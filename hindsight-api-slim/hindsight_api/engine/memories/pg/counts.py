"""The count/aggregate surfaces: consolidation freshness, per-document counts,
ingestion over time, observation scopes.

Each is one ``GROUP BY`` (or filtered ``COUNT``) over `memory_units`. They back
the stats and admin views, not retrieval, so they are grouped here away from the
addressed reads. The SQL is lifted verbatim from the engine methods that used to
carry it; only the connection and ``fq_table`` resolver are now parameters.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

from ...search.tags import TagClause, TagGroup, build_tag_groups_where_clause
from ..base import NameCount, StatsSummaryAggregates, SummaryMemory

logger = logging.getLogger(__name__)
T = TypeVar("T")

# The stats summary's answers share this budget; one that would run past it is left out (None).
STATS_SUMMARY_QUERY_TIMEOUT_S = 10.0


async def consolidation_freshness(*, conn, fq_table: Callable[[str], str], bank_id: str) -> dict[str, Any]:
    """Last consolidation time, the pending / failed fact counts, and the write watermark, in one scan.

    ``pending`` and ``failed`` are disjoint: pending carries the consolidator's
    own candidate predicate (``consolidated_at IS NULL AND consolidation_failed_at
    IS NULL``, see ``reads.find_unconsolidated``), so it reads as "work the
    consolidator will still do" and drains to zero. A fact the LLM could not
    handle is counted once, under ``failed``, and only leaves that bucket via the
    consolidation-recovery endpoint.

    All four come from a single pass so keeping ``failed`` — part of the
    published contract — costs nothing over reflect()'s ``pending`` read, and
    ``last_memory_write_at`` (the newest ``updated_at`` anywhere in the bank)
    rides along for free. That watermark is what lets a caller decide a mental
    model is up to date without running its own scoped scan: nothing in the bank
    changed since the refresh, so nothing in the model's scope did either.
    """
    row = await conn.fetchrow(
        f"""
        SELECT
            MAX(consolidated_at) AS last_consolidated_at,
            MAX(updated_at) AS last_memory_write_at,
            COUNT(*) FILTER (
                WHERE consolidated_at IS NULL
                  AND consolidation_failed_at IS NULL
                  AND fact_type IN ('experience', 'world')
            ) AS pending,
            COUNT(*) FILTER (WHERE consolidation_failed_at IS NOT NULL AND fact_type IN ('experience', 'world')) AS failed
        FROM {fq_table("memory_units")}
        WHERE bank_id = $1
        """,
        bank_id,
    )
    if row is None:
        return {"last_consolidated_at": None, "last_memory_write_at": None, "pending": 0, "failed": 0}
    return {
        "last_consolidated_at": row["last_consolidated_at"],
        "last_memory_write_at": row["last_memory_write_at"],
        "pending": row["pending"] or 0,
        "failed": row["failed"] or 0,
    }


async def has_pending_consolidation(*, conn, fq_table: Callable[[str], str], bank_id: str) -> bool:
    """Whether the bank has one fact consolidation will still pick up.

    Same predicate as ``consolidation_freshness``'s ``pending``, but stops at the
    first match on ``idx_memory_units_unconsolidated`` instead of counting the bank.
    Reads newest first: consolidation works oldest first, so permanently failed facts
    collect at the old end and would otherwise be stepped over one by one.
    """
    found = await conn.fetchval(
        f"""
        SELECT 1 FROM {fq_table("memory_units")}
        WHERE bank_id = $1
          AND consolidated_at IS NULL
          AND consolidation_failed_at IS NULL
          AND fact_type IN ('experience', 'world')
        ORDER BY created_at DESC
        LIMIT 1
        """,
        bank_id,
    )
    return found is not None


async def link_counts(*, conn, fq_table: Callable[[str], str], bank_id: str) -> dict[str, int]:
    """``{link_type: count}`` of live links in a bank.

    Non-entity links (temporal / semantic / caused_by) are a single ``GROUP BY`` over
    ``memory_links``. Entity links are no longer stored there — they are derived on demand
    from ``unit_entities``, replicating the historical writer cap of ``MAX_LINKS_PER_ENTITY``
    bidirectional edges per shared entity — so they are aggregated to one ``entity`` scalar.
    """
    max_links_per_entity = 10
    non_entity_link_rows = await conn.fetch(
        f"""
        SELECT link_type, COUNT(*) as count
        FROM {fq_table("memory_links")}
        WHERE bank_id = $1
        GROUP BY link_type
        """,
        bank_id,
    )
    entity_total_row = await conn.fetchrow(
        f"""
        WITH per_entity AS (
            SELECT ue.entity_id, COUNT(*) AS n
            FROM {fq_table("unit_entities")} ue
            JOIN {fq_table("memory_units")} mu ON mu.id = ue.unit_id
            WHERE mu.bank_id = $1
            GROUP BY ue.entity_id
        )
        -- Each of the n units sharing an entity links to up to LEAST(n - 1, cap) others.
        SELECT COALESCE(SUM(n * LEAST(n - 1, $2)), 0)::bigint AS count
        FROM per_entity
        """,
        bank_id,
        max_links_per_entity,
    )
    entity_link_total = int(entity_total_row["count"] or 0) if entity_total_row else 0
    counts: dict[str, int] = {row["link_type"]: row["count"] for row in non_entity_link_rows}
    if entity_link_total > 0:
        counts["entity"] = entity_link_total
    return counts


async def document_memory_counts(
    *, conn, fq_table: Callable[[str], str], bank_id: str, document_ids: list[str]
) -> dict[str, int]:
    """Live memory count per document id, for the ids given."""
    if not document_ids:
        return {}
    rows = await conn.fetch(
        f"""
        SELECT document_id, COUNT(*) AS unit_count
        FROM {fq_table("memory_units")}
        WHERE bank_id = $1 AND document_id = ANY($2::text[])
        GROUP BY document_id
        """,
        bank_id,
        list(document_ids),
    )
    return {row["document_id"]: row["unit_count"] for row in rows}


async def memories_timeseries(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    time_field: str,
    trunc: str,
    since: datetime,
    tag_groups: list[TagGroup] | None = None,
) -> list[dict[str, Any]]:
    """Memories bucketed by ``time_field`` (truncated to ``trunc``) and fact_type.

    ``time_field`` is whitelisted by the caller before it reaches here — it is
    interpolated into SQL. Event-time fields fall back to ``created_at`` per row so
    rows without an event timestamp still appear.
    """
    bucket_expr = time_field if time_field == "created_at" else f"COALESCE({time_field}, created_at)"
    # On the created_at chart, `updated_at >= $2` drops no row: a memory's updated_at
    # is never earlier than its created_at (pinned by
    # test_memories_timeseries_counts_every_row_in_the_window). It lets the planner read
    # only the window through `(bank_id, updated_at DESC)` instead of scanning the whole
    # table (#6950). It does not hold for the COALESCE'd event-time fields.
    window = f"{bucket_expr} >= $2 AND updated_at >= $2" if time_field == "created_at" else f"{bucket_expr} >= $2"
    groups = build_tag_groups_where_clause(tag_groups, 3)
    rows = await conn.fetch(
        f"""
        SELECT date_trunc('{trunc}', {bucket_expr} AT TIME ZONE 'UTC') AS bucket,
               fact_type, COUNT(*) AS count
        FROM {fq_table("memory_units")}
        WHERE bank_id = $1 AND {window} {groups.sql}
        GROUP BY bucket, fact_type
        ORDER BY bucket
        """,
        bank_id,
        since,
        *groups.params,
    )
    return [{"bucket": r["bucket"], "fact_type": r["fact_type"], "count": r["count"]} for r in rows]


def _utc(when: datetime) -> datetime:
    """Oracle hands a TIMESTAMP WITH TIME ZONE back without its zone; the stored values are UTC."""
    return when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when


async def stats_summary(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    start: datetime,
    end: datetime,
    entity_limit: int,
    tag_groups: list[TagGroup] | None = None,
) -> StatsSummaryAggregates:
    """A bank's ``[start, end)`` summed up in the database: what a year-in-numbers view needs.

    Memories are placed on ``COALESCE(mentioned_at, created_at)``, like the event-time
    timeseries; documents on ``created_at``. Only aggregates and two rows cross the wire.
    Each answer is its own query, and together they get ``STATS_SUMMARY_QUERY_TIMEOUT_S``
    (on both dialects, through ``asyncio.wait_for``): a query that runs past what is left
    comes back ``None``, as does every one after the budget is spent, so a very large bank
    gets a smaller summary instead of a slow one. The cheap answers go first.

    Every query reads the window from a subquery that applies the tag scope on the bare
    ``tags`` column: the Oracle rewriter only translates the tag-group operators there
    (an aliased ``mu.tags`` comes out as ``mu.EXISTS (...)``), the same constraint
    ``_oracle_observation_scope_counts`` works around. The documents' tag expansion
    differs per dialect, so it is written out for each.
    """
    from ...schema import _is_oracle  # noqa: PLC0415

    oracle = _is_oracle()
    groups = build_tag_groups_where_clause(tag_groups, 4)
    params = [bank_id, start, end, *groups.params]
    t = "COALESCE(mentioned_at, created_at)"
    window = f"""(
        SELECT id, text, fact_type, proof_count, {t} AS ts
        FROM {fq_table("memory_units")}
        WHERE bank_id = $1 AND {t} >= $2 AND {t} < $3 {groups.sql}
    ) mu"""
    docs = f"""(
        SELECT tags FROM {fq_table("documents")}
        WHERE bank_id = $1 AND created_at >= $2 AND created_at < $3 {groups.sql}
    ) d"""

    deadline = asyncio.get_running_loop().time() + STATS_SUMMARY_QUERY_TIMEOUT_S

    async def bounded(query: Callable[[], Awaitable[T]]) -> T | None:
        left = deadline - asyncio.get_running_loop().time()
        if left <= 0:
            return None
        try:
            return await asyncio.wait_for(query(), timeout=left)
        except asyncio.TimeoutError:
            logger.warning(f"[stats_summary] out of its {STATS_SUMMARY_QUERY_TIMEOUT_S}s budget for bank {bank_id}")
            return None

    first = await bounded(
        lambda: conn.fetchrow(f"SELECT mu.text AS text, mu.ts AS ts FROM {window} ORDER BY mu.ts LIMIT 1", *params)
    )
    documents = await bounded(lambda: conn.fetchval(f"SELECT COUNT(*) FROM {docs}", *params))
    tag_rows = (
        f"{docs} CROSS APPLY JSON_TABLE(d.tags, '$[*]' COLUMNS (tag VARCHAR2(256) PATH '$')) jt"
        if oracle
        else f"{docs}, unnest(d.tags) AS jt(tag)"
    )
    harnesses = await bounded(
        lambda: conn.fetch(
            f"SELECT jt.tag AS tag, COUNT(*) AS n FROM {tag_rows} WHERE jt.tag LIKE 'harness:%' "
            "GROUP BY jt.tag ORDER BY n DESC, jt.tag",
            *params,
        )
    )
    # NULLS LAST: proof_count is nullable (DEFAULT 1, no NOT NULL), and NULL sorts first descending.
    strongest = await bounded(
        lambda: conn.fetchrow(
            f"SELECT mu.text AS text, mu.proof_count AS proof_count, mu.ts AS ts FROM {window} "
            "WHERE mu.fact_type = 'observation' ORDER BY mu.proof_count DESC NULLS LAST, mu.ts LIMIT 1",
            *params,
        )
    )
    # Last: the join over every memory's entities is the one a very large bank runs out of time on.
    entities = await bounded(
        lambda: conn.fetch(
            f"""
            SELECT e.canonical_name AS name, COUNT(*) AS n
            FROM {window}
            JOIN {fq_table("unit_entities")} ue ON ue.unit_id = mu.id
            JOIN {fq_table("entities")} e ON e.id = ue.entity_id
            GROUP BY e.canonical_name
            ORDER BY n DESC, e.canonical_name
            LIMIT ${groups.next_param_offset}
            """,
            *params,
            entity_limit,
        )
    )
    return StatsSummaryAggregates(
        documents=None if documents is None else int(documents),
        harnesses=None
        if harnesses is None
        else [NameCount(name=r["tag"][len("harness:") :], count=int(r["n"])) for r in harnesses],
        entities=None if entities is None else [NameCount(name=r["name"], count=int(r["n"])) for r in entities],
        strongest_observation=SummaryMemory(
            text=strongest["text"], time=_utc(strongest["ts"]), proof_count=int(strongest["proof_count"] or 1)
        )
        if strongest
        else None,
        first_memory=SummaryMemory(text=first["text"], time=_utc(first["ts"])) if first else None,
    )


async def observation_scope_counts(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    limit: int = 100,
    offset: int = 0,
    tag_groups: list[TagGroup] | None = None,
) -> dict[str, Any]:
    """One page of the bank's observation scope histogram.

    Returns ``{"scopes": [{tags, count}], "total", "limit", "offset"}``. A bank
    can hold as many distinct scopes as it has distinct tag sets, so the
    grouping, the ``count DESC, scope ASC`` ordering and the paging all run in
    SQL — the whole histogram never crosses the wire. ``tag_groups`` (a caller's
    forced tag scope) keeps only the observations it admits.
    """
    from ...schema import _is_oracle  # noqa: PLC0415

    groups = build_tag_groups_where_clause(tag_groups, 2)
    if _is_oracle():
        return await _oracle_observation_scope_counts(
            conn=conn, fq_table=fq_table, bank_id=bank_id, limit=limit, offset=offset, groups=groups
        )
    limit_idx = groups.next_param_offset
    # A scope is the observation's tags, sorted. Sorting per observation is the
    # expensive part, and many observations share the exact same tag list, so
    # count identical lists first (a cheap hash aggregate) and sort only the
    # distinct ones, then merge lists that differ only in order. The page and
    # the total both read that one materialized result. Previously two queries
    # each sorted every observation's tags: 287 ms -> 33 ms at 100k
    # observations over 53 tag sets, 3.2 s -> 0.1 s at 1M (#6328).
    rows = await conn.fetch(
        f"""
        WITH raw_counts AS (
            SELECT tags, COUNT(*) AS count
            FROM {fq_table("memory_units")}
            WHERE bank_id = $1 AND fact_type = 'observation' {groups.sql}
            GROUP BY tags
        ),
        scopes AS MATERIALIZED (
            SELECT COALESCE(ARRAY(SELECT unnest(tags) ORDER BY 1), '{{}}'::text[]) AS scope,
                   SUM(count)::bigint AS count
            FROM raw_counts
            GROUP BY 1
        ),
        page AS (
            SELECT scope, count FROM scopes
            ORDER BY count DESC, scope
            LIMIT ${limit_idx} OFFSET ${limit_idx + 1}
        )
        SELECT tally.total, page.scope, page.count
        FROM (SELECT COUNT(*) AS total FROM scopes) tally
        LEFT JOIN page ON TRUE
        ORDER BY page.count DESC, page.scope
        """,
        bank_id,
        *groups.params,
        limit,
        offset,
    )
    # The LEFT JOIN keeps one row carrying the total when the page is empty
    # (offset past the end); its scope is NULL, while a real untagged scope is '{}'.
    total = int(rows[0]["total"])
    rows = [r for r in rows if r["scope"] is not None]
    return {
        "scopes": [{"tags": list(r["scope"]), "count": int(r["count"])} for r in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


async def _oracle_observation_scope_counts(
    *, conn, fq_table: Callable[[str], str], bank_id: str, limit: int, offset: int, groups: TagClause
) -> dict[str, Any]:
    """Oracle shape of ``observation_scope_counts`` (#6585).

    Oracle keeps ``tags`` as a JSON array in a CLOB, which it cannot group by and which
    has no ``unnest``, so each observation's tags are sorted into a JSON string first and
    the strings are grouped. The ``tags`` column stays unaliased: the SQL rewriter only
    translates the tag-group operators on a bare column name. Ties on ``count`` order by
    that string, not element by element as PostgreSQL does, so a tie can page differently.
    """
    # ponytail: VARCHAR2(4000) caps one observation's sorted tag list at 4000 characters;
    # past that Oracle errors (ORA-40478). Hash-group the CLOB if real tag sets grow that big.
    scopes_sql = f"""
        SELECT scope, COUNT(*) AS n
        FROM (
            SELECT COALESCE(
                (SELECT JSON_ARRAYAGG(jt.val ORDER BY jt.val RETURNING VARCHAR2(4000))
                 FROM JSON_TABLE(tags, '$[*]' COLUMNS (val VARCHAR2(256) PATH '$')) jt),
                '[]') AS scope
            FROM {fq_table("memory_units")}
            WHERE bank_id = $1 AND fact_type = 'observation' {groups.sql}
        )
        GROUP BY scope
    """
    limit_idx = groups.next_param_offset
    rows = await conn.fetch(
        f"""
        SELECT scope, n, COUNT(*) OVER () AS total FROM ({scopes_sql})
        ORDER BY n DESC, scope
        LIMIT ${limit_idx} OFFSET ${limit_idx + 1}
        """,
        bank_id,
        *groups.params,
        limit,
        offset,
    )
    if rows:
        total = int(rows[0]["total"])
    else:
        # Past the last page (or no observations): the window carried no total.
        total = int(await conn.fetchval(f"SELECT COUNT(*) FROM ({scopes_sql})", bank_id, *groups.params) or 0)
    return {
        "scopes": [{"tags": json.loads(r["scope"]), "count": int(r["n"])} for r in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


__all__ = [
    "consolidation_freshness",
    "document_memory_counts",
    "has_pending_consolidation",
    "link_counts",
    "stats_summary",
    "memories_timeseries",
    "observation_scope_counts",
]
