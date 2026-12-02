"""Addressed reads over `memory_units`: get, scan, count, tags, consolidation state.

Not retrieval — nothing here ranks. These are the queries behind the curation
detail view, export, the bank-stats panel and the consolidation queue, lifted out
of the call sites that used to issue them inline (``memory_engine``,
``transfer/export``, ``consolidation/consolidator``) so
:class:`~hindsight_api.engine.memories.postgres.PostgresMemories` can delegate
rather than embed SQL.

Every function takes the live connection and Hindsight's ``fq_table`` resolver, so
each one runs inside whatever transaction the caller already holds; none of them
acquires a connection of its own.

**Cursor semantics.** ``scan_memories``'s ``page_token`` is opaque to callers, and
here it is a *keyset* — ``<created_at iso>|<id>`` of the last row returned — against
the scan's fixed ``ORDER BY created_at, id``. Each page seeks past that row instead
of counting rows from the start, so a full walk is linear rather than quadratic, and
a row deleted behind the cursor no longer shifts the next page onto a row it skips.
An empty token means "start at the beginning", and an empty token comes back once
the walk is exhausted (i.e. the final short page). A keyset cursor is still a
position rather than a snapshot — exactly the guarantee
:class:`~hindsight_api.engine.memories.base.ScanPage` documents:
rows written or deleted mid-walk can shift later pages, so a scan is
eventually-complete browsing rather than a consistent iterator. ``skip`` is applied
*on top of* the decoded cursor, so a caller that pages with both should pass
``skip`` only on the first call — the returned token already accounts for it.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from ...search.tags import (
    TagGroup,
    TagsMatch,
    build_tag_groups_where_clause,
    build_tags_where_clause,
    build_tags_where_clause_simple,
    tag_clause_is_index_only,
)
from ..base import MemoryScopeWatermark, ScanPage, StoredMemory

# The `memory_units` projection every read here shares. Superset of the by-id
# SELECT the recall source-facts path used (text/fact_type/context/timestamps/
# document_id/chunk_id/tags/metadata), plus the observation bookkeeping columns
# `StoredMemory` carries: source_memory_ids and consolidated_at.
_MEMORY_COLUMNS = """
    id, text, fact_type, context, document_id, chunk_id, tags, metadata,
    proof_count, event_date, occurred_start, occurred_end, mentioned_at,
    created_at, updated_at, source_memory_ids, consolidated_at, observation_scopes
"""

# The scan's order. Fixed (created_at, id) like the export loader's, because a
# keyset cursor is only meaningful against a total order.
_SCAN_ORDER = "ORDER BY created_at, id"


def _as_json(value: Any) -> Any:
    """Coerce an asyncpg JSONB column (str or already-decoded) to a Python object.

    Connections differ in whether a JSONB codec is registered, so the column
    arrives either as text or as the decoded object.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            # A valid scalar such as `"combined"` arrives already decoded on
            # connections that do register a decoder.
            return value
    return value


def _as_uuids(unit_ids: list[Any]) -> list[uuid.UUID]:
    """Unit ids as UUIDs, dropping anything unparseable.

    A malformed id is treated the same way a deleted one is — simply absent from
    the result — rather than failing the whole read.
    """
    out: list[uuid.UUID] = []
    for unit_id in unit_ids or []:
        if isinstance(unit_id, uuid.UUID):
            out.append(unit_id)
            continue
        try:
            out.append(uuid.UUID(str(unit_id)))
        except (ValueError, AttributeError, TypeError):
            continue
    return out


def _column(row: Any, name: str, default: Any = None) -> Any:
    """One column of an asyncpg Record, tolerating a narrower projection."""
    try:
        return row[name]
    except (KeyError, IndexError):
        return default


def _stored_from_row(row: Any) -> StoredMemory:
    """Map a `memory_units` row onto :class:`StoredMemory`.

    Shared by every read in this module so the row → dataclass mapping exists
    once. ``entity_ids`` stays empty: the unit→entity posting lives in
    `unit_entities` and is served by ``entities_for_units``, not by a join here.
    """
    source_ids = _column(row, "source_memory_ids") or []
    return StoredMemory(
        unit_id=str(row["id"]),
        text=row["text"],
        fact_type=row["fact_type"],
        context=_column(row, "context"),
        document_id=_column(row, "document_id"),
        chunk_id=str(_column(row, "chunk_id")) if _column(row, "chunk_id") else None,
        tags=list(_column(row, "tags") or []),
        metadata=_as_json(_column(row, "metadata")),
        proof_count=_column(row, "proof_count") or 1,
        event_date=_column(row, "event_date"),
        occurred_start=_column(row, "occurred_start"),
        occurred_end=_column(row, "occurred_end"),
        mentioned_at=_column(row, "mentioned_at"),
        created_at=_column(row, "created_at"),
        updated_at=_column(row, "updated_at"),
        source_memory_ids=[str(sid) for sid in source_ids],
        consolidated_at=_column(row, "consolidated_at"),
        # Consolidation routes a candidate by its scopes, so this has to survive
        # the trip through the store rather than being re-queried per memory.
        observation_scopes=_as_json(_column(row, "observation_scopes")),
    )


@dataclass(frozen=True)
class _ScanCursor:
    """The last row a scan page returned: where the next page starts after."""

    created_at: datetime
    unit_id: uuid.UUID


def _encode_page_token(created_at: datetime, unit_id: uuid.UUID | str) -> str:
    return f"{created_at.isoformat()}|{unit_id}"


def _decode_page_token(page_token: str) -> _ScanCursor | None:
    """Decode the keyset cursor. Empty or malformed both mean "start"."""
    if not page_token:
        return None
    try:
        created_at, unit_id = page_token.split("|", 1)
        return _ScanCursor(created_at=datetime.fromisoformat(created_at), unit_id=uuid.UUID(unit_id))
    except ValueError:
        return None


async def get_memories(
    *, conn, fq_table: Callable[[str], str], bank_id: str, unit_ids: list[str]
) -> list[StoredMemory]:
    """Fetch memories by id. Missing or deleted ids are simply absent."""
    ids = _as_uuids(unit_ids)
    if not ids:
        return []
    rows = await conn.fetch(
        f"""
        SELECT {_MEMORY_COLUMNS}
        FROM {fq_table("memory_units")}
        WHERE bank_id = $1 AND id = ANY($2::uuid[])
        """,
        bank_id,
        ids,
    )
    return [_stored_from_row(row) for row in rows]


async def _semantic_edges(
    *, conn, fq_table: Callable[[str], str], bank_id: str, unit_ids: list[uuid.UUID]
) -> dict[str, list[tuple[str, float]]]:
    """Derived kNN edges for ``unit_ids``, keyed by unit id.

    Walked in both directions, like the graph arm's semantic expansion: a
    `memory_links` row is written once, so a unit's neighbourhood is the union of
    the edges leaving it and those arriving at it.
    """
    if not unit_ids:
        return {}
    rows = await conn.fetch(
        f"""
        SELECT from_unit_id AS unit_id, to_unit_id AS target_id, weight
        FROM {fq_table("memory_links")}
        WHERE bank_id = $1 AND link_type = 'semantic' AND from_unit_id = ANY($2::uuid[])
        UNION ALL
        SELECT to_unit_id AS unit_id, from_unit_id AS target_id, weight
        FROM {fq_table("memory_links")}
        WHERE bank_id = $1 AND link_type = 'semantic' AND to_unit_id = ANY($2::uuid[])
        """,
        bank_id,
        unit_ids,
    )
    edges: dict[str, list[tuple[str, float]]] = {}
    for row in rows:
        edges.setdefault(str(row["unit_id"]), []).append((str(row["target_id"]), float(row["weight"] or 0.0)))
    return edges


async def scan_memories(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    fact_types: list[str] | None = None,
    limit: int = 100,
    page_token: str = "",
    tags: list[str] | None = None,
    tags_match: TagsMatch = "any",
    tag_groups: list | None = None,
    document_id: str | None = None,
    metadata_equals: dict[str, str] | None = None,
    skip: int = 0,
    include_edges: bool = False,
) -> ScanPage:
    """Page through stored memories. A full walk — for browsing and export only.

    See the module docstring for the ``page_token`` (keyset) cursor semantics.
    """
    if limit is None or limit <= 0:
        return ScanPage()

    where: list[str] = ["bank_id = $1"]
    params: list[Any] = [bank_id]

    if fact_types:
        params.append(list(fact_types))
        where.append(f"fact_type = ANY(${len(params)})")

    if document_id is not None:
        # A real column here, which is why it is not folded into
        # `metadata_equals`: only a store without the column keeps it in the bag.
        params.append(document_id)
        where.append(f"document_id = ${len(params)}")

    if metadata_equals:
        # str→str equality across every key, which is exactly JSONB containment.
        params.append(json.dumps(metadata_equals))
        where.append(f"metadata @> ${len(params)}::jsonb")

    # The tags clause owns its own `AND` prefix and, per the helper's contract,
    # only consumes a bind param when `tags` is non-empty (match="exact" with no
    # tags is the untagged/global scope and needs none).
    tags_clause = build_tags_where_clause_simple(tags, len(params) + 1, match=tags_match)
    if tags:
        params.append(list(tags))

    # Compound tag groups (AND/OR/NOT trees), AND-ed on. Also owns its `AND` prefix and appends
    # one bind param per leaf; empty/absent groups yield no clause and no params.
    built = build_tag_groups_where_clause(tag_groups, param_offset=len(params) + 1)
    groups_clause = built.sql
    group_params = built.params
    params.extend(group_params)

    # Seek past the last row returned. Spelled out rather than as a row comparison
    # `(created_at, id) > (...)` because Oracle runs this same statement and has none.
    cursor = _decode_page_token(page_token)
    if cursor is not None:
        params.extend([cursor.created_at, cursor.unit_id])
        at, uid = len(params) - 1, len(params)
        where.append(f"(created_at > ${at} OR (created_at = ${at} AND id > ${uid}))")

    offset = max(int(skip or 0), 0)
    params.append(limit)
    limit_idx = len(params)
    params.append(offset)
    offset_idx = len(params)

    rows = await conn.fetch(
        f"""
        SELECT {_MEMORY_COLUMNS}
        FROM {fq_table("memory_units")}
        WHERE {" AND ".join(where)} {tags_clause} {groups_clause}
        {_SCAN_ORDER}
        LIMIT ${limit_idx} OFFSET ${offset_idx}
        """,
        *params,
    )

    memories = [_stored_from_row(row) for row in rows]
    if include_edges and memories:
        edges = await _semantic_edges(
            conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=_as_uuids([m.unit_id for m in memories])
        )
        for memory in memories:
            memory.semantic_edges = edges.get(memory.unit_id, [])

    # A short page means the walk is exhausted, so the cursor goes empty.
    next_token = _encode_page_token(rows[-1]["created_at"], rows[-1]["id"]) if len(rows) == limit else ""
    return ScanPage(memories=memories, next_page_token=next_token)


async def count_memories(*, conn, fq_table: Callable[[str], str], bank_id: str) -> dict[str, int]:
    """Live memory count per fact_type. The bank-stats node counts."""
    rows = await conn.fetch(
        f"""
        SELECT fact_type, COUNT(*) as count
        FROM {fq_table("memory_units")}
        WHERE bank_id = $1
        GROUP BY fact_type
        """,
        bank_id,
    )
    return {row["fact_type"]: int(row["count"]) for row in rows}


async def list_tags(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    pattern: str | None = None,
    limit: int = 100,
    offset: int = 0,
    tag_groups: list[TagGroup] | None = None,
) -> dict[str, Any]:
    """One page of a bank's tag histogram: ``{"items": [{tag, count}], "total", "limit", "offset"}``.

    ``memory_units`` lives in SQL for this store, so the wildcard filter, the
    ``count DESC, tag ASC`` ordering and the paging all run in SQL — the whole
    histogram never crosses the wire. The dialect fragments come from
    ``build_tag_listing_parts`` (``unnest`` on Postgres, ``JSON_TABLE`` on Oracle):
    this module backs both dialects, so it must not inline either one's SQL.
    """
    from ...db import create_data_access_ops

    ops = create_data_access_ops(getattr(conn, "backend_type", "postgresql"))
    tag_parts = ops.build_tag_listing_parts(fq_table("memory_units"))
    tag_source = tag_parts.tag_source
    non_empty_check = tag_parts.non_empty_check
    tag_col = tag_parts.tag_col
    bank_prefix = tag_parts.bank_prefix

    params: list[Any] = [bank_id]
    pattern_clause = ""
    if pattern:
        # '*' is the wildcard, matched case-insensitively — same anchored ILIKE semantics as before.
        params.append(pattern.replace("*", "%"))
        pattern_clause = f"AND {tag_col} ILIKE $2"
    # A caller's forced tag scope: only memories it admits contribute tags or counts.
    groups = build_tag_groups_where_clause(tag_groups, len(params) + 1, table_alias=bank_prefix)
    params.extend(groups.params)

    total_row = await conn.fetchrow(
        f"""
        SELECT COUNT(DISTINCT {tag_col}) as total
        FROM {tag_source}
        WHERE {bank_prefix}bank_id = $1 {non_empty_check}
        {pattern_clause} {groups.sql}
        """,
        *params,
    )
    total = int(total_row["total"]) if total_row else 0

    limit_param = len(params) + 1
    offset_param = len(params) + 2
    params.extend([limit, offset])
    rows = await conn.fetch(
        f"""
        SELECT {tag_col} as tag, COUNT(*) as count
        FROM {tag_source}
        WHERE {bank_prefix}bank_id = $1 {non_empty_check}
        {pattern_clause} {groups.sql}
        GROUP BY {tag_col}
        ORDER BY count DESC, {tag_col} ASC
        LIMIT ${limit_param} OFFSET ${offset_param}
        """,
        *params,
    )
    return {
        "items": [{"tag": row["tag"], "count": int(row["count"])} for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


async def find_unconsolidated(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    fact_types: list[str],
    limit: int,
    scope_tags: list[str] | None = None,
) -> list[StoredMemory]:
    """Memories not yet folded into an observation, oldest first.

    The consolidator's candidate query: never consolidated, never *failed* to
    consolidate (a memory the LLM could not handle must not be retried forever),
    ordered by ``created_at`` so the queue drains in arrival order. ``scope_tags``
    is the same ``tags @> scope`` containment the job's scope filter uses — the
    job ORs several scopes together; one scope is passed here.
    """
    where = [
        "bank_id = $1",
        "consolidated_at IS NULL",
        "consolidation_failed_at IS NULL",
    ]
    params: list[Any] = [bank_id]
    if fact_types:
        params.append(list(fact_types))
        where.append(f"fact_type = ANY(${len(params)})")
    if scope_tags:
        params.append(list(scope_tags))
        where.append(f"tags @> ${len(params)}::varchar[]")
    params.append(limit)

    rows = await conn.fetch(
        f"""
        SELECT {_MEMORY_COLUMNS}
        FROM {fq_table("memory_units")}
        WHERE {" AND ".join(where)}
        ORDER BY created_at ASC
        LIMIT ${len(params)}
        """,
        *params,
    )
    return [_stored_from_row(row) for row in rows]


async def count_unconsolidated(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    fact_types: list[str],
    scopes: list[list[str] | None],
    limit: int,
) -> int:
    """Bounded ``COUNT(*)`` of unconsolidated candidates matching any scope — the cheap counterpart
    to :func:`find_unconsolidated` that never ships a row.

    Same predicates as ``find_unconsolidated`` (never consolidated, never failed, matching
    fact_type), with the scopes OR'd as ``tags @> scope`` containment. ``id`` is the PK so each row
    counts once; the inner ``LIMIT`` floors the count at ``limit`` exactly as walking that many rows
    would, so a huge backlog stays a single index count instead of a 17-column fetch.

    The inner ``ORDER BY created_at`` does not change the count — any ``limit`` rows count the
    same — but it is what makes Postgres use ``idx_memory_units_unconsolidated (bank_id,
    created_at)``. Without it the planner overestimates the pending rows, expects a seq scan to hit
    ``limit`` early, and reads the whole table when nothing is pending: 756 ms vs 2.5 ms on a
    354k-row bank (#6415). ``find_unconsolidated`` orders the same way and gets the same index.
    """
    where = ["bank_id = $1", "consolidated_at IS NULL", "consolidation_failed_at IS NULL"]
    params: list[Any] = [bank_id]
    if fact_types:
        params.append(list(fact_types))
        where.append(f"fact_type = ANY(${len(params)})")
    # An unscoped entry (None) matches every row, collapsing the OR to no tag filter at all.
    scope_clauses: list[str] = []
    unscoped = any(scope is None for scope in scopes)
    if not unscoped:
        for scope in scopes:
            params.append(list(scope or []))
            scope_clauses.append(f"tags @> ${len(params)}::varchar[]")
        if scope_clauses:
            where.append("(" + " OR ".join(scope_clauses) + ")")
    params.append(limit)
    row = await conn.fetchrow(
        f"""
        SELECT COUNT(*) AS c FROM (
            SELECT 1 FROM {fq_table("memory_units")}
            WHERE {" AND ".join(where)}
            ORDER BY created_at
            LIMIT ${len(params)}
        ) sub
        """,
        *params,
    )
    return int(row["c"]) if row else 0


async def mark_consolidated(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    unit_ids: list[str],
    when: datetime | None,
    failed: bool = False,
) -> None:
    """Stamp (or clear, with ``when=None``) the consolidated marker on sources.

    ``failed`` writes ``consolidation_failed_at`` instead of ``consolidated_at``,
    which is what keeps a memory the LLM could not consolidate out of the queue.

    ``when=None`` clears the column rather than stamping it — that is how a source
    is requeued once the observation built on it is deleted. The clear keeps the
    ``fact_type IN ('experience', 'world')`` guard the requeue sites carry:
    observations are never themselves consolidated, so nothing about them should
    be reset by a requeue.

    ``updated_at`` is deliberately left alone — the one exception to the contract
    documented on ``META_UPDATED_AT`` (``memories.base``) that every other write
    path owes the column. Consolidation bookkeeping is not an edit to the memory, and
    bumping it would make every consolidation pass look like a write to the
    staleness check below.
    """
    ids = _as_uuids(unit_ids)
    if not ids:
        return
    column = "consolidation_failed_at" if failed else "consolidated_at"
    guard = "" if when is not None else " AND fact_type IN ('experience', 'world')"
    # A fact that consolidates (or is requeued) starts its outage count over.
    reset = "" if failed else ", consolidation_outage_failures = NULL, consolidation_outage_at = NULL"
    await conn.execute(
        f"""
        UPDATE {fq_table("memory_units")}
        SET {column} = $1{reset}
        WHERE bank_id = $2 AND id = ANY($3::uuid[]){guard}
        """,
        when,
        bank_id,
        ids,
    )


async def record_consolidation_outage(
    *, conn, fq_table: Callable[[str], str], bank_id: str, unit_id: str, now: datetime, min_interval: timedelta
) -> int:
    """Count a consolidation run a provider outage stopped on this memory; return the total.

    Counted at most once per ``min_interval``: a run inside it returns the count unchanged.
    Bookkeeping like ``mark_consolidated``: ``updated_at`` stays put.
    """
    count = await conn.fetchval(
        f"""
        UPDATE {fq_table("memory_units")}
        SET consolidation_outage_failures = CASE
                WHEN consolidation_outage_at IS NULL OR consolidation_outage_at <= $3
                THEN COALESCE(consolidation_outage_failures, 0) + 1
                ELSE COALESCE(consolidation_outage_failures, 0) END,
            consolidation_outage_at = CASE
                WHEN consolidation_outage_at IS NULL OR consolidation_outage_at <= $3
                THEN CAST($4 AS TIMESTAMP WITH TIME ZONE) ELSE consolidation_outage_at END
        WHERE bank_id = $1 AND id = $2
        RETURNING consolidation_outage_failures
        """,
        bank_id,
        _as_uuids([unit_id])[0],
        now - min_interval,
        now,
    )
    return int(count or 0)


async def any_memory_updated_since(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    since: datetime,
    fact_types: list[str] | None = None,
    tags: list[str] | None = None,
    tags_match: TagsMatch = "any",
    tag_groups: list | None = None,
) -> bool:
    """Whether any memory in ``bank_id``'s scope was written after ``since``.

    Backs the mental-model staleness check. Two shapes, because which index can
    answer it depends on the scope, and the wrong one walks the bank (#4169):

    * **Tag-indexable scopes** — the ``_strict`` modes and ``exact``, whose clause
      is a bare ``tags @>``/``&&`` (see
      :func:`~...search.tags.tag_clause_is_index_only`) — ask ``bool_or(updated_at
      > since)`` with the *tag predicate alone* in the WHERE. Leaving
      ``updated_at`` out of the WHERE is the whole point: it makes ``tags`` the
      only index-eligible filter, so the planner reaches
      ``idx_memory_units_tags`` and reads just the scope's own rows. Put the time
      predicate back and it prefers a scan (measured: a seq scan of the bank).
      Cost is then the size of the scope, not the size of the bank. ``bank_id``
      stays in the WHERE and is still enforced, but as a recheck on the heap rather
      than an index condition — that index is not bank-scoped, so a tag many banks
      share costs their rows too. Bounded by the tag, and still far below a walk of
      every write since the watermark.
    * **Everything else** — ``any``/``all`` (whose ``OR tags IS NULL`` disjunct no
      index can serve), an untagged scope, and compound ``tag_groups`` — keep the
      bounded ``LIMIT 1`` existence test on ``(bank_id, updated_at)``. It stops at
      the first hit, which is fast whenever the answer is "stale"; when it is not,
      it walks every memory written since ``since``, and the caller's bank-wide
      watermark check is what keeps it off that path (see
      ``MemoryEngine.compute_mental_model_is_stale``).

    Measured on 100k rows, one quiet scope: 16-21ms on the ``LIMIT 1`` shape
    against 0.6-0.9ms on the aggregate; for a hot scope the aggregate costs
    1.9-3.1ms against 1.1-1.6ms, which is the trade — bounded by the scope
    instead of by the bank.

    The scope is the mental model's: its flat tags (or the compound
    ``tag_groups``) plus an optional ``fact_types`` restriction. This is where the
    staleness query's WHERE lives, so the same scope that gates a refresh decides
    whether one is due.
    """
    # `since` is bound as $2 either way: in the WHERE for the LIMIT 1 shape, in the
    # aggregate's own expression for the indexable one.
    #
    # Postgres only. The aggregate shape exists to reach a GIN index that Oracle has
    # no counterpart for — its rewriter turns `tags @>` / `&&` into JSON_TABLE
    # existence predicates, which no index serves either way — and `bool_or` is not
    # an Oracle aggregate at all, so on Oracle this would be a syntax error rather
    # than a slower plan. Oracle keeps the LIMIT 1 shape, which rewrites cleanly.
    indexable = (
        getattr(conn, "backend_type", "postgresql") == "postgresql"
        and not tag_groups
        and tag_clause_is_index_only(tags, tags_match)
    )
    params: list[Any] = [bank_id, since]
    where = ["bank_id = $1"] if indexable else ["bank_id = $1", "updated_at > $2"]

    built = build_tags_where_clause(tags, param_offset=len(params) + 1, match=tags_match)
    tag_clause = built.sql
    tag_params = built.params
    next_param = built.next_param_offset
    if tag_clause:
        where.append(tag_clause.removeprefix("AND "))
        params.extend(tag_params)

    built = build_tag_groups_where_clause(tag_groups, param_offset=next_param)
    group_clause = built.sql
    group_params = built.params
    if group_clause:
        where.append(group_clause.removeprefix("AND "))
        params.extend(group_params)
    # Untagged, no tag_groups → no tag constraint, matching any memory in the bank.

    if fact_types:
        params.append(list(fact_types))
        where.append(f"fact_type = ANY(${len(params)}::text[])")

    if indexable:
        # bool_or over an empty match set is NULL, which is "no in-scope memory at
        # all" — not stale, same as the LIMIT 1 shape returning no row.
        hit = await conn.fetchval(
            f"SELECT bool_or(updated_at > $2) FROM {fq_table('memory_units')} WHERE {' AND '.join(where)}",
            *params,
        )
        return bool(hit)

    row = await conn.fetchval(
        f"SELECT 1 FROM {fq_table('memory_units')} WHERE {' AND '.join(where)} LIMIT 1",
        *params,
    )
    return row is not None


@dataclass(frozen=True)
class _ScopeWhere:
    sql: str
    params: list[Any]


async def newest_memory_updated_at(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    until: datetime,
    since: datetime | None = None,
    fact_types: list[str] | None = None,
    tags: list[str] | None = None,
    tags_match: TagsMatch = "any",
    tag_groups: list | None = None,
) -> datetime | None:
    """``MAX(updated_at)`` over ``bank_id``'s scope within ``(since, until]``.

    Only rows visible to this statement count, which is the point: a row whose
    writing transaction has not committed yet is left out of the max, so once it
    commits it is still newer than the watermark the refresh persists and the next
    staleness check catches it.
    """
    is_oracle = getattr(conn, "backend_type", None) == "oracle"
    scope = _refresh_scope_where(bank_id, until, since, fact_types, tags, tags_match, tag_groups, is_oracle=is_oracle)
    if is_oracle:
        # Oracle's DESC index key is SYS_EXTRACT_UTC(updated_at), so MAX(timestamp
        # with time zone) cannot use it while preserving the original zone. The hint
        # stops a peeked bind from settling on IDX_MU_BANK_ID plus a sort (#6771).
        return await conn.fetchval(
            f"SELECT /*+ INDEX(m idx_mu_bank_updated_at) */ updated_at FROM {fq_table('memory_units')} m "
            f"WHERE {scope.sql} ORDER BY SYS_EXTRACT_UTC(updated_at) DESC FETCH FIRST 1 ROW ONLY",
            *scope.params,
        )
    return await conn.fetchval(
        f"SELECT MAX(updated_at) FROM {fq_table('memory_units')} WHERE {scope.sql}",
        *scope.params,
    )


async def memories_updated_between(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    until: datetime,
    since: datetime,
    limit: int,
    fact_types: list[str] | None = None,
    tags: list[str] | None = None,
    tags_match: TagsMatch = "any",
    tag_groups: list | None = None,
) -> list[StoredMemory]:
    """The memories :func:`newest_memory_updated_at` takes the max over, oldest first, at most ``limit``."""
    is_oracle = getattr(conn, "backend_type", None) == "oracle"
    scope = _refresh_scope_where(bank_id, until, since, fact_types, tags, tags_match, tag_groups, is_oracle=is_oracle)
    order_col = "SYS_EXTRACT_UTC(updated_at)" if is_oracle else "updated_at"
    rows = await conn.fetch(
        f"SELECT {_MEMORY_COLUMNS} FROM {fq_table('memory_units')} WHERE {scope.sql} "
        f"ORDER BY {order_col}, id LIMIT ${len(scope.params) + 1}",
        *scope.params,
        limit,
    )
    return [_stored_from_row(row) for row in rows]


def _refresh_scope_where(
    bank_id: str,
    until: datetime,
    since: datetime | None,
    fact_types: list[str] | None,
    tags: list[str] | None,
    tags_match: TagsMatch,
    tag_groups: list | None,
    *,
    is_oracle: bool = False,
) -> _ScopeWhere:
    """A refresh's scope within ``(since, until]`` as a WHERE clause and its params."""
    until_bound = until if (not is_oracle or until.tzinfo is not None) else until.replace(tzinfo=timezone.utc)
    params: list[Any] = [bank_id, until_bound]
    if is_oracle:
        where = [
            "bank_id = $1",
            "SYS_EXTRACT_UTC(updated_at) <= SYS_EXTRACT_UTC(CAST($2 AS TIMESTAMP WITH TIME ZONE))",
        ]
    else:
        where = ["bank_id = $1", "updated_at <= $2"]
    if since is not None:
        since_bound = since if (not is_oracle or since.tzinfo is not None) else since.replace(tzinfo=timezone.utc)
        params.append(since_bound)
        idx = len(params)
        if is_oracle:
            where.append(f"SYS_EXTRACT_UTC(updated_at) > SYS_EXTRACT_UTC(CAST(${idx} AS TIMESTAMP WITH TIME ZONE))")
        else:
            where.append(f"updated_at > ${idx}")

    built = build_tags_where_clause(tags, param_offset=len(params) + 1, match=tags_match)
    if built.sql:
        where.append(built.sql.removeprefix("AND "))
        params.extend(built.params)

    built = build_tag_groups_where_clause(tag_groups, param_offset=len(params) + 1)
    if built.sql:
        where.append(built.sql.removeprefix("AND "))
        params.extend(built.params)
    # Untagged, no tag_groups → no tag constraint, matching any memory in the bank.

    if fact_types:
        params.append(list(fact_types))
        where.append(f"fact_type = ANY(${len(params)}::text[])")
    return _ScopeWhere(sql=" AND ".join(where), params=params)


async def latest_memory_write_at(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
) -> datetime | None:
    """The newest ``updated_at`` across ``bank_id``'s memories, or None if it has none.

    The bank-wide half of the staleness question, and the cheap one: ``MAX`` over
    the leading column of ``idx_memory_units_bank_updated_at`` is a single backward
    index probe, whatever the bank's size. A mental model that has read the
    memories at or past this cannot be stale however its scope is drawn, which is
    what lets the staleness surfaces skip the scoped scan entirely on a bank whose
    writes have not moved since.
    """
    if getattr(conn, "backend_type", None) == "oracle":
        # Selecting the row, rather than MAX(timestamp with time zone), lets Oracle
        # walk its SYS_EXTRACT_UTC-based index and still return the original timestamp.
        return await conn.fetchval(
            f"SELECT /*+ INDEX(m idx_mu_bank_updated_at) */ updated_at FROM {fq_table('memory_units')} m "
            "WHERE bank_id = $1 ORDER BY SYS_EXTRACT_UTC(updated_at) DESC FETCH FIRST 1 ROW ONLY",
            bank_id,
        )
    return await conn.fetchval(
        f"SELECT MAX(updated_at) FROM {fq_table('memory_units')} WHERE bank_id = $1",
        bank_id,
    )


@dataclass(frozen=True)
class _ScopeGroupKey:
    """What makes two staleness scopes answerable by one query.

    Scopes with the same tag clause *and* the same query shape share a prepared
    plan, so they are asked together; anything else needs its own statement.
    """

    tag_clause: str
    """The generated tag predicate, phrased over the joined scope's `s.tags`."""

    indexable: bool
    """Whether that predicate can be answered from the GIN index on ``tags`` alone."""


@dataclass(frozen=True)
class _ScopeFilterKey:
    """What makes two scopes in one group the same filter, so one lookup answers both.

    Sorted, because every tag mode and the fact-type filter are set semantics:
    ``[a, b]`` and ``[b, a]`` select the same rows.
    """

    tags: tuple[str, ...]
    fact_types: tuple[str, ...]


async def any_memory_updated_since_batch(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    scopes: list["MemoryScopeWatermark"],
) -> dict[str, bool]:
    """:func:`any_memory_updated_since` for many scopes, in one query per scope *shape*.

    The page tree and the mental-model list ask this for every model in the
    bank on a poll, and one round-trip each is what made the exact answer look
    expensive. Scopes are grouped by the tag clause they generate and the query
    shape it implies (a bank's pages almost always share both), each group is
    joined against its scope set as JSON, and every group is a single prepared
    plan however many pages it covers.

    Which of the two shapes a group gets is :func:`any_memory_updated_since`'s
    decision, made per group here — the aggregate over the tag index for scopes
    whose clause that index can serve, the time-ordered ``LIMIT 1`` for the rest.
    Read that docstring first; what follows is what the *batched* form adds.

    Within a group, scopes with the same tags and fact types are asked once. They
    differ only in their cutoff, so each distinct filter is asked for its newest
    matching write, and every page compares its own cutoff against it in Python.
    Asking per page instead re-read the same rows once per page: 53 pages on one
    shared tag paid 53 scans of that tag (#6325).

    Four details in the SQL are load-bearing:

    * ``ORDER BY mu.updated_at DESC`` inside the ``LIMIT 1`` LATERAL. Without it
      the planner estimates the ``LIMIT 1`` will be satisfied early, picks a
      sequential scan, and the whole point is lost (measured: 13 ms per scope
      instead of 0.03 ms). It also makes the row found the filter's newest write,
      which is the answer. The walk starts from the *earliest* cutoff in the
      filter: a later cutoff can only be crossed by a later write, so that row
      answers every page. It is the cheapest form **when the scope has a match**
      — and a walk to the end of the index when it does not. That is the cost the
      other shape exists to avoid, and for the modes still on this one it is the
      caller's bank-wide watermark check that keeps them off it.
    * ``FILTER (WHERE mu.updated_at IS NOT NULL)`` on the aggregate shape's
      ``max``. It never changes the answer (the column is NOT NULL), but a bare
      ``max`` lets the planner rewrite it as a newest-first walk of
      ``(bank_id, updated_at DESC)`` — fast for a hot tag, a walk of the whole bank
      for a filter that matches nothing (measured: 0.5 ms to 15 ms on 100k rows).
      The FILTER keeps it on the tag index, bounded by the scope.
    * A NULL ``latest`` means "nothing written". ``max`` over no rows yields one
      row holding NULL; a ``LIMIT 1`` LATERAL with no match yields NULL through the
      ``LEFT JOIN``. Both read as "not stale".
    * ``LEFT JOIN LATERAL`` rather than a correlated subquery. A scalar subquery
      over a function scan gets no useful row estimate and falls back to a
      sequential scan for the same reason.

    Compound ``tag_groups`` scopes cannot be expressed against a joined row, so
    they fall back to one :func:`any_memory_updated_since` each — they are rare,
    and correctness beats uniformity.

    Postgres only. This module backs both SQL dialects, and Oracle reaches it
    through a regex rewriter that does not model ``jsonb_to_recordset`` or
    ``LATERAL``, so an Oracle connection takes the same per-scope path — which is
    :func:`any_memory_updated_since`, and therefore picks up the same two shapes.
    """
    if not scopes:
        return {}

    if getattr(conn, "backend_type", "postgresql") != "postgresql":
        return {
            scope.key: await any_memory_updated_since(
                conn=conn,
                fq_table=fq_table,
                bank_id=bank_id,
                since=scope.since,
                fact_types=scope.fact_types,
                tags=scope.tags,
                tags_match=scope.tags_match,
                tag_groups=scope.tag_groups,
            )
            for scope in scopes
        }

    table = fq_table("memory_units")
    results: dict[str, bool] = {}

    # Group by the generated clause and the shape it implies: same key, same query
    # text, one plan.
    by_clause: dict[_ScopeGroupKey, list[MemoryScopeWatermark]] = {}
    for scope in scopes:
        if scope.tag_groups:
            results[scope.key] = await any_memory_updated_since(
                conn=conn,
                fq_table=fq_table,
                bank_id=bank_id,
                since=scope.since,
                fact_types=scope.fact_types,
                tags=scope.tags,
                tags_match=scope.tags_match,
                tag_groups=scope.tag_groups,
            )
            continue
        # `s.tags` is the joined scope's tag array, so one clause serves every scope
        # in the group whatever its actual tags. The `mu.` alias is required, not
        # cosmetic: both sides of the join expose a `tags` column, and an unqualified
        # one would resolve by scoping rules rather than by intent.
        built = build_tags_where_clause(scope.tags, table_alias="mu.", match=scope.tags_match, value_expr="s.tags")
        # The shape is part of the group key, not just the clause: the two forms are
        # different SQL, and a mode that can use the tag index must not be folded in
        # with one that cannot.
        indexable = tag_clause_is_index_only(scope.tags, scope.tags_match)
        by_clause.setdefault(_ScopeGroupKey(built.sql, indexable), []).append(scope)

    for key, group in by_clause.items():
        tag_clause = key.tag_clause
        # Pages with the same filter share one answer to "when was the newest
        # matching write?" — only their cutoffs differ. Ask it once per filter and
        # compare each page's own cutoff against it, instead of re-scanning the
        # same rows for every page (#6325).
        by_filter: dict[_ScopeFilterKey, list[MemoryScopeWatermark]] = {}
        for scope in group:
            filter_key = _ScopeFilterKey(tuple(sorted(scope.tags or ())), tuple(sorted(scope.fact_types or ())))
            by_filter.setdefault(filter_key, []).append(scope)
        filters = list(by_filter.values())
        payload = [
            {
                "filter_id": i,
                # The walk shape only needs rows past the earliest cutoff in the
                # filter: a later cutoff can only be crossed by a later write.
                "since": min(_as_utc(scope.since) for scope in scoped).isoformat(),
                "tags": list(scoped[0].tags) if scoped[0].tags else None,
                # Empty means "no fact-type filter", exactly as in the single-scope
                # query; NULL is how the SQL below spells that.
                "fact_types": list(scoped[0].fact_types) if scoped[0].fact_types else None,
            }
            for i, scoped in enumerate(filters)
        ]
        # `tags` must be varchar[], matching memory_units.tags: there is no
        # `varchar[] @> text[]` operator, so a text[] column here fails to resolve
        # the containment operators the tag clauses are built from.
        scope_set = (
            "FROM jsonb_to_recordset($2::jsonb)\n"
            "     AS s(filter_id int, since timestamptz, tags varchar[], fact_types text[])"
        )
        fact_type_clause = "AND (s.fact_types IS NULL OR mu.fact_type = ANY(s.fact_types))"
        if key.indexable:
            # The tag predicate is the only index-eligible filter, deliberately: no
            # time comparison in the WHERE, so the planner reaches the GIN index on
            # `tags` and touches only the filter's own rows. MAX over an empty set
            # is NULL, which reads as "nothing written".
            sql = f"""
            SELECT s.filter_id, h.latest
            {scope_set}
            LEFT JOIN LATERAL (
                SELECT max(mu.updated_at) FILTER (WHERE mu.updated_at IS NOT NULL) AS latest
                FROM {table} mu
                WHERE mu.bank_id = $1
                  {tag_clause}
                  {fact_type_clause}
            ) h ON TRUE
            """
        else:
            sql = f"""
            SELECT s.filter_id, h.latest
            {scope_set}
            LEFT JOIN LATERAL (
                SELECT mu.updated_at AS latest
                FROM {table} mu
                WHERE mu.bank_id = $1
                  AND mu.updated_at > s.since
                  {tag_clause}
                  {fact_type_clause}
                ORDER BY mu.updated_at DESC
                LIMIT 1
            ) h ON TRUE
            """
        rows = await conn.fetch(sql, bank_id, json.dumps(payload))
        for row in rows:
            latest = row["latest"]
            for scope in filters[row["filter_id"]]:
                results[scope.key] = latest is not None and latest > _as_utc(scope.since)

    return results


def _as_utc(value: datetime) -> datetime:
    """Treat a naive timestamp as UTC, so the JSON payload always carries an offset.

    The scope watermarks come from ``TIMESTAMPTZ`` columns and are normally
    aware, but a caller that built one itself may not be; without an offset the
    ``timestamptz`` cast would resolve it against the session's TimeZone.
    """
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


async def live_memory_ids(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    unit_ids: list[Any],
) -> set[str]:
    """Which of ``unit_ids`` still exist in ``bank_id``'s live memories.

    Backs the retraction check: a mental model's grounding is stored as ids on
    ``reflect_response.based_on``, and an id that no longer answers here has been
    retracted — invalidated (moved to the archive), deleted outright, or swept as
    a stale observation. The three are indistinguishable from the document's point
    of view and are treated the same, so this deliberately does not consult
    ``invalidated_memory_units``: "not live" is the whole question.

    Ids that do not parse as UUIDs are dropped rather than raising, so a caller can
    pass a mixed ``based_on`` without pre-filtering — an unparseable id simply
    reads as absent, which is what it is.
    """
    ids = _as_uuids(unit_ids)
    if not ids:
        return set()
    rows = await conn.fetch(
        f"SELECT id FROM {fq_table('memory_units')} WHERE bank_id = $1 AND id = ANY($2::uuid[])",
        bank_id,
        ids,
    )
    return {str(row["id"]) for row in rows}


__all__ = [
    "any_memory_updated_since",
    "any_memory_updated_since_batch",
    "count_memories",
    "find_unconsolidated",
    "get_memories",
    "latest_memory_write_at",
    "list_tags",
    "live_memory_ids",
    "mark_consolidated",
    "scan_memories",
]
