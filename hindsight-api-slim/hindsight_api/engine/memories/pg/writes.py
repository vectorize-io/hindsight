"""Writes against `memory_units`: the fact insert, the deletes, and observation invalidation.

Everything here mutates the memories slice and nothing else. The document row,
the chunks, the entity registry and the link tables stay with their own callers —
what lands in this module is only the statements that touch `memory_units` (and,
on backends that keep one, the `observation_sources` junction that hangs off it).

Each function takes the live connection and Hindsight's ``fq_table`` resolver, so
it runs inside whatever transaction the caller already holds; ``ops`` is the
dialect ops object, which is what lets the same code serve the PG (native array)
and Oracle (junction table) shapes of the observation→source relation.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ....config import get_config
from ...document_history import note_observations_removed
from ..base import StoredMemory

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...retain.types import ProcessedFact

logger = logging.getLogger(__name__)


async def insert_facts(
    *,
    conn,
    ops,
    bank_id: str,
    facts: list[ProcessedFact],
    document_id: str | None = None,
) -> list[str]:
    """Insert facts into the database in batch.

    Args:
        conn: Database connection
        bank_id: Bank identifier
        facts: List of ProcessedFact objects to insert
        document_id: Optional document ID to associate with facts

    Returns:
        List of unit IDs (UUIDs as strings) for the inserted facts, in the same
        order as ``facts``.
    """
    if not facts:
        return []

    # Imported here: `retain` reaches back into the engine for `fq_table`, so a
    # module-level import would close the cycle once the engine imports this store.
    from ...retain.fact_extraction import _sanitize_text
    from ...retain.types import embedding_to_pgvector

    # Prepare data for batch insert
    fact_texts = []
    embeddings = []
    event_dates = []
    occurred_starts = []
    occurred_ends = []
    mentioned_ats = []
    contexts = []
    fact_types = []
    metadata_jsons = []
    chunk_ids = []
    document_ids = []
    tags_list = []
    observation_scopes_list = []
    text_signals_list = []
    attachment_ids_list = []

    for fact in facts:
        fact_texts.append(_sanitize_text(fact.fact_text))
        # Convert embedding to the pgvector literal asyncpg binds to `vector`. Retain
        # carries it packed (`array("f")`), whose `str()` is a repr, not a literal.
        embeddings.append(embedding_to_pgvector(fact.embedding))
        # event_date: Use occurred_start if available, otherwise use mentioned_at
        # This maintains backward compatibility while handling None occurred_start
        event_dates.append(fact.occurred_start if fact.occurred_start is not None else fact.mentioned_at)
        occurred_starts.append(fact.occurred_start)
        occurred_ends.append(fact.occurred_end)
        mentioned_ats.append(fact.mentioned_at)
        contexts.append(_sanitize_text(fact.context))
        fact_types.append(fact.fact_type)
        metadata_jsons.append(json.dumps(fact.metadata))
        chunk_ids.append(fact.chunk_id)
        # Use per-fact document_id if available, otherwise fallback to batch-level document_id
        document_ids.append(fact.document_id if fact.document_id else document_id)
        # Convert tags to JSON string for proper batch insertion (PostgreSQL unnest doesn't handle 2D arrays well)
        tags_list.append(json.dumps(fact.tags if fact.tags else []))
        # observation_scopes: stored as JSONB (string or 2D array), None if not provided
        observation_scopes_list.append(
            json.dumps(fact.observation_scopes) if fact.observation_scopes is not None else None
        )
        # Build text_signals: entity names + date tokens for enriched BM25 indexing
        signal_parts = []
        if fact.entities:
            signal_parts.extend(e.name for e in fact.entities)
        if fact.occurred_start:
            try:
                signal_parts.append(fact.occurred_start.strftime("%B %d %Y").lstrip("0").replace(" 0", " "))
            except (ValueError, AttributeError):
                pass
        if fact.occurred_end and fact.occurred_end != fact.occurred_start:
            try:
                signal_parts.append(fact.occurred_end.strftime("%B %d %Y").lstrip("0").replace(" 0", " "))
            except (ValueError, AttributeError):
                pass
        text_signals_list.append(" ".join(signal_parts) if signal_parts else None)
        # Short ids of the attachments this fact was drawn from, as the extractor
        # attributed them. Empty for a fact stated in the prose — which is most of
        # them, and the reason this is per fact rather than per chunk.
        attachment_ids_list.append(json.dumps(list(dict.fromkeys(fact.attachment_ids))))

    # Batch insert all facts — delegates to DataAccessOps which handles
    # unnest (PG) vs row-by-row (Oracle) transparently.
    config = get_config()

    return await ops.insert_facts_batch(
        conn,
        bank_id,
        fact_texts,
        embeddings,
        event_dates,
        occurred_starts,
        occurred_ends,
        mentioned_ats,
        contexts,
        fact_types,
        metadata_jsons,
        chunk_ids,
        document_ids,
        tags_list,
        observation_scopes_list,
        text_signals_list,
        attachment_ids_list,
        text_search_extension=config.text_search_extension,
    )


async def delete_document(*, conn, fq_table: Callable[[str], str], bank_id: str, document_id: str) -> None:
    """Delete every memory unit belonging to ``document_id``.

    Explicitly delete memory_units by document_id BEFORE deleting the
    document row. The CASCADE from documents→chunks→memory_units only
    catches units that have a non-NULL chunk_id FK. Units with chunk_id=NULL
    (e.g. from partial writes or edge cases) would survive the cascade.
    This explicit delete ensures complete cleanup.

    Called when a document is replaced, so it races the replacement's writes: it
    must remove only what was written *before* this call, never the facts
    arriving moments later — which the ``document_id``/``bank_id`` predicate
    gives for free inside the caller's transaction.
    """
    await conn.execute(
        f"DELETE FROM {fq_table('memory_units')} WHERE document_id = $1 AND bank_id = $2",
        document_id,
        bank_id,
    )


async def delete_observations(*, conn, fq_table: Callable[[str], str], bank_id: str) -> None:
    """Delete all observations in a bank, leaving the facts behind them.

    Only the observation rows: requeuing the surviving sources (clearing
    ``consolidated_at``) and resetting the bank's consolidation timestamp belong
    to the caller, which owns the bank row.
    """
    await conn.execute(
        f"DELETE FROM {fq_table('memory_units')} WHERE bank_id = $1 AND fact_type = 'observation'",
        bank_id,
    )


async def observations_for_sources(
    *,
    conn,
    ops,
    fq_table: Callable[[str], str],
    bank_id: str,
    # `Sequence`, not `list`: a list is invariant, so neither `list[str]` nor `list[UUID]` --
    # what the two callers hold -- is a `list[str | UUID]`. Nothing here mutates it.
    unit_ids: Sequence[str | uuid.UUID],
) -> list[StoredMemory]:
    """Observations consolidated from any of ``unit_ids``.

    Only ``unit_id`` and ``source_memory_ids`` are populated — the caller uses
    them to delete the observations and to work out which sources survive, and
    the rest of the row is about to be deleted anyway.
    """
    if not unit_ids:
        return []

    fact_uuids = [uuid.UUID(str(fid)) if not isinstance(fid, uuid.UUID) else fid for fid in unit_ids]

    if ops is not None and not ops.uses_observation_sources_table:
        # PG: use native array overlap operator
        rows = await conn.fetch(
            f"""
            SELECT id, source_memory_ids
            FROM {fq_table("memory_units")}
            WHERE bank_id = $1
              AND fact_type = 'observation'
              AND source_memory_ids && $2::uuid[]
            """,
            bank_id,
            fact_uuids,
        )
    else:
        # Oracle / default: use observation_sources junction table
        rows = await conn.fetch(
            f"""
            SELECT mu.id, mu.source_memory_ids
            FROM {fq_table("memory_units")} mu
            WHERE mu.bank_id = $1
              AND mu.fact_type = 'observation'
              AND EXISTS (
                  SELECT 1 FROM {fq_table("observation_sources")} os
                  WHERE os.observation_id = mu.id
                    AND os.source_id = ANY($2::uuid[])
              )
            """,
            bank_id,
            fact_uuids,
        )

    return [
        StoredMemory(
            unit_id=str(row["id"]),
            text="",
            fact_type="observation",
            source_memory_ids=[str(src_id) for src_id in (row["source_memory_ids"] or [])],
        )
        for row in rows
    ]


async def delete_stale_observations(
    *,
    conn,
    ops,
    fq_table: Callable[[str], str],
    bank_id: str,
    fact_ids: Sequence[str | uuid.UUID],
    also_lock: Sequence[uuid.UUID] = (),
) -> int:
    """Delete observations whose source memories are about to be removed.

    Mirrors the cleanup performed by ``MemoryEngine.delete_document`` so that
    every code path that removes ``memory_units`` also removes the
    observations derived from them. Without this, ingesting a fresh version
    of a document via the retain pipeline (which does a full-replace
    ``DELETE FROM documents`` cascade) used to leave orphan observations
    pointing at memory IDs that no longer existed.

    For each observation referencing any of ``fact_ids``:
    1. Delete the observation row (its text is stale once even one source
       memory disappears).
    2. Reset ``consolidated_at = NULL`` on the surviving source memories so
       they get re-consolidated under fresh observations on the next run.

    Must be called within an active transaction, before the source memories
    are deleted.

    ``also_lock`` are rows the caller writes next (a tag update's own units, #6653): they join
    the one id-ordered lock pass below, so the caller never takes a lock outside that order.

    Returns the number of observations deleted.
    """
    if not fact_ids and not also_lock:
        return 0

    fact_uuids = [uuid.UUID(str(fid)) if not isinstance(fid, uuid.UUID) else fid for fid in fact_ids]

    affected_obs = (
        await observations_for_sources(conn=conn, ops=ops, fq_table=fq_table, bank_id=bank_id, unit_ids=fact_uuids)
        if fact_uuids
        else []
    )
    # The rows go for good below; the change history keeps their ids (#5638).
    note_observations_removed({obs.unit_id: list(obs.source_memory_ids) for obs in affected_obs}, fact_uuids)

    deleted_set = {str(uid) for uid in fact_uuids}
    obs_ids = [uuid.UUID(obs.unit_id) for obs in affected_obs]
    seen_remaining: set[str] = set()
    remaining_source_ids: list[uuid.UUID] = []
    for obs in affected_obs:
        for src_str in obs.source_memory_ids:
            if src_str not in deleted_set and src_str not in seen_remaining:
                remaining_source_ids.append(uuid.UUID(src_str))
                seen_remaining.add(src_str)

    # Lock every row this sweep touches — the outgoing facts, the observations and their
    # surviving co-sources, which belong to OTHER documents, plus the caller's `also_lock`
    # rows — in one id order before writing any of them. Two sweeps over a shared observation otherwise each hold rows the other
    # writes next and deadlock (#4251). The engine's delete, edit and invalidate paths, which
    # write their facts first, therefore also sweep before that write, so their locks are
    # taken in this order too.
    # The facts only need a writer lock here: their keys are unchanged until the
    # caller's later delete. FOR UPDATE also blocks the relinker's FOR KEY SHARE
    # parent locks while it holds graph_maintenance_queue rows that our caller
    # next enqueues, forming a cross-table deadlock. NO KEY UPDATE still excludes
    # concurrent sweeps and consolidation's FOR SHARE, but lets those FK guards
    # finish; actual DELETEs acquire the stronger lock when they remove a row.
    # In sorted groups of 1,000, each above the one before, so the order holds across them:
    # Oracle expands `= ANY` into an IN list, which caps at 1,000 (ORA-01795), and a tag
    # update's own units are every unit of the document.
    to_lock = sorted({*fact_uuids, *also_lock, *obs_ids, *remaining_source_ids})
    for start in range(0, len(to_lock), 1000):
        await conn.fetch(
            f"SELECT id FROM {fq_table('memory_units')} WHERE bank_id = $1 AND id = ANY($2::uuid[]) "
            "ORDER BY id FOR NO KEY UPDATE",
            bank_id,
            to_lock[start : start + 1000],
        )
    if not obs_ids:
        return 0

    await conn.execute(
        f"DELETE FROM {fq_table('memory_units')} WHERE id = ANY($1::uuid[])",
        obs_ids,
    )

    # Their history is keyed by observation_id and no longer cascades from memory_units (that FK
    # was dropped so history can be recorded for observations kept outside SQL), so drop the
    # deleted observations' snapshots explicitly rather than leaving them to accumulate.
    await conn.execute(
        f"DELETE FROM {fq_table('observation_history')} WHERE bank_id = $1 AND observation_id = ANY($2::uuid[])",
        bank_id,
        obs_ids,
    )

    if remaining_source_ids:
        # Requeue: consolidation bookkeeping, so `updated_at` is deliberately not
        # stamped (see META_UPDATED_AT in ..base) — nothing about these facts changed.
        await conn.execute(
            f"""
            UPDATE {fq_table("memory_units")}
            SET consolidated_at = NULL
            WHERE id = ANY($1::uuid[])
              AND fact_type IN ('experience', 'world')
            """,
            remaining_source_ids,
        )

    logger.info(
        f"[OBSERVATIONS] Deleted {len(obs_ids)} observations, reset {len(remaining_source_ids)} "
        f"source memories for re-consolidation in bank {bank_id}"
    )
    return len(obs_ids)


# --------------------------------------------------------------------- curation archive
#
# Invalidation moves a rejected memory between two tables rather than flagging it,
# so recall / consolidation / graph never carry a "valid?" predicate: live facts
# live in `memory_units`, invalidated ones in `invalidated_memory_units`. The
# archive is cold storage — no index, so it drops the `embedding` and
# `search_vector` columns, which are recomputed on the way back.

# The two recall-surface columns the archive omits. Both follow server config
# (embedding dimension, search backend), so keeping them out of the INSERT…SELECT
# round-trip makes a model or text-backend switch structurally unable to trip a
# type/dimension mismatch (#2209, #2503); each is recomputed on revert.
_ARCHIVE_OMITTED = ('"embedding"', '"search_vector"')


async def _memory_unit_columns(conn, fq_table: Callable[[str], str]) -> str:
    """The quoted, ordinal column list of `memory_units`.

    Read from the catalog rather than hardcoded so a schema migration cannot make
    the archive round-trip drift from the live table (the archive is created via
    ``LIKE memory_units``, so the lists line up).
    """
    rows = await conn.fetch(
        f"SELECT a.attname FROM pg_attribute a "
        f"WHERE a.attrelid = '{fq_table('memory_units')}'::regclass "
        f"AND a.attnum > 0 AND NOT a.attisdropped ORDER BY a.attnum"
    )
    return ", ".join(f'"{r["attname"]}"' for r in rows)


async def _archive_columns(conn, fq_table: Callable[[str], str]) -> str:
    """`_memory_unit_columns` minus the two the archive does not carry."""
    collist = await _memory_unit_columns(conn, fq_table)
    return ", ".join(c for c in (s.strip() for s in collist.split(",")) if c not in _ARCHIVE_OMITTED)


_ARCHIVE_SELECT = (
    "id, text, fact_type, context, occurred_start, occurred_end, mentioned_at, "
    "document_id, chunk_id, tags, metadata, proof_count, event_date, created_at, "
    "consolidated_at, entity_ids"
)


def _archived_stored(row: Any) -> StoredMemory:
    """Map an `invalidated_memory_units` row onto :class:`StoredMemory`."""
    return StoredMemory(
        unit_id=str(row["id"]),
        text=row["text"],
        fact_type=row["fact_type"],
        context=row["context"],
        document_id=row["document_id"],
        chunk_id=str(row["chunk_id"]) if row["chunk_id"] else None,
        tags=list(row["tags"] or []),
        metadata=row["metadata"] if isinstance(row["metadata"], dict) else None,
        proof_count=row["proof_count"] or 1,
        event_date=row["event_date"],
        occurred_start=row["occurred_start"],
        occurred_end=row["occurred_end"],
        mentioned_at=row["mentioned_at"],
        created_at=row["created_at"],
        consolidated_at=row["consolidated_at"],
        entity_ids=[str(e) for e in (row["entity_ids"] or [])],
    )


async def get_archived_memory(*, conn, fq_table, bank_id: str, unit_id: str) -> StoredMemory | None:
    row = await conn.fetchrow(
        f"SELECT {_ARCHIVE_SELECT} FROM {fq_table('invalidated_memory_units')} WHERE id = $1 AND bank_id = $2",
        str(unit_id),
        bank_id,
    )
    return _archived_stored(row) if row else None


async def invalidate_memory(*, conn, fq_table, bank_id: str, unit_id: str, reason: str | None) -> bool:
    mu = fq_table("memory_units")
    arch = fq_table("invalidated_memory_units")
    ue = fq_table("unit_entities")
    arch_cols = await _archive_columns(conn, fq_table)

    # Snapshot the entity ids before the delete cascade takes `unit_entities`, so
    # revert can restore the postings the move is about to drop.
    entity_ids = [
        r["entity_id"] for r in await conn.fetch(f"SELECT entity_id FROM {ue} WHERE unit_id = $1", str(unit_id))
    ]
    # Causal edges are retain-time extraction output the FK cascade would destroy for good —
    # unlike temporal/semantic links they can't be recomputed, so snapshot their descriptors onto
    # the archive row and revert rematerializes them (#2864).
    from .links import snapshot_causal_links

    causal_links = await snapshot_causal_links(conn, bank_id, str(unit_id))
    inserted = await conn.fetchval(
        f"INSERT INTO {arch} ({arch_cols}, invalidation_reason, invalidated_at, entity_ids, causal_links) "
        f"SELECT {arch_cols}, $2, now(), $3::uuid[], $5::jsonb FROM {mu} WHERE id = $1 AND bank_id = $4 "
        f"RETURNING id",
        str(unit_id),
        reason,
        entity_ids,
        bank_id,
        json.dumps([descriptor.as_json_dict() for descriptor in causal_links]),
    )
    if inserted is None:
        return False
    # Links in lock order (see delete_unit_links) — after the causal snapshot above reads them.
    from .graph import _ops_for

    await _ops_for(conn).delete_unit_links(conn, fq_table("memory_links"), bank_id, [str(unit_id)])
    # The cascade prunes `unit_entities` with the row.
    await conn.execute(f"DELETE FROM {mu} WHERE id = $1 AND bank_id = $2", str(unit_id), bank_id)
    return True


async def set_invalidation_reason(*, conn, fq_table, bank_id: str, unit_id: str, reason: str | None) -> None:
    await conn.execute(
        f"UPDATE {fq_table('invalidated_memory_units')} SET invalidation_reason = $3, updated_at = now() "
        f"WHERE id = $1 AND bank_id = $2",
        str(unit_id),
        bank_id,
        reason,
    )


async def restore_memory(*, conn, fq_table, bank_id: str, unit_id: str) -> StoredMemory | None:
    mu = fq_table("memory_units")
    arch = fq_table("invalidated_memory_units")
    ue = fq_table("unit_entities")
    ent = fq_table("entities")
    arch_cols = await _archive_columns(conn, fq_table)

    arch_row = await conn.fetchrow(
        f"SELECT {_ARCHIVE_SELECT} FROM {arch} WHERE id = $1 AND bank_id = $2", str(unit_id), bank_id
    )
    if arch_row is None:
        return None

    # Move the row back. The archive omits embedding/search_vector, so both default
    # to NULL here; search_vector is rebuilt now, the embedding by the caller.
    await conn.execute(
        f"INSERT INTO {mu} ({arch_cols}) SELECT {arch_cols} FROM {arch} WHERE id = $1 AND bank_id = $2",
        str(unit_id),
        bank_id,
    )
    # Rebuild search_vector with the *current* backend, so a backend change while
    # the fact sat archived cannot leave a stale/wrong-type vector (#2503). None
    # means the backend indexes base columns directly and leaves it empty.
    from ...db.ops_postgresql import pg_search_vector_expr

    sv_expr = pg_search_vector_expr(get_config())
    if sv_expr is not None:
        await conn.execute(
            f"UPDATE {mu} SET search_vector = {sv_expr} WHERE id = $1 AND bank_id = $2", str(unit_id), bank_id
        )
    # Re-consolidate from scratch; links are rebuilt by graph maintenance.
    await conn.execute(
        f"UPDATE {mu} SET consolidated_at = NULL, consolidation_failed_at = NULL, "
        f"consolidation_outage_failures = NULL, consolidation_outage_at = NULL, updated_at = now() "
        f"WHERE id = $1 AND bank_id = $2",
        str(unit_id),
        bank_id,
    )
    from .graph import _ops_for

    # Restore the entity postings for entities that still exist — some may have
    # been swept as orphans while the memory was archived — and give each one
    # back the mention invalidation took from it (#4291). One call: the credit
    # has to follow the postings actually written, so the two cannot be decided
    # separately.
    if arch_row["entity_ids"]:
        await _ops_for(conn).restore_entity_postings(
            conn,
            ue,
            ent,
            bank_id,
            str(unit_id),
            arch_row["entity_ids"],
        )
    # Rematerialize the causal edges parked at invalidation (#2864). Edges whose peer is still
    # archived or permanently deleted are skipped — the peer keeps its own copy and recreates the
    # edge when it reverts, so the restore is order-independent and idempotent.
    from .links import rematerialize_causal_links

    causal_json = await conn.fetchval(
        f"SELECT causal_links FROM {arch} WHERE id = $1 AND bank_id = $2", str(unit_id), bank_id
    )
    if causal_json:
        await rematerialize_causal_links(conn, bank_id, conn.parse_json(causal_json) or [], ops=_ops_for(conn))
    # Invalidation cascaded away this unit's derived outgoing links; queue it so graph maintenance
    # rebuilds them (the drain only touches queued units — it never scans for missing adjacency).
    from .graph import enqueue_graph_maintenance_at_commit

    await enqueue_graph_maintenance_at_commit(conn, fq_table, bank_id, [uuid.UUID(str(unit_id))])
    await conn.execute(f"DELETE FROM {arch} WHERE id = $1 AND bank_id = $2", str(unit_id), bank_id)
    return _archived_stored(arch_row)


async def set_memory_embedding(*, conn, fq_table, bank_id: str, unit_id: str, embedding) -> None:
    await conn.execute(
        f"UPDATE {fq_table('memory_units')} SET embedding = $3::vector, updated_at = now() "
        f"WHERE id = $1 AND bank_id = $2",
        str(unit_id),
        bank_id,
        embedding,
    )


async def clear_unit_entities(*, conn, fq_table, bank_id: str, unit_id: str) -> None:
    await conn.execute(f"DELETE FROM {fq_table('unit_entities')} WHERE unit_id = $1", str(unit_id))


async def apply_edit(
    *,
    conn,
    fq_table,
    bank_id: str,
    unit_id: str,
    text: str,
    context: str | None,
    fact_type: str,
    occurred_start,
    occurred_end,
    event_date,
    mentioned_at,
    entity_ids: list[str] | None,
    embedding=None,
) -> None:
    # `entity_ids` is unused here: the entity postings are re-linked into
    # `unit_entities` by the caller. It is on the signature for a store that carries
    # entities on the memory and rebuilds it wholesale.
    from ...causal_links import CAUSAL_LINK_TYPES
    from ...db.ops_postgresql import pg_search_vector_expr

    mu = fq_table("memory_units")
    ml = fq_table("memory_links")
    # The caller enqueues the relink victims (and the edited unit itself, via
    # ``include_affected_units``) before invoking this — one combined queue insert keeps the
    # graph-maintenance queue's lock ordering intact.
    # Keep the stored text-search vector in sync with the edited text/context.
    # Reference the bind parameters, not the columns: PostgreSQL evaluates the
    # UPDATE's RHS before the sibling SET assignments land, so a column reference
    # would see the pre-edit values.
    # PostgreSQL only: on Oracle search_vector is a CLOB kept by Oracle's own text index, and the
    # ``::regconfig`` cast would reach it as an unbound ``:REGCONFIG`` placeholder (DPY-4010) — the
    # same guard as ``observation_search_vector_expr`` in pg/consolidation.py (#3021).
    from ...schema import _is_oracle

    sv_expr = None if _is_oracle() else pg_search_vector_expr(get_config(), text_col="$3", context_col="$4")
    sv_clause = f", search_vector = {sv_expr}" if sv_expr else ""
    # The re-embedded vector rides the edit's own UPDATE. It describes the text being written by
    # this statement, so writing it here is what keeps the two from ever disagreeing — and it
    # spares a store whose write is not a row update a second write of this row.
    params: list = [
        str(unit_id),
        bank_id,
        text,
        context,
        fact_type,
        occurred_start,
        occurred_end,
        event_date,
        mentioned_at,
    ]
    embedding_clause = ""
    if embedding is not None:
        params.append(embedding)
        embedding_clause = f", embedding = ${len(params)}::vector"
    await conn.execute(
        f"""
        UPDATE {mu}
        SET text = $3, context = $4, fact_type = $5, occurred_start = $6, occurred_end = $7,
            event_date = $8, mentioned_at = $9, consolidated_at = NULL, consolidation_failed_at = NULL,
            consolidation_outage_failures = NULL, consolidation_outage_at = NULL,
            edited_at = now(), updated_at = now(){sv_clause}{embedding_clause}
        WHERE id = $1 AND bank_id = $2
        """,
        *params,
    )
    # Drop only the DERIVED links — graph maintenance recomputes temporal/semantic. Causal edges
    # are retain-time extraction output that nothing recreates, so an edit preserves them (#2864).
    # In lock order, like every other link delete (see delete_unit_links).
    from .graph import _ops_for

    await _ops_for(conn).delete_unit_links(conn, ml, bank_id, [str(unit_id)], keep_link_types=list(CAUSAL_LINK_TYPES))


__all__ = [
    "apply_edit",
    "clear_unit_entities",
    "delete_document",
    "delete_observations",
    "delete_stale_observations",
    "get_archived_memory",
    "insert_facts",
    "invalidate_memory",
    "observations_for_sources",
    "restore_memory",
    "set_invalidation_reason",
    "set_memory_embedding",
]
