"""Tests for which mental models a consolidation run triggers a refresh for.

``_trigger_mental_model_refreshes`` prefilters candidates in SQL and then gates each
one on ``compute_mental_model_is_stale``. The prefilter must key off the model's
*resolved* refresh scope (``_resolve_refresh_tag_filtering``), not its ``tags``
column: ``tags_match`` "any"/"all" and ``trigger.tag_groups`` both let a tagged model
see untagged memories, and gating on the column starved them (#3053). Since #4857 a
tagged model's staleness counts only writes carrying its tags, so tagged "any"/"all"
models are no longer candidates for an untagged-only run; tag_groups still are.

Deterministic — no LLM, no consolidation run: the trigger function is called directly
and refresh submission is monkeypatched.
"""

import json
import uuid
from typing import Any

import pytest

from hindsight_api.engine.consolidation.consolidator import _trigger_mental_model_refreshes
from hindsight_api.engine.memory_engine import MemoryEngine


async def _make_bank(memory: MemoryEngine, request_context) -> str:
    bank_id = f"mmscope-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
    return bank_id


async def _insert_mm(
    conn,
    bank_id: str,
    *,
    tags: list[str] | None = None,
    trigger_extra: dict | None = None,
    last_refreshed_offset: str = "1 day",
) -> str:
    """Insert a pinned mental model with refresh_after_consolidation=true.

    ``last_refreshed_offset`` is an interval string applied as ``now() - INTERVAL <offset>``.
    """
    mm_id = f"mm-{uuid.uuid4().hex}"
    trigger: dict = {"refresh_after_consolidation": True, **(trigger_extra or {})}
    await conn.execute(
        f"""
        INSERT INTO mental_models
          (id, bank_id, subtype, name, source_query, content, tags, trigger, last_refreshed_at)
        VALUES ($1, $2, 'pinned', 'scope model', 'what changed', 'body', $3, $4::jsonb,
                now() - INTERVAL '{last_refreshed_offset}')
        """,
        mm_id,
        bank_id,
        tags or [],
        json.dumps(trigger),
    )
    return mm_id


async def _insert_fact(conn, bank_id: str, tags: list[str] | None = None) -> None:
    """Insert a memory newer than any model's last_refreshed_at."""
    await conn.execute(
        "INSERT INTO memory_units (id, bank_id, text, fact_type, tags, created_at, updated_at) "
        "VALUES ($1, $2, 'a fresh fact', 'observation', $3, now(), now())",
        uuid.uuid4(),
        bank_id,
        tags or [],
    )


def _patch_submit(memory: MemoryEngine, monkeypatch) -> list[str]:
    submitted: list[str] = []

    async def _record(*, bank_id, mental_model_id, request_context, skip_if_in_flight=False, automatic=False):
        submitted.append(mental_model_id)
        return {"operation_id": str(uuid.uuid4())}

    monkeypatch.setattr(memory, "submit_async_refresh_mental_model", _record)
    return submitted


@pytest.mark.asyncio
async def test_tagged_strict_model_skipped_when_only_untagged_consolidated(
    memory: MemoryEngine, request_context, monkeypatch
):
    """A tagged model on the default all_strict scope is NOT refreshed by an
    untagged-only consolidation — strict matching excludes untagged memories, so a
    refresh would regenerate identical content (and risk clobbering it)."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        mm_id = await _insert_mm(conn, bank, tags=["alpha"])
        await _insert_fact(conn, bank)  # untagged -> outside an all_strict scope

    submitted = _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=None
    )

    assert mm_id not in submitted


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_tagged_non_strict_model_skipped_when_only_untagged_consolidated(
    memory: MemoryEngine, request_context, monkeypatch
):
    """A tagged model with tags_match="any" reads untagged memories on refresh, but an
    untagged write does not make it stale (#4857), so an untagged-only consolidation
    does not refresh it."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        mm_id = await _insert_mm(conn, bank, tags=["alpha"], trigger_extra={"tags_match": "any"})
        await _insert_fact(conn, bank)  # untagged -> read by the refresh, but not a staleness signal

    submitted = _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=None
    )

    assert mm_id not in submitted


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_tag_groups_model_skipped_when_only_untagged_consolidated(
    memory: MemoryEngine, request_context, monkeypatch
):
    """trigger.tag_groups overrides the tags column entirely; a leaf's non-strict mode
    lets the refresh read untagged memories, but an untagged write alone does not make
    the model stale (#4857)."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        mm_id = await _insert_mm(
            conn,
            bank,
            tags=["alpha"],
            trigger_extra={"tag_groups": [{"tags": ["beta"], "match": "any"}]},
        )
        await _insert_fact(conn, bank)  # untagged -> read under the group's "any", not a staleness signal

    submitted = _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=None
    )

    assert mm_id not in submitted


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_null_tag_groups_model_not_a_candidate_for_untagged_run(
    memory: MemoryEngine, request_context, monkeypatch
):
    """POST /mental-models stores ``"tag_groups": null``. That means no groups, so a
    tagged model must not even reach the staleness check after an untagged-only run (#7156)."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        mm_id = await _insert_mm(conn, bank, tags=["alpha"], trigger_extra={"tag_groups": None})
        await _insert_fact(conn, bank)

    checked: list[str] = []
    real_is_stale = memory.compute_mental_model_is_stale

    async def _spy(conn: Any, bank_id: str, row: Any) -> bool:
        checked.append(row["id"])
        return await real_is_stale(conn, bank_id, row)

    monkeypatch.setattr(memory, "compute_mental_model_is_stale", _spy)
    _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=None
    )

    assert mm_id not in checked


@pytest.mark.asyncio
async def test_non_strict_model_skipped_when_nothing_changed(memory: MemoryEngine, request_context, monkeypatch):
    """Widening the prefilter must not produce spurious refreshes: with no memory
    newer than last_refreshed_at, the staleness gate still skips the model."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        mm_id = await _insert_mm(conn, bank, tags=["alpha"], trigger_extra={"tags_match": "any"})
        # No facts inserted -> nothing in scope is newer than last_refreshed_at.

    submitted = _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=None
    )

    assert mm_id not in submitted


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_tagged_model_refreshed_when_its_tag_was_consolidated(memory: MemoryEngine, request_context, monkeypatch):
    """The overlap path is unchanged: a strict tagged model is refreshed when a memory
    carrying its tag was consolidated."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        mm_id = await _insert_mm(conn, bank, tags=["alpha"])
        await _insert_fact(conn, bank, tags=["alpha"])

    submitted = _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=["alpha"]
    )

    assert mm_id in submitted


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_non_strict_model_skipped_on_mixed_run_with_foreign_tags(
    memory: MemoryEngine, request_context, monkeypatch
):
    """A run that consolidates both untagged and foreign-tagged memories reports only
    the foreign tags. Neither half is in a tagged model's staleness scope — foreign tags
    never were, untagged writes no longer are (#4857) — so neither model refreshes."""
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        strict_mm = await _insert_mm(conn, bank, tags=["alpha"])
        loose_mm = await _insert_mm(conn, bank, tags=["alpha"], trigger_extra={"tags_match": "any"})
        await _insert_fact(conn, bank)  # the untagged half of the run

    submitted = _patch_submit(memory, monkeypatch)
    await _trigger_mental_model_refreshes(
        memory_engine=memory, bank_id=bank, request_context=request_context, consolidated_tags=["beta"]
    )

    assert loose_mm not in submitted
    assert strict_mm not in submitted
