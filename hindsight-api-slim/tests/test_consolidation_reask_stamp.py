"""A fact a batch response leaves unaddressed is re-asked, and stamped only by that re-ask (#7026).

The first response's write transaction used to stamp ``consolidated_at`` on the whole
sub-batch, the facts it was about to re-ask included. A re-ask that then failed left a fact
carrying both a success and a failure stamp; one that raised a deferring error (or a worker
stop) left it "consolidated" with no observation and nothing to report it.

The LLM is stubbed; recall, the write transaction and the stamps are the real code.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, ValidationError

from hindsight_api.config import _get_raw_config
from hindsight_api.engine.consolidation.consolidator import _CreateAction, run_consolidation_job
from hindsight_api.engine.llm_interface import ProviderRateLimitResetError
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.providers.mock_llm import MockLLM
from tests.consolidation_answers import batch_fact_texts, fact_answer


@pytest.fixture(autouse=True)
def enable_observations():
    config = _get_raw_config()
    original = config.enable_observations
    config.enable_observations = True
    yield
    config.enable_observations = original


def _override_config(memory: MemoryEngine, **overrides):
    raw = _get_raw_config()
    fake = type(raw)(**{**{f: getattr(raw, f) for f in raw.__dataclass_fields__}, **overrides})
    return patch.object(memory._config_resolver, "resolve_full_config", return_value=fake)


def _schema_validation_error() -> ValidationError:
    class _Probe(BaseModel):
        creates: list[_CreateAction]

    try:
        _Probe.model_validate({"creates": "not-a-list"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def _install_llm(memory: MemoryEngine, callback):
    mock_llm = MockLLM(provider="mock", api_key="", base_url="", model="mock-model")
    mock_llm.set_response_callback(callback)
    wrapper = MagicMock()
    wrapper.with_config.return_value = mock_llm
    memory._consolidation_llm_config = wrapper


def _batch_texts(messages) -> dict[str, str]:
    prompt = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
    return batch_fact_texts(prompt)


def _create_for(texts: dict[str, str], wanted: set[str]):
    """An answer writing one observation per fact whose text is in ``wanted``, silent on the rest."""
    return fact_answer(
        creates=[_CreateAction(text=f"Obs: {t}", source_fact_ids=[fid]) for fid, t in texts.items() if t in wanted]
    )


class _StampSpy:
    """Records every success stamp, so a test can tell a fact was stamped exactly once."""

    def __init__(self):
        self.stamped: list[str] = []
        self._real = get_memories().mark_consolidated

    async def __call__(self, *, unit_ids, failed=False, **kwargs):
        if not failed and kwargs.get("when") is not None:
            self.stamped.extend(str(i) for i in unit_ids)
        return await self._real(unit_ids=unit_ids, failed=failed, **kwargs)


async def _setup(memory: MemoryEngine, request_context, texts: list[str], *, tags=None, scopes=None):
    bank_id = f"test-7026-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
    ids: dict[str, uuid.UUID] = {}
    base = datetime.now(timezone.utc) - timedelta(minutes=5)
    # Seeded straight into the table, not through retain: the test needs the exact facts, their
    # order in the batch and their observation scopes, with no extraction LLM call in between.
    async with memory._pool.acquire() as conn:
        for n, text in enumerate(texts):
            ids[text] = uuid.uuid4()
            await conn.execute(
                """
                INSERT INTO memory_units (id, bank_id, text, fact_type, tags, observation_scopes, created_at)
                VALUES ($1, $2, $3, 'world', $4, $5::jsonb, $6)
                """,
                ids[text],
                bank_id,
                text,
                tags or [],
                json.dumps(scopes),
                base + timedelta(seconds=n),
            )
    return bank_id, ids


@dataclass
class _FactState:
    consolidated_at: str | None
    failed_at: str | None
    observations: int


async def _state(memory: MemoryEngine, bank_id: str, mem_id: uuid.UUID, request_context) -> _FactState:
    facts = await memory.list_memory_units(bank_id, fact_type="world", limit=100, request_context=request_context)
    observations = await memory.list_memory_units(
        bank_id, fact_type="observation", limit=100, request_context=request_context
    )
    (fact,) = [f for f in facts["items"] if f["id"] == str(mem_id)]
    return _FactState(
        consolidated_at=fact["consolidated_at"],
        failed_at=fact["consolidation_failed_at"],
        observations=sum(str(mem_id) in o["source_memory_ids"] for o in observations["items"]),
    )


async def _run(memory, bank_id, request_context, spy, **config):
    with (
        _override_config(memory, consolidation_llm_parallelism=1, **config),
        patch.object(memory, "submit_async_consolidation"),
        patch.object(get_memories(), "mark_consolidated", spy),
    ):
        return await run_consolidation_job(memory_engine=memory, bank_id=bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_reask_that_succeeds_stamps_the_fact_once_with_its_observation(memory: MemoryEngine, request_context):
    texts = ["Ana likes tea", "Ana bikes daily", "Ana reads books", "Ana runs races"]
    bank_id, ids = await _setup(memory, request_context, texts)
    original_llm = memory._consolidation_llm_config
    spy = _StampSpy()
    calls: list[list[str]] = []
    try:

        def callback(messages, scope):
            if scope != "consolidation":
                return fact_answer()
            batch = _batch_texts(messages)
            calls.append(sorted(batch.values()))
            # The batch forgets the last fact; the re-ask (alone) answers it.
            return _create_for(batch, set(texts[:3]) if len(batch) > 1 else set(texts))

        _install_llm(memory, callback)
        await _run(memory, bank_id, request_context, spy, consolidation_llm_batch_size=4)

        assert calls == [sorted(texts), [texts[3]]]
        for text in texts:
            st = await _state(memory, bank_id, ids[text], request_context)
            assert st.consolidated_at is not None and st.failed_at is None and st.observations == 1, text
        # Each fact stamped once: the forgotten one by its re-ask, not by the first response.
        assert sorted(spy.stamped) == sorted(str(i) for i in ids.values())
    finally:
        memory._consolidation_llm_config = original_llm
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_reask_that_fails_leaves_only_the_failure_stamp(memory: MemoryEngine, request_context):
    texts = ["Bo likes tea", "Bo bikes daily", "Bo reads books", "Bo runs races"]
    bank_id, ids = await _setup(memory, request_context, texts)
    original_llm = memory._consolidation_llm_config
    spy = _StampSpy()
    try:

        def callback(messages, scope):
            if scope != "consolidation":
                return fact_answer()
            batch = _batch_texts(messages)
            if len(batch) == 1:
                raise _schema_validation_error()
            return _create_for(batch, set(texts[:3]))

        _install_llm(memory, callback)
        result = await _run(
            memory, bank_id, request_context, spy, consolidation_llm_batch_size=4, consolidation_max_attempts=1
        )

        assert result["memories_failed"] == 1
        st = await _state(memory, bank_id, ids[texts[3]], request_context)
        assert st.consolidated_at is None and st.failed_at is not None and st.observations == 0
        for text in texts[:3]:
            st = await _state(memory, bank_id, ids[text], request_context)
            assert st.consolidated_at is not None and st.failed_at is None, text
        assert str(ids[texts[3]]) not in spy.stamped
    finally:
        memory._consolidation_llm_config = original_llm
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_reask_cut_off_by_a_deferring_error_leaves_the_fact_pending(memory: MemoryEngine, request_context):
    """The silent case: the job defers mid re-ask, and the fact must still be pending when it resumes."""
    texts = ["Cy likes tea", "Cy bikes daily", "Cy reads books", "Cy runs races"]
    bank_id, ids = await _setup(memory, request_context, texts)
    original_llm = memory._consolidation_llm_config
    spy = _StampSpy()
    try:

        def callback(messages, scope):
            if scope != "consolidation":
                return fact_answer()
            batch = _batch_texts(messages)
            if len(batch) == 1:
                raise ProviderRateLimitResetError(retry_at=datetime.now(timezone.utc) + timedelta(hours=1))
            return _create_for(batch, set(texts[:3]))

        _install_llm(memory, callback)
        with pytest.raises(ProviderRateLimitResetError):
            await _run(memory, bank_id, request_context, spy, consolidation_llm_batch_size=4)

        st = await _state(memory, bank_id, ids[texts[3]], request_context)
        assert st.consolidated_at is None and st.failed_at is None and st.observations == 0
        for text in texts[:3]:
            st = await _state(memory, bank_id, ids[text], request_context)
            assert st.consolidated_at is not None, text
        stats = await memory.get_bank_stats(bank_id, request_context=request_context)
        assert stats["pending_consolidation"] == 1
    finally:
        memory._consolidation_llm_config = original_llm
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_multi_scope_holds_back_only_facts_no_scope_addressed(memory: MemoryEngine, request_context):
    """Two scopes (per_tag). Only the final scope's pass stamps. A fact an earlier scope wrote
    is never re-asked, so it must be stamped even if the final scope said nothing about it; a
    fact neither scope addressed waits for its re-ask."""
    texts = ["Di likes tea", "Di bikes daily", "Di reads books"]
    both, first_only, neither = texts
    bank_id, ids = await _setup(memory, request_context, texts, tags=["user:di", "topic:life"], scopes="per_tag")
    original_llm = memory._consolidation_llm_config
    spy = _StampSpy()
    batch_calls = 0
    reask_calls: list[str] = []
    try:

        def callback(messages, scope):
            nonlocal batch_calls
            if scope != "consolidation":
                return fact_answer()
            batch = _batch_texts(messages)
            if len(batch) == 1:
                reask_calls.extend(batch.values())
                return _create_for(batch, set(texts))
            batch_calls += 1
            return _create_for(batch, {both, first_only} if batch_calls == 1 else {both})

        _install_llm(memory, callback)
        await _run(memory, bank_id, request_context, spy, consolidation_llm_batch_size=3)

        assert batch_calls == 2
        # Only the fact no scope addressed is re-asked, once per scope.
        assert reask_calls == [neither, neither]
        for text in texts:
            st = await _state(memory, bank_id, ids[text], request_context)
            assert st.consolidated_at is not None and st.failed_at is None, text
        assert sorted(spy.stamped) == sorted(str(i) for i in ids.values())
        stats = await memory.get_bank_stats(bank_id, request_context=request_context)
        assert stats["pending_consolidation"] == 0
    finally:
        memory._consolidation_llm_config = original_llm
        await memory.delete_bank(bank_id, request_context=request_context)
