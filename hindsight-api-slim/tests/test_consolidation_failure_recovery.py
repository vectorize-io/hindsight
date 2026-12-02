"""Tests for consolidation failure handling: adaptive batch splitting, consolidation_failed_at,
and the recovery API.

These tests use a mock LLM to simulate LLM failures deterministically, without making real
API calls. All tests insert memories directly into the database to bypass retain's LLM calls
and focus exclusively on the consolidation code paths.
"""

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio

from hindsight_api.config import _get_raw_config
from hindsight_api.engine.consolidation import consolidator
from hindsight_api.engine.consolidation.consolidator import run_consolidation_job
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.providers.mock_llm import MockLLM
from hindsight_api.engine.schema import fq_table
from hindsight_api.engine.task_backend import SyncTaskBackend
from tests.consolidation_answers import fact_answer

# This module seeds every case with `_insert_memories`, an INSERT into `memory_units`. A MEMORIES extension owns those rows in its own store and leaves the Postgres
# table empty, so the seed lands nowhere the code under test can see it: the failing cases find
# nothing, and the ones that still pass do so vacuously (an assertion that a result set is EMPTY
# holds trivially when nothing was ever seeded). Deselected when the suite runs against an
# alternative store; unchanged, and still required, on Postgres.
pytestmark = pytest.mark.memory_backend_incompatible


@pytest_asyncio.fixture(scope="function")
async def memory_no_llm_verify(pg0_db_url, embeddings, cross_encoder, query_analyzer):
    """MemoryEngine with mock LLM.

    Migrations are already applied by the session-scoped pg0_db_url fixture, so
    run_migrations=False avoids advisory-lock serialization overhead per test.
    """
    mem = MemoryEngine(
        db_url=pg0_db_url,
        memory_llm_provider="mock",
        memory_llm_api_key="",
        memory_llm_model="mock",
        embeddings=embeddings,
        cross_encoder=cross_encoder,
        query_analyzer=query_analyzer,
        pool_min_size=1,
        pool_max_size=5,
        run_migrations=False,
        task_backend=SyncTaskBackend(),
        skip_llm_verification=True,
    )
    await mem.initialize()
    yield mem
    try:
        if mem._pool and not mem._pool._closing:
            await mem.close()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def enable_observations():
    """Enable observations for all tests in this module."""
    from hindsight_api.config import _get_raw_config

    config = _get_raw_config()
    original = config.enable_observations
    config.enable_observations = True
    yield
    config.enable_observations = original


def _make_failing_mock_llm(*, fail_first_n: int = 999) -> MockLLM:
    """Return a MockLLM that raises ValueError for the first `fail_first_n` consolidation calls."""
    mock_llm = MockLLM(provider="mock", api_key="", base_url="", model="mock-model")
    call_count = 0

    def callback(messages, scope):
        nonlocal call_count
        if scope == "consolidation":
            call_count += 1
            if call_count <= fail_first_n:
                raise ValueError(f"Simulated LLM failure (call {call_count})")
        # Return empty response — no creates/updates/deletes

        return fact_answer()

    mock_llm.set_response_callback(callback)
    return mock_llm


def _make_always_success_mock_llm() -> MockLLM:
    """Return a MockLLM that always succeeds with an empty consolidation response."""
    mock_llm = MockLLM(provider="mock", api_key="", base_url="", model="mock-model")

    def callback(messages, scope):
        return fact_answer()

    mock_llm.set_response_callback(callback)
    return mock_llm


def _inject_mock_llm(memory: MemoryEngine, mock_llm: MockLLM) -> None:
    """Replace memory._consolidation_llm_config with a wrapper that returns mock_llm from with_config."""
    wrapper = MagicMock()
    wrapper.with_config.return_value = mock_llm
    memory._consolidation_llm_config = wrapper


async def _insert_memories(conn, bank_id: str, texts: list[str]) -> list[uuid.UUID]:
    """Insert experience memories directly, bypassing LLM-based retain."""
    ids = []
    for text in texts:
        mem_id = uuid.uuid4()
        await conn.execute(
            """
            INSERT INTO memory_units (id, bank_id, text, fact_type, created_at)
            VALUES ($1, $2, $3, 'experience', now())
            """,
            mem_id,
            bank_id,
            text,
        )
        ids.append(mem_id)
    return ids


class TestAdaptiveBatchSplitting:
    """Verify that a failing batch is halved and retried until batch_size=1 succeeds."""

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_splitting_recovers_all_memories(self, memory_no_llm_verify: MemoryEngine, request_context):
        """When a batch of 2 fails, both are retried individually and succeed."""
        bank_id = f"test-split-recovery-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            mem_ids = await _insert_memories(
                conn,
                bank_id,
                [
                    "Alice runs marathons every spring.",
                    "Alice trained for six months for her last race.",
                ],
            )

        # Exhaust all 3 retries for batch=2 (calls 1-3 fail), then each batch=1 succeeds (calls 4-5)
        mock_llm = _make_failing_mock_llm(fail_first_n=3)
        _inject_mock_llm(memory_no_llm_verify, mock_llm)

        result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify,
            bank_id=bank_id,
            request_context=request_context,
        )

        assert result["status"] == "completed"
        assert result["memories_processed"] == 2
        assert result["memories_failed"] == 0

        # Both memories must have consolidated_at set and consolidation_failed_at NULL
        rows = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        assert len(rows) == 2
        for row in rows:
            assert row["consolidated_at"] is not None, f"Memory {row['id']} should have consolidated_at set"
            assert row["consolidation_failed_at"] is None, (
                f"Memory {row['id']} should NOT have consolidation_failed_at set"
            )

        # LLM called 5 times: 3 retries failed (batch=2) + 1 succeeded (batch=1) + 1 succeeded (batch=1)
        consolidation_calls = [c for c in mock_llm.get_mock_calls() if c["scope"] == "consolidation"]
        assert len(consolidation_calls) == 5

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_splitting_with_larger_batch(self, memory_no_llm_verify: MemoryEngine, request_context):
        """A batch of 4 that always fails at size>1 resolves to 4 individual calls."""
        bank_id = f"test-split-large-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            await _insert_memories(
                conn,
                bank_id,
                [
                    "Bob plays chess competitively.",
                    "Bob won a regional chess tournament.",
                    "Bob practices tactics every morning.",
                    "Bob coaches youth chess on weekends.",
                ],
            )

        # Exhaust all 3 retries for batch=4 (calls 1-3 fail), then both batch=2 halves succeed
        # (calls 4-5). This verifies that halving once is sufficient when batch=2 works.
        mock_llm = _make_failing_mock_llm(fail_first_n=3)
        _inject_mock_llm(memory_no_llm_verify, mock_llm)

        result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify,
            bank_id=bank_id,
            request_context=request_context,
        )

        assert result["memories_processed"] == 4
        assert result["memories_failed"] == 0

        rows = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        assert all(r["consolidated_at"] is not None for r in rows)
        assert all(r["consolidation_failed_at"] is None for r in rows)

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)


class TestConsolidationFailedAt:
    """Verify that consolidation_failed_at is set — and consolidated_at is NOT — when all retries fail."""

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_single_memory_permanent_failure(self, memory_no_llm_verify: MemoryEngine, request_context):
        """A single memory that exhausts all LLM retries gets consolidation_failed_at, not consolidated_at."""
        bank_id = f"test-perm-fail-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            (mem_id,) = await _insert_memories(conn, bank_id, ["Carol enjoys painting watercolors."])

        # Always fail
        mock_llm = _make_failing_mock_llm(fail_first_n=999)
        _inject_mock_llm(memory_no_llm_verify, mock_llm)

        result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify,
            bank_id=bank_id,
            request_context=request_context,
        )

        assert result["memories_failed"] == 1
        assert result["memories_processed"] == 1

        units = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        row = next(u for u in units if str(u["id"]) == str(mem_id))

        assert row["consolidated_at"] is None, "consolidated_at must NOT be set for a permanently failed memory"
        assert row["consolidation_failed_at"] is not None, "consolidation_failed_at must be set"

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_failed_memory_excluded_from_next_run(self, memory_no_llm_verify: MemoryEngine, request_context):
        """A memory marked consolidation_failed_at is not re-processed on the next consolidation run."""
        bank_id = f"test-excluded-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            (mem_id,) = await _insert_memories(conn, bank_id, ["Dave collects vinyl records."])
            # Manually stamp consolidation_failed_at to simulate a prior failed run
            await conn.execute(
                "UPDATE memory_units SET consolidation_failed_at = NOW() WHERE id = $1",
                mem_id,
            )

        # Even with a healthy LLM, the memory should be skipped
        mock_llm = _make_always_success_mock_llm()
        _inject_mock_llm(memory_no_llm_verify, mock_llm)

        result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify,
            bank_id=bank_id,
            request_context=request_context,
        )

        # No unconsolidated memories to pick up (consolidation_failed_at ≠ NULL, consolidated_at = NULL
        # but the SELECT filters on consolidated_at IS NULL AND fact_type IN ('experience','world'))
        assert result["status"] in ("no_new_memories", "completed")
        if result["status"] == "completed":
            assert result["memories_processed"] == 0

        # Memory still has consolidation_failed_at set and consolidated_at NULL
        units = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        row = next(u for u in units if str(u["id"]) == str(mem_id))
        assert row["consolidated_at"] is None
        assert row["consolidation_failed_at"] is not None

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_partial_batch_failure(self, memory_no_llm_verify: MemoryEngine, request_context):
        """In a batch of 2, if only the first individual retry fails, the second still succeeds."""
        bank_id = f"test-partial-fail-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            mem_ids = await _insert_memories(
                conn,
                bank_id,
                [
                    "Eve speaks three languages fluently.",
                    "Eve learned Japanese in two years.",
                ],
            )

        # Exhaust 3 retries for batch=2 (calls 1-3), exhaust 3 retries for first batch=1 (calls 4-6),
        # second batch=1 succeeds (call 7)
        mock_llm = _make_failing_mock_llm(fail_first_n=6)
        _inject_mock_llm(memory_no_llm_verify, mock_llm)

        result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify,
            bank_id=bank_id,
            request_context=request_context,
        )

        assert result["memories_processed"] == 2
        assert result["memories_failed"] == 1

        items = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        rows = {str(r["id"]): r for r in items}

        # One should have failed, one should have succeeded
        failed = [r for r in rows.values() if r["consolidation_failed_at"] is not None]
        succeeded = [r for r in rows.values() if r["consolidated_at"] is not None]
        assert len(failed) == 1
        assert len(succeeded) == 1
        # They must be different memories
        assert str(failed[0]["id"]) != str(succeeded[0]["id"])

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)


class TestRecoverConsolidation:
    """Verify the retry_failed_consolidation() method and the /consolidation/recover endpoint."""

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_recover_resets_failed_memories(self, memory_no_llm_verify: MemoryEngine, request_context):
        """retry_failed_consolidation resets consolidation_failed_at and consolidated_at."""
        bank_id = f"test-recover-reset-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            ids = await _insert_memories(
                conn,
                bank_id,
                [
                    "Frank is a competitive cyclist.",
                    "Frank completed the Tour de France route.",
                ],
            )
            # Mark both as failed
            for mem_id in ids:
                await conn.execute(
                    "UPDATE memory_units SET consolidation_failed_at = NOW() WHERE id = $1",
                    mem_id,
                )

        result = await memory_no_llm_verify.retry_failed_consolidation(bank_id, request_context=request_context)

        assert result["retried_count"] == 2

        rows = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        assert all(r["consolidation_failed_at"] is None for r in rows), "consolidation_failed_at must be cleared"
        assert all(r["consolidated_at"] is None for r in rows), "consolidated_at must also be cleared"

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_recover_clears_failures_across_batches(
        self, memory_no_llm_verify: MemoryEngine, request_context, monkeypatch
    ):
        """More failed rows than one update batch: every slice is cleared and the count is the
        rows actually cleared, not a separate pre-count (#6020)."""
        from hindsight_api.engine.memories.pg import engine_curation

        monkeypatch.setattr(engine_curation, "REQUEUE_BATCH_SIZE", 2)
        bank_id = f"test-recover-batches-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            failed = await _insert_memories(conn, bank_id, [f"Grace ran race number {i}." for i in range(5)])
            healthy = await _insert_memories(conn, bank_id, ["Grace likes tea."])
            # Direct SQL forges the failed/consolidated markers: no public API sets them.
            await conn.execute(
                "UPDATE memory_units SET consolidation_failed_at = NOW() WHERE id = ANY($1::uuid[])", failed
            )
            await conn.execute("UPDATE memory_units SET consolidated_at = NOW() WHERE id = $1", healthy[0])

        result = await memory_no_llm_verify.retry_failed_consolidation(bank_id, request_context=request_context)
        assert result["retried_count"] == 5

        rows = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        by_id = {r["id"]: r for r in rows}
        assert all(by_id[str(i)]["consolidation_failed_at"] is None for i in failed)
        assert all(by_id[str(i)]["consolidated_at"] is None for i in failed)
        assert by_id[str(healthy[0])]["consolidated_at"] is not None, "a healthy row must not be requeued"

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_recover_returns_zero_when_none_failed(self, memory_no_llm_verify: MemoryEngine, request_context):
        """retry_failed_consolidation returns 0 when no memories have failed."""
        bank_id = f"test-recover-zero-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        result = await memory_no_llm_verify.retry_failed_consolidation(bank_id, request_context=request_context)

        assert result["retried_count"] == 0

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_recover_then_consolidate_succeeds(self, memory_no_llm_verify: MemoryEngine, request_context):
        """After recovery, the memory is picked up by the next consolidation run."""
        bank_id = f"test-recover-consolidate-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            (mem_id,) = await _insert_memories(conn, bank_id, ["Grace is an expert rock climber."])
            await conn.execute("UPDATE memory_units SET consolidation_failed_at = NOW() WHERE id = $1", mem_id)

        # Recover
        recover_result = await memory_no_llm_verify.retry_failed_consolidation(bank_id, request_context=request_context)
        assert recover_result["retried_count"] == 1

        # Now consolidate with a healthy LLM
        mock_llm = _make_always_success_mock_llm()
        _inject_mock_llm(memory_no_llm_verify, mock_llm)

        run_result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify,
            bank_id=bank_id,
            request_context=request_context,
        )

        assert run_result["memories_processed"] == 1
        assert run_result["memories_failed"] == 0

        units = (
            await memory_no_llm_verify.list_memory_units(
                bank_id, fact_type="experience", limit=1000, request_context=request_context
            )
        )["items"]
        row = next(u for u in units if str(u["id"]) == str(mem_id))
        assert row["consolidated_at"] is not None, "Memory should be consolidated after recovery"
        assert row["consolidation_failed_at"] is None

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    @pytest.mark.memory_backend_incompatible
    async def test_recover_endpoint_via_http(self, memory_no_llm_verify: MemoryEngine, request_context):
        """The POST /consolidation/recover endpoint returns the correct retried_count."""
        import httpx

        from hindsight_api.api.http import create_app

        bank_id = f"test-recover-http-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)

        async with memory_no_llm_verify._pool.acquire() as conn:
            ids = await _insert_memories(
                conn,
                bank_id,
                ["Henry is a professional chef.", "Henry trained at Le Cordon Bleu."],
            )
            for mem_id in ids:
                await conn.execute("UPDATE memory_units SET consolidation_failed_at = NOW() WHERE id = $1", mem_id)

        app = create_app(memory_no_llm_verify, initialize_memory=False)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(f"/v1/default/banks/{bank_id}/consolidation/recover")

        assert response.status_code == 200
        body = response.json()
        assert body["retried_count"] == 2

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)


class _ProviderStatusError(Exception):
    """A provider error carrying an HTTP status, the way the openai/anthropic SDKs expose it."""

    def __init__(self, status_code: int):
        super().__init__(f"provider returned {status_code}")
        self.status_code = status_code


def _make_raising_mock_llm(errors: list[Exception | None]) -> MockLLM:
    """A MockLLM whose Nth consolidation call raises ``errors[N]`` (``None`` = answer); the last
    entry repeats for every call after the list ends."""
    mock_llm = MockLLM(provider="mock", api_key="", base_url="", model="mock-model")
    calls = 0

    def callback(messages, scope):
        nonlocal calls
        if scope == "consolidation":
            error = errors[min(calls, len(errors) - 1)]
            calls += 1
            if error is not None:
                raise error
        return fact_answer()

    mock_llm.set_response_callback(callback)
    return mock_llm


async def _unit_rows(memory: MemoryEngine, bank_id: str, request_context) -> dict[str, dict]:
    items = (
        await memory.list_memory_units(bank_id, fact_type="experience", limit=1000, request_context=request_context)
    )["items"]
    return {str(r["id"]): r for r in items}


class TestProviderOutageDefers:
    """A provider outage retries the operation later; it never dead-letters facts (#7025)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            _ProviderStatusError(503),
            TimeoutError("read timed out"),
            _ProviderStatusError(429),
            _ProviderStatusError(402),
        ],
        ids=["5xx", "timeout", "429-without-reset", "402-out-of-credit"],
    )
    async def test_outage_raises_and_leaves_facts_pending(
        self, memory_no_llm_verify: MemoryEngine, request_context, error
    ):
        bank_id = f"test-outage-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
        async with memory_no_llm_verify._pool.acquire() as conn:
            await _insert_memories(conn, bank_id, ["Gina runs a bakery.", "Gina opens at 6am."])
        _inject_mock_llm(memory_no_llm_verify, _make_raising_mock_llm([error]))

        # Raised, so the worker's consolidation retry (RetryTaskAt with capped backoff, covered by
        # test_consolidation_retry_dedup_by_bank) reschedules the operation.
        with pytest.raises(type(error)):
            await run_consolidation_job(
                memory_engine=memory_no_llm_verify, bank_id=bank_id, request_context=request_context
            )

        rows = await _unit_rows(memory_no_llm_verify, bank_id, request_context)
        assert len(rows) == 2
        for row in rows.values():
            assert row["consolidation_failed_at"] is None, "an outage must not dead-letter the fact"
            assert row["consolidated_at"] is None, "the fact stays pending for the retried operation"

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_bad_request_still_marks_the_fact_failed(self, memory_no_llm_verify: MemoryEngine, request_context):
        """A 400 is about the request, not the moment: the fact fails alone and the run goes on."""
        bank_id = f"test-badreq-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
        async with memory_no_llm_verify._pool.acquire() as conn:
            (mem_id,) = await _insert_memories(conn, bank_id, ["Hugo sails on weekends."])
        _inject_mock_llm(memory_no_llm_verify, _make_raising_mock_llm([_ProviderStatusError(400)]))

        result = await run_consolidation_job(
            memory_engine=memory_no_llm_verify, bank_id=bank_id, request_context=request_context
        )

        assert result["memories_failed"] == 1
        row = (await _unit_rows(memory_no_llm_verify, bank_id, request_context))[str(mem_id)]
        assert row["consolidation_failed_at"] is not None

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_outage_mid_run_keeps_what_already_committed(
        self, memory_no_llm_verify: MemoryEngine, request_context
    ):
        """The pair fails and is split; the first half commits, then the outage hits the second.
        The first fact stays consolidated, the second stays pending, and neither is failed."""
        bank_id = f"test-outage-mid-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
        async with memory_no_llm_verify._pool.acquire() as conn:
            await _insert_memories(conn, bank_id, ["Iris plays the cello.", "Iris joined an orchestra."])
        outage = _ProviderStatusError(503)
        # Three failed attempts on the pair, an answer for the first half, then the outage.
        _inject_mock_llm(memory_no_llm_verify, _make_raising_mock_llm([outage, outage, outage, None, outage]))

        with pytest.raises(_ProviderStatusError):
            await run_consolidation_job(
                memory_engine=memory_no_llm_verify, bank_id=bank_id, request_context=request_context
            )

        rows = list((await _unit_rows(memory_no_llm_verify, bank_id, request_context)).values())
        assert sum(r["consolidated_at"] is not None for r in rows) == 1
        assert sum(r["consolidated_at"] is None for r in rows) == 1
        assert all(r["consolidation_failed_at"] is None for r in rows)

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)

    @pytest.mark.asyncio
    async def test_a_fact_that_always_fails_on_an_outage_gives_up_after_the_bound(
        self, memory_no_llm_verify: MemoryEngine, request_context
    ):
        """The outage retry is bounded per fact: one the provider errors on every time is marked
        failed after ``consolidation_max_outage_retries`` runs, instead of holding the bank back
        forever. Recover clears the count, so a recovered fact gets the full bound again."""
        bank_id = f"test-outage-bound-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
        async with memory_no_llm_verify._pool.acquire() as conn:
            (mem_id,) = await _insert_memories(conn, bank_id, ["Jade fixes bikes."])
        _inject_mock_llm(memory_no_llm_verify, _make_raising_mock_llm([_ProviderStatusError(503)]))
        raw = _get_raw_config()
        bounded = replace(raw, consolidation_max_outage_retries=2, consolidation_max_attempts=1)

        async def run():
            with (
                patch.object(memory_no_llm_verify._config_resolver, "resolve_full_config", return_value=bounded),
                # Count every run: the real interval (30 min) is covered by the test below.
                patch.object(consolidator, "_OUTAGE_COUNT_INTERVAL", timedelta(0)),
            ):
                return await run_consolidation_job(
                    memory_engine=memory_no_llm_verify, bank_id=bank_id, request_context=request_context
                )

        async def row():
            return (await _unit_rows(memory_no_llm_verify, bank_id, request_context))[str(mem_id)]

        # Run 1 of 2: still an outage, the fact stays pending.
        with pytest.raises(_ProviderStatusError):
            await run()
        assert (await row())["consolidation_failed_at"] is None

        # Run 2 of 2: the bound is reached, the fact fails alone and the run completes.
        result = await run()
        assert result["memories_failed"] == 1
        assert (await row())["consolidation_failed_at"] is not None

        # Recover resets the count: the next outage defers again instead of failing at once.
        await memory_no_llm_verify.retry_failed_consolidation(bank_id, request_context=request_context)
        with pytest.raises(_ProviderStatusError):
            await run()
        assert (await row())["consolidation_failed_at"] is None

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)


class TestOutageCount:
    """The per-fact outage count behind ``consolidation_max_outage_retries`` (store level)."""

    @pytest.mark.asyncio
    async def test_counts_at_most_once_per_interval_and_resets_when_the_fact_consolidates(
        self, memory_no_llm_verify: MemoryEngine, request_context
    ):
        bank_id = f"test-outage-count-{uuid.uuid4().hex[:8]}"
        await memory_no_llm_verify.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
        store = get_memories()
        interval = timedelta(minutes=30)
        t0 = datetime.now(UTC)
        async with memory_no_llm_verify._pool.acquire() as conn:
            (mem_id,) = await _insert_memories(conn, bank_id, ["Kai keeps bees."])

            async def record(at: datetime) -> int:
                return await store.record_consolidation_outage(
                    conn=conn, fq_table=fq_table, bank_id=bank_id, unit_id=str(mem_id), now=at, min_interval=interval
                )

            # Quick retries at the start of an outage count once, not once each.
            assert await record(t0) == 1
            assert await record(t0 + timedelta(seconds=5)) == 1
            assert await record(t0 + timedelta(minutes=10)) == 1
            assert await record(t0 + timedelta(minutes=31)) == 2

            # Consolidating, then being requeued, starts the count over.
            await store.mark_consolidated(
                conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=[str(mem_id)], when=t0
            )
            await store.mark_consolidated(
                conn=conn, fq_table=fq_table, bank_id=bank_id, unit_ids=[str(mem_id)], when=None
            )
            assert await record(t0 + timedelta(minutes=32)) == 1

        await memory_no_llm_verify.delete_bank(bank_id, request_context=request_context)
