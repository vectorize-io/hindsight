"""A startup that fails after embedded pg0 is up must stop the pg0 it started (#7031).

Uses a real, dedicated pg0 instance. Only a pg0 this startup started may be
stopped; one that was already running belongs to someone else and stays up.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator

import pytest

pg0 = pytest.importorskip("pg0", reason="needs the embedded-db extra")

from hindsight_api import MemoryEngine
from hindsight_api.engine.task_backend import SyncTaskBackend
from hindsight_api.pg0 import EmbeddedPostgres


class _ProviderDown(Exception):
    """Stands in for e.g. an unreachable remote TEI at startup."""


class _FailingEmbeddings:
    """Fails startup, either at once or only once pg0 is up (like a TEI timing out)."""

    provider_name = "test"

    def __init__(self, pg: EmbeddedPostgres, wait_for_pg0: bool) -> None:
        self._pg = pg
        self._wait_for_pg0 = wait_for_pg0

    async def initialize(self) -> None:
        while self._wait_for_pg0 and not await self._pg.is_running():
            await asyncio.sleep(0.2)
        raise _ProviderDown("embeddings provider unreachable")


class _NoopCrossEncoder:
    provider_name = "test"

    async def initialize(self) -> None:
        return None


class _NoopQueryAnalyzer:
    def load(self) -> None:
        return None


@pytest.fixture
async def pg0_instance() -> AsyncIterator[EmbeddedPostgres]:
    pg = EmbeddedPostgres(name=f"hs-test-7031-{uuid.uuid4().hex[:8]}")
    yield pg
    await pg.stop()
    await asyncio.to_thread(pg0.Pg0(name=pg.name).drop)


async def _failed_startup(pg: EmbeddedPostgres, wait_for_pg0: bool = True) -> None:
    engine = MemoryEngine(
        db_url=f"pg0://{pg.name}",
        memory_llm_provider="none",
        memory_llm_model="none",
        embeddings=_FailingEmbeddings(pg, wait_for_pg0),
        cross_encoder=_NoopCrossEncoder(),
        query_analyzer=_NoopQueryAnalyzer(),
        run_migrations=False,
        task_backend=SyncTaskBackend(),
        skip_llm_verification=True,
    )
    with pytest.raises(_ProviderDown):
        await engine.initialize()
    assert engine._pg0 is None


@pytest.mark.asyncio
async def test_failed_startup_stops_the_pg0_it_started(pg0_instance: EmbeddedPostgres) -> None:
    assert not await pg0_instance.is_running()
    await _failed_startup(pg0_instance)
    assert not await pg0_instance.is_running()


@pytest.mark.asyncio
async def test_failure_before_pg0_is_up_still_stops_it(pg0_instance: EmbeddedPostgres) -> None:
    """A step that fails while pg0 is still starting must not leave it starting in the background."""
    await _failed_startup(pg0_instance, wait_for_pg0=False)
    # Let a pg0 start orphaned by the failure finish before looking.
    orphans = [t for t in asyncio.all_tasks() if "start_pg0" in t.get_coro().__qualname__]
    await asyncio.gather(*orphans, return_exceptions=True)
    assert not await pg0_instance.is_running()


@pytest.mark.asyncio
async def test_failed_startup_leaves_an_already_running_pg0_alone(pg0_instance: EmbeddedPostgres) -> None:
    await pg0_instance.start()
    await _failed_startup(pg0_instance)
    assert await pg0_instance.is_running()


def test_stop_sync_works_without_an_executor(pg0_instance: EmbeddedPostgres) -> None:
    """atexit runs after concurrent.futures refuses new work, so the exit-time stop must not use one."""
    asyncio.run(pg0_instance.start())
    pg0_instance.stop_sync()
    assert not asyncio.run(pg0_instance.is_running())
