"""
Startup loads the query analyzer on its own, before the other initializations start.

Importing the analyzer's model library walks the process's loaded native libraries
(threadpoolctl calls dl_iterate_phdr), which holds the dynamic loader's lock while it
calls back into Python for the GIL. A native extension imported on another thread at
that moment -- a memories store's client, a local model library -- holds the GIL while
it waits for the loader's lock, and the process deadlocks with the event loop frozen,
so the init timeout never fires. Loading the analyzer alone rules out that overlap.
"""

import asyncio
import dataclasses
import threading

import pytest

from hindsight_api import MemoryEngine
from hindsight_api.config import StaticConfigProxy, _get_raw_config
from hindsight_api.engine.task_backend import SyncTaskBackend


class _StopInit(Exception):
    """Sentinel to abort initialize() right after the model loads."""


def _engine(events: list[str], analyzer) -> MemoryEngine:
    class _Embeddings:
        provider_name = "remote"

        async def initialize(self) -> None:
            events.append("embeddings")

    class _CrossEncoder:
        provider_name = "remote"
        blocking_init = False

        async def initialize(self) -> None:
            events.append("cross_encoder")

    return MemoryEngine(
        # Non-pg0 URL so start_pg0() is a no-op and __init__ never connects.
        db_url="postgresql://u:p@localhost:5999/db",
        memory_llm_provider="none",
        memory_llm_api_key=None,
        memory_llm_model="none",
        embeddings=_Embeddings(),
        cross_encoder=_CrossEncoder(),
        query_analyzer=analyzer,
        run_migrations=False,
        skip_llm_verification=True,
        task_backend=SyncTaskBackend(),
    )


async def _stop(*args, **kwargs):
    raise _StopInit


@pytest.mark.asyncio
async def test_query_analyzer_loads_before_other_inits_start():
    events: list[str] = []

    class _SlowAnalyzer:
        def load(self) -> None:
            events.append("analyzer start")
            # Long enough that a parallel init would start before this returns.
            threading.Event().wait(0.2)
            events.append("analyzer done")

    engine = _engine(events, _SlowAnalyzer())
    engine._backend.initialize = _stop  # type: ignore[method-assign]

    with pytest.raises(_StopInit):
        await engine.initialize()

    assert events[:2] == ["analyzer start", "analyzer done"]
    assert set(events[2:]) == {"embeddings", "cross_encoder"}


@pytest.mark.asyncio
async def test_hung_query_analyzer_load_fails_fast(monkeypatch):
    """The analyzer load runs under the same init timeout as the rest."""
    release = threading.Event()
    events: list[str] = []

    class _HangingAnalyzer:
        def load(self) -> None:
            release.wait(10)

    config = StaticConfigProxy(dataclasses.replace(_get_raw_config(), model_init_timeout=0.1))
    monkeypatch.setattr("hindsight_api.engine.memory_engine.get_config", lambda: config)
    engine = _engine(events, _HangingAnalyzer())
    engine._backend.initialize = _stop  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="did not complete within"):
            await asyncio.wait_for(engine.initialize(), timeout=5.0)
        # Nothing else started while the analyzer was still loading.
        assert events == []
    finally:
        release.set()
