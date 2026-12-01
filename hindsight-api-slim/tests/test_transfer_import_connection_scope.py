"""Import holds no pool connection while it decodes and prepares rows (#6732).

The importer used to take one connection and keep it across the whole restore: the
streamed JSON decoding of ``mental_model_history.json`` and the history tables, the row
coercion in ``_restore_rows``, the knowledge-page restore and the store round trip. A large
import pinned that connection for the length of a Python loop, and ``/health`` queued
behind it. These pin the split: a connection is held only around each database call.
Same method as the retain fix (#6603, ``test_entity_resolver_connection_scope.py``).
"""

import asyncio
import io
import json
from collections import defaultdict
from contextlib import asynccontextmanager

import pytest

from hindsight_api.engine import db_utils
from hindsight_api.engine.db_utils import acquire_with_retry
from hindsight_api.engine.schema import fq_store_table
from hindsight_api.engine.transfer import TransferScope, importer, stream_export_bank
from tests.test_document_transfer import _retain, _unique_bank


class _HeldConnections:
    """Counts the connections each task has acquired and not yet released.

    Per task, so a background worker's poll on the shared test pool does not count as
    the import's hold.
    """

    def __init__(self, real) -> None:
        self.real = real
        self.by_task: defaultdict[object, int] = defaultdict(int)

    @property
    def held(self) -> int:
        return self.by_task[asyncio.current_task()]

    @asynccontextmanager
    async def acquire(self, backend, *args, **kwargs):
        async with self.real(backend, *args, **kwargs) as conn:
            task = asyncio.current_task()
            self.by_task[task] += 1
            try:
                yield conn
            finally:
                self.by_task[task] -= 1


class _FakeConn:
    def __init__(self, counter: _HeldConnections) -> None:
        self.counter = counter
        self.batches: list[int] = []

    async def fetch(self, _query, *_args):
        return [{"column_name": "a", "data_type": "integer"}]

    async def executemany(self, _query, rows):
        assert self.counter.held == 1, "the INSERT runs on a held connection"
        self.batches.append(len(rows))


@pytest.mark.asyncio
async def test_restore_rows_prepares_with_no_connection_held(monkeypatch):
    @asynccontextmanager
    async def fake_acquire(_backend, *_args, **_kwargs):
        yield conn

    counter = _HeldConnections(fake_acquire)
    conn = _FakeConn(counter)
    monkeypatch.setattr(db_utils, "acquire_with_retry", counter.acquire)
    monkeypatch.setattr(importer, "_RESTORE_BATCH_SIZE", 2)
    held_while_decoding: list[int] = []

    def rows():
        for i in range(5):
            held_while_decoding.append(counter.held)
            yield {"a": i}

    class _Backend:
        def acquire(self):  # only marks it as a backend for as_connection; acquire_with_retry is patched
            raise AssertionError("unused")

    assert await importer._restore_rows(_Backend(), "t", rows()) == 5
    assert conn.batches == [2, 2, 1]
    assert held_while_decoding == [0] * 5


@pytest.mark.asyncio
async def test_bank_import_decodes_history_with_no_connection_held(memory, request_context, monkeypatch):
    source, target = _unique_bank("import_hold_src"), _unique_bank("import_hold_dst")
    try:
        await _retain(memory, source, "Alan moved to Berlin in 2021.", request_context, "doc-1")
        await memory.create_mental_model(
            source,
            name="Moves",
            source_query="where did Alan move",
            content="Alan moved to Berlin.",
            mental_model_id="mm-hold",
            request_context=request_context,
        )
        backend = await memory._get_backend()
        async with acquire_with_retry(backend) as conn:
            # Seeded directly: no engine method writes history rows without running refreshes.
            await conn.executemany(
                f"INSERT INTO {fq_store_table('mental_model_history')} (mental_model_id, bank_id, content, changed_at) "
                f"VALUES ('mm-hold', $1, $2::jsonb, now())",
                [(source, json.dumps({"previous_content": f"v{seq}"})) for seq in range(5)],
            )
        archive = b"".join(
            [chunk async for chunk in stream_export_bank(backend, source, scope=TransferScope(data=True))]
        )

        counter = _HeldConnections(db_utils.acquire_with_retry)
        monkeypatch.setattr(db_utils, "acquire_with_retry", counter.acquire)
        monkeypatch.setattr(importer, "acquire_with_retry", counter.acquire)
        held_while_decoding: list[int] = []
        real_iter = importer._iter_json_array

        def spy(zf, name):
            for item in real_iter(zf, name):
                if name == "mental_model_history.json":
                    held_while_decoding.append(counter.held)
                yield item

        monkeypatch.setattr(importer, "_iter_json_array", spy)

        result = await memory.import_bank_async(io.BytesIO(archive), request_context, target_bank_id=target)

        assert result.mental_model_history_imported == 5
        # Read twice: once for the evidence ids the replay keeps, once to restore the rows.
        assert len(held_while_decoding) == 10
        assert set(held_while_decoding) == {0}, "no connection may be held while the history decodes"
    finally:
        await memory.delete_bank(source, request_context=request_context)
        await memory.delete_bank(target, request_context=request_context)
