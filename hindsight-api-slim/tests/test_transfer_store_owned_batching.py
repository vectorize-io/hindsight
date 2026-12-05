"""A restore into a store-owned bank writes each document batch as ONE store write.

A store that owns a bank's memories pays for every write in round trips — memlake pays one bump of
the bank's WAL head, paced at about one per second — so the import must not open a retain session,
restore a creation time, or restore consolidation markers once per document. These pin that a
batch goes through one session (with every document's body ahead of its facts), one created-at
restore and one lifecycle restore, and that each document still gets back its own unit ids.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.engine import memories as memories_pkg
from hindsight_api.engine.memories.base import MemoriesExtension, RetainDocumentPart
from hindsight_api.engine.retain import orchestrator
from hindsight_api.engine.transfer import importer
from hindsight_api.engine.transfer.schema import TransferDocument, TransferFact

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _prepared(n: int) -> list:
    out = []
    for i in range(n):
        facts = [
            TransferFact(text=f"fact {i}.{k}", fact_type="world", consolidated_at=T0.replace(minute=i, second=k))
            for k in range(2)
        ]
        out.append(
            importer._PreparedDocument(
                document=TransferDocument(id=f"src-{i}", original_text=f"body {i}", created_at=T0, facts=facts),
                target_id=f"doc-{i}",
                extracted_facts=[],
                processed_facts=[],
                retained_index_by_original=[0, 1],
                legacy_causal_relations=[],
                chunk_meta=[],
            )
        )
    return out


@pytest.fixture
def store(monkeypatch):
    parts: list[RetainDocumentPart] = []
    session = MagicMock(
        add=AsyncMock(side_effect=lambda part: parts.append(part)),
        commit=AsyncMock(),
        abort=AsyncMock(),
    )
    store = MagicMock(
        store_owned_for=MagicMock(return_value=True),
        begin_retain=AsyncMock(return_value=session),
        restore_documents_created_at=AsyncMock(),
        restore_document_created_at=AsyncMock(),
        restore_fact_lifecycle=AsyncMock(),
    )
    store.parts = parts
    store.session = session
    monkeypatch.setattr(memories_pkg, "get_memories", lambda: store)

    async def facts_part(*, session, effective_doc_id, **_kwargs):
        # A facts-only part, as the real streaming retain hands over, with ids minted per document.
        await session.add(
            RetainDocumentPart(
                document_id=effective_doc_id,
                document_body="body",
                content_hash="h",
                chunk_offset=0,
                chunk_texts=[],
                facts=[MagicMock(), MagicMock()],
            )
        )
        return [[f"{effective_doc_id}-u0", f"{effective_doc_id}-u1"]]

    monkeypatch.setattr(orchestrator, "_streaming_session_retain", facts_part)
    return store


async def _import(prepared):
    return await importer._import_document_batch(
        backend=None,
        entity_resolver=None,
        config=None,
        bank_id="bank",
        prepared=prepared,
        ops=None,
        outbox_callback_factory=None,
    )


async def test_a_batch_is_one_retain_session_and_one_commit(store):
    imported = await _import(_prepared(3))

    store.begin_retain.assert_awaited_once()
    store.session.commit.assert_awaited_once()
    store.session.abort.assert_not_awaited()
    # Every document's body part reaches the session before its facts.
    order = [(p.document_id, bool(p.facts)) for p in store.parts]
    for i in range(3):
        assert order.index((f"doc-{i}", False)) < order.index((f"doc-{i}", True))
    # Each document still maps back to its OWN unit ids.
    assert [b.unit_ids for b in imported] == [[f"doc-{i}-u0", f"doc-{i}-u1"] for i in range(3)]


async def test_creation_times_and_markers_are_restored_once_per_batch(store):
    await _import(_prepared(3))

    store.restore_documents_created_at.assert_awaited_once()
    assert store.restore_documents_created_at.await_args.kwargs["created_at_by_document"] == {
        f"doc-{i}": T0 for i in range(3)
    }
    store.restore_document_created_at.assert_not_awaited()
    store.restore_fact_lifecycle.assert_awaited_once()
    rows = store.restore_fact_lifecycle.await_args.kwargs["rows"]
    assert sorted(r.unit_id for r in rows) == sorted(f"doc-{i}-u{k}" for i in range(3) for k in range(2))
    assert {r.unit_id: r.consolidated_at for r in rows}["doc-2-u1"] == T0.replace(minute=2, second=1)


async def test_a_failure_aborts_the_whole_batch(store, monkeypatch):
    async def boom(**_kwargs):
        raise RuntimeError("extraction failed")

    monkeypatch.setattr(orchestrator, "_streaming_session_retain", boom)
    with pytest.raises(RuntimeError):
        await _import(_prepared(2))
    store.session.abort.assert_awaited_once()
    store.session.commit.assert_not_awaited()
    store.restore_fact_lifecycle.assert_not_awaited()


class _Defaults:
    """Only the per-document methods; the seam's batch defaults must fall back to them."""

    def __init__(self):
        self.asked: list[str] = []
        self.stamped: dict[str, datetime] = {}

    async def transfer_document_exists(self, *, backend, fq_table, bank_id, document_id):
        self.asked.append(document_id)
        return document_id == "b"

    async def restore_document_created_at(self, *, conn, fq_table, bank_id, document_id, created_at):
        self.stamped[document_id] = created_at


async def test_the_batch_defaults_fall_back_to_the_single_document_methods():
    store = _Defaults()
    found = await MemoriesExtension.transfer_documents_existing(
        store, backend=None, fq_table=None, bank_id="bank", document_ids=["a", "b", "c"]
    )
    assert found == {"b"} and store.asked == ["a", "b", "c"]
    await MemoriesExtension.restore_documents_created_at(
        store, conn=None, fq_table=None, bank_id="bank", created_at_by_document={"a": T0, "c": T0}
    )
    assert store.stamped == {"a": T0, "c": T0}
