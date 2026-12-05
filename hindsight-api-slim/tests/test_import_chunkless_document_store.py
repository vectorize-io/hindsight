"""Importing a document that has facts but no chunks into a store-owned bank.

An archive can carry such a document (exported from a bank that returned no chunk texts, or from
older Postgres data with facts but no `chunks` rows). The importer's first part for it then has
neither chunk texts nor facts, and that empty part is the store's only signal that the document has
no chunks rather than chunks that never arrived (`RetainDocumentPart.chunk_texts`). A store that
writes facts only once it holds their document's chunks refuses the facts without it, so the import
fails on every retry. This pins that the importer sends it.
"""

from unittest.mock import AsyncMock, MagicMock

from hindsight_api.engine.memories.base import RetainDocumentPart
from hindsight_api.engine.retain import orchestrator
from hindsight_api.engine.transfer import importer
from hindsight_api.engine.transfer.schema import TransferDocument


async def test_a_chunkless_document_sends_an_empty_body_part_ahead_of_its_facts(monkeypatch):
    parts: list[RetainDocumentPart] = []
    session = MagicMock(
        add=AsyncMock(side_effect=lambda part: parts.append(part)),
        commit=AsyncMock(),
        abort=AsyncMock(),
    )
    store = MagicMock(begin_retain=AsyncMock(return_value=session))

    async def facts_part(*, session, effective_doc_id, **_kwargs):
        # Stands in for the facts the real streaming retain hands over: a facts-only part.
        await session.add(
            RetainDocumentPart(
                document_id=effective_doc_id,
                document_body="body",
                content_hash="h",
                chunk_offset=0,
                chunk_texts=[],
                facts=[MagicMock()],
            )
        )
        return [["u1"]]

    monkeypatch.setattr(orchestrator, "_streaming_session_retain", facts_part)

    await importer._write_documents_to_store(
        store=store,
        entity_resolver=None,
        config=None,
        bank_id="bank",
        prepared=[
            importer._PreparedDocument(
                document=TransferDocument(id="src", original_text="body", chunks=[]),
                target_id="doc",
                extracted_facts=[],
                processed_facts=[],
                retained_index_by_original=[],
                legacy_causal_relations=[],
                chunk_meta=[],
            )
        ],
        log_buffer=[],
    )

    body = [p for p in parts if not p.facts]
    assert len(body) == 1, "the chunkless document's body part was not sent"
    assert parts[0] is body[0], "the body part must reach the session before the facts"
    assert len(parts) == 2
    assert body[0].document_id == "doc"
    assert body[0].chunk_offset == 0
    assert body[0].chunk_texts == []
    assert body[0].document_body == "body"
    session.commit.assert_awaited_once()
