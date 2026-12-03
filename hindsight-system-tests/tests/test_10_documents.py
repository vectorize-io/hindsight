"""A retain is a document, and the document stays addressable afterwards.

The facts are what recall returns, but the document is what a caller *manages* —
it is the handle for updating, reprocessing and deleting. So the identity a
retain establishes has to survive: the id you supplied, the text you sent, the
chunks it was split into, and the count of what was extracted from it.

`document_id` is caller-supplied and only unique *within* a bank, which is why
every statement touching it needs a bank predicate — the class of bug behind
#3429. Story 13 covers that directly; this one establishes what a well-formed
document looks like so the later stories have something to contradict.
"""

from __future__ import annotations

import pytest

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio

CONTENT = "Alice moved to Berlin and plays cello."
DOCUMENT_ID = "profile-alice"


@pytest.fixture
async def bank_with_document(client, llm, bank_id, settled) -> str:
    llm.on_step("extract_facts").returns(
        extracted(
            fact("Alice moved to Berlin", who="Alice", entities=["Alice", "Berlin"]),
            fact("Alice plays cello", who="Alice", entities=["Alice", "cello"]),
        )
    )
    llm.on_step("consolidate").returns(consolidation())
    await client.aretain(bank_id=bank_id, content=CONTENT, document_id=DOCUMENT_ID)
    await settled(bank_id)
    return bank_id


async def test_the_document_keeps_the_id_and_text_it_was_given(client, bank_with_document):
    document = await client.documents.get_document(bank_with_document, DOCUMENT_ID)

    assert document.id == DOCUMENT_ID
    assert document.bank_id == bank_with_document
    # The original text is kept verbatim — this is what a reprocess re-extracts
    # from, so a document that stored a transformed or truncated copy would
    # silently change what a later re-extraction can find.
    assert document.original_text == CONTENT
    assert document.memory_unit_count == 2
    assert document.nodes_by_fact_type == {"world": 2, "experience": 0, "observation": 0}


async def test_the_document_appears_in_the_bank_listing(client, bank_with_document):
    """Typed rows, like the single fetch.

    The two used to disagree — `get_document` returned a model and
    `list_documents` returned dicts, so `items[0].id` raised and a field renamed
    server-side was a compile error on one path and a runtime KeyError on the
    other (#4218). Attribute access here is the assertion.
    """
    listing = await client.documents.list_documents(bank_with_document)

    assert listing.total == 1
    assert [d.id for d in listing.items] == [DOCUMENT_ID]
    assert listing.items[0].memory_unit_count == 2


async def test_the_chunk_is_addressable_by_its_composite_id(client, bank_with_document):
    """Chunk ids are `{bank_id}_{document_id}_{index}`. The bank is baked into the
    id, which is what makes a chunk id globally unique — and therefore safe to
    query without a separate bank predicate, unlike `document_id` itself."""
    chunks = await client.documents.list_document_chunks(bank_with_document, DOCUMENT_ID)

    assert chunks.total == 1
    chunk = chunks.items[0]
    assert chunk.chunk_id == f"{bank_with_document}_{DOCUMENT_ID}_0"
    assert chunk.chunk_index == 0
    assert chunk.chunk_text == CONTENT


async def test_every_fact_points_back_at_the_document_it_came_from(client, bank_with_document):
    """Provenance. A fact that cannot name its document cannot be re-extracted,
    invalidated with it, or deleted with it."""
    memories = await client.memory.list_memories(bank_with_document, limit=100)

    assert memories.total == 2
    for item in memories.items:
        assert item.document_id == DOCUMENT_ID
        assert item.chunk_id == f"{bank_with_document}_{DOCUMENT_ID}_0"


async def test_the_listing_search_matches_the_text_and_says_where(client, bank_with_document):
    """`q` searches the document text as well as the id, and each row names the
    fields that matched — the control plane highlights those cells (#5214)."""
    by_text = await client.documents.list_documents(bank_with_document, q="CELLO")
    assert by_text.total == 1
    # Under the match cap the count is exact, and the client says so.
    assert by_text.total_is_estimate is False
    assert [(d.id, d.matched_fields) for d in by_text.items] == [(DOCUMENT_ID, ["original_text"])]

    by_id = await client.documents.list_documents(bank_with_document, q="profile-")
    assert [(d.id, d.matched_fields) for d in by_id.items] == [(DOCUMENT_ID, ["id"])]

    by_both = await client.documents.list_documents(bank_with_document, q="alice")
    assert [(d.id, d.matched_fields) for d in by_both.items] == [(DOCUMENT_ID, ["id", "original_text"])]

    nothing = await client.documents.list_documents(bank_with_document, q="violin")
    assert nothing.total == 0
    assert nothing.items == []

    unsearched = await client.documents.list_documents(bank_with_document)
    assert unsearched.items[0].matched_fields == []
    assert unsearched.total_is_estimate is False


async def test_a_cursor_walk_reads_every_document_once_with_the_first_total(client, llm, bank_id, settled):
    """Following `next_cursor` page to page reads the whole bank in listing order (#7184).

    That is how the CLI and the coding-agents sync read every document: an `offset` walk made the
    server re-sort and re-count the bank on every page. Pages after the first carry its `total`.
    """
    llm.on_step("extract_facts").returns(extracted(fact("A note was written", who="Alice", entities=["Alice"])))
    llm.on_step("consolidate").returns(consolidation())
    for i in range(3):
        await client.aretain(bank_id=bank_id, content=f"Note {i}.", document_id=f"note-{i}")
    await settled(bank_id)

    listing = await client.documents.list_documents(bank_id, limit=10)
    pages = [await client.documents.list_documents(bank_id, limit=1)]
    while pages[-1].next_cursor:
        pages.append(await client.documents.list_documents(bank_id, limit=1, cursor=pages[-1].next_cursor))

    assert [d.id for page in pages for d in page.items] == [d.id for d in listing.items]
    assert sorted(d.id for d in listing.items) == ["note-0", "note-1", "note-2"]
    assert [page.total for page in pages] == [3] * len(pages)
