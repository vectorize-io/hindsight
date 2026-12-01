"""An extension reviews what retain extracted and what consolidation decided, before either is
written: it can drop an item or replace its tags.

A deployment uses this to keep secrets out of a bank and to mark what it has vetted. The two
reviews meet: consolidation only ever sees the memories the retain review kept, and the
observation it writes carries the tags of both reviews. The server's validator
(``server_extensions/memory_review_validator.py``) drops anything mentioning a password and tags
the rest.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from hindsight_client import Hindsight

from hindsight_system_tests.payloads import consolidation, extracted, fact, observes
from hindsight_system_tests.server import HindsightServer, start_hindsight_server
from hindsight_system_tests.waiting import wait_until_settled

pytestmark = pytest.mark.asyncio

#: Its own schema: consolidation is queued work, and another server's worker sharing the schema
#: (without this validator) could claim it.
REVIEW_SCHEMA = "systest_memory_review"
EXTENSIONS_DIR = Path(__file__).resolve().parent.parent / "server_extensions"


@pytest.fixture(scope="module")
def review_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[HindsightServer]:
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("review-server") / "server.log",
        extra_env={
            "HINDSIGHT_API_DATABASE_SCHEMA": REVIEW_SCHEMA,
            "HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION": "memory_review_validator:MemoryReviewer",
            "PYTHONPATH": str(EXTENSIONS_DIR),
        },
    )
    yield server
    server.stop()


async def test_the_extension_drops_and_tags_memories_and_observations(review_server, llm, bank_id):
    llm.on_step("extract_facts", contains="Theodora").returns(
        extracted(
            fact("Theodora lives in Reykjavík", who="Theodora", entities=["Theodora"]),
            fact("Theodora's password is hunter2", who="Theodora", entities=["Theodora"]),
        )
    )
    llm.on_step("consolidate", contains="Theodora").answers_with(observes("Theodora is settled in Reykjavík"))

    client = Hindsight(base_url=review_server.url)
    try:
        await client.aretain(
            bank_id=bank_id,
            content="Theodora lives in Reykjavík. Her password is hunter2.",
            tags=["user:theodora"],
        )
        await wait_until_settled(client, bank_id)
        memories = await client.memory.list_memories(bank_id, limit=100)
    finally:
        # This server's own schema: the shared ``bank_id`` cleanup deletes on the default server.
        await client.banks.delete_bank(bank_id)
        await client.aclose()

    stored = sorted((m.fact_type, m.text, sorted(m.tags or [])) for m in memories.items)
    assert len(stored) == 2, stored
    (obs_type, obs_text, obs_tags), (fact_type, fact_text, fact_tags) = stored
    assert (obs_type, obs_text) == ("observation", "Theodora is settled in Reykjavík")
    # The observation inherits its source memory's tags, then the consolidation review adds its own.
    assert obs_tags == ["reviewed", "reviewed:observation", "user:theodora"]
    assert fact_type == "world" and "Reykjavík" in fact_text and "password" not in fact_text
    assert fact_tags == ["reviewed", "user:theodora"]


#: The stored text of each memory: the extracted fact, then who it involves.
OSLO = "Ingrid lives in Oslo | Involving: Ingrid"
CARPENTER = "Ingrid works as a carpenter | Involving: Ingrid"


async def test_appending_to_a_document_keeps_the_tags_the_review_gave_its_earlier_memories(review_server, llm, bank_id):
    """#6452: an append extracts only the new content, so the review never sees the document's
    earlier memories again. They must keep the tags it gave them, not fall back to the document's."""
    # The append's rule first: its content is the new text alone, but be explicit about which wins.
    llm.on_step("extract_facts", contains="carpenter").returns(
        extracted(fact("Ingrid works as a carpenter", who="Ingrid", entities=["Ingrid"]))
    )
    llm.on_step("extract_facts", contains="Oslo").returns(
        extracted(fact("Ingrid lives in Oslo", who="Ingrid", entities=["Ingrid"]))
    )
    llm.on_step("consolidate").returns(consolidation())

    client = Hindsight(base_url=review_server.url)

    async def world_memories() -> list[tuple[str, str, list[str]]]:
        page = await client.memory.list_memories(bank_id, limit=100)
        return sorted((m.text, m.id, sorted(m.tags or [])) for m in page.items if m.fact_type == "world")

    try:
        # One sentence per chunk, so the append leaves the Oslo chunk unchanged and its memory is
        # kept without being extracted (or reviewed) again. That kept memory is the one #6452 broke.
        await client.banks.update_bank_config(bank_id, {"updates": {"retain_chunk_size": 30}})
        await client.aretain(
            bank_id=bank_id, content="Ingrid lives in Oslo.", document_id="ingrid", tags=["user:ingrid"]
        )
        await wait_until_settled(client, bank_id)
        [(oslo_text, oslo_id, oslo_tags)] = await world_memories()
        assert (oslo_text, oslo_tags) == (OSLO, ["reviewed", "user:ingrid"])

        await client.aretain(
            bank_id=bank_id,
            content="Ingrid works as a carpenter.",
            document_id="ingrid",
            tags=["user:ingrid"],
            update_mode="append",
        )
        await wait_until_settled(client, bank_id)
        stored = await world_memories()
    finally:
        await client.banks.delete_bank(bank_id)
        await client.aclose()

    # The Oslo memory is the same one (not re-extracted), still carrying the review's tag.
    assert [(text, tags) for text, _, tags in stored] == [
        (OSLO, ["reviewed", "user:ingrid"]),
        (CARPENTER, ["reviewed", "user:ingrid"]),
    ], stored
    assert stored[0][1] == oslo_id
