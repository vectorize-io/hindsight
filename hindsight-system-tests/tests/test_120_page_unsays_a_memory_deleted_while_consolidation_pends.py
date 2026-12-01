"""A tagged page drops a memory deleted while unrelated consolidation was pending (#6895).

Deleting a document asks every self-refreshing page whether it still cites a memory that is
gone. While facts are pending consolidation it does not ask: consolidation is about to run,
and its completion hook asks instead. That hook, though, only looked at pages whose tags
overlap what the run consolidated. So when the pending fact was untagged, a page tagged
``person:ananya`` citing the deleted memory was never asked, and kept stating the deleted
claim until some later delete happened to land on a bank with nothing pending.

Auto-consolidation is off so the pending window is held open on purpose: the untagged fact
waits, the delete lands, and only then is consolidation triggered.
"""

from __future__ import annotations

import pytest

from hindsight_system_tests import reflect_loop
from hindsight_system_tests.payloads import consolidation, extracted, fact, remove_block_saying

pytestmark = pytest.mark.asyncio

TAG = "person:ananya"
QUERY = "What do we know about Ananya?"
PHONE = "Ananya's phone number is 555-0100."
CITY = "Ananya lives in Pune."
CHAI = "The user likes masala chai."
PAGE = f"## Ananya\n\n{CITY}\n\n{PHONE}"


async def _retain(client, llm, bank_id: str, document_id: str, text: str, tags: list[str] | None) -> None:
    llm.on_step("extract_facts", contains=text).returns(extracted(fact(text)))
    await client.aretain(bank_id=bank_id, content=text, document_id=document_id, tags=tags)


async def _refreshes(client, bank_id: str) -> int:
    operations = await client.operations.list_operations(bank_id, type="refresh_mental_model", limit=100)
    return operations.total


async def _content(client, bank_id: str, model_id: str) -> str:
    return (await client.mental_models.get_mental_model(bank_id, model_id, detail="full")).content.strip()


async def test_a_tagged_page_drops_a_memory_deleted_while_an_untagged_fact_was_pending(client, llm, bank_id, settled):
    await client.banks.update_bank_config(bank_id, {"updates": {"enable_auto_consolidation": False}})
    llm.on_step("consolidate").returns(consolidation())
    await _retain(client, llm, bank_id, "city", CITY, [TAG])
    await _retain(client, llm, bank_id, "phone", PHONE, [TAG])
    await client.banks.trigger_consolidation(bank_id)
    await settled(bank_id)

    reflect_loop(llm, answer=PAGE, query=QUERY)
    # Through the pages API, as the report did: it stores only the trigger fields the caller
    # set, so the page's scope is its tags alone — the shape the completion hook skipped.
    created = await client.acreate_page(
        bank_id,
        name="Ananya",
        source_query=QUERY,
        tags=[TAG],
        trigger={
            "mode": "delta",
            "fact_types": ["world"],
            "exclude_mental_models": True,
            "refresh_after_consolidation": True,
        },
    )
    await settled(bank_id)
    model = created.mental_model_id
    page = await client.mental_models.get_mental_model(bank_id, model, detail="full")
    assert page.tags == [TAG]
    assert page.content.strip() == PAGE
    before = await _refreshes(client, bank_id)

    # An unrelated, untagged fact now waits for consolidation, and the delete lands meanwhile:
    # its own check is skipped and left to the consolidation that is about to run.
    await _retain(client, llm, bank_id, "chai", CHAI, None)
    await settled(bank_id)
    await client.documents.delete_document(bank_id, "phone")
    await settled(bank_id)
    assert await _refreshes(client, bank_id) == before, "the delete itself should have left the check to consolidation"

    llm.reset()
    reflect_loop(llm, answer=PAGE, query=QUERY)
    llm.on_step("consolidate").returns(consolidation())
    llm.on_step("mental_model_retraction").answers_with(remove_block_saying(PHONE))
    await client.banks.trigger_consolidation(bank_id)
    await settled(bank_id)

    assert await _refreshes(client, bank_id) == before + 1, "consolidation finished without refreshing the page"
    retractions = llm.prompts_for("mental_model_retraction")
    assert len(retractions) == 1 and PHONE in retractions[0], "the removal was never asked for"
    assert await _content(client, bank_id, model) == f"## Ananya\n\n{CITY}"
