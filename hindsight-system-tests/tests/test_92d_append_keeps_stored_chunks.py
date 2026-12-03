"""An append after the chunk cut changed keeps what is stored: chunks, facts and their dates (#7212).

Upgrading Hindsight can change how a document is cut into chunks (#7086 did, for long turns).
A long conversation stored before the upgrade then got a new cut on its next append: most of its
chunks counted as changed, went back to the model, and their facts were dated at the append, so
"what did we decide last month" was answered from facts that all looked new. Here the cut is
changed through the bank config, which moves every boundary the same way an upgrade does.

The story: a conversation is stored, the cut changes, one short turn is appended. Only the last
stored chunk may go back to the model; every other chunk, and every fact drawn from it, stays as it
was, and no fact of the stored conversation is dated at the append.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio

ANSWER = " ".join(f"Bed {{i}} step {k}: water the tomatoes before nine." for k in range(25))
TURNS = []
for _i in range(6):
    TURNS.append({"role": "user", "content": f"How do I care for bed {_i}?"})
    TURNS.append({"role": "assistant", "content": ANSWER.replace("{i}", str(_i))})
NEW_TURN = {"role": "user", "content": "Thanks, one more question about compost."}


@pytest.fixture
async def appended(client, llm, bank_id, settled) -> dict:
    await client.acreate_bank(bank_id=bank_id, name="Gardener")
    await client.banks.update_bank_config(bank_id, {"updates": {"retain_chunk_size": 900}})

    sent: list[str] = []

    def record(request):
        sent.append(request.all_text)
        return extracted(fact(f"Gardening note {len(sent)}", who="assistant", entities=["garden"]))

    llm.on_step("extract_facts").answers_with(record)
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content=json.dumps(TURNS), document_id="chat")
    await settled(bank_id)
    stored = await client.documents.list_document_chunks(bank_id, "chat")
    facts = await client.memory.list_memories(bank_id, document_id="chat", limit=500)

    # The cut changes, as an upgrade can change it, then one short turn is appended.
    await client.banks.update_bank_config(bank_id, {"updates": {"retain_chunk_size": 2500}})
    calls_before_append = len(sent)
    appended_at = datetime.now(timezone.utc)
    await client.aretain(bank_id=bank_id, content=json.dumps([NEW_TURN]), document_id="chat", update_mode="append")
    await settled(bank_id)

    return {
        "stored": sorted(stored.items, key=lambda c: c.chunk_index),
        "after": sorted(
            (await client.documents.list_document_chunks(bank_id, "chat")).items, key=lambda c: c.chunk_index
        ),
        "facts_before": facts.items,
        "facts_after": (await client.memory.list_memories(bank_id, document_id="chat", limit=500)).items,
        "append_calls": sent[calls_before_append:],
        "appended_at": appended_at,
    }


async def test_only_the_last_stored_chunk_is_re_cut(appended):
    stored, after = appended["stored"], appended["after"]
    assert len(stored) > 3, "the conversation did not split; nothing would be left to keep"
    assert [c.chunk_text for c in after[: len(stored) - 1]] == [c.chunk_text for c in stored[:-1]]
    assert NEW_TURN["content"] in after[-1].chunk_text


async def test_the_append_sends_the_model_only_the_new_turn_and_the_chunk_it_joins(appended):
    calls = appended["append_calls"]
    assert calls and len(calls) <= 2, f"the append sent {len(calls)} chunks to the model"
    assert any(NEW_TURN["content"] in text for text in calls)


async def test_facts_of_untouched_chunks_survive_with_their_dates(appended):
    last = appended["stored"][-1].chunk_id
    untouched = {m.id for m in appended["facts_before"] if m.chunk_id != last}
    after = {m.id: m for m in appended["facts_after"]}
    assert untouched and untouched <= set(after), "facts of chunks the append never touched were replaced"
    # The re-cut chunk's facts are new rows, but dated when its text was first retained.
    for memory in after.values():
        mentioned = datetime.fromisoformat(str(memory.mentioned_at).replace("Z", "+00:00"))
        assert mentioned < appended["appended_at"], f"{memory.text!r} was dated at the append"
