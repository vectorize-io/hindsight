"""An append after the chunk cut changed keeps what is stored: chunks, facts and their dates (#7212).

Upgrading Hindsight can change how a document is cut into chunks (#7086 did, for long turns).
A long conversation stored before the upgrade then got a new cut on its next append: most of its
chunks counted as changed, went back to the model, and their facts were dated at the append, so
"what did we decide last month" was answered from facts that all looked new. Here the cut is
changed through the bank config, which moves every boundary the same way an upgrade does.

The story: a conversation is stored, the cut changes, one short turn is appended. Only the last
stored chunk may go back to the model; every other chunk, and every fact drawn from it, stays as it
was. The last chunk is re-cut together with the new turn into one piece, and a piece has one date:
it keeps the date that chunk was first retained, so the new turn's facts take that date too. That is
the chosen trade-off: back-dating the new turn beats re-dating the stored conversation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio

ANSWER = " ".join(f"Bed {{i}} step {k}: water the tomatoes before nine." for k in range(25))
TURNS = []
for _i in range(6):
    TURNS.append({"role": "user", "content": f"How do I care for bed {_i}?"})
    TURNS.append({"role": "assistant", "content": ANSWER.replace("{i}", str(_i))})
#: The stored conversation's date. Far from the test's clock, so a fact wrongly dated at the append shows.
SEED_DATE = "2025-01-01T00:00:00+00:00"
NEW_TURN = {"role": "user", "content": "Thanks, one more question about compost."}


@dataclass
class Appended:
    stored: list  # chunks before the append, in order
    after: list  # chunks after it, in order
    facts_before: list
    facts_after: list
    append_calls: list[str]  # what the append sent the model


def _ordered(chunks) -> list:
    return sorted(chunks.items, key=lambda c: c.chunk_index)


def _when(memory) -> datetime:
    return datetime.fromisoformat(str(memory.mentioned_at).replace("Z", "+00:00"))


@pytest.fixture
async def appended(client, llm, bank_id, settled) -> Appended:
    await client.acreate_bank(bank_id=bank_id, name="Gardener")
    await client.banks.update_bank_config(bank_id, {"updates": {"retain_chunk_size": 900}})

    sent: list[str] = []

    def record(request):
        sent.append(request.all_text)
        return extracted(fact(f"Gardening note {len(sent)}", who="assistant", entities=["garden"]))

    llm.on_step("extract_facts").answers_with(record)
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content=json.dumps(TURNS), document_id="chat", timestamp=SEED_DATE)
    await settled(bank_id)
    stored = _ordered(await client.documents.list_document_chunks(bank_id, "chat"))
    facts_before = (await client.memory.list_memories(bank_id, document_id="chat", limit=500)).items

    # The cut changes, as an upgrade can change it, then one short turn is appended.
    await client.banks.update_bank_config(bank_id, {"updates": {"retain_chunk_size": 2500}})
    calls_before_append = len(sent)
    await client.aretain(bank_id=bank_id, content=json.dumps([NEW_TURN]), document_id="chat", update_mode="append")
    await settled(bank_id)

    return Appended(
        stored=stored,
        after=_ordered(await client.documents.list_document_chunks(bank_id, "chat")),
        facts_before=facts_before,
        facts_after=(await client.memory.list_memories(bank_id, document_id="chat", limit=500)).items,
        append_calls=sent[calls_before_append:],
    )


async def test_only_the_last_stored_chunk_is_re_cut(appended: Appended):
    stored, after = appended.stored, appended.after
    assert len(stored) > 3, "the conversation did not split; nothing would be left to keep"
    assert [c.chunk_text for c in after[:-1]] == [c.chunk_text for c in stored[:-1]]
    # The last stored chunk and the new turn fit the new size together: one chunk, both in it.
    assert len(after) == len(stored)
    assert json.loads(after[-1].chunk_text) == json.loads(stored[-1].chunk_text) + [NEW_TURN]


async def test_the_append_sends_the_model_only_the_chunk_the_new_turn_joins(appended: Appended):
    assert len(appended.append_calls) == 1, f"the append made {len(appended.append_calls)} extraction calls"
    call = appended.append_calls[0]
    assert NEW_TURN["content"] in call
    assert all(turn["content"] in call for turn in json.loads(appended.stored[-1].chunk_text))


async def test_facts_of_untouched_chunks_survive_with_their_dates(appended: Appended):
    last = appended.stored[-1].chunk_id
    before = {m.id: m for m in appended.facts_before}
    after = {m.id: m for m in appended.facts_after}
    untouched = {i for i, m in before.items() if m.chunk_id != last}
    assert untouched and untouched <= set(after), "facts of chunks the append never touched were replaced"
    assert all(_when(after[i]) == _when(before[i]) for i in untouched), "an untouched fact changed its date"


async def test_the_re_cut_chunk_keeps_the_date_it_was_first_retained(appended: Appended):
    """Its facts are new rows, the new turn's included: they share one piece with the old text, and a
    piece has one date. By design (#7212): back-dating the new turn beats re-dating the stored text."""
    last = appended.stored[-1].chunk_id
    first_retained = min(_when(m) for m in appended.facts_before if m.chunk_id == last)
    assert first_retained - datetime.fromisoformat(SEED_DATE) < timedelta(seconds=5)
    replaced = [m for m in appended.facts_after if m.chunk_id == last]
    assert replaced
    # (plus the milliseconds extraction adds per fact to keep their order)
    assert all(timedelta(0) <= _when(m) - first_retained < timedelta(seconds=5) for m in replaced)
