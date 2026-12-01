"""A conversation turn too long for one chunk keeps its speaker in every chunk.

A long assistant answer is cut into several chunks. Each chunk is extracted on its
own, so a chunk that does not say who is speaking leaves the model to guess, and the
assistant's recommendations come back as facts about the user (issues #6963, #2548).
Every chunk the model sees must still be a turn with its role and timestamp.
"""

from __future__ import annotations

import json

import pytest

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio

CHUNK_SIZE = 600
TIMESTAMP = "2026-06-15T17:22:29Z"
ANSWER = " ".join(f"Step {i}: the assistant recommends running the migration in a transaction." for i in range(40))
TURNS = [
    {"role": "user", "content": "How should I run the migration?"},
    {"role": "assistant", "content": ANSWER, "timestamp": TIMESTAMP},
]


@pytest.fixture
async def long_turn(client, llm, bank_id, settled) -> list[str]:
    await client.acreate_bank(bank_id=bank_id, name="Alice")
    await client.banks.update_bank_config(bank_id, {"updates": {"retain_chunk_size": CHUNK_SIZE}})

    seen: list[str] = []

    def record(request):
        seen.append(request.all_text)
        return extracted(fact("The assistant recommended a transaction", who="assistant", entities=["assistant"]))

    llm.on_step("extract_facts").answers_with(record)
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content=json.dumps(TURNS), document_id="chat")
    await settled(bank_id)
    return seen


async def test_every_chunk_of_the_long_turn_names_its_speaker(client, bank_id, long_turn):
    chunks = await client.documents.list_document_chunks(bank_id, "chat")
    ordered = [json.loads(chunk.chunk_text) for chunk in sorted(chunks.items, key=lambda c: c.chunk_index)]

    assert ordered[0] == [TURNS[0]]
    pieces = [chunk[0] for chunk in ordered[1:]]
    assert len(pieces) > 1, "the long answer was not split"
    assert all(piece["role"] == "assistant" and piece["timestamp"] == TIMESTAMP for piece in pieces)
    assert "".join(piece["content"] for piece in pieces) == ANSWER
    assert all(len(chunk.chunk_text) <= CHUNK_SIZE for chunk in chunks.items)


async def test_the_model_is_told_the_speaker_in_every_extraction(long_turn):
    answer_calls = [text for text in long_turn if "Step " in text]
    assert len(answer_calls) > 1
    assert all('"role": "assistant"' in text for text in answer_calls)
