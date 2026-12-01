"""An operation says when a worker started it, when it ended, and so how long it ran (#6545).

Created and updated times could not tell a job that waited in the queue from one that was slow to
run. The start is the worker's claim, which only a real worker sets, so this is where it is seen:
the api-slim suite runs tasks inline and never claims them. A batch's parent is never claimed
itself; the single read takes its start from the sub-batch that did the work. For a knowledge bank
that needs the parent marked as one, which an async ingest's parent used not to be — so the jobs
list showed every upload twice, once with no start.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import datetime

import pytest

from hindsight_system_tests import KnowledgeBanks
from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio


def _at(value: str | None) -> datetime:
    assert value is not None
    return datetime.fromisoformat(value)


async def test_an_async_retain_says_when_it_ran(client, llm, bank_id, settled):
    await client.acreate_bank(bank_id=bank_id, name="Alice")
    llm.on_step("extract_facts").returns(extracted(fact("Alice moved to Berlin", who="Alice", entities=["Alice"])))
    # The retain queues a consolidation; this story is about when operations ran, not what it learns.
    llm.on_step("consolidate").returns(consolidation())

    receipt = await client.aretain(bank_id=bank_id, content="Alice moved to Berlin.", retain_async=True)
    await settled(bank_id)

    listed = await client.operations.list_operations(bank_id, exclude_parents=True, limit=100)
    [retain] = [op for op in listed.operations if op.task_type == "retain"]
    assert retain.status == "completed"
    assert _at(retain.created_at) <= _at(retain.started_at) <= _at(retain.completed_at)

    # The receipt is the parent batch: the worker ran its sub-batch, so that is when it started.
    parent = await client.operations.get_operation_status(bank_id, receipt.operation_id)
    assert parent.status == "completed"
    assert parent.started_at == retain.started_at
    assert parent.completed_at is not None


@pytest.fixture
async def knowledge_bank(client) -> AsyncIterator[tuple[KnowledgeBanks, str]]:
    kb = KnowledgeBanks(client)
    bank_id = f"systest-kb-{uuid.uuid4().hex[:12]}"
    r = await kb.create(bank_id)
    assert r.status == 200, r.body
    yield kb, bank_id
    await kb.delete(bank_id)


async def test_an_async_ingest_lists_once_and_says_when_it_ran(knowledge_bank):
    kb, bank_id = knowledge_bank
    r = await kb.ingest(bank_id, [{"document_id": "keys", "text": "Rotate every api key each month."}], wait=False)
    [parent_id] = r.body["operation_ids"]
    for _ in range(60):
        parent = (await kb.operation(bank_id, parent_id)).body
        if parent["status"] == "completed":
            break
        await asyncio.sleep(0.5)
    else:
        raise AssertionError(f"the ingest never completed: {parent}")

    # The jobs list shows the child that did the work, once, not the parent beside it.
    [child] = (await kb.operations(bank_id, exclude_parents=True)).body["operations"]
    assert child["id"] != parent_id
    assert _at(child["created_at"]) <= _at(child["started_at"]) <= _at(child["completed_at"])

    assert parent["started_at"] == child["started_at"]
    assert parent["completed_at"] is not None
