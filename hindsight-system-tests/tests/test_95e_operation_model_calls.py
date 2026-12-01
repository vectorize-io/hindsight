"""A background operation's model calls are listed under it, and each call names its operation.

When a background operation is slow or fails, you want the model calls it made; when a call
looks wrong, you want the operation that made it (#6547). Retain in the background: the request
history filtered by the operation id the retain returned must hold exactly its calls, even though
they were made by its sub-batch, and each one must name that sub-batch. The consolidation the
retain queued gets its own calls. A recall, which runs in the request and not in a background
operation, names none, so no operation's filter returns it.
"""

from __future__ import annotations

import asyncio

import pytest
from hindsight_client_api.api.llm_traces_api import LLMTracesApi
from hindsight_client_api.api.operations_api import OperationsApi

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio


async def test_background_operation_lists_the_model_calls_it_made(client, llm, bank_id, settled):
    llm.on_step("extract_facts").returns(extracted(fact("Alice lives in Lisbon")))
    llm.on_step("consolidate").returns(consolidation())

    queued = await client.aretain(bank_id=bank_id, content="Alice lives in Lisbon.", retain_async=True)
    await settled(bank_id)
    await client.arecall(bank_id=bank_id, query="Where does Alice live?")

    operations = OperationsApi(client._api_client)
    parent = await operations.get_operation_status(bank_id, queued.operation_id)
    [sub_batch] = parent.child_operations
    listed = (await operations.list_operations(bank_id, limit=100)).operations
    [consolidation_op] = [op for op in listed if op.task_type == "consolidation"]

    traces = LLMTracesApi(client._api_client)
    # Rows are buffered and written in batches; poll until the recall's calls are written too.
    for _ in range(50):
        everything = (await traces.list_llm_requests(bank_id, limit=500)).items
        if any(r.operation == "recall" for r in everything):
            break
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(f"recall left no request history: {[r.operation for r in everything]}")

    retain_calls = (await traces.list_llm_requests(bank_id, operation_id=queued.operation_id, limit=500)).items
    assert {r.scope for r in retain_calls} == {"retain_extract_facts", "embedding_document"}
    assert {r.operation for r in retain_calls} == {"retain"}
    assert {r.metadata["operation_id"] for r in retain_calls} == {sub_batch.operation_id}
    # The sub-batch's own id selects the same calls as its parent's.
    by_sub_batch = (await traces.list_llm_requests(bank_id, operation_id=sub_batch.operation_id, limit=500)).items
    assert {r.id for r in by_sub_batch} == {r.id for r in retain_calls}

    consolidation_calls = (await traces.list_llm_requests(bank_id, operation_id=consolidation_op.id, limit=500)).items
    assert consolidation_calls and {r.operation for r in consolidation_calls} == {"consolidation"}
    assert {r.metadata["operation_id"] for r in consolidation_calls} == {consolidation_op.id}

    # Every call is either one of the two operations' or the recall's, which names none.
    stamped = {r.id for r in retain_calls} | {r.id for r in consolidation_calls}
    unstamped = [r for r in everything if r.id not in stamped]
    assert unstamped and {r.operation for r in unstamped} == {"recall"}
    assert all("operation_id" not in (r.metadata or {}) for r in unstamped)
