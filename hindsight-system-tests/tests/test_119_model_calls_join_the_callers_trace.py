"""A model call records the distributed trace it ran in, so history joins the caller's trace.

A gateway sends W3C trace context with each request and wants to find the model calls that
request caused (#6543). Retain in the background under one trace: the worker resumes it, so
the request history filtered by that trace id holds the retain's calls. Recall under a second
trace whose sampled flag is off: correlation must not depend on sampling, so its calls are
found by their trace too. Each call keeps its own per-run ``trace_id``, which is not the
distributed one: several runs can share a distributed trace.
"""

from __future__ import annotations

import asyncio

import pytest
from hindsight_client_api.api.llm_traces_api import LLMTracesApi
from hindsight_client_api.api.memory_api import MemoryApi
from hindsight_client_api.models.content import Content
from hindsight_client_api.models.memory_item import MemoryItem
from hindsight_client_api.models.recall_request import RecallRequest
from hindsight_client_api.models.retain_request import RetainRequest

from hindsight_system_tests import wait_until_settled
from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio

RETAIN_TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
RECALL_TRACE = "0af7651916cd43dd8448eb211c80319c"


def _traceparent(trace_id: str, *, sampled: bool) -> dict[str, str]:
    return {"traceparent": f"00-{trace_id}-00f067aa0ba902b7-{'01' if sampled else '00'}"}


async def test_model_calls_are_found_by_the_callers_trace(otel_client, llm, otel_bank):
    llm.on_step("extract_facts").returns(extracted(fact("Alice lives in Lisbon")))
    llm.on_step("consolidate").returns(consolidation())
    memory = MemoryApi(otel_client._api_client)
    traces = LLMTracesApi(otel_client._api_client)

    await memory.retain_memories(
        otel_bank,
        RetainRequest(items=[MemoryItem(content=Content(actual_instance="Alice lives in Lisbon."))], var_async=True),
        _headers=_traceparent(RETAIN_TRACE, sampled=True),
    )
    await wait_until_settled(otel_client, otel_bank)
    await memory.recall_memories(
        otel_bank, RecallRequest(query="Where does Alice live?"), _headers=_traceparent(RECALL_TRACE, sampled=False)
    )

    # Rows are buffered and written in batches; poll until the recall's calls are written too.
    for _ in range(50):
        everything = (await traces.list_llm_requests(otel_bank, limit=500)).items
        if any(r.operation == "recall" for r in everything):
            break
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(f"recall left no request history: {[r.operation for r in everything]}")

    def scopes(calls) -> set[tuple[str, str]]:
        return {(r.operation, r.scope) for r in calls}

    retain_calls = (await traces.list_llm_requests(otel_bank, otel_trace_id=RETAIN_TRACE, limit=500)).items
    assert scopes(retain_calls) == {("retain", "retain_extract_facts"), ("retain", "embedding_document")}
    recall_calls = (await traces.list_llm_requests(otel_bank, otel_trace_id=RECALL_TRACE, limit=500)).items
    assert scopes(recall_calls) == {("recall", "embedding_query"), ("recall", "rerank")}
    assert {r.metadata["otel_trace_id"] for r in retain_calls} == {RETAIN_TRACE}
    assert {r.metadata["otel_trace_id"] for r in recall_calls} == {RECALL_TRACE}

    # The consolidation the retain queued is the server's own work, not either caller's: it is
    # in neither trace (linking it to the requests that fed it is #6541).
    selected = {r.id for r in retain_calls} | {r.id for r in recall_calls}
    rest = [r for r in everything if r.id not in selected]
    assert rest and {r.operation for r in rest} == {"consolidation"}
    assert all((r.metadata or {}).get("otel_trace_id") not in (RETAIN_TRACE, RECALL_TRACE) for r in rest)
    # The per-run trace_id is untouched: it is never the distributed trace's id.
    assert all(r.trace_id not in (RETAIN_TRACE, RECALL_TRACE) for r in everything)
