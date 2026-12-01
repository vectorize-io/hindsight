"""A recall's embedding and rerank calls show up in the bank's request history.

Hosted embedding and rerank providers bill per token or per document, and recall
makes both calls on every request. Retain then recall, and the bank's history must
show each kind of call, filterable by kind, with the provider's own token count for
the embeddings (the stub reports one token per word) — and each call inside the run of
the operation that made it: the recall's query embedding and rerank share one recall
trace, and the retained text is embedded under the retain.
"""

from __future__ import annotations

import asyncio

import pytest
from hindsight_client_api.api.llm_traces_api import LLMTracesApi
from hindsight_client_api.exceptions import ServiceException

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio


async def test_embedding_and_rerank_calls_are_in_request_history(client, llm, bank_id, settled):
    llm.on_step("extract_facts").returns(extracted(fact("Alice lives in Lisbon")))
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content="Alice lives in Lisbon.")
    await settled(bank_id)
    await client.arecall(bank_id=bank_id, query="Where does Alice live?")

    traces = LLMTracesApi(client._api_client)
    # Rows are buffered and written in batches; poll the public read endpoint.
    for _ in range(50):
        embedding = (await traces.list_llm_requests(bank_id, call_type="embedding", limit=500)).items
        rerank = (await traces.list_llm_requests(bank_id, call_type="rerank", limit=500)).items
        if {"embedding_document", "embedding_query"} <= {r.scope for r in embedding} and rerank:
            break
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(f"missing traces: embedding={[r.scope for r in embedding]} rerank={len(rerank)}")

    query = next(r for r in embedding if r.scope == "embedding_query" and r.operation == "recall")
    assert query.provider == "openai" and query.status == "success"
    assert query.input == {"texts": ["Where does Alice live?"]}
    assert query.input_tokens == len("Where does Alice live?".split())
    assert query.llm_info["input_count"] == 1
    assert all(r.scope == "rerank" and r.llm_info["input_count"] >= 1 for r in rerank)

    # One recall, one run: its rerank carries the same trace as its query embedding.
    [recall_rerank] = [r for r in rerank if r.trace_id == query.trace_id]
    assert query.trace_id and recall_rerank.operation == "recall"
    assert recall_rerank.input["queries"] == ["Where does Alice live?"]
    assert len(recall_rerank.output["scores"]) == len(recall_rerank.input["documents"])

    retained = next(r for r in embedding if r.scope == "embedding_document" and r.operation == "retain")
    assert retained.trace_id and retained.trace_id != query.trace_id
    assert all(r.operation for r in embedding + rerank)  # no call outside a run

    llm_rows = (await traces.list_llm_requests(bank_id, call_type="llm", limit=500)).items
    assert llm_rows and not {r.scope for r in llm_rows} & {"embedding_document", "embedding_query", "rerank"}

    stats = await traces.llm_request_stats(bank_id, call_type="embedding", period="1d")
    assert sum(bucket.total for bucket in stats.buckets) == len(embedding)


async def test_deleting_a_bank_deletes_its_request_history(client, llm, bank_id, settled):
    # The history holds the bank's prompts and memory text: it must not outlive the bank,
    # nor reappear when a bank with the same id is created again (#5839).
    llm.on_step("extract_facts").returns(extracted(fact("Alice lives in Lisbon")))
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content="Alice lives in Lisbon.")
    await settled(bank_id)

    traces = LLMTracesApi(client._api_client)
    for _ in range(50):
        if (await traces.list_llm_requests(bank_id, limit=1)).total:
            break
        await asyncio.sleep(0.1)
    else:
        raise AssertionError("retain left no request history")

    await client.adelete_bank(bank_id)
    await client.acreate_bank(bank_id=bank_id, name="Alice")

    history = await traces.list_llm_requests(bank_id, limit=500)
    assert history.total == 0 and history.items == []


async def test_request_stats_split_by_model_and_operation(client, llm, bank_id, settled):
    # The usage chart draws one line per model or per operation from the stats endpoint,
    # so each line must add up to exactly the calls the request list holds for it. Both
    # say how many days of history the server keeps (the default is one), because a
    # longer period silently covers only that window (#6149).
    llm.on_step("extract_facts").returns(extracted(fact("Alice lives in Lisbon")))
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content="Alice lives in Lisbon.")
    await settled(bank_id)
    await client.arecall(bank_id=bank_id, query="Where does Alice live?")

    traces = LLMTracesApi(client._api_client)
    # Rows are buffered and written in batches: read until the list and the stats agree.
    for _ in range(50):
        listing = await traces.list_llm_requests(bank_id, limit=500)
        by_operation = await traces.llm_request_stats(bank_id, period="1d", split_by="operation")
        by_model = await traces.llm_request_stats(bank_id, period="1d", split_by="model")
        expected_operation: dict[str, int] = {}
        expected_model: dict[str, int] = {}
        for row in listing.items:
            expected_operation[row.operation or "unknown"] = expected_operation.get(row.operation or "unknown", 0) + 1
            expected_model[row.model or "unknown"] = expected_model.get(row.model or "unknown", 0) + 1
        got_operation: dict[str, int] = {}
        got_model: dict[str, int] = {}
        for stats, got in ((by_operation, got_operation), (by_model, got_model)):
            for bucket in stats.buckets:
                for name, sums in (bucket.series or {}).items():
                    got[name] = got.get(name, 0) + sums.calls
        recall_written = "recall" in expected_operation
        if recall_written and got_operation == expected_operation and got_model == expected_model:
            break
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(
            f"split mismatch: {got_operation} vs {expected_operation}; {got_model} vs {expected_model}"
        )

    assert "retain" in got_operation
    for stats in (by_operation, by_model):
        assert stats.trunc == "hour" and len(stats.buckets) <= 24
        # Each bucket's lines add up to its total.
        assert all(sum(s.calls for s in (b.series or {}).values()) == b.total for b in stats.buckets)
        assert stats.retention_days == 1
    assert listing.retention_days == 1

    plain = await traces.llm_request_stats(bank_id, period="1d")
    assert all(b.series is None for b in plain.buckets)


async def test_request_stats_chart_time_in_calls_and_failed_calls(client, llm, bank_id, settled):
    # The usage chart's Time and Failures lines come from the stats endpoint: each bucket's
    # summed call durations and its failed calls, overall and per model or operation (#6546).
    # A provider outage on one retain must show up there call for call, as the request list has it.
    llm.on_step("extract_facts", contains="Lisbon").fails_with_status(503)
    with pytest.raises(ServiceException):
        await client.aretain(bank_id=bank_id, content="Alice lives in Lisbon.")
    llm.reset()
    llm.on_step("extract_facts").returns(extracted(fact("Bob lives in Porto")))
    llm.on_step("consolidate").returns(consolidation())
    await client.aretain(bank_id=bank_id, content="Bob lives in Porto.")
    await settled(bank_id)

    traces = LLMTracesApi(client._api_client)
    # Rows are buffered and written in batches: read until the stats cover every listed call.
    for _ in range(50):
        listing = await traces.list_llm_requests(bank_id, limit=500)
        plain = await traces.llm_request_stats(bank_id, period="1d")
        if any(r.status == "error" for r in listing.items) and sum(b.total for b in plain.buckets) == len(
            listing.items
        ):
            break
        await asyncio.sleep(0.1)
    else:
        raise AssertionError(f"stats never caught up: {len(listing.items)} listed, {plain}")

    failed = [r for r in listing.items if r.status == "error"]
    assert sum(b.statuses.get("error", 0) for b in plain.buckets) == len(failed)
    assert sum(b.duration_ms for b in plain.buckets) == sum(r.duration_ms or 0 for r in listing.items)

    for split_by, key in (("model", "model"), ("operation", "operation")):
        stats = await traces.llm_request_stats(bank_id, period="1d", split_by=split_by)
        errors: dict[str, int] = {}
        duration: dict[str, int] = {}
        for bucket in stats.buckets:
            series = bucket.series or {}
            # Each bucket's lines add up to its own time and failures.
            assert sum(s.duration_ms for s in series.values()) == bucket.duration_ms
            assert sum(s.errors for s in series.values()) == bucket.statuses.get("error", 0)
            for name, sums in series.items():
                errors[name] = errors.get(name, 0) + sums.errors
                duration[name] = duration.get(name, 0) + sums.duration_ms
        expected_errors: dict[str, int] = {}
        expected_duration: dict[str, int] = {}
        for row in listing.items:
            name = getattr(row, key) or "unknown"
            expected_errors[name] = expected_errors.get(name, 0) + (row.status == "error")
            expected_duration[name] = expected_duration.get(name, 0) + (row.duration_ms or 0)
        assert errors == expected_errors
        assert duration == expected_duration
    assert expected_errors.get("retain", 0) == len(failed) > 0
