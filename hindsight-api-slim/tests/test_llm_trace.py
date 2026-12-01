"""Tests for per-bank LLM request tracing.

Capture flows through the OTel GenAI recorder: providers call
``record_llm_call`` on success, and the LLM wrapper forwards failures through
the same recorder. The DB tracer (``LLMTraceRecorder``) is registered as one of
those recorders. Covers serialization, record building, the wrapper
success/error paths, and the HTTP read API (list / stats / tokens).
"""

import asyncio
import dataclasses
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, ValidationError

from hindsight_api import tracing
from hindsight_api.api import create_app
from hindsight_api.engine import llm_trace
from hindsight_api.engine.db.base import DatabaseBackend
from hindsight_api.engine.llm_trace import (
    LLMRequestRecord,
    LLMTraceContext,
    LLMTraceRecorder,
    _BufferedRow,
    _safe_json,
    current_trace_context,
    set_trace_context,
)
from hindsight_api.engine.llm_wrapper import LLMProvider
from hindsight_api.engine.providers.openai_compatible_llm import ProviderResponseError
from tests.llm_trace_drain import drain_traces

# ── serialization helpers ─────────────────────────────────────────────────────


def test_safe_json_none_returns_none():
    assert _safe_json(None, 1000) is None


def test_safe_json_handles_datetime_uuid_set_and_pydantic():
    import uuid

    class Item(BaseModel):
        name: str

    data = {
        "when": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "id": uuid.uuid4(),
        "tags": {"a", "b"},
        "model": Item(name="x"),
        "raw": b"bytes",
    }
    out = json.loads(_safe_json(data, 100_000))
    assert out["when"].startswith("2026-01-01")
    assert isinstance(out["id"], str)
    assert sorted(out["tags"]) == ["a", "b"]
    assert out["model"] == {"name": "x"}
    assert out["raw"] == "<bytes>"


def test_safe_json_truncates_oversized_payload_to_valid_json():
    big = {"text": "x" * 5000}
    parsed = json.loads(_safe_json(big, max_chars=200))  # must stay valid JSON
    assert parsed["_truncated"] is True
    assert parsed["_original_chars"] > 200
    assert len(parsed["preview"]) == 200


def test_context_var_is_unset_by_default():
    assert current_trace_context() is None


# ── recorder: enable / allowlist ──────────────────────────────────────────────


def _recorder(enabled=True, allowed=None):
    return LLMTraceRecorder(
        pool_getter=lambda: None,
        schema_getter=lambda: "public",
        enabled=enabled,
        allowed_scopes=allowed or [],
    )


def test_recorder_disabled_is_not_enabled_for_any_scope():
    assert _recorder(enabled=False).is_enabled("memory") is False


def test_recorder_scope_allowlist():
    r = _recorder(enabled=True, allowed=["reflect"])
    assert r.is_enabled("reflect") is True
    assert r.is_enabled("retain_extract_facts") is False


def test_recorder_disabled_on_oracle_backend(monkeypatch):
    # llm_requests is a PostgreSQL-only table, so on Oracle the recorder must
    # report disabled and write nothing — otherwise every LLM call fires an
    # INSERT that fails with ORA-00903 and spams the error log.
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    rec = _CapturingRecorder()
    assert rec.is_enabled("memory") is False
    rec.record_llm_call(provider="mock", model="mock", scope="memory", messages=[], duration=0.1)
    assert rec.records == []


# ── recorder: record_llm_call builds correct records ──────────────────────────


class _CapturingRecorder(LLMTraceRecorder):
    """Captures records synchronously instead of writing to the DB."""

    def __init__(self, enabled=True, allowed=None):
        super().__init__(
            pool_getter=lambda: None,
            schema_getter=lambda: "public",
            enabled=enabled,
            allowed_scopes=allowed or [],
        )
        self.records: list[LLMRequestRecord] = []

    def _record_fire_and_forget(self, record: LLMRequestRecord) -> None:
        self.records.append(record)


def test_record_llm_call_success_with_context_and_tokens():
    rec = _CapturingRecorder()
    token = set_trace_context(LLMTraceContext(bank_id="bank-x", operation="retain", metadata={"k": "v"}))
    try:
        rec.record_llm_call(
            provider="gemini",
            model="gemini-2.5-flash-lite",
            scope="retain_extract_facts",
            messages=[{"role": "user", "content": "hi"}],
            response_content="some output",
            input_tokens=100,
            output_tokens=20,
            duration=0.5,
            finish_reason="stop",
            cached_tokens=40,
        )
    finally:
        llm_trace.reset_trace_context(token)

    assert len(rec.records) == 1
    r = rec.records[0]
    assert r.status == "success"
    assert r.bank_id == "bank-x"
    assert r.operation == "retain"
    assert r.metadata == {"k": "v"}
    assert r.input_tokens == 100
    assert r.output_tokens == 20
    assert r.cached_tokens == 40
    assert r.total_tokens == 120
    assert r.output == "some output"
    assert r.llm_info["finish_reason"] == "stop"


def test_record_llm_call_keeps_the_prompt_as_sent():
    """The reflect loop appends its tool call and the tool result to the same list
    after the call returns, and the row is serialized later. The recorded prompt
    must be what was sent, not what the list holds by the time it is written."""
    rec = _CapturingRecorder()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    rec.record_llm_call(provider="mock", model="mock", scope="reflect_tool_call", messages=messages)
    messages.append({"role": "assistant", "tool_calls": [{"id": "1"}]})
    messages.append({"role": "tool", "content": "{}"})

    assert [m["role"] for m in rec.records[0].input] == ["system", "user"]


def test_record_llm_call_error_record():
    rec = _CapturingRecorder()
    rec.record_llm_call(
        provider="mock",
        model="mock",
        scope="memory",
        messages=[],
        error=RuntimeError("boom"),
        duration=0.1,
    )
    assert len(rec.records) == 1
    r = rec.records[0]
    assert r.status == "error"
    assert r.error == "RuntimeError: boom"
    assert r.output is None
    assert r.bank_id is None


def test_record_llm_call_disabled_scope_records_nothing():
    rec = _CapturingRecorder(allowed=["reflect"])
    rec.record_llm_call(provider="mock", model="mock", scope="memory", messages=[], duration=0.1)
    assert rec.records == []


# ── wrapper: success via provider, error forwarded ────────────────────────────


@pytest.fixture
def registered_recorder():
    """Register a capturing recorder with the GenAI registry for one test."""
    rec = _CapturingRecorder()
    tracing.register_span_recorder(rec)
    yield rec
    tracing.unregister_span_recorder(rec)


@pytest.mark.asyncio
async def test_wrapper_success_recorded_by_provider(registered_recorder):
    llm = LLMProvider(provider="mock", api_key="", base_url="", model="mock")
    result = (await llm.call(messages=[{"role": "user", "content": "hello"}], scope="memory")).content

    assert result == "mock response"
    assert len(registered_recorder.records) == 1
    r = registered_recorder.records[0]
    assert r.status == "success"
    assert r.provider == "mock"
    assert r.scope == "memory"


@pytest.mark.asyncio
async def test_wrapper_error_forwarded_and_reraised(registered_recorder):
    llm = LLMProvider(provider="mock", api_key="", base_url="", model="mock")
    llm._provider_impl.set_mock_exception(RuntimeError("kaboom"))

    with pytest.raises(RuntimeError, match="kaboom"):
        await llm.call(messages=[{"role": "user", "content": "x"}], scope="memory")

    assert len(registered_recorder.records) == 1
    r = registered_recorder.records[0]
    assert r.status == "error"
    assert "kaboom" in r.error


class _StashThenRaiseProvider:
    """Provider impl that mimics a successful call whose response carries usage,
    then fails locally during parsing/validation (#2387)."""

    def __init__(self, usage: llm_trace.LLMResponseUsage | None, exc: Exception):
        self._usage = usage
        self._exc = exc

    def supports_attempt_scoped_concurrency(self) -> bool:
        return False

    def caches_marked_prefix(self) -> bool:
        return False

    async def call(self, **_kwargs):
        if self._usage is not None:
            llm_trace.stash_response_usage(self._usage)
        raise self._exc

    async def call_with_tools(self, **_kwargs):
        if self._usage is not None:
            llm_trace.stash_response_usage(self._usage)
        raise self._exc


@pytest.mark.asyncio
async def test_wrapper_error_attaches_provider_usage_on_parse_failure(registered_recorder):
    """When the provider call succeeds (and reports usage) but local parsing/
    validation raises, the error trace keeps the provider-reported tokens."""
    llm = LLMProvider(provider="mock", api_key="", base_url="", model="mock")
    llm._provider_impl = _StashThenRaiseProvider(
        usage=llm_trace.LLMResponseUsage(input_tokens=321, output_tokens=12, cached_tokens=64),
        exc=ValueError("invalid structured output"),
    )

    with pytest.raises(ValueError, match="invalid structured output"):
        await llm.call(messages=[{"role": "user", "content": "x"}], scope="memory")

    assert len(registered_recorder.records) == 1
    r = registered_recorder.records[0]
    assert r.status == "error"
    assert r.input_tokens == 321
    assert r.output_tokens == 12
    assert r.cached_tokens == 64
    assert r.total_tokens == 333
    # contextvar is unwound after the call so the next call starts clean
    assert llm_trace.current_response_usage() is None


@pytest.mark.asyncio
async def test_wrapper_error_without_provider_usage_records_zero(registered_recorder):
    """A failure before any response (no usage stashed) still records 0 tokens."""
    llm = LLMProvider(provider="mock", api_key="", base_url="", model="mock")
    llm._provider_impl = _StashThenRaiseProvider(usage=None, exc=RuntimeError("connection reset"))

    with pytest.raises(RuntimeError, match="connection reset"):
        await llm.call(messages=[{"role": "user", "content": "x"}], scope="memory")

    r = registered_recorder.records[0]
    assert r.status == "error"
    assert r.input_tokens is None
    assert r.output_tokens is None
    assert r.cached_tokens is None


@pytest.mark.asyncio
async def test_wrapper_tools_error_attaches_provider_usage(registered_recorder):
    """The tool-calling path forwards provider usage onto error traces too."""
    llm = LLMProvider(provider="mock", api_key="", base_url="", model="mock")
    llm._provider_impl = _StashThenRaiseProvider(
        usage=llm_trace.LLMResponseUsage(input_tokens=50, output_tokens=5),
        exc=ValueError("bad tool args"),
    )

    with pytest.raises(ValueError, match="bad tool args"):
        await llm.call_with_tools(
            messages=[{"role": "user", "content": "x"}],
            tools=[],
            scope="tools",
        )

    r = registered_recorder.records[0]
    assert r.status == "error"
    assert r.input_tokens == 50
    assert r.output_tokens == 5


# ── real provider: structured-output failure keeps provider usage (#2387) ─────


class _Extracted(BaseModel):
    """Stand-in for a retain fact-extraction schema."""

    fact: str


def _openai_response_with_usage(content: str):
    """A successful OpenAI-shaped response carrying usage, like the provider sees
    right before it parses/validates ``content``."""
    message = SimpleNamespace(content=content, tool_calls=None, refusal=None)
    choice = SimpleNamespace(finish_reason="stop", message=message)
    usage = SimpleNamespace(
        prompt_tokens=140,
        completion_tokens=18,
        total_tokens=158,
        prompt_tokens_details=SimpleNamespace(cached_tokens=20),
    )
    return SimpleNamespace(error=None, usage=usage, choices=[choice])


@pytest.mark.asyncio
async def test_openai_reasoning_tokens_reach_success_and_error_traces(registered_recorder):
    """Both outcomes must retain the billable reasoning count separately from visible output."""
    llm = LLMProvider(provider="openai", api_key="test-key", base_url="https://example.test/v1", model="qwen")
    response = _openai_response_with_usage('{"fact": "the sky is blue"}')
    response.usage.prompt_tokens = 100
    response.usage.completion_tokens = 80
    response.usage.total_tokens = 180
    response.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=60)
    llm._provider_impl._client.chat.completions.create = AsyncMock(return_value=response)

    await llm.call(
        messages=[{"role": "user", "content": "extract facts"}],
        response_format=_Extracted,
        scope="retain_extract_facts",
        max_retries=0,
    )
    success = registered_recorder.records[-1]
    assert success.output_tokens == 20
    assert success.total_tokens == 120
    assert success.thoughts_tokens == 60

    response.choices[0].message.content = "not valid json"
    with pytest.raises(json.JSONDecodeError):
        await llm.call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_Extracted,
            scope="retain_extract_facts",
            max_retries=0,
        )
    failure = registered_recorder.records[-1]
    assert failure.status == "error"
    assert failure.output_tokens == 20
    assert failure.total_tokens == 120
    assert failure.thoughts_tokens == 60


@pytest.mark.asyncio
async def test_openai_tool_trace_keeps_cached_and_reasoning_usage(registered_recorder):
    """A successful tool-capable reply must expose both reported usage details in its trace."""
    llm = LLMProvider(provider="openai", api_key="test-key", base_url="https://example.test/v1", model="qwen")
    response = _openai_response_with_usage('{"call": {"name": "done", "arguments": {}}}')
    response.usage.prompt_tokens = 100
    response.usage.completion_tokens = 80
    response.usage.total_tokens = 180
    response.usage.prompt_tokens_details.cached_tokens = 30
    response.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=60)
    llm._provider_impl._client.chat.completions.create = AsyncMock(return_value=response)
    done = {"type": "function", "function": {"name": "done", "parameters": {"type": "object", "properties": {}}}}

    await llm.call_with_tools(
        messages=[{"role": "user", "content": "answer"}], tools=[done], scope="tools", max_retries=0
    )

    assert len(registered_recorder.records) == 1
    trace = registered_recorder.records[0]
    assert trace.status == "success"
    assert trace.input_tokens == 100
    assert trace.output_tokens == 20
    assert trace.cached_tokens == 30
    assert trace.thoughts_tokens == 60


@pytest.mark.asyncio
async def test_openai_tool_parse_error_keeps_billed_reasoning_usage(registered_recorder):
    """Usage is already billed when an unusable tool reply fails local parsing."""
    llm = LLMProvider(provider="openai", api_key="test-key", base_url="https://example.test/v1", model="qwen")
    response = _openai_response_with_usage("done")
    response.usage.prompt_tokens = 100
    response.usage.completion_tokens = 80
    response.usage.total_tokens = 180
    response.usage.prompt_tokens_details.cached_tokens = 30
    response.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=60)
    response.choices = []
    llm._provider_impl._client.chat.completions.create = AsyncMock(return_value=response)

    with pytest.raises(ProviderResponseError, match="no choices"):
        await llm.call_with_tools(
            messages=[{"role": "user", "content": "answer"}], tools=[], scope="tools", max_retries=0
        )

    assert len(registered_recorder.records) == 1
    trace = registered_recorder.records[0]
    assert trace.status == "error"
    assert trace.input_tokens == 100
    assert trace.output_tokens == 20
    assert trace.cached_tokens == 30
    assert trace.thoughts_tokens == 60


@pytest.mark.asyncio
async def test_retain_extract_json_parse_failure_keeps_usage(registered_recorder):
    """The provider call succeeds (and reports usage) but returns non-JSON for a
    structured request; the retain-extraction error trace keeps the tokens."""
    llm = LLMProvider(provider="openai", api_key="test-key", base_url="https://example.test/v1", model="gpt-4o-mini")
    llm._provider_impl._client.chat.completions.create = AsyncMock(
        return_value=_openai_response_with_usage("not valid json at all")
    )

    with pytest.raises(json.JSONDecodeError):
        await llm.call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_Extracted,
            scope="retain_extract_facts",
            max_retries=0,
        )

    assert len(registered_recorder.records) == 1
    r = registered_recorder.records[0]
    assert r.status == "error"
    assert r.scope == "retain_extract_facts"
    assert r.input_tokens == 140
    assert r.output_tokens == 18
    assert r.cached_tokens == 20
    assert r.total_tokens == 158


@pytest.mark.asyncio
async def test_retain_extract_validation_failure_keeps_usage(registered_recorder):
    """Valid JSON that doesn't match the schema fails ``model_validate`` locally
    after a successful (billed) provider call; usage must survive."""
    llm = LLMProvider(provider="openai", api_key="test-key", base_url="https://example.test/v1", model="gpt-4o-mini")
    # Parses fine, but ``fact`` is missing → pydantic ValidationError.
    llm._provider_impl._client.chat.completions.create = AsyncMock(
        return_value=_openai_response_with_usage('{"wrong_field": 1}')
    )

    with pytest.raises(ValidationError):
        await llm.call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_Extracted,
            scope="retain_extract_facts",
            max_retries=0,
        )

    r = registered_recorder.records[0]
    assert r.status == "error"
    assert r.input_tokens == 140
    assert r.output_tokens == 18
    assert r.cached_tokens == 20


@pytest.mark.asyncio
async def test_retain_extract_success_records_usage_once(registered_recorder):
    """Sanity check the happy path the failure tests are contrasted against:
    valid structured output records a single success trace with the same usage."""
    llm = LLMProvider(provider="openai", api_key="test-key", base_url="https://example.test/v1", model="gpt-4o-mini")
    llm._provider_impl._client.chat.completions.create = AsyncMock(
        return_value=_openai_response_with_usage('{"fact": "the sky is blue"}')
    )

    result = (
        await llm.call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_Extracted,
            scope="retain_extract_facts",
            max_retries=0,
        )
    ).content

    assert isinstance(result, _Extracted)
    assert len(registered_recorder.records) == 1
    r = registered_recorder.records[0]
    assert r.status == "success"
    assert r.input_tokens == 140
    assert r.output_tokens == 18
    assert r.cached_tokens == 20


# ── real provider: litellm tool-call arg-parse failure keeps usage (#2387) ────


def _litellm_tool_response_with_usage(content: str):
    """A successful LiteLLM (OpenAI-shaped) reply to a tool turn, carrying usage.

    The turn's call is the reply text, held to a response schema (tools_via_schema). It
    used to be a native tool call with unparseable arguments; a native call is now read as
    the reply (#6520), so a reply that is not JSON is plain text that is not JSON.
    """
    message = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(finish_reason="stop", message=message)
    usage = SimpleNamespace(
        prompt_tokens=140,
        completion_tokens=18,
        total_tokens=158,
        prompt_tokens_details=SimpleNamespace(cached_tokens=20),
    )
    return SimpleNamespace(error=None, usage=usage, choices=[choice])


@pytest.mark.asyncio
async def test_litellm_tool_call_arg_parse_failure_keeps_usage(registered_recorder):
    """A tool turn whose reply is not JSON is billed all the same: the provider reported
    the tokens before the reply was parsed. The turn comes back with no call (a model
    that did not follow the schema), and the error trace keeps the provider's usage."""
    llm = LLMProvider(provider="litellm", api_key="test-key", base_url="https://example.test/v1", model="gpt-4o-mini")
    # Valid response + usage, but the reply is prose, which no JSON repair turns into a call.
    llm._provider_impl._acompletion = AsyncMock(
        return_value=_litellm_tool_response_with_usage("I would search the memories first.")
    )

    result = await llm.call_with_tools(
        messages=[{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": {"name": "recall", "parameters": {"type": "object"}}}],
        scope="tools",
        max_retries=0,
    )

    assert result.tool_calls == []
    assert len(registered_recorder.records) == 1
    r = registered_recorder.records[0]
    assert r.status == "error"
    assert r.input_tokens == 140
    assert r.output_tokens == 18
    assert r.cached_tokens == 20


@pytest.mark.asyncio
async def test_configured_provider_binds_bank_context(registered_recorder):
    llm = LLMProvider(provider="mock", api_key="", base_url="", model="mock")

    class _Cfg:
        llm_gemini_safety_settings = None

    configured = llm.with_config(_Cfg(), bank_id="bank-42", operation="reflect")
    await configured.call(messages=[{"role": "user", "content": "x"}], scope="memory")

    assert len(registered_recorder.records) == 1
    assert registered_recorder.records[0].bank_id == "bank-42"
    assert registered_recorder.records[0].operation == "reflect"
    assert current_trace_context() is None  # unwound after the call


@pytest.mark.asyncio
async def test_engine_teardown_unregisters_recorder_even_when_close_skipped():
    """Regression for #2229.

    Span recorders live in a process-global registry, and providers fan every call
    out to ALL registered recorders. The engine fixtures must remove their recorder
    on teardown even when ``close()`` is skipped (pool already closing/absent) or
    raises before the unregister step — otherwise a leaked, still-enabled recorder
    from an earlier test goes on recording every later test's LLM calls into the
    shared DB under their bank ids. The teardown helper must leave the registry
    exactly as it found it.
    """
    from hindsight_api import tracing
    from tests.conftest import _teardown_memory_engine

    sentinel = object()
    tracing.register_span_recorder(sentinel)
    try:
        assert sentinel in tracing.get_span_recorder()._recorders

        # _pool=None makes the helper's gated close() a no-op, exercising the exact
        # leak path; the finally must still unregister the recorder.
        class _FakeEngine:
            _pool = None
            _llm_recorder = sentinel

        await _teardown_memory_engine(_FakeEngine())
        assert sentinel not in tracing.get_span_recorder()._recorders
    finally:
        # Belt-and-suspenders: don't leave the sentinel in the global registry if an
        # assertion above fails (idempotent — the helper normally already removed it).
        tracing.unregister_span_recorder(sentinel)


# ── HTTP read API (integration) ───────────────────────────────────────────────


@pytest_asyncio.fixture
async def trace_api_client(memory):
    """Test client with LLM tracing enabled on the engine's recorder."""
    memory._llm_recorder._enabled = True
    memory._llm_recorder._allowed_scopes = None  # All scopes

    app = create_app(memory, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    memory._llm_recorder._enabled = False


@pytest.fixture
def bank_id():
    return f"llm_trace_test_{datetime.now().timestamp()}"


@pytest.mark.asyncio
async def test_reasoning_tokens_persist_in_bank_trace_and_stats(trace_api_client, memory, bank_id):
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    trace_id = f"reasoning-{bank_id}"
    token = set_trace_context(LLMTraceContext(bank_id=bank_id, operation="retain", trace_id=trace_id))
    try:
        memory._llm_recorder.record_llm_call(
            provider="openai",
            model="qwen",
            scope="retain_extract_facts",
            messages=[{"role": "user", "content": "extract facts"}],
            response_content="fact",
            input_tokens=100,
            output_tokens=20,
            thoughts_tokens=60,
            duration=0.1,
        )
        await memory._llm_recorder.flush()
    finally:
        llm_trace.reset_trace_context(token)

    response = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests")
    assert response.status_code == 200
    entry = next(item for item in response.json()["items"] if item["trace_id"] == trace_id)
    assert entry["output_tokens"] == 20
    assert entry["thoughts_tokens"] == 60
    assert entry["total_tokens"] == 120

    response = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests/stats", params={"period": "1d"})
    assert response.status_code == 200
    totals = response.json()["buckets"][0]["tokens"]
    assert totals["output"] == 20
    assert totals["thoughts"] == 60
    assert totals["total"] == 120


@pytest.mark.asyncio
async def test_stats_split_by_model_and_operation(trace_api_client, memory, bank_id):
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    for operation, model, tokens in (("retain", "model-a", 10), ("retain", "model-b", 20), ("reflect", "model-a", 30)):
        token = set_trace_context(LLMTraceContext(bank_id=bank_id, operation=operation))
        try:
            memory._llm_recorder.record_llm_call(
                provider="openai",
                model=model,
                scope=f"{operation}_call",
                messages=[{"role": "user", "content": "x"}],
                response_content="y",
                input_tokens=tokens,
                output_tokens=0,
                duration=0.1,
            )
        finally:
            llm_trace.reset_trace_context(token)
    await memory._llm_recorder.flush()

    def totals(split_by: str) -> dict[str, tuple[int, int]]:
        out: dict[str, tuple[int, int]] = {}
        for bucket in stats[split_by]["buckets"]:
            for name, sums in bucket["series"].items():
                calls, tok = out.get(name, (0, 0))
                out[name] = (calls + sums["calls"], tok + sums["tokens"])
        return out

    stats = {}
    for split_by in ("model", "operation"):
        response = await trace_api_client.get(
            f"/v1/default/banks/{bank_id}/llm-requests/stats", params={"period": "1d", "split_by": split_by}
        )
        assert response.status_code == 200
        stats[split_by] = response.json()
    assert totals("model") == {"model-a": (2, 40), "model-b": (1, 20)}
    assert totals("operation") == {"retain": (2, 30), "reflect": (1, 30)}

    plain = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests/stats", params={"period": "1d"})
    assert all(b["series"] is None for b in plain.json()["buckets"])
    assert sum(b["total"] for b in plain.json()["buckets"]) == 3


@pytest.mark.asyncio
async def test_stats_report_time_in_calls_and_failures(trace_api_client, memory, bank_id):
    """Each bucket sums its calls' durations; each split series also counts its failed calls."""
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    calls = (
        ("retain", "model-a", 0.2, None),
        ("retain", "model-b", 0.5, RuntimeError("rate limited")),
        ("reflect", "model-a", 1.0, RuntimeError("timeout")),
    )
    for operation, model, duration, error in calls:
        token = set_trace_context(LLMTraceContext(bank_id=bank_id, operation=operation))
        try:
            memory._llm_recorder.record_llm_call(
                provider="openai",
                model=model,
                scope=f"{operation}_call",
                messages=[{"role": "user", "content": "x"}],
                response_content=None if error else "y",
                input_tokens=1,
                output_tokens=0,
                duration=duration,
                error=error,
            )
        finally:
            llm_trace.reset_trace_context(token)
    await memory._llm_recorder.flush()

    url = f"/v1/default/banks/{bank_id}/llm-requests/stats"
    plain = (await trace_api_client.get(url, params={"period": "1d"})).json()["buckets"]
    assert sum(b["duration_ms"] for b in plain) == 1700
    assert sum(b["statuses"].get("error", 0) for b in plain) == 2

    by_split = {}
    for split_by in ("model", "operation"):
        response = await trace_api_client.get(url, params={"period": "1d", "split_by": split_by})
        assert response.status_code == 200
        out: dict[str, tuple[int, int]] = {}
        for bucket in response.json()["buckets"]:
            for name, sums in bucket["series"].items():
                errors, ms = out.get(name, (0, 0))
                out[name] = (errors + sums["errors"], ms + sums["duration_ms"])
        by_split[split_by] = out
    assert by_split["model"] == {"model-a": (1, 1200), "model-b": (1, 500)}
    assert by_split["operation"] == {"retain": (1, 700), "reflect": (1, 1000)}


@pytest.mark.asyncio
async def test_list_empty(trace_api_client, bank_id):
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    response = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests")
    assert response.status_code == 200
    data = response.json()
    assert data["items"] == []
    assert data["total"] == 0


@pytest.mark.asyncio
async def test_list_and_stats_report_retention_days(trace_api_client, bank_id, monkeypatch):
    # The sweep deletes requests older than the retention, so a 30d stats period
    # only covers the kept days. Both reads say how many days are kept, and null
    # when nothing is ever deleted.
    from types import SimpleNamespace

    from hindsight_api.engine import memory_engine

    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    real_get_config = memory_engine.get_config
    for days, sweep, expected in ((3, 3600, 3), (-1, 3600, None), (3, 0, None)):
        cfg = SimpleNamespace(
            **{
                **vars(real_get_config()),
                "llm_trace_enabled": True,
                "llm_trace_retention_days": days,
                "retention_sweep_interval_seconds": sweep,
            }
        )
        monkeypatch.setattr(memory_engine, "get_config", lambda cfg=cfg: cfg)
        listing = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests")
        stats = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests/stats", params={"period": "30d"})
        assert listing.json()["retention_days"] == expected
        assert stats.json()["retention_days"] == expected


@pytest.mark.asyncio
async def test_llm_requests_read_returns_empty_on_oracle(trace_api_client, bank_id, monkeypatch):
    # llm_requests is PostgreSQL-only, so the list and stats read paths must
    # return an empty result on Oracle rather than querying a table that does
    # not exist there (ORA-00942). The bank still resolves (no 404).
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)

    listing = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests")
    assert listing.status_code == 200
    assert listing.json()["items"] == []
    assert listing.json()["total"] == 0

    stats = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests/stats")
    assert stats.status_code == 200
    assert stats.json()["buckets"] == []


@pytest.mark.asyncio
async def test_retain_creates_trace_rows_with_tokens(trace_api_client, memory, bank_id):
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    response = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": "Alice likes cats", "context": "preferences"}]},
    )
    assert response.status_code == 200
    # retain triggers fact extraction + consolidation (2 LLM calls → 2 trace
    # writes), and the writes are fire-and-forget. Wait for every one of them,
    # so the plain and grouped reads below see the same rows (a late row landing
    # between them made the grouped total one higher).
    await drain_traces(memory)

    # LLM calls only: the embedding calls retain also makes run outside the operation's
    # LLM trace, so they carry no trace ids (covered by test_embedding_and_rerank_calls_traced).
    llm_only = {"call_type": "llm"}
    response = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params=llm_only)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1

    operations = {item["operation"] for item in data["items"]}
    assert "retain" in operations, f"Expected a 'retain' trace, got: {operations}"

    retain_entry = next(it for it in data["items"] if it["operation"] == "retain")
    assert retain_entry["status"] == "success"
    assert retain_entry["provider"] == "mock"
    assert retain_entry["bank_id"] == bank_id
    # The mock provider reports token usage via record_llm_call.
    assert retain_entry["input_tokens"] is not None
    assert retain_entry["total_tokens"] is not None
    # Requested params are captured (retain sets retain_max_completion_tokens=64000).
    assert retain_entry["llm_info"]["request"]["max_completion_tokens"] == 64000

    # The retain extraction call is attributed to its document, and the
    # document_id filter returns that run's calls.
    doc_id = retain_entry["metadata"]["document_id"]
    assert doc_id
    by_doc = (
        await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"document_id": doc_id})
    ).json()
    assert by_doc["total"] >= 1
    assert all(it["metadata"].get("document_id") == doc_id for it in by_doc["items"])

    entry = data["items"][0]

    # OTel-style grouping: every row carries trace ids, and each operation
    # invocation (retain vs consolidation) gets its own trace_id, while a call's
    # parent_span_id is its operation span.
    by_op = {item["operation"]: item for item in data["items"]}
    for item in data["items"]:
        assert item["trace_id"] and item["span_id"] and item["parent_span_id"]
    if "retain" in by_op and "consolidation" in by_op:
        assert by_op["retain"]["trace_id"] != by_op["consolidation"]["trace_id"]

    # Filtering by a trace_id returns only that operation run's calls.
    a_trace = entry["trace_id"]
    resp = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"trace_id": a_trace})
    assert resp.status_code == 200
    filtered = resp.json()
    assert filtered["total"] >= 1
    assert all(it["trace_id"] == a_trace for it in filtered["items"])

    # group=true paginates by run: total counts distinct runs (here retain +
    # consolidation = 2), and every traced row is still returned.
    resp = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"group": "true", **llm_only})
    assert resp.status_code == 200
    grouped = resp.json()
    distinct_traces = {it["trace_id"] for it in data["items"]}
    assert grouped["total"] == len(distinct_traces)
    assert len(grouped["items"]) >= len(data["items"])


@pytest.mark.asyncio
async def test_delta_reretain_binds_document_id(trace_api_client, memory, bank_id):
    """A delta re-retain (editing/appending a document) must tag its trace with
    the document_id, so the document accrues one trace per retain — not just the
    initial full retain. Regression: the delta path used a second extraction call
    site that bypassed the document_id attribution, so edits were orphaned.
    """
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    document_id = "delta-doc-001"

    # v1: a single self-contained chunk.
    v1 = "Alice is a software engineer at Google. She works on search infrastructure."
    resp = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": v1, "context": "people", "document_id": document_id}]},
    )
    assert resp.status_code == 200
    await drain_traces(memory)

    # v2: original content preserved + a new paragraph. The unchanged first chunk
    # forces the delta path (it needs ≥1 unchanged chunk), and the new chunk is
    # extracted via the instrumented delta extraction call site.
    v2 = v1 + "\n\nBob joined Google as a product manager in 2024. He previously worked at Meta."
    resp = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": v2, "context": "people", "document_id": document_id}]},
    )
    assert resp.status_code == 200
    await drain_traces(memory)

    # The document_id filter must now return both the full retain and the delta
    # re-retain — i.e. ≥2 distinct retain trace_ids, every row tagged.
    by_doc = (
        await trace_api_client.get(
            f"/v1/default/banks/{bank_id}/llm-requests",
            params={"document_id": document_id, "operation": "retain"},
        )
    ).json()
    assert all(it["metadata"].get("document_id") == document_id for it in by_doc["items"])
    retain_traces = {it["trace_id"] for it in by_doc["items"]}
    assert len(retain_traces) >= 2, f"expected full + delta retain bound to document, got {len(retain_traces)}"


@pytest.mark.asyncio
async def test_memory_ids_mapped_to_retain_and_consolidation(trace_api_client, memory, bank_id):
    """A retain trace maps to the facts it created; a consolidation trace maps to
    the source memories it consumed (and any observations it produced). These are
    attached to every row of the trace after the operation completes.
    """
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    resp = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": "Alice works at Google as a senior engineer.", "context": "people"}]},
    )
    assert resp.status_code == 200
    # The trace writes and the post-operation memory_id UPDATE are
    # fire-and-forget; wait for them before reading.
    await drain_traces(memory)

    data = (await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests")).json()
    by_op = {item["operation"]: item for item in data["items"]}

    # Retain maps to the created fact unit_ids (outputs).
    retain = by_op["retain"]
    created = retain["metadata"].get("memory_ids")
    assert created, f"retain trace should map to created facts, metadata={retain['metadata']}"

    # Consolidation maps to the source memories consumed (inputs). The retained
    # fact is what gets consolidated, so it appears among the sources.
    if "consolidation" in by_op:
        sources = by_op["consolidation"]["metadata"].get("source_memory_ids")
        assert sources, "consolidation trace should map to the source memories it consumed"

    # Reverse lookup: ?memory_id=<created fact> returns every run touching it —
    # the retain that produced it (memory_ids) and any consolidation that consumed
    # it as a source (source_memory_ids).
    by_mem = (
        await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"memory_id": created[0]})
    ).json()
    assert by_mem["total"] >= 1
    for it in by_mem["items"]:
        meta = it["metadata"]
        assert created[0] in (meta.get("memory_ids") or []) or created[0] in (meta.get("source_memory_ids") or [])
    assert retain["trace_id"] in {it["trace_id"] for it in by_mem["items"]}, "producing retain trace must be returned"


@pytest.mark.asyncio
async def test_filter_by_status_and_operation(trace_api_client, memory, bank_id):
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": "test content", "context": "test"}]},
    )
    await drain_traces(memory)

    response = await trace_api_client.get(
        f"/v1/default/banks/{bank_id}/llm-requests",
        params={"status": "success", "operation": "retain"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    for item in data["items"]:
        assert item["status"] == "success"
        assert item["operation"] == "retain"

    response = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"status": "error"})
    assert response.json()["total"] == 0


@pytest.mark.asyncio
async def test_stats_endpoint_includes_tokens(trace_api_client, memory, bank_id):
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": "stats content", "context": "test"}]},
    )
    await drain_traces(memory)

    response = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests/stats", params={"period": "1d"})
    assert response.status_code == 200
    data = response.json()
    assert data["trunc"] == "hour"
    assert len(data["buckets"]) >= 1
    bucket = data["buckets"][0]
    assert "statuses" in bucket
    assert "tokens" in bucket
    assert set(bucket["tokens"].keys()) == {"input", "output", "cached", "thoughts", "total"}
    assert bucket["total"] >= 1


@pytest.mark.asyncio
async def test_disabled_schedules_no_write(memory, monkeypatch):
    """A disabled recorder schedules no write for a retain that drives real LLM calls.

    Asserted on the recorder, not by counting rows. This used to retain and then
    assert the read API reported 0 rows for the bank, which flaked for three rounds
    of registry hardening (#2229): ``llm_requests`` is one table every test in the
    xdist worker writes to (tracing is on by default), reached through a
    process-global recorder registry that providers fan every LLM call out to. So
    the count was a claim about the whole process, not about the one recorder the
    test disabled, and any recorder outliving its own test turned it into a bare
    ``assert 3 == 0`` naming nothing. Spying on the recorder's schedule point is
    process-local: nothing else can pollute it, and
    ``_record_fire_and_forget`` is the only path that creates a row
    (``attach_memory_ids`` only patches ones already written).

    The read API's empty case is covered by ``test_list_empty``.
    """
    scheduled: list[LLMRequestRecord] = []
    monkeypatch.setattr(memory._llm_recorder, "_record_fire_and_forget", scheduled.append)
    monkeypatch.setattr(memory._llm_recorder, "_enabled", False)

    app = create_app(memory, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        bid = f"llm_trace_disabled_{datetime.now().timestamp()}"
        await client.put(f"/v1/default/banks/{bid}", json={"name": "No Trace"})
        response = await client.post(
            f"/v1/default/banks/{bid}/memories",
            json={"items": [{"content": "nope", "context": "x"}]},
        )
        assert response.status_code == 200  # the retain really ran, so LLM calls really fanned out

    assert scheduled == []
    assert memory._llm_recorder.is_enabled("retain_extract_facts") is False


# ── real-LLM acceptance (provider matrix) ─────────────────────────────────────


@pytest.mark.hs_llm_mat
@pytest.mark.asyncio
async def test_real_llm_retain_and_consolidation_traced(memory_real_llm):
    """A real retain produces traced retain *and* consolidation calls with real
    token usage. Runs across providers in the hs_llm_mat matrix to confirm the
    GenAI record_llm_call path reports tokens for each provider."""
    memory_real_llm._llm_recorder._enabled = True
    memory_real_llm._llm_recorder._allowed_scopes = None  # All scopes

    app = create_app(memory_real_llm, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=120.0) as client:
        bank_id = f"llm_trace_real_{datetime.now().timestamp()}"
        await client.put(f"/v1/default/banks/{bank_id}", json={"name": "Real Trace"})

        resp = await client.post(
            f"/v1/default/banks/{bank_id}/memories",
            json={
                "items": [
                    {
                        "content": "Alice is a data engineer from Turin who loves hiking in the Dolomites.",
                        "context": "profile",
                    }
                ]
            },
        )
        assert resp.status_code == 200

        # Real LLM latency + fire-and-forget writes: poll until both operations
        # land (retain fact-extraction, then consolidation over the new facts).
        by_op: dict[str, list[dict]] = {}
        for _ in range(30):
            await asyncio.sleep(1.0)
            # LLM calls only: the same operations also record their embedding calls now.
            data = (await client.get(f"/v1/default/banks/{bank_id}/llm-requests?limit=50&call_type=llm")).json()
            by_op = {}
            for item in data["items"]:
                by_op.setdefault(item["operation"], []).append(item)
            if "retain" in by_op and "consolidation" in by_op:
                break

        assert "retain" in by_op, f"expected a retain trace, got operations: {list(by_op)}"
        assert "consolidation" in by_op, f"expected a consolidation trace, got operations: {list(by_op)}"

        for operation in ("retain", "consolidation"):
            entry = by_op[operation][0]
            assert entry["status"] == "success", f"{operation} trace not successful: {entry}"
            assert entry["provider"] == memory_real_llm._llm_config.provider
            assert entry["input_tokens"] and entry["input_tokens"] > 0, f"no input tokens for {operation}"
            assert entry["output_tokens"] and entry["output_tokens"] > 0, f"no output tokens for {operation}"
            assert entry["total_tokens"] == entry["input_tokens"] + entry["output_tokens"]
            assert entry["input"] is not None  # the prompt messages were captured

        # The operations map to the memory_units they touched: retain to the
        # facts it created, consolidation to the source memories it consumed.
        assert by_op["retain"][0]["metadata"].get("memory_ids"), "retain trace missing created memory_ids"
        assert by_op["consolidation"][0]["metadata"].get("source_memory_ids"), (
            "consolidation trace missing source_memory_ids"
        )


# ── recorder: lifecycle windows (pre-init / shutdown) ─────────────────────────


class _Backend(DatabaseBackend):
    """Minimal DatabaseBackend whose readiness is set per-test.

    A real subclass (not a duck type) because the recorder gates on the
    ``DatabaseBackend.is_ready`` contract, not on an attribute name.
    """

    def __init__(self, is_ready: bool = True, error: Exception | None = None):
        self._is_ready = is_ready
        self._error = error or RuntimeError("boom")

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    async def initialize(self, dsn: str, **kwargs) -> None: ...

    async def shutdown(self) -> None:
        self._is_ready = False

    def get_pool(self):
        raise self._error

    @asynccontextmanager
    async def acquire(self):
        raise self._error
        yield  # pragma: no cover

    @asynccontextmanager
    async def transaction(self):
        raise self._error
        yield  # pragma: no cover


def _lifecycle_record(scope: str = "verification") -> LLMRequestRecord:
    now = datetime.now(timezone.utc)
    return LLMRequestRecord(
        provider="test",
        model="test-model",
        scope=scope,
        status="success",
        started_at=now,
        ended_at=now,
    )


def _lifecycle_recorder(backend) -> LLMTraceRecorder:
    return LLMTraceRecorder(
        pool_getter=lambda: backend,
        schema_getter=lambda: "public",
        enabled=True,
        allowed_scopes=[],
    )


def _warnings(caplog) -> list[str]:
    return [r.message for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_write_skipped_while_backend_not_ready(caplog):
    """Pre-init and post-shutdown the backend reports not-ready; the write is
    skipped without ever acquiring, so no error can be raised to warn about."""
    backend = _Backend(is_ready=False, error=AssertionError("acquire must not be called"))
    with caplog.at_level(logging.DEBUG, logger="hindsight_api.engine.llm_trace"):
        await _lifecycle_recorder(backend)._write_batch([_BufferedRow("public", _lifecycle_record())])
    assert not _warnings(caplog)


@pytest.mark.asyncio
async def test_attach_memory_ids_skipped_while_backend_not_ready(caplog):
    backend = _Backend(is_ready=False, error=AssertionError("acquire must not be called"))
    with caplog.at_level(logging.DEBUG, logger="hindsight_api.engine.llm_trace"):
        await _lifecycle_recorder(backend)._attach_memory_ids(
            bank_id="bank", trace_id="trace", patch={"memory_ids": ["m1"]}
        )
    assert not _warnings(caplog)


@pytest.mark.asyncio
async def test_write_failure_on_ready_backend_still_warns(caplog):
    """A ready backend that fails is a real problem — it must stay a WARNING."""
    recorder = _lifecycle_recorder(_Backend(is_ready=True, error=RuntimeError("connection refused")))
    with caplog.at_level(logging.DEBUG, logger="hindsight_api.engine.llm_trace"):
        await recorder._write_batch([_BufferedRow("public", _lifecycle_record())])
    assert len(_warnings(caplog)) == 1


# ── recorder: buffered batch writes ───────────────────────────────────────────


@dataclass
class _Batch:
    query: str
    rows: list[list]


class _CollectingBackend(_Backend):
    """Ready backend whose connection records every ``executemany``."""

    def __init__(self):
        super().__init__(is_ready=True)
        self.batches: list[_Batch] = []
        self.acquires = 0

    @asynccontextmanager
    async def acquire(self):
        self.acquires += 1
        yield SimpleNamespace(executemany=self._executemany)

    async def _executemany(self, query, rows, **_kw):
        self.batches.append(_Batch(query, rows))


@pytest.mark.asyncio
async def test_rows_are_buffered_and_written_in_one_batch_per_schema():
    backend = _CollectingBackend()
    schema = {"value": "tenant_a"}
    recorder = LLMTraceRecorder(
        pool_getter=lambda: backend, schema_getter=lambda: schema["value"], enabled=True, allowed_scopes=[]
    )
    for i in range(3):
        recorder.record_llm_call(provider="p", model="m", scope="embedding_query", messages=[], input_count=i)
    # The schema is the one each call ran under, not the one current when the batch is written.
    schema["value"] = "tenant_b"
    recorder.record_llm_call(provider="p", model="m", scope="rerank", messages=[])
    assert backend.batches == []  # nothing written yet: the rows wait for the timer

    await recorder.flush()

    assert backend.acquires == 1
    assert [(b.query.split()[2], len(b.rows)) for b in backend.batches] == [
        ("tenant_a.llm_requests", 3),
        ("tenant_b.llm_requests", 1),
    ]
    assert json.loads(backend.batches[0].rows[2][21]) == {"input_count": 2}  # llm_info column


@pytest.mark.asyncio
async def test_buffered_rows_are_written_by_the_timer(monkeypatch):
    backend = _CollectingBackend()
    recorder = _lifecycle_recorder(backend)
    monkeypatch.setattr(recorder, "FLUSH_INTERVAL_SECONDS", 0.01)
    recorder.record_llm_call(provider="p", model="m", scope="rerank", messages=[])
    recorder.record_llm_call(provider="p", model="m", scope="rerank", messages=[])
    await asyncio.sleep(0.1)
    assert [len(b.rows) for b in backend.batches] == [2]


@pytest.mark.asyncio
async def test_a_full_buffer_is_written_without_waiting(monkeypatch):
    backend = _CollectingBackend()
    recorder = _lifecycle_recorder(backend)
    monkeypatch.setattr(recorder, "FLUSH_MAX_ROWS", 2)
    monkeypatch.setattr(recorder, "FLUSH_INTERVAL_SECONDS", 60)
    for _ in range(2):
        recorder.record_llm_call(provider="p", model="m", scope="rerank", messages=[])
    await recorder._writes.drain_all(1)  # the 60s timer is not what writes it
    assert [len(b.rows) for b in backend.batches] == [2]


def test_excluded_scopes_win_and_patterns_match_prefixes():
    recorder = LLMTraceRecorder(
        pool_getter=lambda: None,
        schema_getter=lambda: "public",
        enabled=True,
        allowed_scopes=["embedding_*", "rerank"],
        excluded_scopes=["embedding_query"],
    )
    assert recorder.is_enabled("embedding_document")
    assert not recorder.is_enabled("embedding_query")
    assert recorder.is_enabled("rerank")
    assert not recorder.is_enabled("reranking")
    assert not recorder.is_enabled("retain_extract_facts")


def test_call_types_partition_scopes():
    """Every scope falls in exactly one call_type: the four filters split the table."""
    import re

    def matches(clause: str, scope: str) -> bool:
        # The clauses are plain LIKE/= over scope; evaluate them as regexes, honouring the
        # escaped ``\_`` (a bare ``_`` would be a LIKE wildcard).
        def one(part: str) -> bool:
            like = re.fullmatch(r"scope LIKE '(.+)%' ESCAPE '\\'", part)
            if like:
                return scope.startswith(like.group(1).replace("\\_", "_"))
            return scope == re.fullmatch(r"scope = '(.+)'", part).group(1)

        if clause.startswith("NOT ("):
            parts = clause[5:-1].replace("COALESCE(scope, '')", "scope").split(" OR ")
            return not any(one(p) for p in parts)
        return one(clause)

    expected = {
        "embedding_document": "embedding",
        "embedding_query": "embedding",
        "rerank": "rerank",
        "decision_recall_rerank": "decision",
        "decision_consolidation_triage": "decision",
        "retain_extract_facts": "llm",
        "reflect": "llm",
        "decisionXfoo": "llm",  # an unescaped ``_`` would let LIKE count this as a decision
    }
    for scope, call_type in expected.items():
        hits = [t for t in ("llm", "embedding", "rerank", "decision") if matches(llm_trace.call_type_clause(t), scope)]
        assert hits == [call_type], scope
    with pytest.raises(ValueError):
        llm_trace.call_type_clause("chat")


@pytest.mark.asyncio
async def test_embedding_and_rerank_calls_traced(trace_api_client, memory, bank_id):
    """Retain embeds documents, recall embeds the query and reranks: each is a row of its
    own kind, inside the run of the operation that made it."""
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    response = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories",
        json={"items": [{"content": "Alice likes cats", "context": "preferences"}]},
    )
    assert response.status_code == 200
    response = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories/recall", json={"query": "What does Alice like?"}
    )
    assert response.status_code == 200
    await memory._llm_recorder.flush()

    async def rows(call_type: str) -> list[dict]:
        resp = await trace_api_client.get(
            f"/v1/default/banks/{bank_id}/llm-requests", params={"call_type": call_type, "limit": 500}
        )
        assert resp.status_code == 200
        return resp.json()["items"]

    embedding = await rows("embedding")
    assert {"embedding_document", "embedding_query"} <= {r["scope"] for r in embedding}
    assert all(r["bank_id"] == bank_id and r["llm_info"]["input_count"] >= 1 for r in embedding)
    query = next(r for r in embedding if r["scope"] == "embedding_query")
    assert query["input"] == {"texts": ["What does Alice like?"]}
    assert query["operation"] == "recall" and query["trace_id"]

    rerank = await rows("rerank")
    assert rerank and all(r["scope"] == "rerank" and r["llm_info"]["input_count"] >= 1 for r in rerank)
    [recall_rerank] = [r for r in rerank if r["trace_id"] == query["trace_id"]]  # one recall, one run
    assert recall_rerank["input"]["queries"] == ["What does Alice like?"]
    assert len(recall_rerank["output"]["scores"]) == len(recall_rerank["input"]["documents"])

    llm_rows = await rows("llm")
    assert not {r["scope"] for r in llm_rows} & {"embedding_document", "embedding_query", "rerank"}
    # The retained text is embedded inside the retain's run, next to its fact extraction.
    retain_traces = {r["trace_id"] for r in llm_rows if r["operation"] == "retain"}
    retained = [r for r in embedding if r["scope"] == "embedding_document" and r["operation"] == "retain"]
    assert retained and all(r["trace_id"] in retain_traces for r in retained)
    bad = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"call_type": "chat"})
    assert bad.status_code == 422


@pytest.mark.asyncio
async def test_reflect_searches_join_the_reflect_run(trace_api_client, memory, bank_id):
    """A reflect's search tools recall; those embedding and rerank calls belong to the reflect's
    run, not to recall runs of their own."""
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/memories", json={"items": [{"content": "Alice likes cats"}]}
    )
    response = await trace_api_client.post(
        f"/v1/default/banks/{bank_id}/reflect", json={"query": "What does Alice like?"}
    )
    assert response.status_code == 200
    await memory._llm_recorder.flush()

    resp = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"limit": 500})
    items = resp.json()["items"]
    reflect_traces = {r["trace_id"] for r in items if r["scope"] == "reflect" or r["operation"] == "reflect"}
    searches = [r for r in items if r["scope"] in ("embedding_query", "rerank") and r["trace_id"] in reflect_traces]
    assert searches and all(r["operation"] == "reflect" for r in searches)
    assert not [r for r in items if r["operation"] == "recall"]  # the reflect made no run of its own for them


@pytest.mark.asyncio
async def test_a_refused_row_does_not_lose_the_rest_of_its_batch():
    """executemany is all-or-nothing, so a failed batch is retried row by row."""
    written: list[list] = []

    class _OneBadRow(_Backend):
        def __init__(self):
            super().__init__(is_ready=True)

        @asynccontextmanager
        async def acquire(self):
            yield SimpleNamespace(executemany=self._executemany, execute=self._execute)

        async def _executemany(self, query, rows, **_kw):
            raise ValueError("invalid input syntax for type json")

        async def _execute(self, query, *row):
            if row[3] == "bad":  # scope column
                raise ValueError("invalid input syntax for type json")
            written.append(list(row))

    recorder = _lifecycle_recorder(_OneBadRow())
    for scope in ("rerank", "bad", "embedding_query"):
        recorder.record_llm_call(provider="p", model="m", scope=scope, messages=[])
    await recorder.flush()
    assert [row[3] for row in written] == ["rerank", "embedding_query"]


def test_with_config_joins_a_run_the_same_operation_bound():
    """A mental-model refresh binds its run around the reflect pass AND the page write, so
    the reflect's with_config must join it rather than open a second run."""
    from hindsight_api.engine.llm_trace import operation_run, operation_trace_context

    assert operation_trace_context(None, None, None) is None
    with operation_run("b1", "refresh_mental_model"):
        bound = current_trace_context()
        assert operation_trace_context("b1", "refresh_mental_model", None) is bound
        assert operation_trace_context("b1", "reflect", None) is not bound
        assert operation_trace_context("b2", "refresh_mental_model", None) is not bound
        with operation_run("b1", "mental_model_write"):
            assert current_trace_context() is bound  # an enclosing run wins
    assert current_trace_context() is None
    fresh = operation_trace_context("b1", "refresh_mental_model", None)
    assert fresh is not None and fresh.trace_id


@pytest.mark.asyncio
async def test_page_embedding_outside_a_run_gets_an_operation(trace_api_client, memory, bank_id, request_context):
    """Creating a page embeds it inside the HTTP request, where nothing else binds a run."""
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    await memory.create_mental_model(
        bank_id=bank_id,
        name="Alice",
        source_query="Who is Alice?",
        content="Alice likes cats",
        request_context=request_context,
    )
    await memory._llm_recorder.flush()
    resp = await trace_api_client.get(
        f"/v1/default/banks/{bank_id}/llm-requests", params={"call_type": "embedding", "limit": 500}
    )
    [row] = [r for r in resp.json()["items"] if r["input"] == {"texts": ["Alice Alice likes cats"]}]
    assert row["operation"] == "mental_model_write" and row["trace_id"]


@pytest.mark.asyncio
async def test_deleting_bank_deletes_its_request_history(trace_api_client, memory, bank_id):
    # #5839: a deleted bank's prompts must not outlive it until the retention sweep.
    other = f"{bank_id}_other"
    for b in (bank_id, other):
        await trace_api_client.put(f"/v1/default/banks/{b}", json={"name": "Trace Bank"})
        token = set_trace_context(LLMTraceContext(bank_id=b, operation="retain", trace_id=f"t-{b}"))
        try:
            memory._llm_recorder.record_llm_call(
                provider="mock", model="mock", scope="memory", messages=[{"role": "user", "content": "x"}], duration=0.1
            )
        finally:
            llm_trace.reset_trace_context(token)
    await memory._llm_recorder.flush()

    assert (await trace_api_client.delete(f"/v1/default/banks/{bank_id}")).status_code == 200
    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})

    assert (await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests")).json()["total"] == 0
    assert (await trace_api_client.get(f"/v1/default/banks/{other}/llm-requests")).json()["total"] == 1


@pytest.mark.asyncio
async def test_bank_delete_and_memory_id_patch_lock_rows_in_id_order(
    memory, request_context, bank_id, pg0_db_url, caplog
):
    # #6191/#6006: the memory-id patch is fire-and-forget, so it can still be running when the
    # bank is deleted. Each statement used to lock the rows in whatever order its plan read them
    # (storage order, started_at descending, started_at ascending), and two that disagreed
    # deadlocked. Which plans CI's shared table gets is not something a test can pin, so this
    # checks the order itself: with the lowest-id row held, a writer that locks by id is stuck
    # on its very first row and holds nothing else, while any other order grabs rows first.
    import asyncpg

    trace_id = f"t-{bank_id}"
    gate = await asyncpg.connect(pg0_db_url)
    probe = await asyncpg.connect(pg0_db_url)
    try:
        await gate.execute(
            "INSERT INTO llm_requests (bank_id, trace_id, status, started_at) "
            "SELECT $1, $2, 'success', now() - make_interval(secs => g) FROM generate_series(1, 300) g",
            bank_id,
            trace_id,
        )
        gate_tx = gate.transaction()
        await gate_tx.start()
        await gate.execute("SELECT 1 FROM llm_requests WHERE bank_id = $1 ORDER BY id LIMIT 1 FOR UPDATE", bank_id)
        with caplog.at_level(logging.WARNING, logger=llm_trace.__name__):
            racing = asyncio.gather(
                memory.delete_bank(bank_id, request_context=request_context),
                memory._llm_recorder._attach_memory_ids(bank_id, trace_id, {"memory_ids": ["m"]}),
            )
            try:
                async with asyncio.timeout(10):
                    while (
                        await probe.fetchval(
                            "SELECT count(*) FROM pg_stat_activity "
                            "WHERE wait_event_type = 'Lock' AND query LIKE '%llm_requests%'"
                        )
                        < 2
                    ):
                        await asyncio.sleep(0.01)
                async with probe.transaction():
                    free = await probe.fetchval(
                        "SELECT count(*) FROM (SELECT 1 FROM llm_requests WHERE bank_id = $1 FOR UPDATE SKIP LOCKED) s",
                        bank_id,
                    )
                assert free == 299, "a writer locked rows before reaching the lowest id"
            finally:
                await gate_tx.rollback()
                await racing
        assert "memory_id attach failed" not in caplog.text
    finally:
        await gate.execute("DELETE FROM llm_requests WHERE bank_id = $1", bank_id)
        await gate.close()
        await probe.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_with_document", [False, True])
async def test_deleting_document_deletes_its_request_history_when_enabled(
    trace_api_client, memory, bank_id, monkeypatch, delete_with_document
):
    # #6098: with HINDSIGHT_API_LLM_TRACE_DELETE_WITH_DOCUMENT on, a deleted document's prompts go
    # with it (its retain runs, and runs that consumed its memories); off, they wait for the sweep.
    base = f"/v1/default/banks/{bank_id}"
    await trace_api_client.put(base, json={"name": "Trace Bank"})
    resp = await trace_api_client.post(
        f"{base}/memories", json={"items": [{"content": "Alice likes cats", "document_id": "doc-1"}]}
    )
    assert resp.status_code == 200
    listed = (await trace_api_client.get(f"{base}/memories/list")).json()["items"]
    unit_id = next(m["id"] for m in listed if m.get("document_id") == "doc-1")

    def record(trace_id: str, call_metadata: dict | None = None) -> LLMTraceContext:
        ctx = LLMTraceContext(bank_id=bank_id, operation="retain", trace_id=trace_id)
        token = set_trace_context(ctx)
        meta_token = llm_trace.set_call_metadata(call_metadata)
        try:
            memory._llm_recorder.record_llm_call(
                provider="mock", model="mock", scope="memory", messages=[{"role": "user", "content": "x"}], duration=0.1
            )
        finally:
            llm_trace.reset_call_metadata(meta_token)
            llm_trace.reset_trace_context(token)
        return ctx

    record("t-retain", {"document_id": "doc-1"})
    consolidation = record("t-consolidation")
    record("t-other", {"document_id": "doc-2"})
    await memory._llm_recorder.flush()
    memory._llm_recorder.attach_memory_ids(consolidation, source=[unit_id])
    await memory._llm_recorder.flush()

    from hindsight_api.config import _get_raw_config
    from hindsight_api.engine import memory_engine as memory_engine_mod

    config = dataclasses.replace(_get_raw_config(), llm_trace_delete_with_document=delete_with_document)
    monkeypatch.setattr(memory_engine_mod, "get_config", lambda: config)
    assert (await trace_api_client.delete(f"{base}/documents/doc-1")).status_code == 200

    async def trace_total(trace_id: str) -> int:
        return (await trace_api_client.get(f"{base}/llm-requests", params={"trace_id": trace_id})).json()["total"]

    expected = 0 if delete_with_document else 1
    assert await trace_total("t-retain") == expected
    assert await trace_total("t-consolidation") == expected
    assert await trace_total("t-other") == 1


@pytest.mark.asyncio
async def test_deleting_document_deletes_its_rows_still_buffered(trace_api_client, memory, bank_id, monkeypatch):
    # #6098 follow-up: rows are buffered before they are written, so a retain answered just before
    # the delete would land its row after the DELETE and outlive the document — unless the delete
    # writes the buffer out first.
    base = f"/v1/default/banks/{bank_id}"
    await trace_api_client.put(base, json={"name": "Trace Bank"})
    resp = await trace_api_client.post(
        f"{base}/memories", json={"items": [{"content": "Alice likes cats", "document_id": "doc-1"}]}
    )
    assert resp.status_code == 200
    await memory._llm_recorder.flush()

    token = set_trace_context(LLMTraceContext(bank_id=bank_id, operation="retain", trace_id="t-buffered"))
    meta_token = llm_trace.set_call_metadata({"document_id": "doc-1"})
    try:
        memory._llm_recorder.record_llm_call(
            provider="mock", model="mock", scope="memory", messages=[{"role": "user", "content": "x"}], duration=0.1
        )
    finally:
        llm_trace.reset_call_metadata(meta_token)
        llm_trace.reset_trace_context(token)

    from hindsight_api.config import _get_raw_config
    from hindsight_api.engine import memory_engine as memory_engine_mod

    config = dataclasses.replace(_get_raw_config(), llm_trace_delete_with_document=True)
    monkeypatch.setattr(memory_engine_mod, "get_config", lambda: config)
    assert (await trace_api_client.delete(f"{base}/documents/doc-1")).status_code == 200
    await memory._llm_recorder.flush()

    resp = await trace_api_client.get(f"{base}/llm-requests", params={"trace_id": "t-buffered"})
    assert resp.json()["total"] == 0


def test_background_operation_stamps_calls_through_nested_call_metadata():
    """A traced call made while a background task runs carries the task's operation_id,
    even under a per-call binding (document_id) that replaces the call metadata."""
    rec = _CapturingRecorder()
    with llm_trace.background_operation("op-1"):
        meta_token = llm_trace.set_call_metadata({"document_id": "doc-1"})
        try:
            rec.record_llm_call(provider="mock", model="m", scope="retain_extract_facts", messages=[], duration=0.1)
        finally:
            llm_trace.reset_call_metadata(meta_token)
    rec.record_llm_call(provider="mock", model="m", scope="retain_extract_facts", messages=[], duration=0.1)
    assert rec.records[0].metadata == {"document_id": "doc-1", "operation_id": "op-1"}
    assert "operation_id" not in rec.records[1].metadata


@pytest.mark.asyncio
async def test_operation_id_filter_includes_sub_batch_calls(trace_api_client, memory, bank_id):
    """Filtering by an operation returns its calls; by a parent batch, also its sub-batches' calls."""
    import uuid

    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    parent, child, other = (str(uuid.uuid4()) for _ in range(3))
    # Forge a parent batch and its sub-batch directly: no public call creates the pair without
    # running a worker, and the filter only reads the link (result_metadata.parent_operation_id).
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        for op_id, meta in ((parent, {}), (child, {"parent_operation_id": parent}), (other, {})):
            await conn.execute(
                "INSERT INTO async_operations (operation_id, bank_id, operation_type, result_metadata, status) "
                "VALUES ($1, $2, 'retain', $3::jsonb, 'completed')",
                uuid.UUID(op_id),
                bank_id,
                json.dumps(meta),
            )
    for op_id in (parent, child, other, None):
        with llm_trace.background_operation(op_id):
            token = set_trace_context(LLMTraceContext(bank_id=bank_id, operation="retain"))
            try:
                memory._llm_recorder.record_llm_call(
                    provider="mock", model="m", scope="retain_extract_facts", messages=[], duration=0.1
                )
            finally:
                llm_trace.reset_trace_context(token)
    await memory._llm_recorder.flush()

    async def ids_for(op_id: str) -> list[str | None]:
        resp = await trace_api_client.get(f"/v1/default/banks/{bank_id}/llm-requests", params={"operation_id": op_id})
        assert resp.status_code == 200
        return sorted(it["metadata"].get("operation_id") for it in resp.json()["items"])

    assert await ids_for(parent) == sorted([parent, child])
    assert await ids_for(child) == [child]
    assert await ids_for("not-a-uuid") == []


def _remote_span(trace_id: int, sampled: bool):
    """A span as an incoming W3C traceparent leaves it: remote, sampled or not."""
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import SpanContext, TraceFlags

    return otel_trace.NonRecordingSpan(
        SpanContext(
            trace_id=trace_id,
            span_id=0x00F067AA0BA902B7,
            is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED if sampled else TraceFlags.DEFAULT),
        )
    )


@pytest.mark.parametrize("sampled", [True, False])
def test_call_records_the_active_otel_trace_id_sampled_or_not(sampled):
    """#6543: a call carries the distributed trace it ran in, sampled or not, and keeps its run's trace_id."""
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider

    tracer = TracerProvider().get_tracer(__name__)
    parent = otel_trace.set_span_in_context(_remote_span(0x4BF92F3577B34DA6A3CE929D0E0E4736, sampled))
    rec = _CapturingRecorder()
    with tracer.start_as_current_span("POST /reflect", context=parent):
        token = set_trace_context(LLMTraceContext(bank_id="b", operation="reflect", trace_id="run-1"))
        try:
            rec.record_llm_call(provider="mock", model="m", scope="reflect", messages=[], duration=0.1)
        finally:
            llm_trace.reset_trace_context(token)
    assert rec.records[0].metadata["otel_trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert rec.records[0].trace_id == "run-1"


def test_call_outside_any_otel_trace_records_no_otel_trace_id():
    rec = _CapturingRecorder()
    rec.record_llm_call(provider="mock", model="m", scope="reflect", messages=[], duration=0.1)
    assert "otel_trace_id" not in rec.records[0].metadata


@pytest.mark.asyncio
async def test_worker_call_records_the_trace_its_task_resumed(monkeypatch):
    """A queued task resumes the enqueueing request's trace; the calls the worker makes carry it."""
    import types

    from opentelemetry.sdk.trace import TracerProvider

    import hindsight_api.tracing as tracing
    from hindsight_api.engine.memory_engine import MemoryEngine

    tracer = TracerProvider().get_tracer(__name__)
    monkeypatch.setattr(tracing, "_tracing_enabled", True)
    monkeypatch.setattr(tracing, "_tracer", tracer)
    payload: dict = {"type": "batch_retain", "bank_id": "b"}
    with tracer.start_as_current_span("POST /memories") as span:
        enqueue_trace_id = format(span.get_span_context().trace_id, "032x")
        tracing.inject_task_trace_context(payload)

    rec = _CapturingRecorder()

    async def _fake_execute(task_dict):
        rec.record_llm_call(provider="mock", model="m", scope="retain_extract_facts", messages=[], duration=0.1)

    await MemoryEngine.execute_task(types.SimpleNamespace(_execute_task=_fake_execute), payload)
    assert rec.records[0].metadata["otel_trace_id"] == enqueue_trace_id


@pytest.mark.asyncio
async def test_otel_trace_id_filter(trace_api_client, memory, bank_id):
    """The llm-requests list filters by the distributed trace a call ran in, ignoring hex case."""
    from opentelemetry import trace as otel_trace

    await trace_api_client.put(f"/v1/default/banks/{bank_id}", json={"name": "Trace Bank"})
    for trace_int in (0xAAAA, 0xBBBB):
        with otel_trace.use_span(_remote_span(trace_int, sampled=False)):
            token = set_trace_context(LLMTraceContext(bank_id=bank_id, operation="reflect"))
            try:
                memory._llm_recorder.record_llm_call(
                    provider="mock", model="m", scope="reflect", messages=[], duration=0.1
                )
            finally:
                llm_trace.reset_trace_context(token)
    await memory._llm_recorder.flush()

    wanted = format(0xAAAA, "032x")
    resp = await trace_api_client.get(
        f"/v1/default/banks/{bank_id}/llm-requests", params={"otel_trace_id": wanted.upper()}
    )
    assert resp.status_code == 200
    assert [it["metadata"]["otel_trace_id"] for it in resp.json()["items"]] == [wanted]
