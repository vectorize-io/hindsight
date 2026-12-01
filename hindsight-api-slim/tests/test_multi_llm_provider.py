"""Unit tests for MultiLLMProvider routing (failover + weighted round-robin).

Deterministic: members are lightweight fakes that record calls and either return
a sentinel or raise a chosen exception. No real providers / network.
"""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from hindsight_api.config import LLMStrategyConfig
from hindsight_api.engine.llm_interface import ProviderRateLimitResetError
from hindsight_api.engine.llm_wrapper import OutputTooLongError
from hindsight_api.engine.multi_llm import (
    MultiLLMProvider,
    _should_failover,
    _WeightedRoundRobin,
)
from hindsight_api.engine.response_models import LLMCallResult, LLMToolCall, LLMToolCallResult, TokenUsage


class FakeMember:
    """Stands in for an LLMProvider member.

    ``behavior`` is a value to return, or an exception instance/class to raise.
    Each ``call`` / ``call_with_tools`` is recorded so tests can assert which
    member served (and how many times).
    """

    def __init__(self, name: str, behavior):
        self.provider = name
        self.model = f"{name}-model"
        self._provider_impl = object()
        self.behavior = behavior
        self.calls = 0
        self.verified = 0

    async def call(self, **kwargs):
        self.calls += 1
        # `call` returns the envelope; `_resolve` yields the payload (or raises).
        return LLMCallResult(content=self._resolve(), usage=TokenUsage())

    async def call_with_tools(self, **kwargs):
        self.calls += 1
        return self._resolve()

    async def verify_connection(self):
        self.verified += 1
        if isinstance(self.behavior, BaseException) or (
            isinstance(self.behavior, type) and issubclass(self.behavior, BaseException)
        ):
            raise self.behavior if isinstance(self.behavior, BaseException) else self.behavior()

    async def cleanup(self):
        pass

    def _resolve(self):
        b = self.behavior
        if isinstance(b, BaseException):
            raise b
        if isinstance(b, type) and issubclass(b, BaseException):
            raise b()
        return b


def _failover(*members):
    return MultiLLMProvider(list(members), LLMStrategyConfig(mode="failover"))


def _round_robin(*members, weights=None):
    return MultiLLMProvider(list(members), LLMStrategyConfig(mode="round-robin", weights=weights))


# ── failover ─────────────────────────────────────────────────────────────────


async def test_failover_uses_primary_on_success():
    a, b = FakeMember("a", "RA"), FakeMember("b", "RB")
    result = (await _failover(a, b).call(messages=[])).content
    assert result == "RA"
    assert (a.calls, b.calls) == (1, 0)  # secondary untouched


async def test_failover_advances_only_after_member_raises():
    a = FakeMember("a", RuntimeError("primary down"))
    b = FakeMember("b", "RB")
    result = (await _failover(a, b).call(messages=[])).content
    assert result == "RB"
    assert (a.calls, b.calls) == (1, 1)


async def test_failover_reraises_last_exception_when_all_fail():
    a = FakeMember("a", RuntimeError("first"))
    b = FakeMember("b", ValueError("last"))
    with pytest.raises(ValueError, match="last"):
        await _failover(a, b).call(messages=[])
    assert (a.calls, b.calls) == (1, 1)


def _reset_at(hours: int) -> ProviderRateLimitResetError:
    return ProviderRateLimitResetError(datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=hours), f"reset in {hours}h")


async def test_all_rate_limited_raises_the_earliest_reset():
    # Member tried last resets latest; the deferral must still use the earliest reset (#6856).
    a = FakeMember("a", _reset_at(2))
    b = FakeMember("b", _reset_at(72))
    with pytest.raises(ProviderRateLimitResetError, match="reset in 2h"):
        await _failover(a, b).call(messages=[])


async def test_transient_failure_wins_over_a_rate_limit_reset():
    # One member failed without a reset time, so a plain retry may succeed: don't park.
    a = FakeMember("a", RuntimeError("blip"))
    b = FakeMember("b", _reset_at(72))
    with pytest.raises(RuntimeError, match="blip"):
        await _failover(a, b).call(messages=[])


_RECALL = LLMToolCallResult(tool_calls=[LLMToolCall(id="c1", name="recall", arguments={})], finish_reason="tool_calls")
_EMPTY = LLMToolCallResult(content=None, tool_calls=[], finish_reason="stop")


async def test_call_with_tools_fails_over_too():
    a = FakeMember("a", RuntimeError("down"))
    b = FakeMember("b", _RECALL)
    result = await _failover(a, b).call_with_tools(messages=[], tools=[])
    assert result is _RECALL
    assert (a.calls, b.calls) == (1, 1)


async def test_empty_tool_reply_moves_to_the_next_member(monkeypatch):
    """A 200 with no call and no text (#6936) is served by the fallback, without cooling the primary."""
    monkeypatch.setattr("hindsight_api.engine.multi_llm.time.monotonic", lambda: 1000.0)
    a, b = FakeMember("a", _EMPTY), FakeMember("b", _RECALL)
    chain = _failover(a, b)
    assert await chain.call_with_tools(messages=[], tools=[]) is _RECALL
    a.behavior = _RECALL
    await chain.call_with_tools(messages=[], tools=[])
    assert (a.calls, b.calls) == (2, 1)  # the primary still goes first


async def test_text_only_tool_reply_is_kept():
    """Text is something the caller can use (an answer, or a call written as text)."""
    text = LLMToolCallResult(content="The answer.", finish_reason="stop")
    a, b = FakeMember("a", text), FakeMember("b", _RECALL)
    assert await _failover(a, b).call_with_tools(messages=[], tools=[]) is text
    assert b.calls == 0


async def test_every_member_empty_returns_the_empty_reply():
    """With no usable reply anywhere, the caller's own handling still applies."""
    a, b = FakeMember("a", _EMPTY), FakeMember("b", _EMPTY)
    assert await _failover(a, b).call_with_tools(messages=[], tools=[]) is _EMPTY
    assert (a.calls, b.calls) == (1, 1)


# ── cooldown ──────────────────────────────────────────────────────────────────


async def test_failed_member_is_tried_last_until_its_cooldown_ends(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("hindsight_api.engine.multi_llm.time.monotonic", lambda: clock[0])
    a = FakeMember("a", RuntimeError("quota exhausted"))
    b = FakeMember("b", "RB")
    chain = _failover(a, b)  # default cooldown_seconds=60

    await chain.call(messages=[])
    assert (a.calls, b.calls) == (1, 1)

    # Cooling: b serves alone, a is not called.
    clock[0] += 59
    assert (await chain.call(messages=[])).content == "RB"
    assert (a.calls, b.calls) == (1, 2)

    # Cooldown over: a is probed first again, fails, and now cools for 120s.
    clock[0] += 2
    await chain.call(messages=[])
    assert a.calls == 2
    clock[0] += 119
    await chain.call(messages=[])
    assert a.calls == 2
    clock[0] += 2
    a.behavior = "RA"
    assert (await chain.call(messages=[])).content == "RA"

    # A success clears it: the next failure starts again at the base cooldown.
    a.behavior = RuntimeError("down again")
    await chain.call(messages=[])
    clock[0] += 61
    await chain.call(messages=[])
    assert a.calls == 5


async def test_cooling_member_is_still_tried_when_the_rest_fail(monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.multi_llm.time.monotonic", lambda: 1000.0)
    a = FakeMember("a", RuntimeError("a down"))
    b = FakeMember("b", RuntimeError("b down"))
    chain = _failover(a, b)
    with pytest.raises(RuntimeError):
        await chain.call(messages=[])
    # Both cooling; both still tried (never refuse outright), in declared order.
    a.behavior = "RA"
    assert (await chain.call(messages=[])).content == "RA"
    assert (a.calls, b.calls) == (2, 1)


async def test_concurrent_failures_do_not_stack_the_cooldown(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("hindsight_api.engine.multi_llm.time.monotonic", lambda: clock[0])
    release = asyncio.Event()

    class SlowFailing(FakeMember):
        async def call(self, **kwargs):
            self.calls += 1
            await release.wait()
            raise RuntimeError("down")

    a = SlowFailing("a", None)
    b = FakeMember("b", "RB")
    chain = _failover(a, b)
    # Ten requests in flight on a fail together: still one 60s cooldown, not 60*2^9.
    pending = [asyncio.create_task(chain.call(messages=[])) for _ in range(10)]
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(*pending)
    assert a.calls == 10
    clock[0] += 61
    await chain.call(messages=[])
    assert a.calls == 11


async def test_cooldown_zero_keeps_trying_every_member():
    a = FakeMember("a", RuntimeError("down"))
    b = FakeMember("b", "RB")
    chain = MultiLLMProvider([a, b], LLMStrategyConfig(mode="failover", cooldown_seconds=0))
    for _ in range(3):
        await chain.call(messages=[])
    assert (a.calls, b.calls) == (3, 3)


# ── unusable replies ──────────────────────────────────────────────────────────


def _has_facts(reply: LLMCallResult) -> bool:
    return isinstance(reply.content, dict) and "facts" in reply.content


async def test_rejected_reply_moves_to_the_next_member():
    """A reply the caller can't use (Gemma echoing the schema) is served by the next member."""
    a = FakeMember("a", {"$defs": {"ExtractedFact": {}}})
    b = FakeMember("b", {"facts": []})
    result = await _failover(a, b).call(messages=[], accept_reply=_has_facts)
    assert result.content == {"facts": []}
    assert (a.calls, b.calls) == (1, 1)


async def test_rejected_reply_does_not_cool_the_member_down(monkeypatch):
    """Unusable for one input is not down: the next request still starts on the primary."""
    monkeypatch.setattr("hindsight_api.engine.multi_llm.time.monotonic", lambda: 1000.0)
    a = FakeMember("a", {"$defs": {}})
    b = FakeMember("b", {"facts": []})
    chain = _failover(a, b)
    await chain.call(messages=[], accept_reply=_has_facts)
    a.behavior = {"facts": [{"what": "x"}]}
    assert (await chain.call(messages=[], accept_reply=_has_facts)).content == {"facts": [{"what": "x"}]}
    assert (a.calls, b.calls) == (2, 1)


async def test_every_member_rejected_returns_the_last_reply():
    """With nothing usable, the caller gets a reply back and applies its own handling."""
    a = FakeMember("a", {"$defs": {}})
    b = FakeMember("b", {"properties": {}})
    result = await _failover(a, b).call(messages=[], accept_reply=_has_facts)
    assert result.content == {"properties": {}}
    assert (a.calls, b.calls) == (1, 1)


async def test_rejected_then_failing_member_returns_the_rejected_reply():
    a = FakeMember("a", {"$defs": {}})
    b = FakeMember("b", RuntimeError("b down"))
    result = await _failover(a, b).call(messages=[], accept_reply=_has_facts)
    assert result.content == {"$defs": {}}


async def test_without_a_check_every_reply_is_accepted():
    a = FakeMember("a", {"$defs": {}})
    b = FakeMember("b", {"facts": []})
    assert (await _failover(a, b).call(messages=[])).content == {"$defs": {}}
    assert b.calls == 0


# ── error classification ──────────────────────────────────────────────────────


async def test_output_too_long_is_not_failed_over():
    a = FakeMember("a", OutputTooLongError("too long"))
    b = FakeMember("b", "RB")
    with pytest.raises(OutputTooLongError):
        await _failover(a, b).call(messages=[])
    assert b.calls == 0  # never tried the secondary


async def test_cancellation_propagates_without_failover():
    a = FakeMember("a", asyncio.CancelledError())
    b = FakeMember("b", "RB")
    with pytest.raises(asyncio.CancelledError):
        await _failover(a, b).call(messages=[])
    assert b.calls == 0


def test_should_failover_classification():
    assert _should_failover(RuntimeError()) is True
    assert _should_failover(ValueError()) is True
    assert _should_failover(OutputTooLongError("x")) is False
    assert _should_failover(asyncio.CancelledError()) is False
    assert _should_failover(KeyboardInterrupt()) is False
    assert _should_failover(SystemExit()) is False


# ── round-robin ───────────────────────────────────────────────────────────────


async def test_round_robin_rotates_start_member():
    a, b, c = FakeMember("a", "RA"), FakeMember("b", "RB"), FakeMember("c", "RC")
    rr = _round_robin(a, b, c)
    results = [(await rr.call(messages=[])).content for _ in range(3)]
    # Smooth WRR with uniform weights visits every member once per cycle.
    assert sorted(results) == ["RA", "RB", "RC"]
    assert (a.calls, b.calls, c.calls) == (1, 1, 1)


async def test_round_robin_falls_over_when_selected_member_fails():
    a = FakeMember("a", RuntimeError("a down"))
    b = FakeMember("b", "RB")
    # Two members, uniform weights: whichever is selected first, a failure must
    # still produce a successful result via the other member.
    rr = _round_robin(a, b)
    result = (await rr.call(messages=[])).content
    assert result == "RB"


async def test_weighted_round_robin_honors_ratio():
    a, b = FakeMember("a", "RA"), FakeMember("b", "RB")
    rr = _round_robin(a, b, weights=[3, 1])
    for _ in range(8):
        await rr.call(messages=[])
    # 3:1 over 8 requests → a served 6, b served 2.
    assert (a.calls, b.calls) == (6, 2)


def test_weighted_scheduler_distribution():
    sched = _WeightedRoundRobin([5, 1])
    picks = [sched.next() for _ in range(6)]
    assert picks.count(0) == 5
    assert picks.count(1) == 1


# ── construction / delegation ─────────────────────────────────────────────────


def test_weights_length_must_match_members():
    with pytest.raises(ValueError, match="weights"):
        MultiLLMProvider(
            [FakeMember("a", "x"), FakeMember("b", "y")],
            LLMStrategyConfig(mode="round-robin", weights=[1, 1, 1]),
        )


def test_attribute_passthrough_to_primary():
    a, b = FakeMember("a", "RA"), FakeMember("b", "RB")
    multi = _failover(a, b)
    assert multi.provider == "a"  # primary
    assert multi.model == "a-model"
    assert multi._provider_impl is a._provider_impl


async def test_verify_connection_strict_primary_soft_secondary():
    # Primary down → raises (strict).
    down_primary = _failover(FakeMember("a", RuntimeError("down")), FakeMember("b", "RB"))
    with pytest.raises(RuntimeError):
        await down_primary.verify_connection()

    # Secondary down → swallowed (soft), primary still verified.
    a = FakeMember("a", "RA")
    b = FakeMember("b", RuntimeError("down"))
    await _failover(a, b).verify_connection()
    assert a.verified == 1 and b.verified == 1


# ── prompt caching (#5123) ───────────────────────────────────────────────────


def _caching_member(name: str, *, caches: bool, fails: bool = False):
    """A real ``LLMProvider`` over a fake impl that records the cache handle it is called with."""
    from hindsight_api.engine.llm_wrapper import LLMProvider

    member = LLMProvider(provider="mock", api_key="", base_url="", model=name, max_retries=0)
    impl = member._provider_impl
    impl.seen_prefix = "unset"

    async def get_or_create_cached_prefix(**kwargs):
        return f"{name}-cache"

    async def call(**kwargs):
        impl.seen_prefix = kwargs.get("cached_prefix")
        if fails:
            raise RuntimeError(f"{name} down")
        return LLMCallResult(content="ok", usage=TokenUsage())

    impl.supports_prompt_caching = lambda: caches
    impl.get_or_create_cached_prefix = get_or_create_cached_prefix
    impl.call = call
    return member, impl


async def test_fallback_member_builds_its_own_prompt_cache():
    """The member that serves the call caches its own prefix, not the primary's."""
    from hindsight_api.engine.llm_interface import PromptCachePrefix

    primary, primary_impl = _caching_member("codex", caches=False, fails=True)
    gemini, gemini_impl = _caching_member("gemini", caches=True)

    await _failover(primary, gemini).call(
        messages=[{"role": "system", "content": "s"}],
        prompt_cache=PromptCachePrefix(system_instruction="s"),
    )

    assert primary_impl.seen_prefix is None  # non-caching primary is never handed a handle
    assert gemini_impl.seen_prefix == "gemini-cache"


async def test_caching_primary_handle_never_reaches_fallback_member():
    from hindsight_api.engine.llm_interface import PromptCachePrefix

    primary, primary_impl = _caching_member("gemini", caches=True, fails=True)
    other, other_impl = _caching_member("openai", caches=False)

    await _failover(primary, other).call(
        messages=[{"role": "system", "content": "s"}],
        prompt_cache=PromptCachePrefix(system_instruction="s"),
    )

    assert primary_impl.seen_prefix == "gemini-cache"
    assert other_impl.seen_prefix is None
