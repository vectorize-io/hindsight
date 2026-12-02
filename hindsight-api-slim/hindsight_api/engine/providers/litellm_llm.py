"""
LiteLLM LLM provider for universal model support.

This provider enables using 100+ LLM providers via the LiteLLM SDK, including:
- AWS Bedrock (bedrock/anthropic.claude-3-5-sonnet-...)
- Azure OpenAI (azure/gpt-4o)
- Together AI (together_ai/meta-llama/...)
- Any other LiteLLM-supported provider

Uses litellm.acompletion() for async chat completions.
Authentication for cloud providers (e.g., AWS Bedrock via boto3 credential chain)
is handled automatically by LiteLLM.
"""

import asyncio
import json
import logging
import time
from contextlib import AbstractAsyncContextManager, nullcontext
from functools import lru_cache
from typing import Any, Callable

from hindsight_api.config import get_config
from hindsight_api.engine.llm_interface import (
    LLMInterface,
    OutputTooLongError,
    ProviderContentPolicyError,
)
from hindsight_api.engine.llm_trace import LLMResponseUsage, stash_response_usage
from hindsight_api.engine.llm_wrapper import parse_llm_json, validate_reply
from hindsight_api.engine.providers.llm_debug import dump_request_on_4xx
from hindsight_api.engine.providers.openai_compatible_llm import (
    ProviderResponseError,
    _raise_if_generation_failed,
    _served_by,
    _strip_code_fences,
    record_retried_attempt,
    visible_token_usage,
)
from hindsight_api.engine.providers.tools_via_schema import native_call_reply
from hindsight_api.engine.remote_retry import is_transient_remote_error, jittered_backoff
from hindsight_api.engine.response_models import TokenUsage
from hindsight_api.engine.structured_output import provider_json_schema, strict_json_schema
from hindsight_api.metrics import get_metrics_collector
from hindsight_api.worker.stage import set_stage

from ..response_models import LLMCallResult


@lru_cache(maxsize=1)
def _litellm_timeout_exc() -> type[BaseException]:
    """LiteLLM's ``Timeout``, imported on first use rather than at module scope.

    This module was importing the whole of LiteLLM for one exception type used in two
    ``except`` clauses, and it is imported unconditionally -- so every process paid
    ~1.3s of LiteLLM import whether or not LiteLLM was the configured provider. That
    cost lands on each ``--workers`` child and each spawned worker, not once.

    ``except`` tuples are evaluated when an exception propagates, not at definition, so
    resolving the class lazily here is behaviour-preserving.

    Falls back to a private sentinel when LiteLLM is not installed, so the ``except``
    tuples below stay valid rather than raising ImportError while handling an error.
    """
    try:
        from litellm.exceptions import Timeout
    except ImportError:  # pragma: no cover - only when litellm is absent

        class _NeverRaised(Exception):
            pass

        return _NeverRaised
    return Timeout


logger = logging.getLogger(__name__)


def _usage_from_litellm_response(response: Any) -> LLMResponseUsage:
    """Extract input / visible-output / cached / reasoning counts from a LiteLLM (OpenAI-shaped) usage block."""
    usage = visible_token_usage(response)
    return LLMResponseUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.cached_tokens,
        thoughts_tokens=usage.thoughts_tokens,
    )


# LiteLLM backends that authenticate with the ``api_key`` of the call (see
# LiteLLMLLM.supports_request_overrides).
_KEYED_LITELLM_BACKENDS = frozenset(
    {
        "openai",
        "text-completion-openai",
        "azure",
        "anthropic",
        "gemini",
        "openrouter",
        "litellm_proxy",
        "groq",
        "mistral",
        "deepseek",
        "together_ai",
        "fireworks_ai",
        "xai",
        "cohere",
        "cohere_chat",
        "perplexity",
        "deepinfra",
        "hosted_vllm",
    }
)


def _is_retryable(exc: BaseException) -> bool:
    """A transient transport error, or a 200 whose body says the generation failed (#5612)."""
    if isinstance(exc, ProviderResponseError):
        return exc.retryable
    return is_transient_remote_error(exc)


def _with_cached_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with the system prompt marked for Claude's prompt cache.

    The system prompt (with any prompt-injected schema) is the prefix every call of a scope
    shares, as ``anthropic_llm`` marks it. Below the model's minimum cacheable length a marker
    is ignored at no cost. A copy: the list is the caller's.
    """
    if not messages or messages[0].get("role") != "system" or not isinstance(messages[0].get("content"), str):
        return messages
    system = {"type": "text", "text": messages[0]["content"], "cache_control": {"type": "ephemeral"}}
    return [{**messages[0], "content": [system]}, *messages[1:]]


class LiteLLMLLM(LLMInterface):
    """
    LLM provider using the LiteLLM SDK for universal model support.

    Supports any model accessible via litellm.acompletion(), including AWS Bedrock,
    Azure OpenAI, Together AI, Fireworks AI, and more.

    Model names follow LiteLLM conventions with provider prefixes:
    - bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0
    - azure/gpt-4o
    - together_ai/meta-llama/Llama-3-70b-chat-hf
    - fireworks_ai/accounts/fireworks/models/llama-v3p1-70b-instruct
    """

    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
        reasoning_effort: str | None = None,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
        bedrock_service_tier: str | None = None,
        default_headers: dict[str, Any] | None = None,
        structured_output_in_prompt: bool = False,
        **kwargs: Any,
    ):
        super().__init__(provider, api_key, base_url, model, reasoning_effort, **kwargs)
        # ``None`` falls back to HINDSIGHT_API_LLM_TIMEOUT, then DEFAULT_LLM_TIMEOUT — never None,
        # so the hard ``asyncio.wait_for`` backstop in ``call`` is always bounded.
        self.timeout = timeout if timeout is not None else get_config().llm_timeout
        self._litellm: Any = None
        # User-configured extra params merged as top-level kwargs into every
        # completion call so LiteLLM normalizes them per-provider (e.g. maps
        # temperature/top_p/max_tokens across OpenAI, Anthropic, Bedrock, …) and
        # drops any the target model rejects (litellm.drop_params=True below).
        # Sourced from llm_extra_body (env: HINDSIGHT_API_LLM_EXTRA_BODY).
        self._extra_body: dict[str, Any] = extra_body or {}
        # Operator-configured default headers forwarded to litellm.acompletion as
        # ``extra_headers`` (used by deployments routing through proxies / request-
        # tracing middleware). Mirrors the Anthropic provider's default_headers
        # wiring. Sourced from llm_default_headers (env: HINDSIGHT_API_LLM_DEFAULT_HEADERS).
        # Copied so a caller-owned dict can't be mutated through us, and a fresh
        # copy is handed to each call below to avoid cross-request contamination.
        self._default_headers: dict[str, Any] = dict(default_headers or {})
        self.bedrock_service_tier = bedrock_service_tier
        # Give the structured-output schema in the prompt instead of ``response_format``.
        # Opt-in (HINDSIGHT_API_LLM_STRUCTURED_OUTPUT_IN_PROMPT) for backends that reject
        # the response_format route — Bedrock Claude's Converse layer refuses the
        # translated ``outputConfig`` in some regions (#3300).
        self.structured_output_in_prompt = structured_output_in_prompt

        try:
            import litellm

            self._litellm = litellm
            # Suppress LiteLLM's verbose logging
            litellm.suppress_debug_info = True  # type: ignore[assignment]
            # Drop unsupported params instead of raising errors (e.g. tool_choice on some Bedrock models)
            litellm.drop_params = True  # type: ignore[assignment]
            logging.getLogger("LiteLLM").setLevel(logging.WARNING)
            logger.info(f"LiteLLM SDK initialized for model: {self.model}")
        except ImportError as e:
            raise RuntimeError("LiteLLM SDK not installed. Run: uv add litellm or pip install litellm") from e

    async def verify_connection(self) -> None:
        from ...config import get_config

        try:
            test_messages = [{"role": "user", "content": "test"}]
            await self.call(
                messages=test_messages,
                max_completion_tokens=50,
                temperature=get_config().llm_temperature_verification,
                scope="verification",
                max_retries=0,
            )
            logger.info("LiteLLM connection verified successfully")
        except OutputTooLongError:
            # Truncation is fine for verification — it means the connection works
            logger.info("LiteLLM connection verified successfully (response truncated)")
        except Exception as e:
            logger.error(f"LiteLLM connection verification failed: {e}")
            raise RuntimeError(f"Failed to verify LiteLLM connection: {e}") from e

    def _build_common_kwargs(
        self,
        messages: list[dict[str, Any]],
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Build common kwargs for litellm calls."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.timeout,
        }

        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["api_base"] = self.base_url
        if max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = self._cap_max_completion_tokens(max_completion_tokens)
        if temperature is not None:
            kwargs["temperature"] = temperature
        # LiteLLM translates reasoning_effort per target provider (Anthropic thinking
        # budgets, Gemini thinking config, OpenAI's flat param), so forwarding the
        # operator's setting is all that is needed to honour it here — dropping it was
        # a silent no-op on every model behind this lane (issue #3449). Only sent when
        # configured; ``litellm.drop_params = True`` discards it for models that have
        # no reasoning knob rather than raising.
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort

        # User-configured extras fill in only where the caller didn't set a value,
        # so explicit per-call params (model, messages, temperature, …) always win.
        for key, value in self._extra_body.items():
            kwargs.setdefault(key, value)

        # Forward operator-configured default headers as ``extra_headers`` so they
        # reach the provider behind LiteLLM (proxies / request-tracing middleware).
        # ``setdefault`` keeps any explicit per-call ``extra_headers`` authoritative;
        # a per-call copy prevents LiteLLM/downstream from mutating the stored dict.
        if self._default_headers:
            kwargs.setdefault("extra_headers", dict(self._default_headers))

        # Credentials an LLM request extension chose for this call (see
        # supports_request_overrides). Lazy: importing the extensions package here
        # would be circular.
        from hindsight_api.extensions.llm_request import current_llm_request_overrides

        overrides = current_llm_request_overrides()
        if overrides is not None:
            if overrides.api_key is not None:
                kwargs["api_key"] = overrides.api_key
            if overrides.headers:
                kwargs["extra_headers"] = {**kwargs.get("extra_headers", {}), **overrides.headers}

        # Bedrock service tier: flex (50% cheaper), priority, or reserved
        if self.model.startswith("bedrock/") and self.bedrock_service_tier is not None:
            kwargs["service_tier"] = self.bedrock_service_tier

        return kwargs

    # ── per-model output-tokens cap (shared with Router subclass) ────────────
    # Hindsight's defaults (e.g. retain_max_completion_tokens=64000) target
    # high-capacity models. When a configured deployment supports fewer
    # completion tokens (e.g. gpt-4.1-nano caps at 32768), the call would
    # otherwise be rejected. Cap pre-emptively using LiteLLM's per-model
    # registry so things work out of the box across the supported model set.

    def _cap_max_completion_tokens(self, value: int) -> int:
        cap = self._get_model_output_cap()
        if cap and value > cap:
            logger.debug("capping max_completion_tokens %d -> %d for model %s", value, cap, self.model)
            return cap
        return value

    def _get_model_output_cap(self) -> int | None:
        """Return the configured model's max output tokens, per LiteLLM's registry."""
        try:
            cap = self._litellm.get_max_tokens(self.model)
            return int(cap) if cap else None
        except Exception:
            return None

    # ── hooks for Router-style subclasses ────────────────────────────────────
    # The retry+parse loop in call() is shared by every
    # LiteLLM-backed provider. Subclasses override the small surface below to
    # swap the completion fn (direct vs Router) and rename the deployment that
    # actually answered the request.

    @property
    def _stage_label(self) -> str:
        """Stage breadcrumb label — overridden by subclasses (e.g. ``litellmrouter``)."""
        return "litellm"

    async def _acompletion(self, **kwargs: Any) -> Any:
        """Issue a chat completion. Subclasses override to route via ``litellm.Router``."""
        return await self._litellm.acompletion(**kwargs)

    def caches_marked_prefix(self) -> bool:
        """A Claude model (Bedrock, Vertex, Anthropic) caches up to a ``cache_control`` part,
        which LiteLLM turns into the provider's own marker (a Bedrock ``cachePoint``).

        ``HINDSIGHT_API_LLM_LITELLM_PROMPT_CACHE`` overrides the name check both ways: a Claude model
        behind an ARN or a proxy alias has no "claude" in its name."""
        override = get_config().llm_litellm_prompt_cache
        if override is not None:
            return override
        return "claude" in self.model.lower()

    def _resolve_completion_model(self, response: Any) -> str:
        """
        Return the model name to record in metrics/tracing.

        For Router-backed providers this can differ from ``self.model`` — the Router
        may pick a different deployment than the primary. Default: ``self.model``.
        """
        return self.model

    async def call(
        self,
        messages: list[dict[str, str]],
        response_format: Any | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        scope: str = "memory",
        max_retries: int = 10,
        initial_backoff: float = 1.0,
        max_backoff: float = 60.0,
        skip_validation: bool = False,
        strict_schema: bool = False,
        attempt_context: Callable[[], AbstractAsyncContextManager[None]] | None = None,
    ) -> LLMCallResult:
        start_time = time.perf_counter()

        call_kwargs = self._build_common_kwargs(messages, max_completion_tokens, temperature)

        # Add JSON schema response format if provided
        if response_format is not None and hasattr(response_format, "model_json_schema"):
            schema = strict_json_schema(response_format) if strict_schema else provider_json_schema(response_format)
            schema_name = response_format.__name__ if hasattr(response_format, "__name__") else "response"
            if self.structured_output_in_prompt:
                # A backend that rejects response_format (Bedrock Claude in some regions,
                # #3300) gets the schema in the prompt; the reply is parsed below as usual.
                schema_msg = (
                    f"\n\nYou must respond with valid JSON matching this schema:\n"
                    f"{json.dumps(schema, separators=(',', ':'), ensure_ascii=False)}"
                )
                # A copy: the list is the caller's.
                messages_in = call_kwargs["messages"] = list(call_kwargs["messages"])
                if (
                    messages_in
                    and messages_in[0].get("role") == "system"
                    and isinstance(messages_in[0].get("content"), str)
                ):
                    messages_in[0] = {**messages_in[0], "content": messages_in[0]["content"] + schema_msg}
                else:
                    messages_in.insert(0, {"role": "system", "content": schema_msg.strip()})
            else:
                call_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": schema,
                        "strict": strict_schema,
                    },
                }

        if self.caches_marked_prefix():
            call_kwargs["messages"] = _with_cached_system(call_kwargs["messages"])

        last_exception = None
        # Kept outside the try so the final invalid-JSON log can name it (#5443).
        finish_reason = None

        for attempt in range(max_retries + 1):
            attempt_started = time.perf_counter()
            try:
                async with attempt_context() if attempt_context is not None else nullcontext():
                    set_stage(f"llm.{self._stage_label}.{scope}.attempt={attempt + 1}/{max_retries + 1}")
                    response = await asyncio.wait_for(
                        self._acompletion(**call_kwargs),
                        timeout=self.timeout,
                    )
                # Stash usage before the length check and parse/validate below,
                # which may raise locally even though the provider charged for
                # these tokens (#2387).
                stash_response_usage(_usage_from_litellm_response(response))

                choice = response.choices[0]
                _raise_if_generation_failed(response, choice, provider=self.provider, model=self.model, scope=scope)
                message = choice.message
                content = message.content or native_call_reply(response_format, message.tool_calls) or ""
                finish_reason = choice.finish_reason
                model_name = self._resolve_completion_model(response)

                # A content block is permanent: fail once, don't retry (#6503).
                if finish_reason == "content_filter" and not content:
                    raise ProviderContentPolicyError(
                        f"LiteLLM provider blocked the request ({self.provider}/{self.model}, scope={scope}, "
                        "finish_reason=content_filter); not retrying"
                    )

                # Check for length-limited output
                if finish_reason == "length":
                    raise OutputTooLongError("LiteLLM response was truncated due to token limit")

                if response_format is not None:
                    # Fences are stripped line-based by the shared helper, so a
                    # JSON value that itself contains the text "```json" is no
                    # longer truncated mid-payload (#4819).
                    try:
                        json_data = json.loads(_strip_code_fences(content))
                    except json.JSONDecodeError:
                        if attempt < max_retries:
                            # Prefer a clean re-roll first — a fresh generation
                            # usually beats repairing a malformed one.
                            raise
                        # Retry budget spent: structural repair as a last
                        # resort (#2547/#2544). Raises again if unrecoverable,
                        # which the outer handler surfaces loudly.
                        json_data = parse_llm_json(content)

                    if skip_validation:
                        result = json_data
                    else:
                        result = validate_reply(response_format, json_data)
                else:
                    result = content

                # Extract usage
                response_usage = _usage_from_litellm_response(response)
                input_tokens = response_usage.input_tokens
                output_tokens = response_usage.output_tokens
                thoughts_tokens = response_usage.thoughts_tokens
                total_tokens = input_tokens + output_tokens

                # Record metrics
                duration = time.perf_counter() - start_time
                metrics = get_metrics_collector()
                metrics.record_llm_call(
                    provider=self.provider,
                    model=model_name,
                    scope=scope,
                    duration=duration,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    success=True,
                    cached_input_tokens=response_usage.cached_tokens,
                    thoughts_tokens=thoughts_tokens,
                )

                # Record trace span
                from hindsight_api.tracing import _serialize_for_span, get_span_recorder

                span_recorder = get_span_recorder()
                span_recorder.record_llm_call(
                    provider=self.provider,
                    model=model_name,
                    scope=scope,
                    messages=messages,
                    response_content=_serialize_for_span(result),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    duration=duration,
                    finish_reason=finish_reason,
                    error=None,
                    cached_tokens=response_usage.cached_tokens,
                    thoughts_tokens=thoughts_tokens,
                    served_by=_served_by(response),
                )

                if duration > 10.0:
                    logger.info(
                        f"slow llm call: scope={scope}, model={self.provider}/{model_name}, "
                        f"input_tokens={input_tokens}, output_tokens={output_tokens}, "
                        f"time={duration:.3f}s"
                    )

                token_usage = TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    cached_tokens=response_usage.cached_tokens,
                    thoughts_tokens=thoughts_tokens,
                )
                return LLMCallResult(content=result, usage=token_usage)

            except (OutputTooLongError, ProviderContentPolicyError):
                raise

            except json.JSONDecodeError as e:
                last_exception = e
                if attempt < max_retries:
                    logger.warning("LiteLLM returned invalid JSON, retrying...")
                    backoff = min(initial_backoff * (2**attempt), max_backoff)
                    await asyncio.sleep(backoff)
                    continue
                else:
                    # finish_reason and a content prefix tell a prose reply ("stop",
                    # "No facts found...") apart from truncation or an empty body (#5443).
                    logger.error(
                        f"LiteLLM returned invalid JSON after {max_retries + 1} attempts "
                        f"(finish_reason={finish_reason!r}, content={e.doc[:200]!r})"
                    )
                    raise

            except (TimeoutError, asyncio.TimeoutError, _litellm_timeout_exc()) as e:
                # litellm/httpx don't always honor their own ``timeout=`` (e.g. a connection held
                # open with no token progress), so ``wait_for`` is the hard cap that cancels a hung
                # call regardless — otherwise one straggler pins a worker slot and stalls its gather.
                last_exception = e
                exc_name = type(e).__name__
                if attempt < max_retries:
                    logger.warning(
                        f"LiteLLM call exceeded timeout={self.timeout}s ({exc_name}, scope={scope}), retrying..."
                    )
                    record_retried_attempt(
                        provider=self.provider,
                        model=self.model,
                        scope=scope,
                        messages=messages,
                        error=e,
                        started=attempt_started,
                    )
                    backoff = min(initial_backoff * (2**attempt), max_backoff)
                    await asyncio.sleep(backoff)
                    continue
                logger.error(
                    f"LiteLLM call timed out after {self.timeout}s on {attempt + 1} attempts "
                    f"({exc_name}, scope={scope})"
                )
                raise

            except Exception as e:
                # Diagnostic dump (opt-in) of the exact request behind any 4xx.
                dump_request_on_4xx(scope=scope, provider=self.provider, model=self.model, err=e, request=call_kwargs)

                last_exception = e
                # Retry on the HTTP status LiteLLM maps onto every provider error
                # (``status_code``): 408/409/425/429 and 5xx retry, other 4xx fail fast.
                # This used to search the message for rate/limit/timeout/500/503/...,
                # but the message often omits the status -- Bedrock's transient 503
                # failed on its first attempt -- and a 400 mentioning a "limit" was
                # retried (#5009).
                if attempt < max_retries and _is_retryable(e):
                    if isinstance(e, ProviderResponseError):
                        record_retried_attempt(
                            provider=self.provider,
                            model=self.model,
                            scope=scope,
                            messages=messages,
                            error=e,
                            started=attempt_started,
                        )
                    await asyncio.sleep(jittered_backoff(attempt, initial_backoff, max_backoff))
                    continue

                logger.error(f"LiteLLM API error after {attempt + 1} attempts: {e}")
                raise

        if last_exception:
            raise last_exception
        raise RuntimeError("LiteLLM call failed after all retries")

    async def cleanup(self) -> None:
        """Clean up resources."""
        pass

    def supports_request_overrides(self) -> bool:
        # Decided by the backend LiteLLM routes the model to, not by our provider name:
        # Bedrock, Vertex AI, SageMaker, ... authenticate with cloud credentials and
        # ignore ``api_key``, which would send the call on the server's account. So an
        # allowlist of backends known to read it; an unknown backend refuses.
        if self.provider == "bedrock":
            return False
        try:
            backend = self._litellm.get_llm_provider(self.model, api_base=self.base_url or None)[1]
        except Exception:
            return False
        return backend in _KEYED_LITELLM_BACKENDS

    def supports_attempt_scoped_concurrency(self) -> bool:
        return True
