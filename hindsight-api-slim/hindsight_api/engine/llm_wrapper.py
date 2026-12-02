"""
LLM wrapper for unified configuration across providers.
"""

import copy
import importlib.util
import json
import logging
import re
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Any, TypeVar, Union

from json_repair import repair_json
from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails

from .._cross_loop import CrossLoopSemaphore
from .response_models import LLMCallResult, TokenUsage

# Vertex AI credentials (for LLMProvider to pass to GeminiLLM). Only checked for
# here; google-auth is imported where a key is actually loaded, not on every start.
try:
    VERTEXAI_AVAILABLE = importlib.util.find_spec("google.oauth2") is not None
except ModuleNotFoundError:  # no `google` namespace package at all
    VERTEXAI_AVAILABLE = False

from ..config import (
    ENV_CONSOLIDATION_LLM_MAX_CONCURRENT,
    ENV_MENTAL_MODEL_REFRESH_LLM_MAX_CONCURRENT,
    ENV_REFLECT_LLM_MAX_CONCURRENT,
    ENV_RETAIN_LLM_MAX_CONCURRENT,
    _get_raw_config,
)
from ..provider_auth import is_custom_llm_provider

# Re-exported: this module is where callers have always imported it from.
from ..provider_auth import requires_api_key as requires_api_key
from .cache_affinity import parse_cache_affinity
from .llm_interface import (
    LLM_TOOL_CHOICE_AUTO,
    LLM_TOOL_CHOICE_REQUIRED,
    LLMInterface,
    LLMToolChoice,
    LLMToolChoiceMode,
    PromptCachePrefix,
    ProviderUnavailableError,
)
from .llm_interface import (
    OutputTooLongError as OutputTooLongError,
)
from .llm_transport import configure_http_logging

if TYPE_CHECKING:
    from .multi_llm import MultiLLMProvider
    from .response_models import LLMToolCallResult

logger = logging.getLogger(__name__)

# httpx/httpcore log levels (WARNING by default; raise to DEBUG to see which phase a
# stalled request is stuck in -- see llm_transport.py).
configure_http_logging()

# Global semaphore to limit concurrent LLM requests across all instances.
# Set HINDSIGHT_API_LLM_MAX_CONCURRENT=1 for local LLMs (LM Studio, Ollama).
#
# CrossLoopSemaphore, not asyncio.Semaphore: this is module-level state shared by
# every event loop in the process, and an asyncio.Semaphore binds to whichever loop
# first waits on it — so the first contended LLM call claims it and any other loop
# reaching it then fails. The cap stays process-wide, which is what --workers N
# already implied.
_llm_max_concurrent = _get_raw_config().llm_max_concurrent
_global_llm_semaphore = CrossLoopSemaphore(_llm_max_concurrent)


def _build_per_op_semaphores() -> dict[str, CrossLoopSemaphore]:
    """Build the per-operation semaphore registry from the resolved config.

    Each per-op cap is composed with — not a substitute for — the global cap:
    a call that matches a configured operation must acquire both its per-op
    semaphore and the global semaphore. This lets operators reserve headroom
    in the global pool by capping individual operations (e.g. cap retain at 2
    of 4 global slots so the live chat path always has 2 slots available).

    Operations without a configured env var are absent from the registry and
    therefore only constrained by the global cap.
    """
    config = _get_raw_config()
    semaphores: dict[str, CrossLoopSemaphore] = {}
    for op, env_var, value in (
        ("retain", ENV_RETAIN_LLM_MAX_CONCURRENT, config.retain_llm_max_concurrent),
        ("reflect", ENV_REFLECT_LLM_MAX_CONCURRENT, config.reflect_llm_max_concurrent),
        ("consolidation", ENV_CONSOLIDATION_LLM_MAX_CONCURRENT, config.consolidation_llm_max_concurrent),
        (
            "mental_model_refresh",
            ENV_MENTAL_MODEL_REFRESH_LLM_MAX_CONCURRENT,
            config.mental_model_refresh_llm_max_concurrent,
        ),
    ):
        # None is "unset" (config maps an absent or empty value onto it); the env name is
        # carried alongside purely so the error names the knob the operator actually set.
        if value is None:
            continue
        if value <= 0:
            raise ValueError(f"{env_var} must be a positive integer, got {value!r}")
        semaphores[op] = CrossLoopSemaphore(value)
    return semaphores


_per_op_llm_semaphores: dict[str, CrossLoopSemaphore] = _build_per_op_semaphores()

# Operation labels (and call scopes) of the automatic mental-model refresh: the reflect
# pass itself, its dry run, and the structured delta/retraction ops that follow it.
_MENTAL_MODEL_REFRESH_SCOPES = (
    "refresh_mental_model",
    "dry_run_refresh_mental_model",
    "mental_model_delta_ops",
)


def _scope_to_operation(scope: str) -> str | None:
    """Map a call scope to its per-operation concurrency bucket.

    Returns None for scopes that don't belong to a tracked operation
    (verification probes, bank_mission, memory_think), which then run under the
    global cap only.
    """
    # The background mental-model refresh, its dry run and its delta ops form one
    # bucket, separate from interactive reflect: capping it is how an operator stops
    # the background job from starving the interactive path (issue #4463).
    if scope.startswith(_MENTAL_MODEL_REFRESH_SCOPES):
        return "mental_model_refresh"
    if scope.startswith("retain"):
        return "retain"
    if scope.startswith("reflect"):
        return "reflect"
    if scope.startswith("consolidation"):
        return "consolidation"
    return None


def _semaphores_for_scope(scope: str) -> list[CrossLoopSemaphore]:
    """Return the semaphores a call with the given scope must acquire.

    Always includes the global semaphore; includes the per-op semaphore when one
    is configured for the call's bucket — the refresh bucket when the call runs
    under a refresh operation, otherwise the bucket of its scope.
    """
    from .llm_trace import current_trace_context

    # The refresh runs the reflect agent, whose calls are scoped reflect/
    # reflect_tool_call/final_rewrite/...: classify by the operation the call runs
    # under first, or those calls would land in the interactive reflect bucket (#5027).
    trace_ctx = current_trace_context()
    op = _scope_to_operation(scope)
    if trace_ctx is not None and trace_ctx.operation and trace_ctx.operation.startswith(_MENTAL_MODEL_REFRESH_SCOPES):
        op = "mental_model_refresh"
    per_op = _per_op_llm_semaphores.get(op) if op is not None else None
    if per_op is None:
        return [_global_llm_semaphore]
    # Per-op acquired first so contention queues on the narrower cap before
    # holding a global slot.
    return [per_op, _global_llm_semaphore]


async def _acquire_permits(stack: AsyncExitStack, scope: str) -> None:
    """Enter the scope's concurrency permits on ``stack``, timing the wait.

    The wait is reported to the caller's queue-wait sink (when one is bound) so a
    slow LLM call can be attributed to queueing rather than to the provider --
    the two are otherwise indistinguishable in the reported duration (#3881).
    """
    from ..schema_context import get_current_bank_id, get_current_schema
    from ..worker.background import in_background_task
    from .llm_trace import current_call_metadata, current_trace_context, record_queue_wait
    from .permit_wait import waiting_for_permit

    # Calls from a background worker task yield the next free permit to any waiting
    # live request.
    background = in_background_task()
    # Waiters take turns by tenant, then bank, so one bank's big document does not
    # make every other bank's calls wait behind all of its chunks. Inside a bank, the
    # document closest to done goes first.
    tenant = get_current_schema()
    trace_ctx = current_trace_context()
    bank = (trace_ctx.bank_id if trace_ctx is not None else None) or get_current_bank_id()
    call_meta = current_call_metadata()
    document = call_meta.get("document_id") if call_meta else None
    queue_start = time.monotonic()
    # Queued time is not this operation's work; time limits that opted in exclude it (#6140).
    with waiting_for_permit():
        for sem in _semaphores_for_scope(scope):
            await sem.acquire(background=background, tenant=tenant, bank=bank, document=document)
            stack.callback(sem.release)
    record_queue_wait(time.monotonic() - queue_start)


@asynccontextmanager
async def _attempt_permits(scope: str):
    """Hold configured LLM concurrency permits for one upstream attempt."""
    from ..worker.stage import get_stage, set_stage

    async with AsyncExitStack() as stack:
        await _acquire_permits(stack, scope)
        try:
            yield
        except BaseException:
            # A failed attempt exits here with its permits released while the
            # provider classifies the error and sleeps out its backoff. Suffix
            # the stage so `attempt=N` always means "permits held, request in
            # flight" (#3002); the next attempt re-stamps after re-acquiring.
            # MemoryEngine.on_task_wall_timeout reads this suffix: a refresh cut off
            # during a backoff does not pause automatic refresh (#5561).
            stage = get_stage()
            if stage is not None and not stage.endswith(".backoff"):
                set_stage(f"{stage}.backoff")
            raise


def _request_params(
    *,
    max_completion_tokens: int | None = None,
    temperature: float | None = None,
    scope: str | None = None,
    response_format: Any | None = None,
    tool_choice: LLMToolChoice | None = None,
) -> dict[str, Any] | None:
    """Build the requested-params bag for tracing — only values the caller set.

    Omitting unset values avoids the misleading nulls we used to record (e.g.
    consolidation, which passes no token cap), while surfacing the real cap for
    callers that do set one (e.g. retain's ``retain_max_completion_tokens``).
    """
    params: dict[str, Any] = {}
    if max_completion_tokens is not None:
        params["max_completion_tokens"] = max_completion_tokens
    if temperature is not None:
        params["temperature"] = temperature
    if response_format is not None:
        params["response_schema"] = getattr(response_format, "__name__", None) or "structured"
    if tool_choice is not None and tool_choice.mode is not LLMToolChoiceMode.AUTO:
        params["tool_choice"] = tool_choice.function_name or tool_choice.mode.value
    return params or None


_UNSAFE_TEXT_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


def sanitize_text(text: str | None) -> str | None:
    """
    Sanitize text by removing characters that break downstream systems.

    Removes:
    - ASCII control characters (0x00-0x08, 0x0B-0x0C, 0x0E-0x1F, 0x7F): break
      json.loads and PostgreSQL UTF-8 encoding; tab (0x09), newline (0x0A), and
      carriage return (0x0D) are preserved as they are valid in text and JSON.
    - Unicode surrogates (U+D800-U+DFFF): Invalid in UTF-8, break LLM APIs

    Surrogate characters are used in UTF-16 encoding but cannot be encoded
    in UTF-8. They can appear in Python strings from improperly decoded data
    (e.g., from JavaScript or broken files): a client may serialize a half-emoji
    split at a boundary as a lone ``\\udXXX`` escape. Such input crashes the
    SentenceTransformers/cross-encoder Rust tokenizers and stdout logging, so
    user content is sanitized at the retain/recall/reflect ingress (see issue
    #1875). Control characters commonly appear in LLM output embedded inside
    JSON string values.
    """
    if text is None:
        return None
    if not text:
        return text
    return _UNSAFE_TEXT_RE.sub("", text)


# Back-compat alias: this helper was originally introduced to scrub LLM *output*;
# it now also scrubs user *input* at ingress, hence the broader name.
sanitize_llm_output = sanitize_text


def sanitize_value(value: Any) -> Any:
    """
    Recursively strip UTF-8-hostile characters from every string in a value.

    ``sanitize_text`` guards a single field. This guards a whole structure — the
    text a provider returned, the dict a structured call parsed, the pydantic
    model it validated into, the ``LLMCallResult`` ``call`` hands back, and
    equally a whole client-supplied retain item — so that *every* such boundary
    is covered at one place instead of each consumer remembering to scrub its
    own fields (see issue #3729). It was introduced to scrub LLM output and now
    also scrubs user input at the retain ingress, hence the broad name.

    It matters beyond embeddings. A lone surrogate is legal in a Python ``str``
    but cannot be UTF-8 encoded, so it also breaks the cross-encoder's Rust
    tokenizer at rerank time, asyncpg on the way into a ``text`` column, and
    stdout logging. ``U+0000`` is rejected by ``jsonb`` as well as ``text``, so a
    retain item carrying one aborts the ``async_operations.task_payload`` INSERT
    no matter which of its fields — content, a tag, a nested ``metadata`` value,
    even a metadata *key* — happens to hold it. Sanitizing where the text enters
    the process means the downstream stages never have to care which field it
    landed in.

    Only strings are touched; ints, floats, datetimes and the like pass through
    as-is. Every container returns the *same object* when nothing inside it
    changed, so the overwhelmingly common clean response is not copied and
    object identity (a validated response model, an enum member) survives
    untouched.
    """
    if isinstance(value, str):
        # A str subclass (a StrEnum member, say) comes back as itself unless it
        # actually carries a hostile character — at which point a plain str is the
        # only safe answer, and the alternative was a crash.
        cleaned = _UNSAFE_TEXT_RE.sub("", value)
        return cleaned if cleaned != value else value

    if isinstance(value, BaseModel):
        updates = {}
        for name, field_value in value.__dict__.items():
            cleaned = sanitize_value(field_value)
            if cleaned is not field_value:
                updates[name] = cleaned
        # ``model_copy`` skips validation, which is what we want: the values are
        # already sanitized, and re-validating could reject a model the provider
        # built with ``model_construct``.
        return value.model_copy(update=updates) if updates else value

    if isinstance(value, dict):
        cleaned_dict = {}
        changed = False
        for key, item in value.items():
            # Keys are sanitized too: a surrogate in a key is just as fatal once
            # the dict is rendered to text or bound to a query parameter.
            cleaned_key = sanitize_value(key)
            cleaned_item = sanitize_value(item)
            changed = changed or cleaned_key is not key or cleaned_item is not item
            cleaned_dict[cleaned_key] = cleaned_item
        return cleaned_dict if changed else value

    # ``call`` returns an ``LLMCallResult`` now, handled by the BaseModel branch
    # above; ``tuple`` stays because a parsed JSON payload can nest either.
    if isinstance(value, (list, tuple)):
        cleaned_items = [sanitize_value(item) for item in value]
        if all(cleaned is original for cleaned, original in zip(cleaned_items, value)):
            return value
        return cleaned_items if isinstance(value, list) else tuple(cleaned_items)

    return value


# ``OutputTooLongError`` is re-exported from ``llm_interface`` (the canonical
# definition the providers raise) so that ``fact_extraction`` and ``multi_llm``,
# which import it from here, catch/inspect the very same class. Do NOT redefine
# it locally: a shadow class silently breaks ``except OutputTooLongError`` on the
# real provider path (see issue #3172).


_JSON_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}


def _escape_control_chars_in_json(text: str) -> str:
    """Make raw control characters inside JSON string values parseable.

    ``json.loads`` rejects an unescaped control character in a string. Models
    hit this whenever they write a multi-line value (a markdown table, a list,
    a code fence) without escaping the line breaks.

    A line break, tab or form feed inside a string is *content*: it is escaped
    so it survives. Blanking it out instead welds a markdown table onto one
    line, and the damage is invisible downstream (#3361). Every other control
    character carries no meaning in text, so it keeps the historical treatment
    of becoming a space.

    The scan tracks string state because only characters inside a string need
    escaping; the same byte between tokens is junk either way.
    """
    out: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if in_string and escape:
            escape = False
            out.append(ch)
            continue
        if in_string and ch == "\\":
            escape = True
            out.append(ch)
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string and ch in _JSON_CONTROL_ESCAPES:
            out.append(_JSON_CONTROL_ESCAPES[ch])
            continue
        if ch <= "\x1f" or ch == "\x7f":
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def parse_llm_json(raw: str) -> Any:
    """
    Robustly parse JSON returned by an LLM.

    Handles common LLM output quirks:
    1. Markdown code fences (```json ... ```) — strip them before parsing.
    2. Embedded control characters (\\x00-\\x1f, \\x7f) — escape the ones inside
       string values (so a raw newline stays a line break), drop the ones
       between tokens, and retry if the initial parse fails.
    3. Structural malformation (trailing commas, unterminated strings, single
       quotes, invalid ``\\escape`` sequences) — repaired as a last resort via
       ``json_repair`` (#2547/#2544).

    The repair pass is purely *structural*: it fixes JSON that ``json.loads``
    cannot parse at all. It deliberately does NOT touch content semantics —
    degenerate-but-valid JSON (repetition loops or leaked scaffolding inside
    string values) parses fine here and is out of scope for this helper.

    Every successful parse is passed through ``sanitize_value``. Decoding is
    where an un-encodable surrogate is *born*: a model that writes ``"\\ud83d"``
    emits six harmless ASCII characters, and only ``json.loads`` turns them into a
    lone surrogate no downstream stage can UTF-8 encode (#3729). Scrubbing the raw
    text beforehand cannot see it; scrubbing the parsed object can.

    Args:
        raw: Raw text returned by the LLM.

    Returns:
        Parsed Python object (dict, list, etc.), with model-authored strings
        scrubbed of surrogates and control characters.

    Raises:
        json.JSONDecodeError: If the text cannot be parsed even after cleanup
            and structural repair (e.g. repair yields an empty result).
    """
    text = raw.strip()

    # Strip markdown code fences (some models wrap JSON in ```json ... ```)
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        return sanitize_value(json.loads(text))
    except json.JSONDecodeError:
        # Some models (e.g. Gemini) embed raw control characters inside JSON
        # string values. Escape them rather than blank them out: a raw newline
        # in a string is the model writing a real line break, and replacing it
        # with a space silently welds a markdown table or list onto one line
        # (#3361). Control characters *outside* a string are noise and are
        # dropped, since nothing meaningful can sit between JSON tokens.
        cleaned = _escape_control_chars_in_json(text)

    try:
        return sanitize_value(json.loads(cleaned))
    except json.JSONDecodeError:
        # Last resort: structural repair of malformed JSON. ``repair_json`` never
        # raises — unrecoverable input yields an empty result ("" / {} / []). Keep
        # failing loudly in that case rather than let an empty object masquerade
        # as a successful parse: callers (retry ladders, the #1833 fail-loud path)
        # rely on JSONDecodeError to retry or surface the failure.
        #
        # Repair the text as the model wrote it, not ``cleaned``. The escaping pass
        # tracks string state by counting quotes, so one unescaped quote inside a
        # value (Gemma 4: ``"... `cmd".",``) flips it, and every newline between
        # later fields is escaped as if it were string content. The repair then sees
        # one long string and returns the first fact plus a list of fragments, which
        # retain drops as malformed (#6729). ``repair_json`` handles raw control
        # characters on its own, and ``sanitize_value`` scrubs what it keeps.
        repaired = repair_json(text, return_objects=True)
        if not repaired:
            raise
        return sanitize_value(repaired)


ModelT = TypeVar("ModelT", bound=BaseModel)
#: Pydantic error types for "wanted an array or object here".
_CONTAINER_ERRORS = frozenset({"list_type", "dict_type", "model_type", "model_attributes_type", "tuple_type"})


def validate_reply(model: type[ModelT], data: Any) -> ModelT:
    """``model.model_validate(data)``, after decoding any array or object field the model sent as a JSON string.

    Claude Haiku 5.5 on Bedrock opens a string where an array or object belongs and writes the
    rest of the reply inside it: ``{"facts": "[{...}], \\"deletes\\": []}"}`` (#7075, and the same
    habit as reflect's ``call``, #6956). Pydantic names each field that wanted an array or object and
    got a string; only those are decoded, so a real string field is never touched. The string is read
    as the rest of its parent object first, which gives back the siblings it swallowed (``deletes``
    above); failing that, as one value with whatever trails it ignored. Anything else still raises.
    """
    copied = False
    while True:
        try:
            return model.model_validate(data)
        except ValidationError as exc:
            errors = [e for e in exc.errors() if e["type"] in _CONTAINER_ERRORS]
            if not errors:
                raise
            if not copied:  # decoded in place, so never on the caller's reply
                data, copied = copy.deepcopy(data), True
            decoded = [".".join(map(str, e["loc"])) for e in errors if _decode_stringified(data, e)]
            if not decoded:
                raise
            logger.info(f"[{model.__name__}] decoded field(s) the model sent as a JSON string: {', '.join(decoded)}")


def _decode_stringified(data: Any, error: ErrorDetails) -> bool:
    """Decode, in place, the string a validation error points at. True when it changed ``data``."""
    *path, key = error["loc"] or (None,)
    parent = data
    for step in path:
        try:
            parent = parent[step]
        except (KeyError, IndexError, TypeError):
            return False
    if not isinstance(parent, dict | list) or isinstance(parent, list) and not isinstance(key, int):
        return False
    try:
        value = parent[key]
    except (KeyError, IndexError, TypeError):
        return False
    if not isinstance(value, str):
        return False
    decoder = json.JSONDecoder()
    if isinstance(parent, dict) and isinstance(key, str):
        try:
            rest, _ = decoder.raw_decode("{" + json.dumps(key) + ": " + value.strip())
        except json.JSONDecodeError:
            pass
        else:
            parent[key] = rest[key]
            for sibling, v in rest.items():
                parent.setdefault(sibling, v)
            return True
    try:
        decoded, _ = decoder.raw_decode(value.strip())
    except json.JSONDecodeError:
        return False
    if not isinstance(decoded, dict | list):
        return False
    parent[key] = decoded
    return True


def reask_messages(messages: list[dict[str, Any]], reply: Any, correction: str) -> list[dict[str, Any]]:
    """The request again, plus the refused reply and what was wrong with it: one re-ask.

    Every structured call that re-asks after a bad reply (retain, consolidation, the
    mental-model delta) goes through here. At a fixed low temperature an identical prompt
    returns the identical bad reply (#3421), so the re-ask must change the input: it quotes
    the reply and the errors. It appends and never rewrites, so the original request stays a
    byte-identical prefix and the provider's prompt cache still covers it.

    The reply goes back as text. A provider parses the body when the call set a
    ``response_format`` (a dict under ``skip_validation``, a model otherwise), and a strict
    request validator refuses anything but a string as ``content`` with a 422 (#4965).
    Serialized, not stringified, so the model reads back the JSON it wrote.
    """
    if isinstance(reply, BaseModel):
        text = reply.model_dump_json()
    elif isinstance(reply, dict | list):
        text = json.dumps(reply, ensure_ascii=False, default=str)
    else:
        text = "" if reply is None else str(reply)
    return [*messages, {"role": "assistant", "content": text}, {"role": "user", "content": correction}]


def _validate_ollama_num_ctx(value: Any) -> int | None:
    """Validate a native Ollama context-window override."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"ollama_num_ctx must be a positive integer, got {value!r}")
    if value < 1:
        raise ValueError(f"ollama_num_ctx must be >= 1, got {value}")
    return value


def _create_custom_llm_provider(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str | None,
    timeout: float | None,
    extra_body: dict[str, Any] | None,
    default_headers: dict[str, str] | None,
) -> LLMInterface:
    """Build the operator's own provider named by ``provider`` (``package.module:ClassName``).

    The class must subclass ``LLMInterface``. It is constructed with keyword arguments
    only: the ``LLMInterface.__init__`` ones plus ``extra_body`` and ``default_headers``,
    so a subclass of ``OpenAICompatibleLLM`` takes them as-is and a direct
    ``LLMInterface`` subclass receives the last two in ``**kwargs``.
    """
    # Lazy: the extensions package imports the engine.
    from ..extensions.loader import ExtensionLoadError, resolve_class_path

    try:
        provider_class = resolve_class_path(provider, LLMInterface)
    except ExtensionLoadError as e:
        raise ValueError(f"Cannot load custom LLM provider {provider!r}: {e}") from e
    return provider_class(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
        extra_body=extra_body,
        default_headers=default_headers,
    )


def create_llm_provider(
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str | None,
    groq_service_tier: str | None = None,
    openai_service_tier: str | None = None,
    bedrock_service_tier: str | None = None,
    extra_body: dict[str, Any] | None = None,
    default_headers: dict[str, str] | None = None,
    vertexai_project_id: str | None = None,
    vertexai_region: str | None = None,
    vertexai_credentials: Any = None,
    gemini_safety_settings: list | None = None,
    prompt_cache_enabled: bool = False,
    litellmrouter_config: dict[str, Any] | None = None,
    gemini_service_tier: str | None = None,
    timeout: float | None = None,
    ollama_num_ctx: int | None = None,
    cache_affinity: str | None = None,
    structured_output_in_prompt: bool = False,
    # Appended rather than inserted: some callers still pass the older settings
    # positionally (guarded by the positional-compatibility tests in
    # tests/test_llm_wrapper.py), so a parameter added mid-list silently steals
    # another one's slot. New parameters go at the end.
    codex_home: str | None = None,
) -> Any:  # Returns LLMInterface
    """
    Factory function to create the appropriate LLM provider implementation.

    Args:
        provider: Provider name ("openai", "groq", "ollama", "gemini", "anthropic", etc.).
        api_key: API key (may be None for local providers or OAuth providers).
        base_url: Base URL for the API.
        model: Model name.
        reasoning_effort: Reasoning effort level for supported providers, or None when
            the operator configured none (providers then fall back to the default level
            and may skip the parameter entirely).
        groq_service_tier: Groq service tier (for Groq provider) - "on_demand", "flex", or "auto".
        openai_service_tier: OpenAI service tier (for OpenAI provider) - None (default) or "flex" (50% cheaper).
        bedrock_service_tier: Bedrock service tier (for Bedrock provider) - None (default), "flex", "priority", or "reserved".
        gemini_service_tier: Gemini service tier (for Gemini provider) - None (default) or "flex" (50% cheaper).
        ollama_num_ctx: Native Ollama context window override. None lets Ollama use the
            model/server default.
        extra_body: Extra request-body params merged into the provider's native
            call. Threaded into OpenAI-compatible, Fireworks, Anthropic, Gemini/
            VertexAI and LiteLLM providers (each merges them in its own parameter
            space). Keys must use each provider's native names (e.g. ``max_tokens``
            for OpenAI/Anthropic vs ``max_output_tokens`` for Gemini).
        default_headers: Custom headers passed to provider SDK clients (used by operators
            routing through proxies / request-tracing middleware). Wired into the Anthropic
            provider, the ``OpenAICompatibleLLM`` branch, ``fireworks``, ``nous`` and the
            Responses API (SDK ``default_headers``), and into the LiteLLM-backed providers —
            ``litellm``, ``litellmrouter`` and ``bedrock`` — as the LiteLLM ``extra_headers``
            completion kwarg; other providers may opt in as needed.
        cache_affinity: Backend prompt-cache pinning mode, forwarded to the
            ``OpenAICompatibleLLM`` branch, ``fireworks`` and ``nous`` (all three share the
            OpenAI-compatible wire format): "none" (default), "xai_conv_id",
            "openai_prompt_cache_key", or "auto". Providers on other branches do their own
            cache work or none at all. See ``engine/cache_affinity.py``.
        structured_output_in_prompt: Give the LiteLLM-backed providers (``litellm``,
            ``litellmrouter``, ``bedrock``) the structured-output schema in the prompt
            instead of ``response_format``. For backends that reject the response_format
            route — see ``HINDSIGHT_API_LLM_STRUCTURED_OUTPUT_IN_PROMPT``. Other
            providers ignore it.
        vertexai_project_id: Vertex AI project ID (for VertexAI provider).
        vertexai_region: Vertex AI region (for VertexAI provider).
        vertexai_credentials: Vertex AI credentials object (for VertexAI provider).
        timeout: Per-request LLM timeout in seconds (resolved by the caller from the
            per-operation/global config). Threaded into the providers that honour a
            configurable request timeout (LiteLLM, LiteLLM Router, OpenAI-compatible,
            Nous). ``None`` lets each provider fall back to its own default
            (``HINDSIGHT_API_LLM_TIMEOUT`` / ``DEFAULT_LLM_TIMEOUT`` for those four;
            Anthropic and Gemini keep their provider-specific defaults).
        codex_home: Codex credentials directory (for the openai-codex provider); overrides
            the process-wide ``CODEX_HOME``.

    Returns:
        LLMInterface implementation for the specified provider.
    """
    ollama_num_ctx = _validate_ollama_num_ctx(ollama_num_ctx)

    # Each provider (and its SDK) loads only when chosen; see providers/__init__.py.
    from . import providers

    if is_custom_llm_provider(provider):
        return _create_custom_llm_provider(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
            extra_body=extra_body,
            default_headers=default_headers,
        )

    provider_lower = provider.lower()
    if provider_lower == "gemini":
        from ..config import parse_gemini_service_tier

        gemini_service_tier = parse_gemini_service_tier(gemini_service_tier)
    else:
        gemini_service_tier = None

    if provider_lower == "openai-codex":
        return providers.CodexLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            codex_home=codex_home,
            timeout=timeout,
        )

    elif provider_lower == "cursor":
        return providers.CursorLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )

    elif provider_lower == "antigravity":
        return providers.AntigravityLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )

    elif provider_lower == "claude-code":
        return providers.ClaudeCodeLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
        )

    elif provider_lower == "github-copilot":
        return providers.GitHubCopilotLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )

    elif provider_lower == "mock":
        return providers.MockLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
        )

    elif provider_lower == "none":
        return providers.NoneLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
        )

    elif provider_lower in ("gemini", "vertexai"):
        return providers.GeminiLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
            vertexai_project_id=vertexai_project_id,
            vertexai_region=vertexai_region,
            vertexai_credentials=vertexai_credentials,
            gemini_safety_settings=gemini_safety_settings,
            gemini_service_tier=gemini_service_tier,
            prompt_cache_enabled=prompt_cache_enabled,
            extra_body=extra_body,
        )

    elif provider_lower == "anthropic":
        return providers.AnthropicLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            default_headers=default_headers,
            extra_body=extra_body,
            timeout=timeout,
        )

    elif provider_lower == "litellm":
        return providers.LiteLLMLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            default_headers=default_headers,
            timeout=timeout,
            structured_output_in_prompt=structured_output_in_prompt,
        )

    elif provider_lower == "litellmrouter":
        if not litellmrouter_config:
            raise ValueError(
                "Provider 'litellmrouter' requires a config object. "
                "Set HINDSIGHT_API_LLM_LITELLMROUTER_CONFIG (or the per-op variant) "
                "to a JSON object accepted by litellm.Router. "
                "See https://docs.litellm.ai/docs/routing."
            )
        return providers.LiteLLMRouterLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            config=litellmrouter_config,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            default_headers=default_headers,
            timeout=timeout,
            structured_output_in_prompt=structured_output_in_prompt,
        )

    elif provider_lower == "bedrock":
        # Bedrock is a first-class alias backed by LiteLLM with auto-prefixed model names
        bedrock_model = model if model.startswith("bedrock/") else f"bedrock/{model}"
        return providers.LiteLLMLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=bedrock_model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            default_headers=default_headers,
            bedrock_service_tier=bedrock_service_tier,
            timeout=timeout,
            structured_output_in_prompt=structured_output_in_prompt,
        )

    elif provider_lower == "llamacpp":
        from ..config import get_config

        config = get_config()
        return providers.LlamaCppLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            timeout=timeout,
            model_path=config.llamacpp_model_path,
            gpu_layers=config.llamacpp_gpu_layers,
            context_size=config.llamacpp_context_size,
            chat_format=config.llamacpp_chat_format,
            no_grammar=config.llamacpp_no_grammar,
            extra_args=config.llamacpp_extra_args,
        )

    elif provider_lower == "fireworks":
        # Fireworks online inference is OpenAI-compatible; FireworksLLM adds the
        # native (non-OpenAI) batch API on top. The existing LiteLLM
        # ``fireworks_ai/...`` online path (provider="litellm") is untouched.
        return providers.FireworksLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            default_headers=default_headers,
            cache_affinity=cache_affinity,
            timeout=timeout,
        )

    elif provider_lower == "nous":
        # Nous Portal is OpenAI-compatible on the wire; NousLLM adds rotating
        # inference:invoke JWT auth read natively from ~/.hermes/auth.json
        # (no static api_key, no hermes_cli dependency — same shape as Codex).
        # default_headers/cache_affinity ride NousLLM's **kwargs passthrough to
        # OpenAICompatibleLLM.__init__ unchanged (see NousLLM.__init__).
        from hindsight_api.engine.providers.nous_llm import NousLLM

        return NousLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            default_headers=default_headers,
            cache_affinity=cache_affinity,
            timeout=timeout,
        )

    elif provider_lower == "xai-oauth":
        # SuperGrok subscription lane: api.x.ai spoken plainly, but the
        # credential is a device-code OAuth grant with proactive/reactive
        # refresh over a shared on-disk store, and xAI's 403 shapes need their
        # own classification — neither fits the OpenAI SDK client, hence its
        # own provider.
        from hindsight_api.engine.providers.xai_oauth_llm import XaiOAuthLLM

        return XaiOAuthLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )

    elif provider_lower == "chatgpt":
        # The public Responses API billed to a ChatGPT plan through OpenAI's
        # Sign in with ChatGPT flow (credentials from `hindsight-admin chatgpt login`).
        from hindsight_api.engine.providers.chatgpt_llm import ChatGPTLLM

        return ChatGPTLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            timeout=timeout,
        )

    elif provider_lower == "openai-responses":
        # OpenAI Responses API (/v1/responses). Unlike chat/completions, it
        # supports reasoning + function tools together, so reflect's tool loop
        # can run with a real reasoning_effort. See OpenAIResponsesLLM.
        return providers.OpenAIResponsesLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            openai_service_tier=openai_service_tier,
            extra_body=extra_body,
            default_headers=default_headers,
            timeout=timeout,
        )

    elif provider_lower in (
        "openai",
        "groq",
        "ollama",
        "ollama-cloud",
        "lmstudio",
        "minimax",
        "deepseek",
        "volcano",
        "openrouter",
        "requesty",
        "zai",
        "opencode-go",
        "atlas",
        "meta",
    ):
        return providers.OpenAICompatibleLLM(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
            groq_service_tier=groq_service_tier,
            openai_service_tier=openai_service_tier,
            extra_body=extra_body,
            default_headers=default_headers,
            cache_affinity=cache_affinity,
            ollama_num_ctx=ollama_num_ctx,
            timeout=timeout,
        )

    else:
        raise ValueError(f"Unknown provider: {provider}")


class LLMProvider:
    """
    Unified LLM provider.

    Supports OpenAI, Groq, Ollama (OpenAI-compatible), and Gemini.
    """

    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
        reasoning_effort: str | None = None,
        groq_service_tier: str | None = None,
        openai_service_tier: str | None = None,
        bedrock_service_tier: str | None = None,
        gemini_safety_settings: list | None = None,
        prompt_cache_enabled: bool = False,
        extra_body: dict[str, Any] | None = None,
        default_headers: dict[str, str] | None = None,
        litellmrouter_config: dict[str, Any] | None = None,
        gemini_service_tier: str | None = None,
        vertexai_project_id: str | None = None,
        vertexai_region: str | None = None,
        vertexai_service_account_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        initial_backoff: float | None = None,
        max_backoff: float | None = None,
        ollama_num_ctx: int | None = None,
        cache_affinity: str | None = None,
        structured_output_in_prompt: bool = False,
        # Appended rather than inserted — see the note on ``create_llm_provider``:
        # callers that pass these positionally would otherwise have one argument
        # land in the wrong slot.
        codex_home: str | None = None,
    ):
        """
        Initialize LLM provider.

        Args:
            provider: Provider name ("openai", "groq", "ollama", "gemini", "anthropic", "lmstudio").
            api_key: API key.
            base_url: Base URL for the API.
            model: Model name.
            reasoning_effort: Reasoning effort level for supported providers, or None
                when the operator configured none.
            groq_service_tier: Groq service tier ("on_demand", "flex", "auto") - from config.
            openai_service_tier: OpenAI service tier (None or "flex") - from config.
            bedrock_service_tier: Bedrock service tier (None, "flex", "priority", "reserved") - from config.
            gemini_service_tier: Gemini service tier (None or "flex") - from config.
            ollama_num_ctx: Native Ollama context window override. ``None`` lets Ollama
                use the model/server default.
            gemini_safety_settings: Safety settings for Gemini/VertexAI providers.
            extra_body: Extra request-body params merged into the provider's native call
                (OpenAI-compatible, Fireworks, Anthropic, Gemini/VertexAI, LiteLLM).
            default_headers: Custom headers passed as ``default_headers`` to provider SDK clients.
                Used by operators routing through proxies / request-tracing middleware.
            cache_affinity: Backend prompt-cache pinning mode for the OpenAI-compatible and
                Fireworks providers ("none", "xai_conv_id", "openai_prompt_cache_key",
                "auto"). Validated here for every provider so a typo never fails silently;
                providers on other factory branches ignore it. Used verbatim — callers
                resolve the per-operation/global fallback.
            litellmrouter_config: Provider-specific config for ``provider="litellmrouter"``.
                JSON object passed verbatim to ``litellm.Router(**config)`` — see
                https://docs.litellm.ai/docs/routing. Ignored unless ``provider == "litellmrouter"``.
            vertexai_project_id: Vertex AI project ID for ``provider="vertexai"`` (required for
                that provider).
            vertexai_region: Vertex AI region for ``provider="vertexai"`` (defaults to
                ``"us-central1"`` when ``None``).
            vertexai_service_account_key: Path to a Vertex AI service-account key file for
                ``provider="vertexai"`` (uses ADC when ``None``).
            timeout: Per-request LLM timeout in seconds. Resolved by the caller from the
                per-operation/global config (``retain_llm_timeout`` falling back to
                ``llm_timeout``, etc.). ``None`` lets each provider apply its own default.
            max_retries: Default retry-attempt budget for ``call`` / ``call_with_tools``
                when the per-call argument is omitted. Resolved by the caller from the
                per-operation/global config (``reflect_llm_max_retries`` falling back to
                ``llm_max_retries``, etc.). ``None`` keeps each method's own fallback.
            initial_backoff: Default initial retry backoff (seconds), same resolution as
                ``max_retries``. ``None`` keeps each method's own fallback.
            max_backoff: Default maximum retry backoff (seconds), same resolution as
                ``max_retries``. ``None`` keeps each method's own fallback.
            structured_output_in_prompt: The structured-output schema in the prompt
                instead of ``response_format``, for the LiteLLM-backed providers - from
                config (``HINDSIGHT_API_LLM_STRUCTURED_OUTPUT_IN_PROMPT``).
            codex_home: Codex credentials directory for ``provider="openai-codex"`` — the
                directory holding the ``auth.json`` this provider authenticates with. ``None``
                uses the process-wide ``CODEX_HOME`` (else ``~/.codex``). Set it per member of a
                multi-LLM chain to run two independently authorized ChatGPT profiles, so that
                failover away from a rate-limited profile actually reaches a different account.

        This constructor uses every argument as passed and does not read global
        ``HindsightConfig``: resolving the server-level default for a ``None`` argument is the
        caller's responsibility (see ``MemoryEngine``'s per-op builds, ``_member_to_llm``, and
        ``LLMProvider.from_env``). Keeping it config-free makes a provider's effective settings a
        pure function of its arguments — which is what lets each member of a multi-LLM chain be
        configured independently.
        """
        # A custom provider is a class path, and class names are case-sensitive.
        self.provider = provider if is_custom_llm_provider(provider) else provider.lower()
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.reasoning_effort = reasoning_effort
        # Per-request timeout (seconds). Used verbatim — the caller resolves the
        # per-operation/global fallback. ``None`` defers to the provider default.
        self.timeout = timeout
        # Default retry policy for call()/call_with_tools(). The caller resolves the
        # per-operation/global fallback; ``None`` keeps each method's own fallback so
        # providers built without a resolved config (from_env, tests) are unchanged.
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.litellmrouter_config = litellmrouter_config
        # Codex credentials directory (openai-codex only). Used verbatim — the caller
        # resolves the server-level default, like the fields around it.
        self.codex_home = codex_home
        # Service tiers from hierarchical config (not env vars)
        self.groq_service_tier = groq_service_tier
        self.openai_service_tier = openai_service_tier
        self.bedrock_service_tier = bedrock_service_tier
        self.gemini_service_tier = gemini_service_tier
        # Structured-output transport for the LiteLLM-backed providers. Used verbatim —
        # the caller resolves the server-level default, like the fields above.
        self.structured_output_in_prompt = structured_output_in_prompt
        self.ollama_num_ctx = _validate_ollama_num_ctx(ollama_num_ctx)
        # Gemini safety settings (instance default; can be overridden per-request via context var)
        self.gemini_safety_settings = gemini_safety_settings
        # Gemini prompt caching: when True, retain extraction (and any future
        # caller that opts in) will reuse a CachedContent prefix to cut
        # input-token cost. Off by default so the change is observable behind
        # a flip rather than a silent behaviour change on upgrade.
        self.prompt_cache_enabled = prompt_cache_enabled
        # Extra body params for OpenAI-compatible providers (e.g. chat_template_kwargs)
        self.extra_body = extra_body
        # Default headers passed to provider SDK clients (e.g. proxy auth, request tracing).
        # Used verbatim — callers resolve the global fallback (see _member_to_llm /
        # the per-op builds in MemoryEngine, and LLMProvider.from_env).
        self.default_headers = default_headers
        # Backend prompt-cache pinning mode. Validated here rather than only at the
        # provider so a typo fails for every provider, not just the ones that act on
        # it — the setting has no visible effect in the response, so a silent
        # fallback to "none" would be indistinguishable from it working.
        self.cache_affinity = parse_cache_affinity(cache_affinity).value

        # Validate provider
        valid_providers = [
            "openai",
            "openai-responses",
            "groq",
            "ollama",
            "ollama-cloud",
            "gemini",
            "anthropic",
            "lmstudio",
            "llamacpp",
            "vertexai",
            "openai-codex",
            "chatgpt",
            "claude-code",
            "cursor",
            "antigravity",
            "github-copilot",
            "mock",
            "none",
            "minimax",
            "deepseek",
            "litellm",
            "litellmrouter",
            "bedrock",
            "volcano",
            "openrouter",
            "requesty",
            "zai",
            "opencode-go",
            "atlas",
            "fireworks",
            "nous",
            "xai-oauth",
            "meta",
        ]
        if self.provider not in valid_providers and not is_custom_llm_provider(self.provider):
            raise ValueError(
                f"Invalid LLM provider: {self.provider}. Must be one of: {', '.join(valid_providers)}, "
                "or package.module:ClassName for a custom provider."
            )

        # Set default base URLs
        if not self.base_url:
            if self.provider == "groq":
                self.base_url = "https://api.groq.com/openai/v1"
            elif self.provider == "ollama":
                self.base_url = "http://localhost:11434/v1"
            elif self.provider == "ollama-cloud":
                self.base_url = "https://ollama.com/v1"
            elif self.provider == "lmstudio":
                self.base_url = "http://localhost:1234/v1"
            elif self.provider == "minimax":
                self.base_url = "https://api.minimax.io/v1"
            elif self.provider == "deepseek":
                self.base_url = "https://api.deepseek.com"
            elif self.provider == "openrouter":
                self.base_url = "https://openrouter.ai/api/v1"
            elif self.provider == "requesty":
                self.base_url = "https://router.requesty.ai/v1"
            elif self.provider == "zai":
                self.base_url = "https://api.z.ai/api/coding/paas/v4"
            elif self.provider == "opencode-go":
                self.base_url = "https://opencode.ai/zen/go/v1"
            elif self.provider == "atlas":
                self.base_url = "https://api.atlascloud.ai/v1"
            elif self.provider == "meta":
                self.base_url = "https://api.meta.ai/v1"
            elif self.provider == "nous":
                self.base_url = "https://inference-api.nousresearch.com/v1"

        # Prepare Vertex AI config (if applicable). Values are used as passed; the
        # caller resolves the global-config fallback (MemoryEngine builds /
        # _member_to_llm / from_env). The region keeps a constant default here.
        vertexai_credentials = None

        if self.provider == "vertexai":
            if not vertexai_project_id:
                raise ValueError(
                    "HINDSIGHT_API_LLM_VERTEXAI_PROJECT_ID is required for Vertex AI provider. "
                    "Set it to your GCP project ID."
                )

            vertexai_region = vertexai_region or "us-central1"
            service_account_key = vertexai_service_account_key

            # Load explicit service account credentials if provided
            if service_account_key:
                if not VERTEXAI_AVAILABLE:
                    raise ValueError(
                        "Vertex AI service account auth requires 'google-auth' package. "
                        "Install with: pip install google-auth"
                    )
                from google.oauth2 import service_account

                vertexai_credentials = service_account.Credentials.from_service_account_file(
                    service_account_key,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
                logger.info(f"Vertex AI: Using service account key: {service_account_key}")

            # Strip google/ prefix from model name — native SDK uses bare names
            if self.model.startswith("google/"):
                self.model = self.model[len("google/") :]

            logger.info(
                f"Vertex AI: project={vertexai_project_id}, region={vertexai_region}, "
                f"model={self.model}, auth={'service_account' if service_account_key else 'ADC'}"
            )

        # Normalize the Gemini service tier (pure: maps/validates the passed value,
        # no global config read). Non-Gemini providers never carry a tier. The
        # server-level default is resolved by the caller, like the other fields.
        if self.provider == "gemini":
            from ..config import parse_gemini_service_tier

            self.gemini_service_tier = parse_gemini_service_tier(self.gemini_service_tier)
        else:
            self.gemini_service_tier = None

        # gemini_safety_settings / prompt_cache_enabled / litellmrouter_config are
        # used as passed — the caller resolves the global-config fallback. Providers
        # that don't support prompt caching ignore the flag.
        router_config: dict[str, Any] | None = self.litellmrouter_config

        # Create provider implementation using factory
        try:
            self._provider_impl = create_llm_provider(
                provider=self.provider,
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                groq_service_tier=self.groq_service_tier,
                openai_service_tier=self.openai_service_tier,
                bedrock_service_tier=self.bedrock_service_tier,
                gemini_service_tier=self.gemini_service_tier,
                codex_home=self.codex_home,
                extra_body=self.extra_body,
                default_headers=self.default_headers,
                vertexai_project_id=vertexai_project_id,
                vertexai_region=vertexai_region,
                vertexai_credentials=vertexai_credentials,
                gemini_safety_settings=self.gemini_safety_settings,
                prompt_cache_enabled=self.prompt_cache_enabled,
                litellmrouter_config=router_config,
                ollama_num_ctx=self.ollama_num_ctx,
                timeout=self.timeout,
                cache_affinity=self.cache_affinity,
                structured_output_in_prompt=self.structured_output_in_prompt,
            )
        except ProviderUnavailableError as e:
            from .providers.none_llm import UnavailableLLM

            # A missing or revoked sign-in must not stop the server: build a member
            # that fails every call instead, so a failover chain moves on to its next
            # member and recall keeps working (#6095). Bad configuration still raises.
            logger.warning(
                "LLM %s/%s is unavailable and will fail every call until it is fixed and the server restarted: %s",
                self.provider,
                self.model,
                e,
            )
            self._provider_impl = UnavailableLLM(
                e,
                provider=self.provider,
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
            )

        # Backward compatibility: Keep mock provider properties
        self._mock_calls: list[dict] = []
        self._mock_response: Any = None

    @property
    def _client(self) -> Any:
        """
        Get the OpenAI client for OpenAI-compatible providers.

        This property provides backward compatibility for code that directly accesses
        the _client attribute (e.g., benchmarks, memory_engine).

        Returns:
            AsyncOpenAI client instance for OpenAI-compatible providers, or None for other providers.
        """
        from .providers.openai_compatible_llm import OpenAICompatibleLLM

        if isinstance(self._provider_impl, OpenAICompatibleLLM):
            return self._provider_impl._client
        return None

    @property
    def _gemini_client(self) -> Any:
        """
        Get the Gemini client for Gemini/VertexAI providers.

        This property provides backward compatibility for code that directly accesses
        the _gemini_client attribute.

        Returns:
            genai.Client instance for Gemini/VertexAI providers, or None for other providers.
        """
        from .providers.gemini_llm import GeminiLLM

        if isinstance(self._provider_impl, GeminiLLM):
            return self._provider_impl._client
        return None

    async def verify_connection(self) -> None:
        """
        Verify that the LLM provider is configured correctly by making a simple test call.

        Raises:
            RuntimeError: If the connection test fails.
        """
        await self._provider_impl.verify_connection()

    async def supports_batch_api(self) -> bool:
        """Whether the underlying provider supports the OpenAI/Groq Batch API."""
        return await self._provider_impl.supports_batch_api()

    def supports_vision(self) -> bool | None:
        """Whether images may be sent to this LLM; ``None`` when unknowable.

        ``HINDSIGHT_API_LLM_VISION`` wins over the provider's own answer in both
        directions: it is the escape hatch for a vision model behind a gateway
        the provider cannot identify, and the off switch for an operator whose
        endpoint rejects image parts despite the model name.
        """
        from ..config import get_config

        override = get_config().llm_vision
        if override is not None:
            return override
        return self._provider_impl.supports_vision()

    async def batch_provider_impl(self, account_key: str | None = None) -> LLMInterface | None:
        """The implementation serving batch, or ``None`` when it cannot serve one.

        Exists so the batch path (``extract_facts_from_contents_batch_api``) can
        target the implementation through the same interface as a multi-LLM chain:
        ``MultiLLMProvider`` returns the first batch-capable member's impl here,
        while a single provider returns its own. Returning ``None`` rather than a
        provider that would reject every batch call keeps the "can it serve one?"
        answer in one place — the caller raises on ``None``.

        ``account_key`` is a :attr:`LLMInterface.batch_account_key` persisted when
        an in-flight batch was submitted. Passing it restricts the answer to the
        account that actually owns that batch, so a same-provider lookalike is
        rejected (``None``) instead of being handed the wrong credentials.
        """
        if not await self._provider_impl.supports_batch_api():
            return None
        if account_key is not None and self._provider_impl.batch_account_key != account_key:
            return None
        return self._provider_impl

    async def _cached_prefix_for(self, prompt_cache: PromptCachePrefix) -> str | None:
        """This provider's cache handle for ``prompt_cache``, or None to call uncached.

        Caching is a soft optimisation: a cache-side error never blocks the call.
        """
        if not self._provider_impl.supports_prompt_caching():
            return None
        try:
            return await self._provider_impl.get_or_create_cached_prefix(
                system_instruction=prompt_cache.system_instruction,
                response_schema=prompt_cache.response_schema,
            )
        except Exception:
            logger.exception("Cache prefix lookup failed; falling back to uncached call")
            return None

    async def call(
        self,
        messages: list[dict[str, str]],
        response_format: Any | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        scope: str = "memory",
        max_retries: int | None = None,
        initial_backoff: float | None = None,
        max_backoff: float | None = None,
        skip_validation: bool = False,
        strict_schema: bool | None = None,
        prompt_cache: PromptCachePrefix | None = None,
        accept_reply: Callable[[LLMCallResult], bool] | None = None,
    ) -> LLMCallResult:
        """Make an LLM API call with retry logic — see ``_call`` for the arguments.

        ``accept_reply`` is for a fallback chain (``MultiLLMProvider``), which asks its
        next member when it returns False. A single provider has no other member to ask,
        so it ignores the check and the caller handles the reply itself.

        An installed LLM request extension decides first how the call is sent: its
        credentials, or a different LLM altogether, which then runs the call in this
        one's place. Decided before anything else so a refused call creates nothing
        (e.g. a provider-side prompt cache) on the way to being refused.
        """
        from ..extensions.llm_request import bind_llm_request

        bound = await bind_llm_request(self)
        try:
            return await (bound.llm or self)._call(
                messages=messages,
                response_format=response_format,
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                scope=scope,
                max_retries=max_retries,
                initial_backoff=initial_backoff,
                max_backoff=max_backoff,
                skip_validation=skip_validation,
                strict_schema=strict_schema,
                prompt_cache=prompt_cache,
            )
        finally:
            bound.reset()

    async def _call(
        self,
        messages: list[dict[str, str]],
        response_format: Any | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        scope: str = "memory",
        max_retries: int | None = None,
        initial_backoff: float | None = None,
        max_backoff: float | None = None,
        skip_validation: bool = False,
        strict_schema: bool | None = None,
        prompt_cache: PromptCachePrefix | None = None,
    ) -> LLMCallResult:
        """
        Make an LLM API call with retry logic.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            response_format: Optional Pydantic model for structured output.
            max_completion_tokens: Maximum tokens in response.
            temperature: Sampling temperature (0.0-2.0).
            scope: Scope identifier for tracking.
            max_retries: Maximum retry attempts. ``None`` uses the provider's configured
                default (per-operation/global ``llm_max_retries``), else 10.
            initial_backoff: Initial backoff time in seconds. ``None`` uses the provider's
                configured default (``llm_initial_backoff``), else 1.0.
            max_backoff: Maximum backoff time in seconds. ``None`` uses the provider's
                configured default (``llm_max_backoff``), else 60.0.
            skip_validation: Return raw JSON without Pydantic validation.
            strict_schema: Per-call override requesting grammar-enforced (json_schema strict)
                structured output instead of the soft json_object path. None (the default)
                inherits the server-level HINDSIGHT_API_LLM_STRICT_SCHEMA flag; an explicit
                True or False wins over it, so a caller can force strict output on -- or off --
                for its own scope. Providers without a strict mode ignore it.
            prompt_cache: The cacheable prompt prefix, or None. Resolved to a cache
                handle by THIS provider, so each member of a multi-LLM chain uses its
                own. Providers without explicit caching ignore it.

        Returns:

        Raises:
            OutputTooLongError: If output exceeds token limits.
            Exception: Re-raises API errors after retries exhausted.
        """
        # Stage breadcrumb so the worker log shows which LLM call a task is
        # currently inside; the stage_age field then reveals long JSON-schema
        # retry loops (e.g. a small model that can't satisfy strict_schema).
        # No-op outside a worker context.
        from ..worker.stage import set_stage

        structured = "+structured" if response_format is not None else ""
        # `.queued` until the concurrency permits are in hand — see the acquire
        # below. Without it, a call waiting on a saturated semaphore is
        # indistinguishable from one the provider is actively running, and the
        # label points at the provider (#3002: an operator lost an hour to
        # "llm.bedrock.*" for tasks that had never reached Bedrock).
        base_stage = f"llm.{self.provider}.{scope}{structured}"
        set_stage(f"{base_stage}.queued")

        # Resolve the retry policy: explicit per-call arg wins, else the provider's
        # configured per-operation/global default, else this method's own fallback.
        max_retries = (
            max_retries if max_retries is not None else (self.max_retries if self.max_retries is not None else 10)
        )
        initial_backoff = (
            initial_backoff
            if initial_backoff is not None
            else (self.initial_backoff if self.initial_backoff is not None else 1.0)
        )
        max_backoff = (
            max_backoff if max_backoff is not None else (self.max_backoff if self.max_backoff is not None else 60.0)
        )

        # Resolve strict-schema once, here, rather than in each provider: the
        # per-call argument, falling back to the server-level
        # HINDSIGHT_API_LLM_STRICT_SCHEMA flag when the caller expressed no
        # preference. Providers with a json_schema response_format (OpenAI-compatible,
        # LiteLLM) then grammar-enforce structured output instead of the fragile
        # soft json_object path; Gemini already enforces its native response_schema,
        # and providers without a strict mode simply ignore the flag.
        from ..config import get_config

        # An explicit per-call value wins in BOTH directions -- `or` would have made a
        # per-call False indistinguishable from "unset", silently ignoring any caller
        # that opts out while the global flag is on.
        strict_schema = strict_schema if strict_schema is not None else get_config().llm_strict_schema

        # LLM call observability flows through the OTel GenAI recorder
        # (tracing.get_span_recorder().record_llm_call). Provider implementations
        # record successful calls; we forward failures here since they don't.
        # The requested params are stashed in a contextvar (only what the caller
        # actually set) so the recorder can attach them to either path.
        from ..tracing import get_span_recorder
        from .llm_trace import (
            current_response_usage,
            reset_request_context,
            reset_response_usage,
            set_request_context,
            set_response_usage,
        )

        call_start = time.monotonic()
        request_token = set_request_context(
            _request_params(
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                scope=scope,
                response_format=response_format,
            )
        )
        # Cleared per call; the provider stashes real usage once a response is in
        # hand so the error path below can attach it if parsing/validation fails.
        usage_token = set_response_usage(None)
        try:
            cached_prefix = await self._cached_prefix_for(prompt_cache) if prompt_cache is not None else None
            # Providers that own retry loops acquire the shared permits for each
            # upstream attempt so backoff never occupies request capacity.
            attempt_gated = self._provider_impl.supports_attempt_scoped_concurrency()
            async with AsyncExitStack() as stack:
                if not attempt_gated:
                    await _acquire_permits(stack, scope)
                    # Permits in hand — only now leave `.queued`. Attempt-gated
                    # providers acquire permits per attempt instead, so they keep
                    # `.queued` until their first `attempt=N` stamp lands after
                    # the permit acquire inside attempt_context (#3002).
                    set_stage(base_stage)

                # cached_prefix is only set for providers that returned a handle
                # from get_or_create_cached_prefix() (e.g. Gemini); it's None for
                # the rest. Forward it only when present so providers that don't
                # implement caching keep their call() signature untouched.
                cache_kwarg = {"cached_prefix": cached_prefix} if cached_prefix is not None else {}
                try:
                    # Delegate to provider implementation
                    attempt_kwarg = {"attempt_context": lambda: _attempt_permits(scope)} if attempt_gated else {}
                    result = await self._provider_impl.call(
                        messages=messages,
                        response_format=response_format,
                        max_completion_tokens=max_completion_tokens,
                        temperature=temperature,
                        scope=scope,
                        max_retries=max_retries,
                        initial_backoff=initial_backoff,
                        max_backoff=max_backoff,
                        skip_validation=skip_validation,
                        strict_schema=strict_schema,
                        **cache_kwarg,
                        **attempt_kwarg,
                    )
                except BaseException as e:
                    # The provider call may have succeeded (and incurred token
                    # cost) before local parsing/validation raised; attach the
                    # provider-reported usage to the error trace when available.
                    # BaseException so a cancelled call (client gone mid-reflect)
                    # still leaves a span; it is re-raised unchanged (#6624).
                    usage = current_response_usage()
                    get_span_recorder().record_llm_call(
                        provider=self.provider,
                        model=self.model,
                        scope=scope,
                        messages=messages,
                        response_content=None,
                        input_tokens=usage.input_tokens if usage else 0,
                        output_tokens=usage.output_tokens if usage else 0,
                        cached_tokens=usage.cached_tokens if usage else 0,
                        thoughts_tokens=usage.thoughts_tokens if usage else 0,
                        duration=time.monotonic() - call_start,
                        error=e,
                    )
                    raise

                # Backward compatibility: Update mock call tracking for mock provider
                # This allows existing tests using LLMProvider._mock_calls to continue working
                if self.provider == "mock":
                    from .providers.mock_llm import MockLLM

                    if isinstance(self._provider_impl, MockLLM):
                        # Sync the mock calls from provider implementation to wrapper
                        self._mock_calls = self._provider_impl.get_mock_calls()
        finally:
            reset_request_context(request_token)
            reset_response_usage(usage_token)

        # Single scrub point for every structured/text LLM response in the engine:
        # a model can emit a lone `\udXXX` escape that JSON decoding turns into an
        # un-encodable surrogate, and the field it lands in is not knowable here
        # (#3729). Clean output is returned unchanged, object identity included.
        return sanitize_value(result)

    async def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        scope: str = "tools",
        max_retries: int | None = None,
        initial_backoff: float | None = None,
        max_backoff: float | None = None,
        tool_choice: LLMToolChoice = LLM_TOOL_CHOICE_REQUIRED,
        declared_tools: list[dict[str, Any]] | None = None,
        strict_schema: bool = True,
    ) -> "LLMToolCallResult":
        """One turn of a tool-using conversation: the call the model makes next.

        Made through ``call`` with a response schema, for every provider — no provider is
        sent ``tools`` or ``tool_choice`` (see ``providers/tools_via_schema.py``). ``tool_choice``
        names the function this turn must call, or leaves the model to pick one (``auto`` and
        ``required`` both mean "exactly one"). ``messages`` may hold earlier calls
        (``tool_calls`` on an assistant turn) and their results (``role: tool``).

        ``declared_tools`` are the functions described in the system prompt, when they are
        not just ``tools`` (the ones this turn may call): declaring the same functions on
        every turn of a conversation keeps its prompt prefix, and the provider's cache of
        it, the same while a turn narrows what it may call.

        ``strict_schema`` holds the reply to the schema with the provider's grammar; ``False``
        sends it the soft way (in the prompt), for models that run away under the grammar.
        """
        from .llm_trace import SchemaToolTurn, reset_schema_tool_turn, set_schema_tool_turn
        from .providers import tools_via_schema
        from .providers.mock_llm import MockLLM
        from .response_models import LLMToolCallResult

        if isinstance(self._provider_impl, MockLLM):
            # The test double scripts calls directly; it sends nothing anywhere.
            return await self._call_with_tools(
                messages=messages,
                tools=tools,
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                scope=scope,
                max_retries=max_retries,
                initial_backoff=initial_backoff,
                max_backoff=max_backoff,
                tool_choice=tool_choice,
            )
        declared = declared_tools or tools
        # Claude keeps a cached prefix only while the reply schema stays the same, so there every
        # turn is held to "one of the declared functions" and a forced or narrowed turn is checked
        # below instead: with a schema per turn kind, no reflect turn read a cache back on Bedrock.
        # Elsewhere a forced turn keeps its own schema, which small models need to follow it
        # (Gemma 4 made 1/12 forced searches without it, see tools_via_schema).
        # The price on Claude: the reply schema no longer holds a turn's own limits. A forced or
        # narrowed turn is checked below, and the closing ``done``'s cited-handle limits
        # (reflect's ``_with_cited_handles``) go: an invented handle is dropped when the answer
        # is read (``_cited_ids``), and a reply that runs to the token cap fails the closing
        # call, which falls back to the standalone synthesis prompt.
        shared_shape = self._provider_impl.caches_marked_prefix()
        reply_choice = LLM_TOOL_CHOICE_REQUIRED if shared_shape else tool_choice
        held = tools_via_schema.response_schema(declared if shared_shape else tools, reply_choice)
        request = tools_via_schema.turn_request(tools, tool_choice, as_call=shared_shape)
        if shared_shape:
            text_messages = tools_via_schema.with_cached_turn_request(
                tools_via_schema.as_text_messages(messages, declared, keep_parts=True), request
            )
        else:
            text_messages = tools_via_schema.as_text_messages(
                [*messages, {"role": "user", "content": request}], declared
            )
        # The model-call record is built inside ``call``: bound here, it carries the turn's calls.
        turn_token = set_schema_tool_turn(SchemaToolTurn(tools=tools, tool_choice=tool_choice))
        usage = TokenUsage()  # a correction is billed too
        try:
            for correction in range(2):
                for attempt in range(2):
                    try:
                        result = await self.call(
                            messages=text_messages,
                            response_format=tools_via_schema.schema_format(held),
                            max_completion_tokens=max_completion_tokens,
                            temperature=temperature,
                            scope=scope,
                            max_retries=max_retries,
                            initial_backoff=initial_backoff,
                            max_backoff=max_backoff,
                            skip_validation=True,
                            strict_schema=strict_schema,
                        )
                        break
                    except OutputTooLongError:
                        # A held reply that loops (whitespace, a digit run) until the cap is a sampling
                        # accident: one more sample came back whole in every case measured on Gemma 4.
                        if attempt:
                            raise
                        logger.warning(f"[{scope}] schema reply hit the token cap; sampling once more")
                    except json.JSONDecodeError as exc:
                        # Prose where the schema asked for JSON, after the provider's own retries: a
                        # model that does not follow the schema. A turn with no call, as a prose reply
                        # always was, so the caller can say the model is the problem (reflect raises
                        # ReflectToolCallError on a first turn) rather than fail on a parse error.
                        logger.warning(f"[{scope}] reply did not follow the response schema: {exc}")
                        # The prose rides as content, so the error can quote what the model said.
                        return LLMToolCallResult(content=exc.doc or None, tool_calls=[], finish_reason="stop")
                usage = usage + result.usage
                reply = (
                    result.content
                    if isinstance(result.content, str)
                    else json.dumps(result.content, ensure_ascii=False)
                )
                tool_calls = tools_via_schema.calls_from_reply(reply, tools, reply_choice)
                violation = tools_via_schema.reply_violation(reply, tool_calls, tools)
                forced = tool_choice.function_name
                if violation is None and forced is not None and tool_calls[0].name != forced:
                    violation = f"this turn must call `{forced}`, not `{tool_calls[0].name}`"
                if violation is None:
                    break
                if correction:
                    # Corrected once and still wrong: a model (or endpoint) that does not follow
                    # the schema. A turn with no call, so the caller reports that, not a missing answer.
                    logger.warning(f"[{scope}] reply broke the response schema after a correction: {violation}")
                    tool_calls = []
                    break
                logger.warning(f"[{scope}] reply broke the response schema, asking once more: {violation}")
                text_messages = [
                    *text_messages,
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": f"That reply does not fit the required format: {violation}. " + request,
                    },
                ]
        finally:
            reset_schema_tool_turn(turn_token)
        return LLMToolCallResult(
            content=None if tool_calls else reply,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            thoughts_tokens=usage.thoughts_tokens,
        )

    async def _call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        scope: str = "tools",
        max_retries: int | None = None,
        initial_backoff: float | None = None,
        max_backoff: float | None = None,
        tool_choice: LLMToolChoice = LLM_TOOL_CHOICE_AUTO,
    ) -> "LLMToolCallResult":
        """
        The mock provider's scripted tool call, with the wrapper's permits and tracing.

        Args:
            messages: List of message dicts. Can include tool results with role='tool'.
            tools: List of tool definitions in OpenAI format.
            max_completion_tokens: Maximum tokens in response.
            temperature: Sampling temperature (0.0-2.0).
            scope: Scope identifier for tracking.
            max_retries: Maximum retry attempts. ``None`` uses the provider's configured
                default (per-operation/global ``llm_max_retries``), else 5.
            initial_backoff: Initial backoff time in seconds. ``None`` uses the provider's
                configured default (``llm_initial_backoff``), else 1.0.
            max_backoff: Maximum backoff time in seconds. ``None`` uses the provider's
                configured default (``llm_max_backoff``), else 30.0.
            tool_choice: Canonical tool-selection policy.

        Returns:
            LLMToolCallResult with content and/or tool_calls.
        """
        from ..worker.stage import set_stage

        # `.queued` until the permits are held — see the structured path above.
        base_stage = f"llm.{self.provider}.{scope}+tools"
        set_stage(f"{base_stage}.queued")

        # Resolve the retry policy: explicit per-call arg wins, else the provider's
        # configured per-operation/global default, else this method's own fallback.
        max_retries = (
            max_retries if max_retries is not None else (self.max_retries if self.max_retries is not None else 5)
        )
        initial_backoff = (
            initial_backoff
            if initial_backoff is not None
            else (self.initial_backoff if self.initial_backoff is not None else 1.0)
        )
        max_backoff = (
            max_backoff if max_backoff is not None else (self.max_backoff if self.max_backoff is not None else 30.0)
        )

        # Failures forwarded to the GenAI recorder; successes recorded by providers.
        from ..tracing import get_span_recorder
        from .llm_trace import (
            current_response_usage,
            reset_request_context,
            reset_response_usage,
            set_request_context,
            set_response_usage,
        )

        call_start = time.monotonic()
        request_token = set_request_context(
            _request_params(
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                scope=scope,
                tool_choice=tool_choice,
            )
        )
        # Cleared per call; the provider stashes real usage once a response is in
        # hand so the error path below can attach it if parsing/validation fails.
        usage_token = set_response_usage(None)
        try:
            attempt_gated = self._provider_impl.supports_attempt_scoped_concurrency()
            async with AsyncExitStack() as stack:
                if not attempt_gated:
                    await _acquire_permits(stack, scope)
                    # Permits in hand — only now leave `.queued`; attempt-gated
                    # providers stay `.queued` until their first post-acquire
                    # `attempt=N` stamp (see call() above, #3002).
                    set_stage(base_stage)

                try:
                    # Delegate to provider implementation
                    attempt_kwarg = {"attempt_context": lambda: _attempt_permits(scope)} if attempt_gated else {}
                    result = await self._provider_impl.call_with_tools(
                        messages=messages,
                        tools=tools,
                        max_completion_tokens=max_completion_tokens,
                        temperature=temperature,
                        scope=scope,
                        max_retries=max_retries,
                        initial_backoff=initial_backoff,
                        max_backoff=max_backoff,
                        tool_choice=tool_choice,
                        **attempt_kwarg,
                    )
                except BaseException as e:
                    # The provider call may have succeeded (and incurred token
                    # cost) before local parsing/validation raised; attach the
                    # provider-reported usage to the error trace when available.
                    # BaseException so a cancelled call (client gone mid-reflect)
                    # still leaves a span; it is re-raised unchanged (#6624).
                    usage = current_response_usage()
                    get_span_recorder().record_llm_call(
                        provider=self.provider,
                        model=self.model,
                        scope=scope,
                        messages=messages,
                        response_content=None,
                        input_tokens=usage.input_tokens if usage else 0,
                        output_tokens=usage.output_tokens if usage else 0,
                        cached_tokens=usage.cached_tokens if usage else 0,
                        thoughts_tokens=usage.thoughts_tokens if usage else 0,
                        duration=time.monotonic() - call_start,
                        error=e,
                    )
                    raise

                # Backward compatibility: Update mock call tracking for mock provider
                # This allows existing tests using LLMProvider._mock_calls to continue working
                if self.provider == "mock":
                    from .providers.mock_llm import MockLLM

                    if isinstance(self._provider_impl, MockLLM):
                        # Sync the mock calls from provider implementation to wrapper
                        self._mock_calls = self._provider_impl.get_mock_calls()
        finally:
            reset_request_context(request_token)
            reset_response_usage(usage_token)

        # Same scrub for the tool-calling path: the agent's text content and every
        # tool-call argument are model-authored and flow on to storage and reranking.
        return sanitize_value(result)

    def set_response_callback(self, fn: Any) -> None:
        """Set a callback invoked on each call() instead of the fixed mock response."""
        if self.provider == "mock":
            from .providers.mock_llm import MockLLM

            if isinstance(self._provider_impl, MockLLM):
                self._provider_impl.set_response_callback(fn)

    def set_mock_response(self, response: Any) -> None:
        """Set the response to return from mock calls."""
        # Backward compatibility: Store in both wrapper and provider implementation
        self._mock_response = response
        if self.provider == "mock":
            from .providers.mock_llm import MockLLM

            if isinstance(self._provider_impl, MockLLM):
                self._provider_impl.set_mock_response(response)

    def get_mock_calls(self) -> list[dict]:
        """Get the list of recorded mock calls."""
        # Backward compatibility: Read from provider implementation if mock provider
        if self.provider == "mock":
            from .providers.mock_llm import MockLLM

            if isinstance(self._provider_impl, MockLLM):
                return self._provider_impl.get_mock_calls()
        return self._mock_calls

    def clear_mock_calls(self) -> None:
        """Clear the recorded mock calls."""
        # Backward compatibility: Clear in both wrapper and provider implementation
        self._mock_calls = []
        if self.provider == "mock":
            from .providers.mock_llm import MockLLM

            if isinstance(self._provider_impl, MockLLM):
                self._provider_impl.clear_mock_calls()

    def _load_codex_auth(self) -> tuple[str, str]:
        """
        Load OAuth credentials from the Codex ``auth.json``.

        Honors this provider's ``codex_home``, then ``CODEX_HOME`` (falling back
        to ``~/.codex``).

        Returns:
            Tuple of (access_token, account_id).

        Raises:
            FileNotFoundError: If auth file doesn't exist.
            ValueError: If auth file is invalid.
        """
        from .providers.codex_auth import default_codex_auth_file

        auth_file = default_codex_auth_file(self.codex_home)

        if not auth_file.exists():
            raise FileNotFoundError(
                f"Codex auth file not found: {auth_file}\nRun 'codex auth login' to authenticate with ChatGPT Plus/Pro."
            )

        with open(auth_file) as f:
            data = json.load(f)

        # Validate auth structure
        auth_mode = data.get("auth_mode")
        if auth_mode != "chatgpt":
            raise ValueError(f"Expected auth_mode='chatgpt', got: {auth_mode}")

        tokens = data.get("tokens", {})
        access_token = tokens.get("access_token")
        account_id = tokens.get("account_id")

        if not access_token:
            raise ValueError("No access_token found in Codex auth file. Run 'codex auth login' again.")

        return access_token, account_id

    def _verify_claude_code_available(self) -> None:
        """
        Verify that Claude Agent SDK can be imported and is properly configured.

        Raises:
            ImportError: If Claude Agent SDK is not installed.
            RuntimeError: If Claude Code is not authenticated.
        """
        try:
            # Import Claude Agent SDK
            # Reduce Claude Agent SDK logging verbosity
            import logging as sdk_logging

            from claude_agent_sdk import query  # noqa: F401  # type: ignore[unresolved-import]

            sdk_logging.getLogger("claude_agent_sdk").setLevel(sdk_logging.WARNING)
            sdk_logging.getLogger("claude_agent_sdk._internal").setLevel(sdk_logging.WARNING)

            logger.debug("Claude Agent SDK imported successfully")
        except ImportError as e:
            raise ImportError(
                "Claude Agent SDK not installed. Run: uv add claude-agent-sdk or pip install claude-agent-sdk"
            ) from e

        # SDK will automatically check for authentication when first used
        # No need to verify here - let it fail gracefully on first call with helpful error

    def with_config(
        self,
        config: Any,
        *,
        bank_id: str | None = None,
        operation: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ConfiguredLLMProvider":
        """
        Return a configured wrapper for a specific bank operation.

        The wrapper applies per-bank overrides (e.g. Gemini safety settings)
        to every ``call()`` / ``call_with_tools()`` invocation without
        changing the underlying provider or its long-lived client connection.

        Args:
            config: Resolved ``HindsightConfig`` for the current bank/request.
            bank_id: Bank the operation runs for; attributed to LLM trace rows.
            operation: Logical operation label ("retain", "reflect", ...) for
                LLM trace rows.
            metadata: Optional extra caller metadata stored on trace rows.

        Returns:
            A ``ConfiguredLLMProvider`` that delegates to this provider with
            the supplied config applied.
        """
        from .llm_trace import operation_trace_context

        trace_ctx = operation_trace_context(bank_id, operation, metadata)
        return ConfiguredLLMProvider(self, config.llm_gemini_safety_settings, trace_ctx)

    async def cleanup(self) -> None:
        """Clean up resources (e.g. stop llamacpp subprocess)."""
        if self._provider_impl:
            await self._provider_impl.cleanup()

    @classmethod
    def from_env(cls) -> "LLMProvider":
        """Create provider from the resolved :class:`HindsightConfig`.

        Every ``HINDSIGHT_API_*`` value is parsed in one place — ``config.py`` — so this
        factory reads fields rather than re-deriving them from ``os.environ``. A second
        parser is how the two paths drift: the env-only loader this replaced had already
        grown its own copies of the provider defaulting, the Gemini tier gating and the
        cache-affinity default, each needing a comment to say it must not disagree with
        config.
        """
        from ..config import ENV_LLM_API_KEY, _get_raw_config

        # The raw dataclass, not get_config(): gemini_safety_settings is bank-configurable,
        # and the static proxy refuses those. This is the process-wide default provider, so
        # the global value is the correct one to read here.
        config = _get_raw_config()

        provider = config.llm_provider
        api_key = config.llm_api_key or ""

        if not api_key and not requires_api_key(provider):
            pass  # Provider handles its own auth
        elif not api_key:
            raise ValueError(f"{ENV_LLM_API_KEY} environment variable is required for provider '{provider}'")

        return cls(
            provider=provider,
            api_key=api_key,
            base_url=config.llm_base_url or "",
            model=config.llm_model,
            reasoning_effort=config.llm_reasoning_effort,
            extra_body=config.llm_extra_body,
            default_headers=config.llm_default_headers,
            cache_affinity=config.llm_cache_affinity,
            groq_service_tier=config.llm_groq_service_tier,
            openai_service_tier=config.llm_openai_service_tier,
            bedrock_service_tier=config.llm_bedrock_service_tier,
            gemini_service_tier=config.llm_gemini_service_tier,
            gemini_safety_settings=config.llm_gemini_safety_settings,
            prompt_cache_enabled=config.llm_prompt_cache_enabled,
            ollama_num_ctx=config.llm_ollama_num_ctx,
            litellmrouter_config=config.llm_litellmrouter_config,
            codex_home=config.llm_codex_home,
            vertexai_project_id=config.llm_vertexai_project_id,
            vertexai_region=config.llm_vertexai_region,
            vertexai_service_account_key=config.llm_vertexai_service_account_key,
            timeout=config.llm_timeout,
            structured_output_in_prompt=config.llm_structured_output_in_prompt,
        )


class ConfiguredLLMProvider:
    """
    Thin wrapper around LLMProvider that applies bank-specific config to every call.

    Obtained via ``LLMProvider.with_config(resolved_config)``.  The wrapper
    sets any provider-specific overrides (currently Gemini safety settings)
    immediately before each call using a ContextVar token, then resets it
    afterwards — so nesting is safe and the configuration cannot leak across
    operations.

    All attribute access falls through to the underlying provider so callers
    that read ``llm.provider``, ``llm.model``, etc. continue to work without
    any changes.
    """

    def __init__(
        self,
        provider: "AnyLLMProvider",
        gemini_safety_settings: list | None,
        trace_ctx: Any | None = None,
    ) -> None:
        # Use object.__setattr__ to avoid triggering __getattr__
        object.__setattr__(self, "_provider", provider)
        object.__setattr__(self, "_gemini_safety_settings", gemini_safety_settings)
        object.__setattr__(self, "_trace_ctx", trace_ctx)

    # ── attribute passthrough ──────────────────────────────────────────────────

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_provider"), name)

    # ── overridden call methods ────────────────────────────────────────────────

    async def call(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMCallResult:
        from .providers.gemini_llm import _safety_settings_ctx

        token = _safety_settings_ctx.set(object.__getattribute__(self, "_gemini_safety_settings"))
        trace_token = self._bind_trace_context()
        try:
            return await object.__getattribute__(self, "_provider").call(messages=messages, **kwargs)
        finally:
            _safety_settings_ctx.reset(token)
            self._reset_trace_context(trace_token)

    async def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> "LLMToolCallResult":
        from .providers.gemini_llm import _safety_settings_ctx

        token = _safety_settings_ctx.set(object.__getattribute__(self, "_gemini_safety_settings"))
        trace_token = self._bind_trace_context()
        try:
            return await object.__getattribute__(self, "_provider").call_with_tools(
                messages=messages, tools=tools, **kwargs
            )
        finally:
            _safety_settings_ctx.reset(token)
            self._reset_trace_context(trace_token)

    def route_for(self, metadata: dict[str, Any] | None) -> "ConfiguredLLMProvider":
        """Re-bind to the member a metadata-routed chain selects for *metadata*.

        Returns ``self`` unless the underlying provider is a multi-LLM chain in
        ``metadata`` mode with a route matching *metadata*. The re-bound wrapper
        keeps this one's bank config and trace context, so a routed call is
        attributed to the same operation and trace as its siblings — only the
        member changes.
        """
        provider = object.__getattribute__(self, "_provider")
        member_for_metadata = getattr(provider, "member_for_metadata", None)
        if member_for_metadata is None:
            return self
        member = member_for_metadata(metadata)
        if member is None:
            return self
        return ConfiguredLLMProvider(
            member,
            object.__getattribute__(self, "_gemini_safety_settings"),
            object.__getattribute__(self, "_trace_ctx"),
        )

    def trace_context(self) -> Any | None:
        """The operation-level LLM trace context (or None when untraced).

        Lets the engine attach the operation's produced/consumed memory_ids to
        this run's trace rows once they're known (after the LLM calls).
        """
        return object.__getattribute__(self, "_trace_ctx")

    def _bind_trace_context(self) -> Any | None:
        """Bind bank/operation attribution for the duration of one call."""
        trace_ctx = object.__getattribute__(self, "_trace_ctx")
        if trace_ctx is None:
            return None
        from .llm_trace import set_trace_context

        return set_trace_context(trace_ctx)

    def _reset_trace_context(self, trace_token: Any | None) -> None:
        if trace_token is None:
            return
        from .llm_trace import reset_trace_context

        reset_trace_context(trace_token)


# Backwards compatibility alias
LLMConfig = LLMProvider

#: Anything a call site can use as "the LLM to call".
#:
#: Three unrelated classes are interchangeable here and none subclasses another:
#: :class:`LLMProvider`, :class:`ConfiguredLLMProvider` (``with_config()``, which delegates every
#: attribute to the provider it wraps) and ``MultiLLMProvider`` (a fallback chain presenting the
#: same surface). Annotating a parameter with :class:`LLMProvider` alone therefore rejects two of
#: the three, and the call sites that pass them are correct code a nominal check reads as wrong.
#:
#: Widening only: every existing caller stays valid. A function that genuinely needs the concrete
#: class -- to reach something the wrappers do not forward -- should keep naming it.
AnyLLMProvider = Union["LLMProvider", "ConfiguredLLMProvider", "MultiLLMProvider"]
