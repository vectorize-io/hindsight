"""
Centralized configuration for Hindsight API.

All environment variables and their defaults are defined here.
"""

import importlib.util
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, Union, cast, overload
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ._pg_search import normalize_pg_search_tokenizer
from ._vector_index import validate_extension
from .utils import mask_network_location

logger = logging.getLogger(__name__)


def load_dotenv_for_entrypoint() -> None:
    """Load a discovered ``.env`` file for Hindsight's own entry points.

    Importing ``hindsight_api`` (or anything that pulls it in) must NOT mutate
    the host application's ``os.environ``. See issue #2961: doing so at module
    scope let an upward ``.env`` walk from the process cwd silently overwrite an
    embedding application's own configuration.

    This helper is therefore called explicitly from Hindsight's standalone entry
    points only — the API server (CLI and ``hindsight_api.server:app``), the
    worker, and the admin CLI. ``override=True`` is deliberate: it preserves the
    exact precedence those entry points have always had (a discovered ``.env``
    is authoritative over the ambient process environment). Because a library
    import never reaches this code path, that precedence no longer leaks into
    embedders.

    The cache clear matters as much as the load. ``HindsightConfig`` is built once and
    cached for the process, and an entry point imports its whole module graph before
    ``main()`` reaches this call — so a module that reads the config at import scope
    (``llm_wrapper`` sizes its semaphores there, for one) has already frozen a config
    built from an environment the ``.env`` had not been applied to. Leaving that in
    place makes the discovered ``.env`` silently ineffective for every later reader.
    Clearing here means the next read rebuilds against the environment this function
    just finished assembling.
    """
    load_dotenv(find_dotenv(usecwd=True), override=True)
    clear_config_cache()


class ConfigFieldAccessError(AttributeError):
    """Raised when trying to access a bank-configurable field from global config."""

    pass


class StaticConfigProxy:
    """
    Proxy that wraps HindsightConfig and only allows access to static (non-configurable) fields.

    Raises ConfigFieldAccessError when trying to access configurable fields that vary per-bank.
    Forces developers to use get_resolved_config(bank_id, context) for bank-specific settings.
    """

    def __init__(self, config: "HindsightConfig"):
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_configurable_fields", HindsightConfig.get_configurable_fields())

    def __getattribute__(self, name: str):
        if name.startswith("_"):
            return object.__getattribute__(self, name)

        configurable_fields = object.__getattribute__(self, "_configurable_fields")
        if name in configurable_fields:
            raise ConfigFieldAccessError(
                f"Field '{name}' is bank-configurable and cannot be accessed from global config. "
                f"Use ConfigResolver.resolve_full_config(bank_id, context) to get bank-specific config. "
                f"This prevents accidentally using global defaults when bank-specific overrides exist."
            )

        config = object.__getattribute__(self, "_config")
        return getattr(config, name)

    def __setattr__(self, name: str, value):
        raise AttributeError("Config is read-only. Modifications must go through ConfigResolver.")


# Configuration field markers for hierarchical configuration
def hierarchical(default_value):
    """
    Mark a config field as hierarchical (can be overridden per-tenant/bank).

    Hierarchical fields can be customized at the tenant or bank level via database
    configuration. Examples: LLM settings, retention parameters, retrieval settings.
    """
    return field(default=default_value, metadata={"hierarchical": True})


def static(default_value):
    """
    Mark a config field as static (server-level only, cannot be overridden).

    Static fields are infrastructure-level settings that affect the entire server
    and cannot vary per tenant or bank. Examples: database URL, API port, worker settings.
    """
    return field(default=default_value, metadata={"hierarchical": False})


# Config keys that were renamed: old name -> new name. Old names keep working
# everywhere a key is read (env-style overrides, tenant overrides, stored bank
# config, config PATCH bodies), so no stored row needs migrating. Remove in 2.x.
_RENAMED_CONFIG_KEYS = {"knowledge_page_default_trigger": "page_default_trigger"}


# Configuration key normalization utilities
def normalize_config_key(key: str) -> str:
    """
    Convert environment variable format to Python field name format.

    Examples:
        HINDSIGHT_API_LLM_PROVIDER -> llm_provider
        LLM_MODEL -> llm_model
        llm_model -> llm_model (already normalized)

    Args:
        key: Environment variable name or Python field name

    Returns:
        Normalized Python field name (lowercase snake_case)
    """
    if key.startswith("HINDSIGHT_API_"):
        key = key[len("HINDSIGHT_API_") :]
    key = key.lower()
    return _RENAMED_CONFIG_KEYS.get(key, key)


def normalize_config_dict(config: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize all keys in a config dict to Python field names.

    Allows users to provide config overrides in either format:
    - Python field format: {"llm_provider": "openai"}
    - Env var format: {"HINDSIGHT_API_LLM_PROVIDER": "openai"}

    Args:
        config: Dict with env var or Python field names as keys

    Returns:
        Dict with all keys normalized to Python field names
    """
    return {normalize_config_key(k): v for k, v in config.items()}


# Environment variable names
ENV_DATABASE_BACKEND = "HINDSIGHT_API_DATABASE_BACKEND"
ENV_DATABASE_URL = "HINDSIGHT_API_DATABASE_URL"
ENV_READ_DATABASE_URL = "HINDSIGHT_API_READ_DATABASE_URL"
ENV_READ_DB_POOL_MIN_SIZE = "HINDSIGHT_API_READ_DB_POOL_MIN_SIZE"
ENV_READ_DB_POOL_MAX_SIZE = "HINDSIGHT_API_READ_DB_POOL_MAX_SIZE"
ENV_MIGRATION_DATABASE_URL = "HINDSIGHT_API_MIGRATION_DATABASE_URL"
ENV_DATABASE_CONNECT_HOOK = "HINDSIGHT_API_DATABASE_CONNECT_HOOK"
ENV_DATABASE_SCHEMA = "HINDSIGHT_API_DATABASE_SCHEMA"
ENV_LLM_PROVIDER = "HINDSIGHT_API_LLM_PROVIDER"
ENV_LLM_API_KEY = "HINDSIGHT_API_LLM_API_KEY"
ENV_LLM_MODEL = "HINDSIGHT_API_LLM_MODEL"
ENV_LLM_BASE_URL = "HINDSIGHT_API_LLM_BASE_URL"
ENV_LLM_MAX_CONCURRENT = "HINDSIGHT_API_LLM_MAX_CONCURRENT"
ENV_LLM_MAX_RETRIES = "HINDSIGHT_API_LLM_MAX_RETRIES"
ENV_LLM_INITIAL_BACKOFF = "HINDSIGHT_API_LLM_INITIAL_BACKOFF"
ENV_LLM_MAX_BACKOFF = "HINDSIGHT_API_LLM_MAX_BACKOFF"
ENV_LLM_TIMEOUT = "HINDSIGHT_API_LLM_TIMEOUT"
ENV_LLM_CONNECT_TIMEOUT = "HINDSIGHT_API_LLM_CONNECT_TIMEOUT"
ENV_LLM_HTTP_LOG_LEVEL = "HINDSIGHT_API_LLM_HTTP_LOG_LEVEL"
ENV_LLM_REASONING_EFFORT = "HINDSIGHT_API_LLM_REASONING_EFFORT"
ENV_LLM_GROQ_SERVICE_TIER = "HINDSIGHT_API_LLM_GROQ_SERVICE_TIER"
ENV_LLM_OPENAI_SERVICE_TIER = "HINDSIGHT_API_LLM_OPENAI_SERVICE_TIER"
ENV_LLM_BEDROCK_SERVICE_TIER = "HINDSIGHT_API_LLM_BEDROCK_SERVICE_TIER"
ENV_LLM_GEMINI_SERVICE_TIER = "HINDSIGHT_API_LLM_GEMINI_SERVICE_TIER"
ENV_LLM_EXTRA_BODY = "HINDSIGHT_API_LLM_EXTRA_BODY"
ENV_LLM_DEFAULT_HEADERS = "HINDSIGHT_API_LLM_DEFAULT_HEADERS"
# Backend prompt-cache pinning for the OpenAI-compatible providers and Fireworks. Server-side
# prompt caches are per backend server, so the same conversation has to reach the same
# one: "xai_conv_id" sends xAI's documented x-grok-conv-id header, and
# "openai_prompt_cache_key" sends OpenAI's prompt_cache_key field. See
# engine/cache_affinity.py. Per-operation variants override the global one.
ENV_LLM_CACHE_AFFINITY = "HINDSIGHT_API_LLM_CACHE_AFFINITY"
# Grammar-enforced structured output. The global flag applies to every internal
# LLM call; the per-operation variants override it for a single operation, so an
# operator can enable strict schema where it fixes malformed/truncated JSON
# without paying the retry cost on operations whose model can't satisfy it.
# Resolution per operation: per-operation env -> global env -> built-in default.
ENV_LLM_STRICT_SCHEMA = "HINDSIGHT_API_LLM_STRICT_SCHEMA"
ENV_LLM_STRICT_SCHEMA_RETAIN = "HINDSIGHT_API_LLM_STRICT_SCHEMA_RETAIN"
ENV_LLM_STRICT_SCHEMA_REFLECT = "HINDSIGHT_API_LLM_STRICT_SCHEMA_REFLECT"
ENV_LLM_STRICT_SCHEMA_CONSOLIDATION = "HINDSIGHT_API_LLM_STRICT_SCHEMA_CONSOLIDATION"
ENV_LLM_SUPPORTS_STRING_PATTERN = "HINDSIGHT_API_LLM_SUPPORTS_STRING_PATTERN"
# Give the structured-output schema in the prompt instead of the
# OpenAI-style ``response_format`` on the LiteLLM-backed providers (``litellm``,
# ``litellmrouter``, ``bedrock``). Off by default; see
# DEFAULT_LLM_STRUCTURED_OUTPUT_IN_PROMPT.
ENV_LLM_STRUCTURED_OUTPUT_IN_PROMPT = "HINDSIGHT_API_LLM_STRUCTURED_OUTPUT_IN_PROMPT"
# Whether the configured LLM accepts image parts in a user message. Tri-state:
# unset lets each provider answer for itself (see LLMInterface.supports_vision),
# while an explicit true/false overrides it in both directions. The escape hatch
# for a vision model behind a gateway whose model catalogue the provider cannot
# identify — and the off switch for an endpoint that rejects images despite its
# model name.
ENV_LLM_VISION = "HINDSIGHT_API_LLM_VISION"
# The same override for one model only, so turning images on for a vision model behind a
# gateway does not also claim the text-only reflect model reads them (#7069). Unset: falls
# back to ENV_LLM_VISION.
ENV_VLM_VISION = "HINDSIGHT_API_VLM_VISION"
ENV_REFLECT_LLM_VISION = "HINDSIGHT_API_REFLECT_LLM_VISION"
# Whether the LiteLLM-backed providers (``litellm``, ``litellmrouter``, ``bedrock``) mark the
# prompt for the provider's prompt cache and keep one reply shape across a tool conversation.
# Tri-state like ENV_LLM_VISION: unset turns it on for a model named "claude"; true/false
# overrides that, e.g. true for a Bedrock application inference profile ARN of a Claude model.
ENV_LLM_LITELLM_PROMPT_CACHE = "HINDSIGHT_API_LLM_LITELLM_PROMPT_CACHE"
# Whether the backend honours OpenAI's ``response_format={"type": "json_object"}``.
# Tri-state like ENV_LLM_VISION: unset lets the provider decide (LM Studio, Ollama,
# Volcano and z.ai say no; llama.cpp follows HINDSIGHT_API_LLAMACPP_NO_GRAMMAR; the
# rest say yes). When false, the soft path sends the schema in the prompt only. Needed
# for ``provider=openai`` pointed at a local server that can't constrain output and
# instead rewrites the prompt in ways a thinking model can loop on (issue #4935).
ENV_LLM_OPENAI_COMPATIBLE_JSON_MODE = "HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_JSON_MODE"
# On that soft path, ask the backend to enforce the response schema itself
# (``response_format={"type": "json_schema", ..., "strict": false}``) instead of
# ``json_object``, which only promises some JSON object. For a backend that
# grammar-constrains any schema (vLLM, llama.cpp). Gemma 4 on vLLM is why: under
# json_object, long nested replies (mental-model delta ops, consolidation) closed
# the list early and repeated keys until the token cap (6 of 663 delta-ops replays);
# enforced, 1 of 663, and 0 of 190 consolidation replays. The schema stays in the prompt: a grammar
# forces only the required fields, and without the text Gemma never wrote the
# optional ones it was not told about (retain's event dates on 0 of 390 facts, 252
# of 402 with it). An earlier version left the text out, after retain went empty
# with it; that was the whitespace below, not the text. Not the strict path: that
# sends a rewritten schema (every field required, no defaults), which did worse.
ENV_LLM_OPENAI_COMPATIBLE_ENFORCE_SCHEMA = "HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_ENFORCE_SCHEMA"
# HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_JSON_MODE for retain's fact extraction only,
# falling back to the global value. Retain is the one answer that may legally be
# empty, and under any decoding constraint -- json_object or the enforced schema --
# Gemma 4 on vLLM took that exit on content full of facts: 17 to 39 of 120 hard
# replays came back {"facts": []}. The cause is vLLM's
# --structured-outputs-config.disable_any_whitespace: Gemma writes JSON across
# lines, and the newline it wants right after '"facts": [' (probability ~1) is not
# allowed, so ']' wins. Allowing whitespace fixed retain (0 of 120) but let a delta-ops
# reply loop on newlines to the token cap (1 of 663), the loop that flag exists to stop,
# so retain decodes unconstrained instead: 126/126 over three eval runs with
# ENFORCE_SCHEMA on for everything else. Consolidation and refresh need no such switch.
ENV_RETAIN_LLM_OPENAI_COMPATIBLE_JSON_MODE = "HINDSIGHT_API_RETAIN_LLM_OPENAI_COMPATIBLE_JSON_MODE"
ENV_LLM_SEND_BANK_AS_USER = "HINDSIGHT_API_LLM_SEND_BANK_AS_USER"
ENV_LLM_OLLAMA_NUM_CTX = "HINDSIGHT_API_LLM_OLLAMA_NUM_CTX"

# Per-operation sampling temperature. Each internal LLM call uses a temperature
# tuned for its task (deterministic extraction vs. creative reflection). These
# expose those as overridable knobs. Resolution per operation:
#   per-operation env -> global env (ENV_LLM_TEMPERATURE) -> built-in default.
# A value of "none"/"default"/"" (or "off") omits the temperature parameter
# entirely, for models that reject explicit temperatures (e.g. Azure GPT-5.5,
# which only accepts the default value) -- see issue #2459.
ENV_LLM_TEMPERATURE = "HINDSIGHT_API_LLM_TEMPERATURE"
ENV_LLM_TEMPERATURE_VERIFICATION = "HINDSIGHT_API_LLM_TEMPERATURE_VERIFICATION"
ENV_LLM_TEMPERATURE_RETAIN = "HINDSIGHT_API_LLM_TEMPERATURE_RETAIN"
ENV_LLM_TEMPERATURE_REFLECT = "HINDSIGHT_API_LLM_TEMPERATURE_REFLECT"
ENV_LLM_TEMPERATURE_CONSOLIDATION = "HINDSIGHT_API_LLM_TEMPERATURE_CONSOLIDATION"
# The mental-model refresh's structured edit calls (delta and retraction ops).
# Unset, it takes the resolved consolidation temperature, which those calls used
# before it existed; see _resolve_inherited_temperature.
ENV_LLM_TEMPERATURE_MENTAL_MODEL_REFRESH = "HINDSIGHT_API_LLM_TEMPERATURE_MENTAL_MODEL_REFRESH"

# Multi-LLM strategy. Extra LLMs are configured by index alongside the unindexed
# primary (e.g. HINDSIGHT_API_LLM_1_PROVIDER, HINDSIGHT_API_LLM_2_PROVIDER, ...),
# and HINDSIGHT_API_LLM_STRATEGY (JSON) selects how to route across them — see
# _parse_llm_members / _parse_llm_strategy below. Each operation can override the
# global chain with its own HINDSIGHT_API_<OP>_LLM_<n>_* members + _STRATEGY.
ENV_LLM_STRATEGY = "HINDSIGHT_API_LLM_STRATEGY"
ENV_RETAIN_LLM_STRATEGY = "HINDSIGHT_API_RETAIN_LLM_STRATEGY"
ENV_REFLECT_LLM_STRATEGY = "HINDSIGHT_API_REFLECT_LLM_STRATEGY"
ENV_CONSOLIDATION_LLM_STRATEGY = "HINDSIGHT_API_CONSOLIDATION_LLM_STRATEGY"
ENV_MENTAL_MODEL_REFRESH_LLM_STRATEGY = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_STRATEGY"

# LiteLLM Router chain — provider-specific config consumed by the "litellmrouter"
# provider. Each entry is a deployment; the Router tries them in declared order and
# falls back to the next on transient errors (5xx, rate-limit, timeout).
# Provider-scoped naming mirrors other provider-specific flags (e.g. llm_groq_*,
# llm_vertexai_*). Note the single token "LITELLMROUTER" — keeping it one word
# disambiguates from the embeddings/reranker LITELLM_* settings.
ENV_LLM_LITELLMROUTER_CONFIG = "HINDSIGHT_API_LLM_LITELLMROUTER_CONFIG"

# Per-operation temperature defaults (preserve historical hardcoded values).
DEFAULT_LLM_TEMPERATURE_VERIFICATION = 0.0  # connection check
DEFAULT_LLM_TEMPERATURE_RETAIN = 0.1  # fact extraction
DEFAULT_LLM_TEMPERATURE_REFLECT = 0.9  # reflect "thinking"
DEFAULT_LLM_TEMPERATURE_CONSOLIDATION = 0.0  # dedup; mental-model delta/retraction unless overridden

# Defaults for service tiers
DEFAULT_LLM_GROQ_SERVICE_TIER = "auto"  # "on_demand", "flex", or "auto"
DEFAULT_LLM_OPENAI_SERVICE_TIER = None  # None (default) or "flex" (50% cheaper)
DEFAULT_LLM_BEDROCK_SERVICE_TIER = None  # None (default), "flex", "priority", or "reserved"
DEFAULT_LLM_GEMINI_SERVICE_TIER = None  # None (default) or "flex" (50% cheaper best-effort tier)
DEFAULT_LLM_EXTRA_BODY = None  # None = no extra body params; JSON dict merged into OpenAI extra_body
DEFAULT_LLM_DEFAULT_HEADERS = (
    None  # None = no extra headers; JSON dict passed as default_headers to provider SDK clients
)
# "auto" is safe as a default because it is an allowlist, not a best-effort probe:
# it emits a hint only for hosts documented to accept one (x.ai / grok.com get the
# header, native OpenAI / openai.com get the field) and resolves to
# "none" for every other backend, so vLLM, ollama, groq, openrouter and any custom
# OpenAI-compatible endpoint keep receiving byte-identical requests. Measured on a
# live xAI backend: 29% of a shared prefix cached without the header vs 99% with it,
# so defaulting to "none" silently costs most deployments the benefit.
DEFAULT_LLM_CACHE_AFFINITY = "auto"


def parse_gemini_service_tier(value: str | None) -> str | None:
    """Normalize and validate the Gemini service tier."""
    tier = value or None
    valid_tiers = (None, "flex")
    if tier not in valid_tiers:
        raise ValueError(
            f"Invalid HINDSIGHT_API_LLM_GEMINI_SERVICE_TIER: "
            f"{tier!r}. Must be one of: {', '.join(t for t in valid_tiers if t is not None)}."
        )
    return tier


# Sentinel strings that, as a temperature value, mean "omit the temperature
# parameter entirely" rather than a numeric setting.
_TEMPERATURE_OMIT_VALUES = frozenset({"", "none", "default", "off", "unset"})


def _parse_temperature(raw: str) -> float | None:
    """Parse a raw temperature env value into a float, or None to omit it.

    Returns None for the omit sentinels (so the temperature parameter is dropped
    from the LLM call); otherwise parses a float and validates the 0.0-2.0 range.
    """
    if raw.strip().lower() in _TEMPERATURE_OMIT_VALUES:
        return None
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(
            f"Invalid LLM temperature {raw!r}: must be a number in [0.0, 2.0] "
            f"or one of {sorted(_TEMPERATURE_OMIT_VALUES)} to omit it."
        ) from e
    if not 0.0 <= value <= 2.0:
        raise ValueError(f"Invalid LLM temperature {value}: must be in [0.0, 2.0].")
    return value


def _resolve_operation_temperature(operation_env: str, default: float) -> float | None:
    """Resolve a per-operation temperature: per-op env -> global env -> default.

    The omit sentinels resolve to None at any layer, so a single
    ``HINDSIGHT_API_LLM_TEMPERATURE=none`` drops temperature from every operation
    that has no explicit per-operation override.
    """
    raw = os.getenv(operation_env)
    if raw is None:
        raw = os.getenv(ENV_LLM_TEMPERATURE)
    if raw is None:
        return default
    return _parse_temperature(raw)


def _resolve_inherited_temperature(operation_env: str, inherited: float | None) -> float | None:
    """Resolve a temperature that inherits another operation's when unset: per-op env -> ``inherited``.

    ``inherited`` is that operation's already-resolved value, so the global env and
    the omit sentinels reach this one through it, and leaving ``operation_env`` unset
    changes nothing.
    """
    raw = os.getenv(operation_env)
    if raw is None:
        return inherited
    return _parse_temperature(raw)


def _resolve_operation_strict_schema(operation_env: str) -> bool:
    """Resolve a per-operation strict-schema flag: per-op env -> global env -> default.

    Resolved to a concrete bool here rather than left as None, so the call site
    passes an explicit value and a per-operation "false" can override a global
    "true" (the wrapper honours an explicit False -- see LLMConfig.call).
    """
    raw = os.getenv(operation_env)
    if raw is None:
        raw = os.getenv(ENV_LLM_STRICT_SCHEMA)
    if raw is None:
        return DEFAULT_LLM_STRICT_SCHEMA
    return raw.strip().lower() in ("true", "1")


OBSERVATION_SCOPES_MODES = ("combined", "per_tag", "all_combinations", "shared")


def validate_observation_scopes(value: object, name: str) -> None:
    """Reject an ``observation_scopes`` value retain would not accept: a mode, or a list of tag lists.

    Shared by the env parser (so a typo stops start-up instead of failing every consolidation
    later) and the bank-config API.
    """
    if isinstance(value, str) and value in OBSERVATION_SCOPES_MODES:
        return
    if isinstance(value, list) and all(
        isinstance(scope, list) and all(isinstance(tag, str) for tag in scope) for scope in value
    ):
        return
    raise ValueError(
        f"{name} must be one of {', '.join(OBSERVATION_SCOPES_MODES)} or a list of tag lists "
        f'(e.g. [["topic:*"]]), got {value!r}'
    )


def _parse_observation_scopes_env(raw: str | None) -> str | list | None:
    """A mode name (``combined``, ``shared`` ...) as-is, or a JSON scope list (``[["topic:*"]]``)."""
    if not raw or not raw.strip():
        return None
    raw = raw.strip()
    if raw.startswith("["):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid {ENV_DEFAULT_OBSERVATION_SCOPES}: invalid JSON: {e}") from e
    else:
        value = raw
    validate_observation_scopes(value, ENV_DEFAULT_OBSERVATION_SCOPES)
    return value


def _parse_boolean_env(env_name: str, default: bool) -> bool:
    """Parse a boolean environment variable, rejecting ambiguous values."""
    raw = os.getenv(env_name)
    if raw is None:
        return default

    normalized = raw.strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    raise ValueError(f"Invalid {env_name} value {raw!r}: expected true, false, 1, or 0")


def _parse_float_env(env_name: str, default: float) -> float:
    """Parse a float environment variable, falling back on an unusable value.

    Deliberately lenient: these tune a refresh loop, and a typo that halted start-up
    would be a worse outcome than one that runs on the documented default and says so.
    """
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s; using %s", env_name, default)
        return default


def _parse_tristate_bool(env_name: str, raw: str | None) -> bool | None:
    """Parse a boolean env var whose *absence* is meaningful, not just a default.

    Unset (or empty) returns ``None``, which callers read as "no opinion" rather
    than as False — the difference between an operator who has not configured
    something and one who has turned it off.
    """
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    raise ValueError(f"Invalid {env_name} value {raw!r}: expected true, false, 1, or 0")


# Per-operation LLM configuration (optional, falls back to global LLM config)
ENV_RETAIN_LLM_PROVIDER = "HINDSIGHT_API_RETAIN_LLM_PROVIDER"
ENV_RETAIN_LLM_API_KEY = "HINDSIGHT_API_RETAIN_LLM_API_KEY"
ENV_RETAIN_LLM_MODEL = "HINDSIGHT_API_RETAIN_LLM_MODEL"
ENV_RETAIN_LLM_BASE_URL = "HINDSIGHT_API_RETAIN_LLM_BASE_URL"

# The vision slot. Extraction uses these ONLY for a chunk that actually carries
# an attachment, falling back to the retain LLM (and then the base LLM) when
# unset — so a bank can keep a cheap text model for the overwhelming majority of
# chunks and pay for a vision model only where one is needed. Before this, a
# single attachment anywhere forced the whole bank onto a vision-capable model.
ENV_VLM_PROVIDER = "HINDSIGHT_API_VLM_PROVIDER"
ENV_VLM_API_KEY = "HINDSIGHT_API_VLM_API_KEY"
ENV_VLM_MODEL = "HINDSIGHT_API_VLM_MODEL"
ENV_VLM_BASE_URL = "HINDSIGHT_API_VLM_BASE_URL"
ENV_VLM_REASONING_EFFORT = "HINDSIGHT_API_VLM_REASONING_EFFORT"
ENV_VLM_EXTRA_BODY = "HINDSIGHT_API_VLM_EXTRA_BODY"
ENV_VLM_CACHE_AFFINITY = "HINDSIGHT_API_VLM_CACHE_AFFINITY"
ENV_VLM_TIMEOUT = "HINDSIGHT_API_VLM_TIMEOUT"
ENV_VLM_MAX_RETRIES = "HINDSIGHT_API_VLM_MAX_RETRIES"
ENV_VLM_INITIAL_BACKOFF = "HINDSIGHT_API_VLM_INITIAL_BACKOFF"
ENV_VLM_MAX_BACKOFF = "HINDSIGHT_API_VLM_MAX_BACKOFF"
ENV_RETAIN_LLM_MAX_CONCURRENT = "HINDSIGHT_API_RETAIN_LLM_MAX_CONCURRENT"
ENV_RETAIN_LLM_MAX_RETRIES = "HINDSIGHT_API_RETAIN_LLM_MAX_RETRIES"
ENV_RETAIN_LLM_INITIAL_BACKOFF = "HINDSIGHT_API_RETAIN_LLM_INITIAL_BACKOFF"
ENV_RETAIN_LLM_MAX_BACKOFF = "HINDSIGHT_API_RETAIN_LLM_MAX_BACKOFF"
ENV_RETAIN_LLM_TIMEOUT = "HINDSIGHT_API_RETAIN_LLM_TIMEOUT"
ENV_RETAIN_LLM_LITELLMROUTER_CONFIG = "HINDSIGHT_API_RETAIN_LLM_LITELLMROUTER_CONFIG"
ENV_RETAIN_LLM_REASONING_EFFORT = "HINDSIGHT_API_RETAIN_LLM_REASONING_EFFORT"
ENV_RETAIN_LLM_EXTRA_BODY = "HINDSIGHT_API_RETAIN_LLM_EXTRA_BODY"
ENV_RETAIN_LLM_CACHE_AFFINITY = "HINDSIGHT_API_RETAIN_LLM_CACHE_AFFINITY"

# Fireworks AI batch inference. Fireworks' batch API is a proprietary
# account-scoped dataset/job REST API on a control-plane host, distinct from the
# OpenAI-compatible inference host. account_id is REQUIRED for batch retain
# (the control-plane endpoints are /v1/accounts/{account_id}/...). Static,
# server-level config — it pairs with the Fireworks API key.
ENV_FIREWORKS_ACCOUNT_ID = "HINDSIGHT_API_FIREWORKS_ACCOUNT_ID"
ENV_FIREWORKS_BATCH_BASE_URL = "HINDSIGHT_API_FIREWORKS_BATCH_BASE_URL"
ENV_FIREWORKS_BATCH_MAX_WAIT_SECONDS = "HINDSIGHT_API_FIREWORKS_BATCH_MAX_WAIT_SECONDS"
DEFAULT_FIREWORKS_BATCH_BASE_URL = "https://api.fireworks.ai"
DEFAULT_FIREWORKS_BATCH_MAX_WAIT_SECONDS = 86_400  # 24h — Fireworks' max job timeout

ENV_REFLECT_LLM_PROVIDER = "HINDSIGHT_API_REFLECT_LLM_PROVIDER"
ENV_REFLECT_LLM_API_KEY = "HINDSIGHT_API_REFLECT_LLM_API_KEY"
ENV_REFLECT_LLM_MODEL = "HINDSIGHT_API_REFLECT_LLM_MODEL"
ENV_REFLECT_LLM_BASE_URL = "HINDSIGHT_API_REFLECT_LLM_BASE_URL"
ENV_REFLECT_LLM_MAX_CONCURRENT = "HINDSIGHT_API_REFLECT_LLM_MAX_CONCURRENT"
ENV_REFLECT_LLM_MAX_RETRIES = "HINDSIGHT_API_REFLECT_LLM_MAX_RETRIES"
ENV_REFLECT_LLM_INITIAL_BACKOFF = "HINDSIGHT_API_REFLECT_LLM_INITIAL_BACKOFF"
ENV_REFLECT_LLM_MAX_BACKOFF = "HINDSIGHT_API_REFLECT_LLM_MAX_BACKOFF"
ENV_REFLECT_LLM_TIMEOUT = "HINDSIGHT_API_REFLECT_LLM_TIMEOUT"
ENV_REFLECT_LLM_LITELLMROUTER_CONFIG = "HINDSIGHT_API_REFLECT_LLM_LITELLMROUTER_CONFIG"
ENV_REFLECT_LLM_REASONING_EFFORT = "HINDSIGHT_API_REFLECT_LLM_REASONING_EFFORT"
ENV_REFLECT_LLM_EXTRA_BODY = "HINDSIGHT_API_REFLECT_LLM_EXTRA_BODY"
ENV_REFLECT_LLM_CACHE_AFFINITY = "HINDSIGHT_API_REFLECT_LLM_CACHE_AFFINITY"

ENV_CONSOLIDATION_LLM_PROVIDER = "HINDSIGHT_API_CONSOLIDATION_LLM_PROVIDER"
ENV_CONSOLIDATION_LLM_API_KEY = "HINDSIGHT_API_CONSOLIDATION_LLM_API_KEY"
ENV_CONSOLIDATION_LLM_MODEL = "HINDSIGHT_API_CONSOLIDATION_LLM_MODEL"
ENV_CONSOLIDATION_LLM_BASE_URL = "HINDSIGHT_API_CONSOLIDATION_LLM_BASE_URL"
ENV_CONSOLIDATION_LLM_MAX_CONCURRENT = "HINDSIGHT_API_CONSOLIDATION_LLM_MAX_CONCURRENT"
ENV_CONSOLIDATION_LLM_MAX_RETRIES = "HINDSIGHT_API_CONSOLIDATION_LLM_MAX_RETRIES"
ENV_CONSOLIDATION_LLM_INITIAL_BACKOFF = "HINDSIGHT_API_CONSOLIDATION_LLM_INITIAL_BACKOFF"
ENV_CONSOLIDATION_LLM_MAX_BACKOFF = "HINDSIGHT_API_CONSOLIDATION_LLM_MAX_BACKOFF"
ENV_CONSOLIDATION_LLM_TIMEOUT = "HINDSIGHT_API_CONSOLIDATION_LLM_TIMEOUT"
ENV_CONSOLIDATION_LLM_LITELLMROUTER_CONFIG = "HINDSIGHT_API_CONSOLIDATION_LLM_LITELLMROUTER_CONFIG"
ENV_CONSOLIDATION_LLM_REASONING_EFFORT = "HINDSIGHT_API_CONSOLIDATION_LLM_REASONING_EFFORT"
ENV_CONSOLIDATION_LLM_EXTRA_BODY = "HINDSIGHT_API_CONSOLIDATION_LLM_EXTRA_BODY"
ENV_CONSOLIDATION_LLM_CACHE_AFFINITY = "HINDSIGHT_API_CONSOLIDATION_LLM_CACHE_AFFINITY"

# Automatic mental-model refresh runs the reflect pipeline in the background, so it
# shares REFLECT_LLM_* by default. This group lets it diverge: on a single-GPU
# self-hosted box the interactive reflect wants a thinking model while the background
# refresh wants a fast no-think one that cannot blow the wall timeout or starve the
# interactive stream (issue #4463). Every field falls back to its REFLECT_LLM_*
# counterpart, which in turn falls back to the global LLM_*.
ENV_MENTAL_MODEL_REFRESH_LLM_PROVIDER = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_PROVIDER"
ENV_MENTAL_MODEL_REFRESH_LLM_API_KEY = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_API_KEY"
ENV_MENTAL_MODEL_REFRESH_LLM_MODEL = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_MODEL"
ENV_MENTAL_MODEL_REFRESH_LLM_BASE_URL = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_BASE_URL"
ENV_MENTAL_MODEL_REFRESH_LLM_MAX_CONCURRENT = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_MAX_CONCURRENT"
ENV_MENTAL_MODEL_REFRESH_LLM_MAX_RETRIES = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_MAX_RETRIES"
ENV_MENTAL_MODEL_REFRESH_LLM_INITIAL_BACKOFF = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_INITIAL_BACKOFF"
ENV_MENTAL_MODEL_REFRESH_LLM_MAX_BACKOFF = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_MAX_BACKOFF"
ENV_MENTAL_MODEL_REFRESH_LLM_TIMEOUT = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_TIMEOUT"
ENV_MENTAL_MODEL_REFRESH_LLM_LITELLMROUTER_CONFIG = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_LITELLMROUTER_CONFIG"
ENV_MENTAL_MODEL_REFRESH_LLM_REASONING_EFFORT = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_REASONING_EFFORT"
ENV_MENTAL_MODEL_REFRESH_LLM_EXTRA_BODY = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_EXTRA_BODY"
ENV_MENTAL_MODEL_REFRESH_LLM_CACHE_AFFINITY = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_CACHE_AFFINITY"

ENV_EMBEDDINGS_PROVIDER = "HINDSIGHT_API_EMBEDDINGS_PROVIDER"

# Per-side embeddings (optional). Recall queries embed through the QUERY side, everything
# that is stored (retain, consolidation, imports, pages) through the PASSAGE side
# (facts, observations and mental models).
# A side is "the main embeddings config, with any HINDSIGHT_API_<SIDE>_EMBEDDINGS_<X> laid
# over HINDSIGHT_API_EMBEDDINGS_<X>" — the same inherit-then-specialize shape as the
# per-operation LLM settings (HINDSIGHT_API_RETAIN_LLM_*), but over every embeddings
# variable, so either side can switch provider (local on one side, remote on the other).
EMBEDDINGS_SIDE_QUERY = "QUERY"
EMBEDDINGS_SIDE_PASSAGE = "PASSAGE"
# The knowledge banks' text embedder ("text" provider), when it is not the memory banks' own:
# HINDSIGHT_API_KB_TEXT_EMBEDDINGS_<X> for any HINDSIGHT_API_EMBEDDINGS_<X>.
EMBEDDINGS_SIDE_KB_TEXT = "KB_TEXT"
_ENV_EMBEDDINGS_PREFIX = "HINDSIGHT_API_EMBEDDINGS_"
# Provider-agnostic asymmetric prefixes: applied client-side by every provider that
# is plain text-in/vector-out (tei, litellm, litellm-sdk, openai-compatible). Providers
# with a native asymmetry mechanism (local, zeroentropy) ignore them; onnx has its own
# pair below because its defaults are non-empty.
ENV_EMBEDDINGS_QUERY_PREFIX = "HINDSIGHT_API_EMBEDDINGS_QUERY_PREFIX"
ENV_EMBEDDINGS_PASSAGE_PREFIX = "HINDSIGHT_API_EMBEDDINGS_PASSAGE_PREFIX"
ENV_EMBEDDINGS_LOCAL_MODEL = "HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL"
ENV_EMBEDDINGS_LOCAL_FORCE_CPU = "HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU"
ENV_EMBEDDINGS_LOCAL_TRUST_REMOTE_CODE = "HINDSIGHT_API_EMBEDDINGS_LOCAL_TRUST_REMOTE_CODE"
ENV_EMBEDDINGS_LOCAL_MAX_CONCURRENT = "HINDSIGHT_API_EMBEDDINGS_LOCAL_MAX_CONCURRENT"
ENV_EMBEDDINGS_ONNX_MODEL_ID = "HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_ID"
ENV_EMBEDDINGS_ONNX_MODEL_PATH = "HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_PATH"
ENV_EMBEDDINGS_ONNX_TOKENIZER_NAME_OR_PATH = "HINDSIGHT_API_EMBEDDINGS_ONNX_TOKENIZER_NAME_OR_PATH"
ENV_EMBEDDINGS_ONNX_FILE = "HINDSIGHT_API_EMBEDDINGS_ONNX_FILE"
ENV_EMBEDDINGS_ONNX_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_ONNX_DIMENSIONS"
ENV_EMBEDDINGS_ONNX_MAX_TOKENS = "HINDSIGHT_API_EMBEDDINGS_ONNX_MAX_TOKENS"
ENV_EMBEDDINGS_ONNX_POOLING = "HINDSIGHT_API_EMBEDDINGS_ONNX_POOLING"
ENV_EMBEDDINGS_ONNX_NORMALIZE = "HINDSIGHT_API_EMBEDDINGS_ONNX_NORMALIZE"
ENV_EMBEDDINGS_ONNX_QUERY_PREFIX = "HINDSIGHT_API_EMBEDDINGS_ONNX_QUERY_PREFIX"
ENV_EMBEDDINGS_ONNX_PASSAGE_PREFIX = "HINDSIGHT_API_EMBEDDINGS_ONNX_PASSAGE_PREFIX"
ENV_EMBEDDINGS_ONNX_OUTPUT_NAME = "HINDSIGHT_API_EMBEDDINGS_ONNX_OUTPUT_NAME"
ENV_EMBEDDINGS_ONNX_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_ONNX_BATCH_SIZE"
ENV_EMBEDDINGS_ONNX_CPU_MEM_ARENA = "HINDSIGHT_API_EMBEDDINGS_ONNX_CPU_MEM_ARENA"
ENV_EMBEDDINGS_ONNX_DEVICE = "HINDSIGHT_API_EMBEDDINGS_ONNX_DEVICE"
ENV_EMBEDDINGS_ONNX_CUDA_DEVICE_ID = "HINDSIGHT_API_EMBEDDINGS_ONNX_CUDA_DEVICE_ID"
ENV_EMBEDDINGS_TEI_URL = "HINDSIGHT_API_EMBEDDINGS_TEI_URL"
ENV_EMBEDDINGS_TEI_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_TEI_BATCH_SIZE"
ENV_EMBEDDINGS_OPENAI_API_KEY = "HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY"
ENV_EMBEDDINGS_OPENAI_MODEL = "HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"
ENV_EMBEDDINGS_OPENAI_BASE_URL = "HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL"
ENV_EMBEDDINGS_OPENAI_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_OPENAI_BATCH_SIZE"
ENV_EMBEDDINGS_OPENAI_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS"
ENV_EMBEDDINGS_OPENAI_EXTRA_BODY = "HINDSIGHT_API_EMBEDDINGS_OPENAI_EXTRA_BODY"

# How many embedding requests a remote provider keeps in flight for one encode()
# call. Applies to every remote provider, not just one.
ENV_EMBEDDINGS_MAX_CONCURRENT_REQUESTS = "HINDSIGHT_API_EMBEDDINGS_MAX_CONCURRENT_REQUESTS"

# Retry/backoff for remote embedding APIs. Recall embeds its query inline on the
# request path, so a single upstream 5xx must not surface as a user-visible 500.
ENV_EMBEDDINGS_MAX_RETRIES = "HINDSIGHT_API_EMBEDDINGS_MAX_RETRIES"
ENV_EMBEDDINGS_INITIAL_BACKOFF = "HINDSIGHT_API_EMBEDDINGS_INITIAL_BACKOFF"
ENV_EMBEDDINGS_MAX_BACKOFF = "HINDSIGHT_API_EMBEDDINGS_MAX_BACKOFF"
ENV_EMBEDDINGS_RETRY_BUDGET = "HINDSIGHT_API_EMBEDDINGS_RETRY_BUDGET"

# Retry/backoff for remote reranker APIs. Rerank sits on the same synchronous recall
# path as the query embedding, and with no fallback chain configured (the default) a
# single upstream 429 used to fail the whole recall (#4134). Budgeted tighter than the
# embedding twin: rerank runs after retrieval, so its latency is added to a request
# that has already spent time.
ENV_RERANKER_MAX_RETRIES = "HINDSIGHT_API_RERANKER_MAX_RETRIES"
ENV_RERANKER_INITIAL_BACKOFF = "HINDSIGHT_API_RERANKER_INITIAL_BACKOFF"
ENV_RERANKER_MAX_BACKOFF = "HINDSIGHT_API_RERANKER_MAX_BACKOFF"
ENV_RERANKER_RETRY_BUDGET = "HINDSIGHT_API_RERANKER_RETRY_BUDGET"

# Gemini/Vertex AI embeddings configuration
ENV_EMBEDDINGS_GEMINI_API_KEY = "HINDSIGHT_API_EMBEDDINGS_GEMINI_API_KEY"
ENV_EMBEDDINGS_GEMINI_MODEL = "HINDSIGHT_API_EMBEDDINGS_GEMINI_MODEL"
ENV_EMBEDDINGS_GEMINI_OUTPUT_DIMENSIONALITY = "HINDSIGHT_API_EMBEDDINGS_GEMINI_OUTPUT_DIMENSIONALITY"
ENV_EMBEDDINGS_GEMINI_FORCE_IPV4 = "HINDSIGHT_API_EMBEDDINGS_GEMINI_FORCE_IPV4"
ENV_EMBEDDINGS_GEMINI_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_GEMINI_BATCH_SIZE"
ENV_EMBEDDINGS_VERTEXAI_PROJECT_ID = "HINDSIGHT_API_EMBEDDINGS_VERTEXAI_PROJECT_ID"
ENV_EMBEDDINGS_VERTEXAI_REGION = "HINDSIGHT_API_EMBEDDINGS_VERTEXAI_REGION"
ENV_EMBEDDINGS_VERTEXAI_SERVICE_ACCOUNT_KEY = "HINDSIGHT_API_EMBEDDINGS_VERTEXAI_SERVICE_ACCOUNT_KEY"

# Cohere configuration (separate for embeddings and reranker)
ENV_EMBEDDINGS_COHERE_API_KEY = "HINDSIGHT_API_EMBEDDINGS_COHERE_API_KEY"
ENV_EMBEDDINGS_COHERE_MODEL = "HINDSIGHT_API_EMBEDDINGS_COHERE_MODEL"
ENV_EMBEDDINGS_COHERE_BASE_URL = "HINDSIGHT_API_EMBEDDINGS_COHERE_BASE_URL"
ENV_EMBEDDINGS_COHERE_OUTPUT_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_COHERE_OUTPUT_DIMENSIONS"
ENV_RERANKER_COHERE_API_KEY = "HINDSIGHT_API_RERANKER_COHERE_API_KEY"
ENV_RERANKER_COHERE_MODEL = "HINDSIGHT_API_RERANKER_COHERE_MODEL"
ENV_RERANKER_COHERE_BASE_URL = "HINDSIGHT_API_RERANKER_COHERE_BASE_URL"

# OpenRouter configuration (embeddings and reranker)
ENV_OPENROUTER_API_KEY = "HINDSIGHT_API_OPENROUTER_API_KEY"
ENV_EMBEDDINGS_OPENROUTER_API_KEY = "HINDSIGHT_API_EMBEDDINGS_OPENROUTER_API_KEY"
ENV_EMBEDDINGS_OPENROUTER_MODEL = "HINDSIGHT_API_EMBEDDINGS_OPENROUTER_MODEL"
ENV_RERANKER_OPENROUTER_API_KEY = "HINDSIGHT_API_RERANKER_OPENROUTER_API_KEY"
ENV_RERANKER_OPENROUTER_MODEL = "HINDSIGHT_API_RERANKER_OPENROUTER_MODEL"
ENV_RERANKER_OPENROUTER_BASE_URL = "HINDSIGHT_API_RERANKER_OPENROUTER_BASE_URL"

# Requesty configuration (OpenAI-compatible gateway; embeddings)
ENV_REQUESTY_API_KEY = "HINDSIGHT_API_REQUESTY_API_KEY"
ENV_EMBEDDINGS_REQUESTY_API_KEY = "HINDSIGHT_API_EMBEDDINGS_REQUESTY_API_KEY"
ENV_EMBEDDINGS_HINDSIGHT_API_KEY = "HINDSIGHT_API_EMBEDDINGS_HINDSIGHT_API_KEY"
ENV_EMBEDDINGS_REQUESTY_MODEL = "HINDSIGHT_API_EMBEDDINGS_REQUESTY_MODEL"

# ZeroEntropy configuration (embeddings)
ENV_EMBEDDINGS_ZEROENTROPY_API_KEY = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_API_KEY"
ENV_EMBEDDINGS_ZEROENTROPY_MODEL = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_MODEL"
ENV_EMBEDDINGS_ZEROENTROPY_BASE_URL = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_BASE_URL"
ENV_EMBEDDINGS_ZEROENTROPY_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_DIMENSIONS"
ENV_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT"
ENV_EMBEDDINGS_ZEROENTROPY_LATENCY = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_LATENCY"
ENV_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE"

# NVIDIA NIM embeddings (OpenAI-shaped /embeddings plus a required input_type)
ENV_EMBEDDINGS_NVIDIA_API_KEY = "HINDSIGHT_API_EMBEDDINGS_NVIDIA_API_KEY"
ENV_EMBEDDINGS_NVIDIA_MODEL = "HINDSIGHT_API_EMBEDDINGS_NVIDIA_MODEL"
ENV_EMBEDDINGS_NVIDIA_BASE_URL = "HINDSIGHT_API_EMBEDDINGS_NVIDIA_BASE_URL"
ENV_EMBEDDINGS_NVIDIA_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_NVIDIA_DIMENSIONS"
ENV_EMBEDDINGS_NVIDIA_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_NVIDIA_BATCH_SIZE"

# Deprecated: Legacy shared Cohere API key (for backward compatibility)
ENV_COHERE_API_KEY = "HINDSIGHT_API_COHERE_API_KEY"

# LiteLLM configuration (separate for embeddings and reranker)
ENV_EMBEDDINGS_LITELLM_API_BASE = "HINDSIGHT_API_EMBEDDINGS_LITELLM_API_BASE"
ENV_EMBEDDINGS_LITELLM_API_KEY = "HINDSIGHT_API_EMBEDDINGS_LITELLM_API_KEY"
ENV_EMBEDDINGS_LITELLM_MODEL = "HINDSIGHT_API_EMBEDDINGS_LITELLM_MODEL"
ENV_EMBEDDINGS_LITELLM_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_LITELLM_DIMENSIONS"
ENV_RERANKER_LITELLM_API_BASE = "HINDSIGHT_API_RERANKER_LITELLM_API_BASE"
ENV_RERANKER_LITELLM_API_KEY = "HINDSIGHT_API_RERANKER_LITELLM_API_KEY"
ENV_RERANKER_LITELLM_MODEL = "HINDSIGHT_API_RERANKER_LITELLM_MODEL"
# Deprecated alias of ENV_RERANKER_MAX_TOKENS_PER_CANDIDATE, folded into it at load time.
ENV_RERANKER_LITELLM_MAX_TOKENS_PER_DOC = "HINDSIGHT_API_RERANKER_LITELLM_MAX_TOKENS_PER_DOC"
# Provider-agnostic per-candidate truncation cap (tokens, see ENV_TOKENIZER_ENCODING).
ENV_RERANKER_MAX_TOKENS_PER_CANDIDATE = "HINDSIGHT_API_RERANKER_MAX_TOKENS_PER_CANDIDATE"

# LiteLLM SDK configuration (direct API access, no proxy needed)
ENV_EMBEDDINGS_LITELLM_SDK_API_KEY = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_API_KEY"
ENV_EMBEDDINGS_LITELLM_SDK_MODEL = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_MODEL"
ENV_EMBEDDINGS_LITELLM_SDK_MODEL_ID = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_MODEL_ID"
ENV_EMBEDDINGS_LITELLM_SDK_API_BASE = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_API_BASE"
ENV_EMBEDDINGS_LITELLM_SDK_OUTPUT_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_OUTPUT_DIMENSIONS"
ENV_EMBEDDINGS_LITELLM_SDK_ENCODING_FORMAT = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_ENCODING_FORMAT"
# Provider-agnostic per-input truncation cap (tokens, see ENV_TOKENIZER_ENCODING).
ENV_EMBEDDINGS_MAX_INPUT_TOKENS = "HINDSIGHT_API_EMBEDDINGS_MAX_INPUT_TOKENS"
# Deprecated alias kept so existing deployments keep working; folded into
# ENV_EMBEDDINGS_MAX_INPUT_TOKENS (the generic name) at load time.
ENV_EMBEDDINGS_LITELLM_SDK_MAX_INPUT_TOKENS = "HINDSIGHT_API_EMBEDDINGS_LITELLM_SDK_MAX_INPUT_TOKENS"
ENV_RERANKER_LITELLM_SDK_API_KEY = "HINDSIGHT_API_RERANKER_LITELLM_SDK_API_KEY"
ENV_RERANKER_LITELLM_SDK_MODEL = "HINDSIGHT_API_RERANKER_LITELLM_SDK_MODEL"
ENV_RERANKER_LITELLM_SDK_API_BASE = "HINDSIGHT_API_RERANKER_LITELLM_SDK_API_BASE"

# Deprecated: Legacy shared LiteLLM config (for backward compatibility)
ENV_LITELLM_API_BASE = "HINDSIGHT_API_LITELLM_API_BASE"
ENV_LITELLM_API_KEY = "HINDSIGHT_API_LITELLM_API_KEY"

ENV_RERANKER_PROVIDER = "HINDSIGHT_API_RERANKER_PROVIDER"
ENV_RERANKER_SEND_BANK_AS_HEADER = "HINDSIGHT_API_RERANKER_SEND_BANK_AS_HEADER"
ENV_RERANKER_LOCAL_MODEL = "HINDSIGHT_API_RERANKER_LOCAL_MODEL"
ENV_RERANKER_LOCAL_FORCE_CPU = "HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU"
ENV_RERANKER_LOCAL_MAX_CONCURRENT = "HINDSIGHT_API_RERANKER_LOCAL_MAX_CONCURRENT"
ENV_RERANKER_LOCAL_TRUST_REMOTE_CODE = "HINDSIGHT_API_RERANKER_LOCAL_TRUST_REMOTE_CODE"
ENV_RERANKER_LOCAL_FP16 = "HINDSIGHT_API_RERANKER_LOCAL_FP16"
ENV_RERANKER_LOCAL_BUCKET_BATCHING = "HINDSIGHT_API_RERANKER_LOCAL_BUCKET_BATCHING"
ENV_RERANKER_LOCAL_BATCH_SIZE = "HINDSIGHT_API_RERANKER_LOCAL_BATCH_SIZE"
ENV_RERANKER_LOCAL_TIMEOUT = "HINDSIGHT_API_RERANKER_LOCAL_TIMEOUT"
ENV_RERANKER_TEI_URL = "HINDSIGHT_API_RERANKER_TEI_URL"
ENV_RERANKER_TEI_BATCH_SIZE = "HINDSIGHT_API_RERANKER_TEI_BATCH_SIZE"
ENV_RERANKER_TEI_MAX_CONCURRENT = "HINDSIGHT_API_RERANKER_TEI_MAX_CONCURRENT"
ENV_RERANKER_TEI_HTTP_TIMEOUT = "HINDSIGHT_API_RERANKER_TEI_HTTP_TIMEOUT"
ENV_RERANKER_COHERE_TIMEOUT = "HINDSIGHT_API_RERANKER_COHERE_TIMEOUT"
ENV_RERANKER_COHERE_MAX_CONCURRENT = "HINDSIGHT_API_RERANKER_COHERE_MAX_CONCURRENT"
ENV_RERANKER_OPENROUTER_TIMEOUT = "HINDSIGHT_API_RERANKER_OPENROUTER_TIMEOUT"
ENV_RERANKER_ZEROENTROPY_TIMEOUT = "HINDSIGHT_API_RERANKER_ZEROENTROPY_TIMEOUT"
ENV_RERANKER_SILICONFLOW_TIMEOUT = "HINDSIGHT_API_RERANKER_SILICONFLOW_TIMEOUT"
ENV_RERANKER_ALIBABA_TIMEOUT = "HINDSIGHT_API_RERANKER_ALIBABA_TIMEOUT"
ENV_RERANKER_LITELLM_TIMEOUT = "HINDSIGHT_API_RERANKER_LITELLM_TIMEOUT"
ENV_RERANKER_LITELLM_SDK_TIMEOUT = "HINDSIGHT_API_RERANKER_LITELLM_SDK_TIMEOUT"
ENV_RERANKER_GOOGLE_TIMEOUT = "HINDSIGHT_API_RERANKER_GOOGLE_TIMEOUT"
ENV_RERANKER_MAX_CANDIDATES = "HINDSIGHT_API_RERANKER_MAX_CANDIDATES"
# Per-budget override of the reranker candidate cap. 0 (default) = unset → fall back to
# ENV_RERANKER_MAX_CANDIDATES, so the mapping is fully backwards-compatible until set.
ENV_RERANKER_MAX_CANDIDATES_LOW = "HINDSIGHT_API_RERANKER_MAX_CANDIDATES_LOW"
ENV_RERANKER_MAX_CANDIDATES_MID = "HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID"
ENV_RERANKER_MAX_CANDIDATES_HIGH = "HINDSIGHT_API_RERANKER_MAX_CANDIDATES_HIGH"
ENV_SEMANTIC_MIN_SIMILARITY = "HINDSIGHT_API_SEMANTIC_MIN_SIMILARITY"
ENV_GRAPH_SEED_MIN_SIMILARITY = "HINDSIGHT_API_GRAPH_SEED_MIN_SIMILARITY"
ENV_TEMPORAL_SEMANTIC_MIN_SIMILARITY = "HINDSIGHT_API_TEMPORAL_SEMANTIC_MIN_SIMILARITY"
ENV_SEMANTIC_LINK_MIN_SIMILARITY = "HINDSIGHT_API_SEMANTIC_LINK_MIN_SIMILARITY"
ENV_RERANKER_FLASHRANK_MODEL = "HINDSIGHT_API_RERANKER_FLASHRANK_MODEL"
ENV_RERANKER_FLASHRANK_CACHE_DIR = "HINDSIGHT_API_RERANKER_FLASHRANK_CACHE_DIR"
ENV_RERANKER_FLASHRANK_CPU_MEM_ARENA = "HINDSIGHT_API_RERANKER_FLASHRANK_CPU_MEM_ARENA"
ENV_RERANKER_FLASHRANK_BATCH_SIZE = "HINDSIGHT_API_RERANKER_FLASHRANK_BATCH_SIZE"

# ZeroEntropy configuration (reranker only)
ENV_RERANKER_ZEROENTROPY_API_KEY = "HINDSIGHT_API_RERANKER_ZEROENTROPY_API_KEY"
ENV_RERANKER_ZEROENTROPY_MODEL = "HINDSIGHT_API_RERANKER_ZEROENTROPY_MODEL"
ENV_RERANKER_ZEROENTROPY_BASE_URL = "HINDSIGHT_API_RERANKER_ZEROENTROPY_BASE_URL"

# SiliconFlow configuration (reranker only; Cohere-compatible /rerank endpoint)
ENV_RERANKER_SILICONFLOW_API_KEY = "HINDSIGHT_API_RERANKER_SILICONFLOW_API_KEY"
ENV_RERANKER_SILICONFLOW_MODEL = "HINDSIGHT_API_RERANKER_SILICONFLOW_MODEL"
ENV_RERANKER_SILICONFLOW_BASE_URL = "HINDSIGHT_API_RERANKER_SILICONFLOW_BASE_URL"

# NVIDIA NIM configuration (reranker only; native /retrieval/<model>/reranking endpoint)
ENV_RERANKER_NVIDIA_API_KEY = "HINDSIGHT_API_RERANKER_NVIDIA_API_KEY"
ENV_RERANKER_NVIDIA_MODEL = "HINDSIGHT_API_RERANKER_NVIDIA_MODEL"
ENV_RERANKER_NVIDIA_BASE_URL = "HINDSIGHT_API_RERANKER_NVIDIA_BASE_URL"
ENV_RERANKER_NVIDIA_TIMEOUT = "HINDSIGHT_API_RERANKER_NVIDIA_TIMEOUT"
ENV_RERANKER_NVIDIA_BATCH_SIZE = "HINDSIGHT_API_RERANKER_NVIDIA_BATCH_SIZE"
ENV_RERANKER_NVIDIA_MAX_CONCURRENT = "HINDSIGHT_API_RERANKER_NVIDIA_MAX_CONCURRENT"

# TypeSafe configuration (reranker only; typed-question API, not a /rerank endpoint).
# Deprecated: set up the shared decision model (ENV_DECISION_MODEL_* below) instead.
ENV_RERANKER_TYPESAFE_API_KEY = "HINDSIGHT_API_RERANKER_TYPESAFE_API_KEY"
ENV_RERANKER_HINDSIGHT_API_KEY = "HINDSIGHT_API_RERANKER_HINDSIGHT_API_KEY"
ENV_RERANKER_TYPESAFE_MODEL = "HINDSIGHT_API_RERANKER_TYPESAFE_MODEL"
ENV_RERANKER_TYPESAFE_BASE_URL = "HINDSIGHT_API_RERANKER_TYPESAFE_BASE_URL"
ENV_RERANKER_TYPESAFE_TIMEOUT = "HINDSIGHT_API_RERANKER_TYPESAFE_TIMEOUT"
ENV_RERANKER_TYPESAFE_MAX_CONCURRENT = "HINDSIGHT_API_RERANKER_TYPESAFE_MAX_CONCURRENT"
ENV_RERANKER_TYPESAFE_PRUNE_CANDIDATES = "HINDSIGHT_API_RERANKER_TYPESAFE_PRUNE_CANDIDATES"

# Alibaba Cloud DashScope configuration (reranker only)
ENV_RERANKER_ALIBABA_API_KEY = "HINDSIGHT_API_RERANKER_ALIBABA_API_KEY"
ENV_RERANKER_ALIBABA_MODEL = "HINDSIGHT_API_RERANKER_ALIBABA_MODEL"

# Google Discovery Engine reranker configuration
ENV_RERANKER_GOOGLE_MODEL = "HINDSIGHT_API_RERANKER_GOOGLE_MODEL"
ENV_RERANKER_GOOGLE_PROJECT_ID = "HINDSIGHT_API_RERANKER_GOOGLE_PROJECT_ID"
ENV_RERANKER_GOOGLE_SERVICE_ACCOUNT_KEY = "HINDSIGHT_API_RERANKER_GOOGLE_SERVICE_ACCOUNT_KEY"

# Decision model (TypeSafe System One): set up once, shared by every operation that supports
# one. Separate from the deprecated typesafe reranker above, which keeps its own settings. Each operation may override provider/key/model/URL with
# HINDSIGHT_API_{RECALL,REFLECT,CONSOLIDATION}_DECISION_MODEL_* (see _decision_model_env).
ENV_DECISION_MODEL_PROVIDER = "HINDSIGHT_API_DECISION_MODEL_PROVIDER"
ENV_DECISION_MODEL_API_KEY = "HINDSIGHT_API_DECISION_MODEL_API_KEY"
ENV_DECISION_MODEL_MODEL = "HINDSIGHT_API_DECISION_MODEL_MODEL"
ENV_DECISION_MODEL_BASE_URL = "HINDSIGHT_API_DECISION_MODEL_BASE_URL"
ENV_DECISION_MODEL_TIMEOUT = "HINDSIGHT_API_DECISION_MODEL_TIMEOUT"
ENV_DECISION_MODEL_MAX_CONCURRENT = "HINDSIGHT_API_DECISION_MODEL_MAX_CONCURRENT"
ENV_DECISION_MODEL_MAX_REQUEST_TOKENS = "HINDSIGHT_API_DECISION_MODEL_MAX_REQUEST_TOKENS"
ENV_DECISION_MODEL_VISION = "HINDSIGHT_API_DECISION_MODEL_VISION"
ENV_DECISION_MODEL_TOKENIZER = "HINDSIGHT_API_DECISION_MODEL_TOKENIZER"
ENV_RECALL_DECISION_MODEL_PRUNE = "HINDSIGHT_API_RECALL_DECISION_MODEL_PRUNE"
ENV_RECALL_DECISION_MODEL_DEDUP = "HINDSIGHT_API_RECALL_DECISION_MODEL_DEDUP"
ENV_RECALL_DECISION_MODEL_FALLBACK = "HINDSIGHT_API_RECALL_DECISION_MODEL_FALLBACK"

ENV_VECTOR_EXTENSION = "HINDSIGHT_API_VECTOR_EXTENSION"
ENV_ANN_ITERATIVE_SCAN = "HINDSIGHT_API_ANN_ITERATIVE_SCAN"
ENV_ANN_MAX_SCAN_TUPLES = "HINDSIGHT_API_ANN_MAX_SCAN_TUPLES"
ENV_TEXT_SEARCH_EXTENSION = "HINDSIGHT_API_TEXT_SEARCH_EXTENSION"
ENV_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE = "HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE"
ENV_TEXT_SEARCH_EXTENSION_PG_SEARCH_TOKENIZER = "HINDSIGHT_API_TEXT_SEARCH_EXTENSION_PG_SEARCH_TOKENIZER"
ENV_TEXT_SEARCH_EXTENSION_PG_SEARCH_FUNCTION_SCHEMA = "HINDSIGHT_API_TEXT_SEARCH_EXTENSION_PG_SEARCH_FUNCTION_SCHEMA"
ENV_LLM_OUTPUT_LANGUAGE = "HINDSIGHT_API_LLM_OUTPUT_LANGUAGE"
ENV_QUERY_ANALYZER = "HINDSIGHT_API_QUERY_ANALYZER"
ENV_QUERY_ANALYZER_LANGUAGES = "HINDSIGHT_API_QUERY_ANALYZER_LANGUAGES"

ENV_HOST = "HINDSIGHT_API_HOST"
ENV_PORT = "HINDSIGHT_API_PORT"
ENV_BASE_PATH = "HINDSIGHT_API_BASE_PATH"
ENV_LOG_LEVEL = "HINDSIGHT_API_LOG_LEVEL"
ENV_LOG_FORMAT = "HINDSIGHT_API_LOG_FORMAT"
ENV_LOG_JSON_FIELDS = "HINDSIGHT_API_LOG_JSON_FIELDS"
ENV_WORKERS = "HINDSIGHT_API_WORKERS"
ENV_ACCESS_LOG = "HINDSIGHT_API_ACCESS_LOG"
# Path the daemon redirects its stdio to. Set per-profile by hindsight-embed so
# concurrent profiles do not interleave into one log.
ENV_DAEMON_LOG = "HINDSIGHT_API_DAEMON_LOG"
# JSON: {"every": <seconds>, "top": <frames>, "mode": "cprofile"}. Absent = profiling off.
ENV_PROFILE = "HINDSIGHT_API_PROFILE"
ENV_MCP_ENABLED = "HINDSIGHT_API_MCP_ENABLED"
ENV_MCP_ENABLED_TOOLS = "HINDSIGHT_API_MCP_ENABLED_TOOLS"
ENV_MCP_STATELESS = "HINDSIGHT_API_MCP_STATELESS"
ENV_MCP_INSTRUCTIONS = "HINDSIGHT_API_MCP_INSTRUCTIONS"
ENV_MCP_SERVER_INSTRUCTIONS = "HINDSIGHT_API_MCP_SERVER_INSTRUCTIONS"
ENV_MCP_AUTH_TOKEN = "HINDSIGHT_API_MCP_AUTH_TOKEN"
ENV_ENABLE_BANK_CONFIG_API = "HINDSIGHT_API_ENABLE_BANK_CONFIG_API"
ENV_ENABLE_BANK_LLM_HEALTH = "HINDSIGHT_API_ENABLE_BANK_LLM_HEALTH"
ENV_ENABLE_DRY_RUN_EXTRACT = "HINDSIGHT_API_ENABLE_DRY_RUN_EXTRACT"
ENV_DEFAULT_BANK_TEMPLATE = "HINDSIGHT_API_DEFAULT_BANK_TEMPLATE"
ENV_GRAPH_RETRIEVER = "HINDSIGHT_API_GRAPH_RETRIEVER"
ENV_RECALL_MAX_CONCURRENT = "HINDSIGHT_API_RECALL_MAX_CONCURRENT"

# Admission control. The engine's *_MAX_CONCURRENT caps limit how much runs at once
# and let an unbounded queue form behind them; these bound how long a request may
# WAIT before being refused with 503. A lane's MAX_IN_FLIGHT of 0 derives the limit
# from the CPU budget; a negative value disables the lane.
ENV_ADMISSION_RECALL_MAX_IN_FLIGHT = "HINDSIGHT_API_ADMISSION_RECALL_MAX_IN_FLIGHT"
ENV_ADMISSION_RECALL_MAX_WAIT_MS = "HINDSIGHT_API_ADMISSION_RECALL_MAX_WAIT_MS"
ENV_ADMISSION_REFLECT_MAX_IN_FLIGHT = "HINDSIGHT_API_ADMISSION_REFLECT_MAX_IN_FLIGHT"
ENV_ADMISSION_REFLECT_MAX_WAIT_MS = "HINDSIGHT_API_ADMISSION_REFLECT_MAX_WAIT_MS"
ENV_ADMISSION_RETAIN_MAX_IN_FLIGHT = "HINDSIGHT_API_ADMISSION_RETAIN_MAX_IN_FLIGHT"
ENV_ADMISSION_RETAIN_MAX_WAIT_MS = "HINDSIGHT_API_ADMISSION_RETAIN_MAX_WAIT_MS"
ENV_ADMISSION_KB_SEARCH_MAX_IN_FLIGHT = "HINDSIGHT_API_ADMISSION_KB_SEARCH_MAX_IN_FLIGHT"
ENV_ADMISSION_KB_SEARCH_MAX_WAIT_MS = "HINDSIGHT_API_ADMISSION_KB_SEARCH_MAX_WAIT_MS"
ENV_RECALL_CONNECTION_BUDGET = "HINDSIGHT_API_RECALL_CONNECTION_BUDGET"
ENV_RECALL_MAX_QUERY_TOKENS = "HINDSIGHT_API_RECALL_MAX_QUERY_TOKENS"
ENV_RECALL_DIAGNOSTIC_PHASES = "HINDSIGHT_API_RECALL_DIAGNOSTIC_PHASES"
ENV_RECALL_TRACE_RERANKER_PROVIDER = "HINDSIGHT_API_RECALL_TRACE_RERANKER_PROVIDER"
ENV_RECALL_PHASE_SAMPLE_EVERY = "HINDSIGHT_API_RECALL_PHASE_SAMPLE_EVERY"
ENV_GZIP_MIN_SIZE = "HINDSIGHT_API_GZIP_MIN_SIZE"
ENV_LOOP_LAG_REPORT_SECONDS = "HINDSIGHT_API_LOOP_LAG_REPORT_SECONDS"
ENV_LOOP_LAG_METRIC = "HINDSIGHT_API_LOOP_LAG_METRIC"
ENV_METRICS_WORKER_LABEL = "HINDSIGHT_API_METRICS_WORKER_LABEL"
ENV_LINK_EXPANSION_PER_ENTITY_LIMIT = "HINDSIGHT_API_LINK_EXPANSION_PER_ENTITY_LIMIT"
ENV_LINK_EXPANSION_TIMEOUT = "HINDSIGHT_API_LINK_EXPANSION_TIMEOUT"
ENV_RETAIN_BATCH_DOCUMENT_WRITES = "HINDSIGHT_API_RETAIN_BATCH_DOCUMENT_WRITES"
ENV_BANK_INFO_CACHE_TTL_SECONDS = "HINDSIGHT_API_BANK_INFO_CACHE_TTL_SECONDS"
ENV_BANK_INFO_CACHE_MAX_ENTRIES = "HINDSIGHT_API_BANK_INFO_CACHE_MAX_ENTRIES"
ENV_BANK_ALIAS_CACHE_TTL_SECONDS = "HINDSIGHT_API_BANK_ALIAS_CACHE_TTL_SECONDS"
ENV_BANK_ALIAS_CACHE_MAX_ENTRIES = "HINDSIGHT_API_BANK_ALIAS_CACHE_MAX_ENTRIES"
ENV_BANK_STATS_CACHE_TTL_SECONDS = "HINDSIGHT_API_BANK_STATS_CACHE_TTL_SECONDS"
ENV_BANK_STATS_CACHE_MAX_ENTRIES = "HINDSIGHT_API_BANK_STATS_CACHE_MAX_ENTRIES"
# Request headers copied into RequestContext.extra_headers for extensions to read.
# Comma-separated, matched case-insensitively. Empty by default: extensions only
# ever see headers an operator has explicitly opted in, so a custom
# TenantExtension/OperationValidatorExtension can't be handed request data its
# author never asked for.
ENV_EXTENSION_PASSTHROUGH_HEADERS = "HINDSIGHT_API_EXTENSION_PASSTHROUGH_HEADERS"

# OpenTelemetry tracing configuration
ENV_OTEL_TRACES_ENABLED = "HINDSIGHT_API_OTEL_TRACES_ENABLED"
ENV_OTEL_EXPORTER_OTLP_ENDPOINT = "HINDSIGHT_API_OTEL_EXPORTER_OTLP_ENDPOINT"
ENV_OTEL_EXPORTER_OTLP_HEADERS = "HINDSIGHT_API_OTEL_EXPORTER_OTLP_HEADERS"
ENV_OTEL_SERVICE_NAME = "HINDSIGHT_API_OTEL_SERVICE_NAME"
ENV_OTEL_DEPLOYMENT_ENVIRONMENT = "HINDSIGHT_API_OTEL_DEPLOYMENT_ENVIRONMENT"
ENV_METRICS_INCLUDE_BANK_ID = "HINDSIGHT_API_METRICS_INCLUDE_BANK_ID"
ENV_METRICS_BACKLOG_ENABLED = "HINDSIGHT_API_METRICS_BACKLOG_ENABLED"
ENV_METRICS_INCLUDE_TENANT = "HINDSIGHT_API_METRICS_INCLUDE_TENANT"

# Runtime-stall observability (loop watchdog + DB pool acquire instrumentation)
ENV_LOOP_WATCHDOG_ENABLED = "HINDSIGHT_API_LOOP_WATCHDOG_ENABLED"
ENV_LOOP_WATCHDOG_STALL_THRESHOLD_MS = "HINDSIGHT_API_LOOP_WATCHDOG_STALL_THRESHOLD_MS"
ENV_LOOP_WATCHDOG_POLL_INTERVAL_MS = "HINDSIGHT_API_LOOP_WATCHDOG_POLL_INTERVAL_MS"
ENV_DB_ACQUIRE_WARN_THRESHOLD_MS = "HINDSIGHT_API_DB_ACQUIRE_WARN_THRESHOLD_MS"

# Codex (ChatGPT OAuth) credentials directory. Overrides the process-wide
# CODEX_HOME for the primary LLM; indexed members set their own
# (HINDSIGHT_API_<OP>LLM_<n>_CODEX_HOME) so a chain can span two profiles.
ENV_LLM_CODEX_HOME = "HINDSIGHT_API_LLM_CODEX_HOME"

# chatgpt provider (Sign in with ChatGPT) credential directory: holds
# credentials.json and this host's host_id. Server-level only.
ENV_LLM_CHATGPT_HOME = "HINDSIGHT_API_LLM_CHATGPT_HOME"

# claude-code provider: a settings file (e.g. an apiKeyHelper) the spawned CLI
# loads despite its isolation (issue #6500). Server-level only.
ENV_LLM_CLAUDE_CODE_SETTINGS = "HINDSIGHT_API_LLM_CLAUDE_CODE_SETTINGS"

# xai-oauth provider. The token store is written by the `login` entrypoint and read on
# every call; the rest exist so a deployment can point at a different OAuth app.
ENV_XAI_OAUTH_TOKEN_PATH = "HINDSIGHT_API_XAI_OAUTH_TOKEN_PATH"
ENV_XAI_OAUTH_CLIENT_ID = "HINDSIGHT_API_XAI_OAUTH_CLIENT_ID"
ENV_XAI_OAUTH_SCOPE = "HINDSIGHT_API_XAI_OAUTH_SCOPE"
ENV_XAI_OAUTH_REFRESH_TIMEOUT_SECONDS = "HINDSIGHT_API_XAI_OAUTH_REFRESH_TIMEOUT_SECONDS"
ENV_XAI_OAUTH_REFRESH_SKEW_SECONDS = "HINDSIGHT_API_XAI_OAUTH_REFRESH_SKEW_SECONDS"
ENV_XAI_OAUTH_BASE_URL = "HINDSIGHT_API_XAI_OAUTH_BASE_URL"
ENV_XAI_OAUTH_DEBUG_HEADERS = "HINDSIGHT_API_XAI_OAUTH_DEBUG_HEADERS"

# Vertex AI configuration
ENV_LLM_VERTEXAI_PROJECT_ID = "HINDSIGHT_API_LLM_VERTEXAI_PROJECT_ID"
ENV_LLM_VERTEXAI_REGION = "HINDSIGHT_API_LLM_VERTEXAI_REGION"
ENV_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY = "HINDSIGHT_API_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY"

# Gemini safety settings
ENV_LLM_GEMINI_SAFETY_SETTINGS = "HINDSIGHT_API_LLM_GEMINI_SAFETY_SETTINGS"

# Gemini prompt caching. When enabled, retain fact-extraction reuses a
# CachedContent prefix for the static system_instruction + response_schema,
# cutting per-call input cost on workloads with many small documents.
# Provider-agnostic prompt-prefix caching. Providers that support it (currently
# Gemini/Vertex via CachedContent) reuse the large, fixed, bank-agnostic system
# prefix at the cached-input rate; providers that don't simply ignore it. On by
# default — the prefix is bank-agnostic so a single cache is shared across all
# banks, and creation soft-fails to an uncached call, so it never breaks a request.
ENV_LLM_PROMPT_CACHE_ENABLED = "HINDSIGHT_API_LLM_PROMPT_CACHE_ENABLED"

# Opt-in diagnostic: when truthy, log the exact request behind any LLM 4xx (the
# serialized request config with message bodies stripped + length-capped per-message
# previews). Off by default; server-level only. See engine/providers/llm_debug.py.
ENV_LLM_DEBUG_DUMP_4XX = "HINDSIGHT_API_LLM_DEBUG_DUMP_4XX"

# Retain settings
ENV_RETAIN_MAX_COMPLETION_TOKENS = "HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS"
ENV_RETAIN_CHUNK_SIZE = "HINDSIGHT_API_RETAIN_CHUNK_SIZE"
ENV_RETAIN_STRUCTURED_CHUNK_SIZE = "HINDSIGHT_API_RETAIN_STRUCTURED_CHUNK_SIZE"
ENV_RETAIN_CHUNK_CONTEXT_TOKENS = "HINDSIGHT_API_RETAIN_CHUNK_CONTEXT_TOKENS"
ENV_RETAIN_EXTRACT_CAUSAL_LINKS = "HINDSIGHT_API_RETAIN_EXTRACT_CAUSAL_LINKS"
ENV_RETAIN_OPTIONAL_FACT_DIMENSIONS = "HINDSIGHT_API_RETAIN_OPTIONAL_FACT_DIMENSIONS"
ENV_RETAIN_EXTRACTION_MODE = "HINDSIGHT_API_RETAIN_EXTRACTION_MODE"
ENV_RETAIN_MISSION = "HINDSIGHT_API_RETAIN_MISSION"
ENV_RETAIN_CUSTOM_INSTRUCTIONS = "HINDSIGHT_API_RETAIN_CUSTOM_INSTRUCTIONS"
ENV_RETAIN_DEFAULT_STRATEGY = "HINDSIGHT_API_RETAIN_DEFAULT_STRATEGY"
ENV_RETAIN_BATCH_TOKENS = "HINDSIGHT_API_RETAIN_BATCH_TOKENS"
ENV_RETAIN_ENTITY_LOOKUP = "HINDSIGHT_API_RETAIN_ENTITY_LOOKUP"
ENV_RETAIN_ENTITY_RESOLUTION_BATCH_SIZE = "HINDSIGHT_API_RETAIN_ENTITY_RESOLUTION_BATCH_SIZE"
ENV_RETAIN_ENTITY_RESOLUTION_MAX_CANDIDATES = "HINDSIGHT_API_RETAIN_ENTITY_RESOLUTION_MAX_CANDIDATES"
ENV_RETAIN_BATCH_ENABLED = "HINDSIGHT_API_RETAIN_BATCH_ENABLED"
ENV_RETAIN_BATCH_POLL_INTERVAL_SECONDS = "HINDSIGHT_API_RETAIN_BATCH_POLL_INTERVAL_SECONDS"
ENV_RETAIN_CHUNK_BATCH_SIZE = "HINDSIGHT_API_RETAIN_CHUNK_BATCH_SIZE"
ENV_RETAIN_MEMORY_BUDGET_MB = "HINDSIGHT_API_RETAIN_MEMORY_BUDGET_MB"

# Inline images in retain content (content: [{"type": "image", ...}, ...]).
# The two size caps are static server-level limits, like the file-conversion ones:
# they bound what a single request may push through the ingress. The two chunking
# knobs are hierarchical, because they shape extraction the way retain_chunk_size
# does and a bank ingesting screenshot-heavy documents may want different values.
ENV_RETAIN_ATTACHMENT_MAX_SIZE_MB = "HINDSIGHT_API_RETAIN_ATTACHMENT_MAX_SIZE_MB"
ENV_RETAIN_ATTACHMENT_MAX_COUNT = "HINDSIGHT_API_RETAIN_ATTACHMENT_MAX_COUNT"
ENV_RETAIN_MAX_ATTACHMENTS_PER_CHUNK = "HINDSIGHT_API_RETAIN_MAX_ATTACHMENTS_PER_CHUNK"

# File storage configuration
ENV_FILE_STORAGE_TYPE = "HINDSIGHT_API_FILE_STORAGE_TYPE"
# "module.path:ClassName" naming a FileStorage implementation. Every other
# HINDSIGHT_API_FILE_STORAGE_* variable is handed to it as a lowercased config dict,
# so those stay dynamic and are read from the environment by the storage factory.
ENV_FILE_STORAGE_EXTENSION = "HINDSIGHT_API_FILE_STORAGE_EXTENSION"
ENV_FILE_STORAGE_S3_BUCKET = "HINDSIGHT_API_FILE_STORAGE_S3_BUCKET"
ENV_FILE_STORAGE_S3_REGION = "HINDSIGHT_API_FILE_STORAGE_S3_REGION"
ENV_FILE_STORAGE_S3_ENDPOINT = "HINDSIGHT_API_FILE_STORAGE_S3_ENDPOINT"
ENV_FILE_STORAGE_S3_ACCESS_KEY_ID = "HINDSIGHT_API_FILE_STORAGE_S3_ACCESS_KEY_ID"
ENV_FILE_STORAGE_S3_SECRET_ACCESS_KEY = "HINDSIGHT_API_FILE_STORAGE_S3_SECRET_ACCESS_KEY"
ENV_FILE_STORAGE_GCS_BUCKET = "HINDSIGHT_API_FILE_STORAGE_GCS_BUCKET"
ENV_FILE_STORAGE_GCS_SERVICE_ACCOUNT_KEY = "HINDSIGHT_API_FILE_STORAGE_GCS_SERVICE_ACCOUNT_KEY"
ENV_FILE_STORAGE_AZURE_CONTAINER = "HINDSIGHT_API_FILE_STORAGE_AZURE_CONTAINER"
ENV_FILE_STORAGE_AZURE_ACCOUNT_NAME = "HINDSIGHT_API_FILE_STORAGE_AZURE_ACCOUNT_NAME"
ENV_FILE_STORAGE_AZURE_ACCOUNT_KEY = "HINDSIGHT_API_FILE_STORAGE_AZURE_ACCOUNT_KEY"
ENV_FILE_PARSER = "HINDSIGHT_API_FILE_PARSER"
ENV_FILE_PARSER_ALLOWLIST = "HINDSIGHT_API_FILE_PARSER_ALLOWLIST"
ENV_FILE_PARSER_MARKITDOWN_OCR_ENABLED = "HINDSIGHT_API_FILE_PARSER_MARKITDOWN_OCR_ENABLED"
ENV_FILE_PARSER_MARKITDOWN_OCR_API_KEY = "HINDSIGHT_API_FILE_PARSER_MARKITDOWN_OCR_API_KEY"
ENV_FILE_PARSER_MARKITDOWN_OCR_BASE_URL = "HINDSIGHT_API_FILE_PARSER_MARKITDOWN_OCR_BASE_URL"
ENV_FILE_PARSER_MARKITDOWN_OCR_MODEL = "HINDSIGHT_API_FILE_PARSER_MARKITDOWN_OCR_MODEL"
ENV_FILE_PARSER_MARKITDOWN_OCR_PROMPT = "HINDSIGHT_API_FILE_PARSER_MARKITDOWN_OCR_PROMPT"
ENV_FILE_PARSER_MARKITDOWN_OCR_DEFAULT_HEADERS = "HINDSIGHT_API_FILE_PARSER_MARKITDOWN_OCR_DEFAULT_HEADERS"
ENV_FILE_PARSER_IRIS_TOKEN = "HINDSIGHT_API_FILE_PARSER_IRIS_TOKEN"
ENV_FILE_PARSER_IRIS_ORG_ID = "HINDSIGHT_API_FILE_PARSER_IRIS_ORG_ID"
ENV_FILE_PARSER_LLAMA_PARSE_API_KEY = "HINDSIGHT_API_FILE_PARSER_LLAMA_PARSE_API_KEY"
ENV_FILE_CONVERSION_MAX_BATCH_SIZE_MB = "HINDSIGHT_API_FILE_CONVERSION_MAX_BATCH_SIZE_MB"
ENV_FILE_CONVERSION_MAX_BATCH_SIZE = "HINDSIGHT_API_FILE_CONVERSION_MAX_BATCH_SIZE"
# Knowledge banks: multimodal document search (hindsight_api/knowledge/), no LLM anywhere
ENV_KB_EMBEDDINGS_PROVIDER = "HINDSIGHT_API_KB_EMBEDDINGS_PROVIDER"
ENV_KB_EMBEDDINGS_MODEL = "HINDSIGHT_API_KB_EMBEDDINGS_MODEL"
ENV_KB_EMBEDDINGS_API_KEY = "HINDSIGHT_API_KB_EMBEDDINGS_API_KEY"
ENV_KB_EMBEDDINGS_DIMENSIONS = "HINDSIGHT_API_KB_EMBEDDINGS_DIMENSIONS"
ENV_KB_EMBEDDINGS_BASE_URL = "HINDSIGHT_API_KB_EMBEDDINGS_BASE_URL"
ENV_KB_EMBEDDINGS_MODALITIES = "HINDSIGHT_API_KB_EMBEDDINGS_MODALITIES"
ENV_KB_EMBEDDINGS_DEVICE = "HINDSIGHT_API_KB_EMBEDDINGS_DEVICE"
ENV_KB_EMBEDDINGS_BATCH_SIZE = "HINDSIGHT_API_KB_EMBEDDINGS_BATCH_SIZE"
ENV_KB_EMBEDDINGS_MAX_IN_FLIGHT = "HINDSIGHT_API_KB_EMBEDDINGS_MAX_IN_FLIGHT"
# Knowledge-bank search's reranker: any endpoint speaking Cohere's rerank API ({model, query,
# documents} in, {results: [{index, relevance_score}]} out). Unset URL: search keeps its own order.
ENV_KB_RERANKER_URL = "HINDSIGHT_API_KB_RERANKER_URL"
ENV_KB_RERANKER_API_KEY = "HINDSIGHT_API_KB_RERANKER_API_KEY"
ENV_KB_RERANKER_MODEL = "HINDSIGHT_API_KB_RERANKER_MODEL"
ENV_KB_RERANKER_MAX_TOKENS = "HINDSIGHT_API_KB_RERANKER_MAX_TOKENS"
ENV_KB_RERANKER_TOKENIZER = "HINDSIGHT_API_KB_RERANKER_TOKENIZER"
ENV_KB_RERANKER_IMAGES = "HINDSIGHT_API_KB_RERANKER_IMAGES"
ENV_KB_RERANKER_QUERY_IMAGES = "HINDSIGHT_API_KB_RERANKER_QUERY_IMAGES"
# Whether a search that leaves enable_reranking unset is reranked; false: only an explicit true reranks.
ENV_KB_ENABLE_RERANKING = "HINDSIGHT_API_KB_ENABLE_RERANKING"
# Media types (document, image, audio, video, text) this server refuses to ingest, comma-separated,
# whatever its embedder could embed: e.g. "video,audio" to skip the cost of decoding clips.
ENV_KB_DISABLED_MEDIA_TYPES = "HINDSIGHT_API_KB_DISABLED_MEDIA_TYPES"
ENV_KB_IMAGE_TOKENS = "HINDSIGHT_API_KB_IMAGE_TOKENS"
ENV_KB_MAX_FILE_MB = "HINDSIGHT_API_KB_MAX_FILE_MB"
ENV_KB_MAX_FILE_MB_BY_MEDIA_TYPE = "HINDSIGHT_API_KB_MAX_FILE_MB_BY_MEDIA_TYPE"
ENV_KB_MAX_IMAGE_MEGAPIXELS = "HINDSIGHT_API_KB_MAX_IMAGE_MEGAPIXELS"
ENV_KB_WORKER_MEMORY_MB = "HINDSIGHT_API_KB_WORKER_MEMORY_MB"
ENV_KB_MAX_MEDIA_SECONDS = "HINDSIGHT_API_KB_MAX_MEDIA_SECONDS"
ENV_KB_MAX_VIDEO_WORK_SECONDS = "HINDSIGHT_API_KB_MAX_VIDEO_WORK_SECONDS"
ENV_KB_MAX_PDF_PAGES = "HINDSIGHT_API_KB_MAX_PDF_PAGES"
ENV_KB_AUDIO_WINDOW_SECONDS = "HINDSIGHT_API_KB_AUDIO_WINDOW_SECONDS"
ENV_KB_VIDEO_WINDOW_SECONDS = "HINDSIGHT_API_KB_VIDEO_WINDOW_SECONDS"
ENV_KB_MEDIA_OVERLAP_SECONDS = "HINDSIGHT_API_KB_MEDIA_OVERLAP_SECONDS"
ENV_KB_PDF_PAGE_PIXELS = "HINDSIGHT_API_KB_PDF_PAGE_PIXELS"
ENV_KB_PDF_TEXT_WEIGHT = "HINDSIGHT_API_KB_PDF_TEXT_WEIGHT"
ENV_KB_PDF_BANDS = "HINDSIGHT_API_KB_PDF_BANDS"
ENV_KB_KEYWORD_WEIGHT = "HINDSIGHT_API_KB_KEYWORD_WEIGHT"
ENV_KB_TEXT_PASSAGE_TOKENS = "HINDSIGHT_API_KB_TEXT_PASSAGE_TOKENS"
ENV_KB_INGEST_CHILD_BYTES = "HINDSIGHT_API_KB_INGEST_CHILD_BYTES"
ENV_KB_INGEST_MEMORY_BUDGET_MB = "HINDSIGHT_API_KB_INGEST_MEMORY_BUDGET_MB"
ENV_KB_STORE_EXTENSION = "HINDSIGHT_API_KB_STORE_EXTENSION"
# Knowledge-bank ingestion strategies (knowledge/ingest_strategy.py): named mappings of file types to
# the extension that pre-processes them (JSON, {name: {file_type: {"extension": "module:Class",
# "settings": {...}}}}), and the one an ingest uses unless its item names another. Server-wide only.
ENV_KB_INGEST_STRATEGIES = "HINDSIGHT_API_KB_INGEST_STRATEGIES"
ENV_KB_INGEST_DEFAULT_STRATEGY = "HINDSIGHT_API_KB_INGEST_DEFAULT_STRATEGY"
ENV_ENABLE_FILE_UPLOAD_API = "HINDSIGHT_API_ENABLE_FILE_UPLOAD_API"
ENV_FILE_DELETE_AFTER_RETAIN = "HINDSIGHT_API_FILE_DELETE_AFTER_RETAIN"
ENV_STORE_DOCUMENT_TEXT = "HINDSIGHT_API_STORE_DOCUMENT_TEXT"
ENV_DEFAULT_TIMEZONE = "HINDSIGHT_API_DEFAULT_TIMEZONE"

# Document transfer (export/import documents between banks without re-running the LLM)
ENV_ENABLE_DOCUMENT_EXPORT_API = "HINDSIGHT_API_ENABLE_DOCUMENT_EXPORT_API"
ENV_ENABLE_DOCUMENT_IMPORT_API = "HINDSIGHT_API_ENABLE_DOCUMENT_IMPORT_API"
ENV_ENABLE_KB = "HINDSIGHT_API_ENABLE_KB"

# Observations settings (consolidated knowledge from facts)
ENV_ENABLE_OBSERVATIONS = "HINDSIGHT_API_ENABLE_OBSERVATIONS"
ENV_ENABLE_AUTO_CONSOLIDATION = "HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION"
ENV_CONSOLIDATION_BATCH_SIZE = "HINDSIGHT_API_CONSOLIDATION_BATCH_SIZE"
ENV_CONSOLIDATION_MAX_MEMORIES_PER_ROUND = "HINDSIGHT_API_CONSOLIDATION_MAX_MEMORIES_PER_ROUND"
ENV_CONSOLIDATION_LLM_BATCH_SIZE = "HINDSIGHT_API_CONSOLIDATION_LLM_BATCH_SIZE"
ENV_CONSOLIDATION_DEDUP_THRESHOLD = "HINDSIGHT_API_CONSOLIDATION_DEDUP_THRESHOLD"
ENV_CONSOLIDATION_LLM_PARALLELISM = "HINDSIGHT_API_CONSOLIDATION_LLM_PARALLELISM"
ENV_CONSOLIDATION_MAX_TOKENS = "HINDSIGHT_API_CONSOLIDATION_MAX_TOKENS"
ENV_CONSOLIDATION_MAX_COMPLETION_TOKENS = "HINDSIGHT_API_CONSOLIDATION_MAX_COMPLETION_TOKENS"
ENV_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS = "HINDSIGHT_API_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS"
ENV_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS_PER_OBSERVATION = (
    "HINDSIGHT_API_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS_PER_OBSERVATION"
)
ENV_CONSOLIDATION_RECALL_BUDGET = "HINDSIGHT_API_CONSOLIDATION_RECALL_BUDGET"
ENV_CONSOLIDATION_MAX_ATTEMPTS = "HINDSIGHT_API_CONSOLIDATION_MAX_ATTEMPTS"
ENV_CONSOLIDATION_MAX_OUTAGE_RETRIES = "HINDSIGHT_API_CONSOLIDATION_MAX_OUTAGE_RETRIES"
ENV_CONSOLIDATION_USE_DECISION_MODEL = "HINDSIGHT_API_CONSOLIDATION_USE_DECISION_MODEL"
ENV_OBSERVATIONS_MISSION = "HINDSIGHT_API_OBSERVATIONS_MISSION"
ENV_MAX_OBSERVATIONS_PER_SCOPE = "HINDSIGHT_API_MAX_OBSERVATIONS_PER_SCOPE"
ENV_OBSERVATION_SCOPE_LIMITS = "HINDSIGHT_API_OBSERVATION_SCOPE_LIMITS"
ENV_DEFAULT_OBSERVATION_SCOPES = "HINDSIGHT_API_DEFAULT_OBSERVATION_SCOPES"
ENV_CONSOLIDATION_STRATEGIES = "HINDSIGHT_API_CONSOLIDATION_STRATEGIES"
ENV_ENABLE_OBSERVATION_HISTORY = "HINDSIGHT_API_ENABLE_OBSERVATION_HISTORY"
ENV_OBSERVATION_HISTORY_MAX_ENTRIES = "HINDSIGHT_API_OBSERVATION_HISTORY_MAX_ENTRIES"
ENV_ENABLE_MENTAL_MODEL_HISTORY = "HINDSIGHT_API_ENABLE_MENTAL_MODEL_HISTORY"
ENV_MENTAL_MODEL_HISTORY_MAX_ENTRIES = "HINDSIGHT_API_MENTAL_MODEL_HISTORY_MAX_ENTRIES"
ENV_MENTAL_MODEL_MIN_REFRESH_INTERVAL_SECONDS = "HINDSIGHT_API_MENTAL_MODEL_MIN_REFRESH_INTERVAL_SECONDS"
ENV_PAGE_DEFAULT_TRIGGER = "HINDSIGHT_API_PAGE_DEFAULT_TRIGGER"
# Deprecated name of ENV_PAGE_DEFAULT_TRIGGER, still read as a fallback. Remove in 2.x.
ENV_PAGE_DEFAULT_TRIGGER_DEPRECATED = "HINDSIGHT_API_KNOWLEDGE_PAGE_DEFAULT_TRIGGER"
ENV_REFLECT_DEFAULT_OPTIONS = "HINDSIGHT_API_REFLECT_DEFAULT_OPTIONS"

# Webhook configuration (global, static - server-level only)
ENV_WEBHOOK_URL = "HINDSIGHT_API_WEBHOOK_URL"
ENV_WEBHOOK_SECRET = "HINDSIGHT_API_WEBHOOK_SECRET"
ENV_WEBHOOK_EVENT_TYPES = "HINDSIGHT_API_WEBHOOK_EVENT_TYPES"
# SSRF hardening for outbound webhook delivery. Private/loopback/link-local
# destinations are blocked by default; list hosts or IP/CIDRs here to re-permit
# them (e.g. "127.0.0.1" for local testing, or an internal receiver).
ENV_WEBHOOK_ALLOWED_HOSTS = "HINDSIGHT_API_WEBHOOK_ALLOWED_HOSTS"
# When true, the delivery-history API returns the raw upstream response body.
# Off by default: returning arbitrary internal response bodies to the caller is
# an information-exfiltration primitive. The delivery status is always returned.
ENV_WEBHOOK_EXPOSE_RESPONSE_BODY = "HINDSIGHT_API_WEBHOOK_EXPOSE_RESPONSE_BODY"

# Built-in llama.cpp configuration (for provider=llamacpp)
ENV_LLAMACPP_MODEL_PATH = "HINDSIGHT_API_LLAMACPP_MODEL_PATH"
ENV_LLAMACPP_GPU_LAYERS = "HINDSIGHT_API_LLAMACPP_GPU_LAYERS"
ENV_LLAMACPP_CONTEXT_SIZE = "HINDSIGHT_API_LLAMACPP_CONTEXT_SIZE"
ENV_LLAMACPP_CHAT_FORMAT = "HINDSIGHT_API_LLAMACPP_CHAT_FORMAT"
ENV_LLAMACPP_NO_GRAMMAR = "HINDSIGHT_API_LLAMACPP_NO_GRAMMAR"
ENV_LLAMACPP_EXTRA_ARGS = "HINDSIGHT_API_LLAMACPP_EXTRA_ARGS"

# Optimization flags
ENV_SKIP_LLM_VERIFICATION = "HINDSIGHT_API_SKIP_LLM_VERIFICATION"

# Database migrations
ENV_RUN_MIGRATIONS_ON_STARTUP = "HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP"
# Whether migrations run in a subprocess instead of in the calling process, keeping
# alembic's import graph and its psycopg2 sync engine out of a long-lived server.
# "false" (the default) runs them in-process. See migrations._should_isolate_migrations.
ENV_MIGRATION_ISOLATION = "HINDSIGHT_API_MIGRATION_ISOLATION"
ENV_MIGRATION_CONCURRENCY = "HINDSIGHT_API_MIGRATION_CONCURRENCY"

# Database connection pool
ENV_DB_POOL_MIN_SIZE = "HINDSIGHT_API_DB_POOL_MIN_SIZE"
ENV_DB_POOL_MAX_SIZE = "HINDSIGHT_API_DB_POOL_MAX_SIZE"
ENV_DB_COMMAND_TIMEOUT = "HINDSIGHT_API_DB_COMMAND_TIMEOUT"
ENV_DB_ACQUIRE_TIMEOUT = "HINDSIGHT_API_DB_ACQUIRE_TIMEOUT"
ENV_DB_POOL_SLOW_ACQUIRE_THRESHOLD_SECONDS = "HINDSIGHT_API_DB_POOL_SLOW_ACQUIRE_THRESHOLD_SECONDS"
ENV_DB_STATEMENT_TIMEOUT = "HINDSIGHT_API_DB_STATEMENT_TIMEOUT"
ENV_DB_MAX_PARALLEL_WORKERS_PER_GATHER = "HINDSIGHT_API_DB_MAX_PARALLEL_WORKERS_PER_GATHER"
ENV_DB_SESSION_SETUP_ON_ACQUIRE = "HINDSIGHT_API_DB_SESSION_SETUP_ON_ACQUIRE"
ENV_ENTITY_TRGM_SIMILARITY_THRESHOLD = "HINDSIGHT_API_ENTITY_TRGM_SIMILARITY_THRESHOLD"
ENV_ENTITY_INTRABATCH_MERGE_SIMILARITY = "HINDSIGHT_API_ENTITY_INTRABATCH_MERGE_SIMILARITY"
ENV_ENTITY_MERGE_MIN_SIMILARITY = "HINDSIGHT_API_ENTITY_MERGE_MIN_SIMILARITY"

# Wall-clock cap on model/connection initialization at startup. If embeddings,
# cross-encoder, or LLM verification hang (e.g. an offline HuggingFace download
# or an unreachable provider), the daemon fails fast instead of hanging forever.
ENV_MODEL_INIT_TIMEOUT = "HINDSIGHT_API_MODEL_INIT_TIMEOUT"

# Worker configuration (distributed task processing)
ENV_WORKER_ENABLED = "HINDSIGHT_API_WORKER_ENABLED"
ENV_WORKER_ID = "HINDSIGHT_API_WORKER_ID"
ENV_WORKER_POLL_INTERVAL_MS = "HINDSIGHT_API_WORKER_POLL_INTERVAL_MS"
ENV_WORKER_MAX_RETRIES = "HINDSIGHT_API_WORKER_MAX_RETRIES"
ENV_WORKER_TASK_RETRY_BACKOFF_SECONDS = "HINDSIGHT_API_WORKER_TASK_RETRY_BACKOFF_SECONDS"
ENV_WORKER_HTTP_PORT = "HINDSIGHT_API_WORKER_HTTP_PORT"
ENV_WORKER_MAX_SLOTS = "HINDSIGHT_API_WORKER_MAX_SLOTS"
ENV_WORKER_SHUTDOWN_DRAIN_SECONDS = "HINDSIGHT_API_WORKER_SHUTDOWN_DRAIN_SECONDS"
# How long a task shed for store backpressure is held before it is retried.
ENV_BACKPRESSURE_DEFER_SECONDS = "HINDSIGHT_API_BACKPRESSURE_DEFER_SECONDS"
ENV_OPERATION_RETENTION_DAYS = "HINDSIGHT_API_OPERATION_RETENTION_DAYS"
ENV_OPERATION_CLEANUP_BATCH_SIZE = "HINDSIGHT_API_OPERATION_CLEANUP_BATCH_SIZE"


# Per-operation-type worker slot reservations: op_type -> default reserved count.
# Each entry reserves a guaranteed *minimum* number of slots (a floor) for that
# operation type within the global WORKER_MAX_SLOTS pool, so a saturated pool can't
# starve it. Remaining capacity (WORKER_MAX_SLOTS - sum of reservations) is a shared
# pool usable by any type, so a reservation does NOT cap the type — it may overflow
# the shared pool. Adding a type here is the only change needed to make it reservable.
#
# op_type matches the value stored in async_operations.operation_type; the env var
# names are derived from it (see _parse_worker_slot_reservations).
WORKER_SLOT_TYPE_DEFAULTS: dict[str, int] = {
    "consolidation": 2,
    "retain": 0,
    "file_convert_retain": 0,
    "refresh_mental_model": 0,
    "graph_maintenance": 0,
    "vector_index_maintenance": 0,
    "import_documents": 0,
    "export_documents": 0,
    "import_bank": 0,
    "export_bank": 0,
    "clone_bank": 0,
    "knowledge_ingest": 0,
}


def _parse_worker_slot_reservations() -> dict[str, int]:
    """Parse per-type RESERVED_SLOTS (and the deprecated _MAX_SLOTS alias).

    ``HINDSIGHT_API_WORKER_<TYPE>_MAX_SLOTS`` is a deprecated alias for
    ``..._RESERVED_SLOTS`` — despite its name it always set the reservation floor,
    never a ceiling. It still works but logs a warning. Returns op_type -> reserved
    floor for entries with a reservation > 0.
    """
    reservations: dict[str, int] = {}
    for op_type, default in WORKER_SLOT_TYPE_DEFAULTS.items():
        reserved_env = f"HINDSIGHT_API_WORKER_{op_type.upper()}_RESERVED_SLOTS"
        legacy_env = f"HINDSIGHT_API_WORKER_{op_type.upper()}_MAX_SLOTS"
        raw_reserved = os.getenv(reserved_env)
        raw_legacy = os.getenv(legacy_env)
        if raw_reserved is not None and raw_legacy is not None:
            raise ValueError(
                f"Both {reserved_env} and the deprecated {legacy_env} are set; "
                f"they configure the same value. Keep only {reserved_env}."
            )
        if raw_legacy is not None:
            logger.warning(
                "%s is deprecated and will be removed in a future release. Despite its name it "
                "reserves a *minimum* (floor), not a maximum. Rename it to %s.",
                legacy_env,
                reserved_env,
            )
        reserved_source = raw_reserved if raw_reserved is not None else raw_legacy
        reserved = int(reserved_source) if reserved_source is not None else default
        if reserved < 0:
            raise ValueError(f"{reserved_env} must be >= 0, got {reserved}")
        if reserved > 0:
            reservations[op_type] = reserved
    return reservations


ENV_WORKER_CONSOLIDATION_BANK_PRIORITY = "HINDSIGHT_API_WORKER_CONSOLIDATION_BANK_PRIORITY"
ENV_RETAIN_MAX_CONCURRENT = "HINDSIGHT_API_RETAIN_MAX_CONCURRENT"
ENV_RETAIN_SUBBATCH_CONCURRENCY = "HINDSIGHT_API_RETAIN_SUBBATCH_CONCURRENCY"
ENV_RETAIN_STORE_MAX_CONCURRENT = "HINDSIGHT_API_RETAIN_STORE_MAX_CONCURRENT"
ENV_RETAIN_WALL_TIMEOUT = "HINDSIGHT_API_RETAIN_WALL_TIMEOUT"
ENV_CONSOLIDATION_WALL_TIMEOUT = "HINDSIGHT_API_CONSOLIDATION_WALL_TIMEOUT"

# Reflect agent settings
ENV_REFLECT_MAX_ITERATIONS = "HINDSIGHT_API_REFLECT_MAX_ITERATIONS"
ENV_REFLECT_USE_DECISION_MODEL = "HINDSIGHT_API_REFLECT_USE_DECISION_MODEL"
ENV_MENTAL_MODEL_REFRESH_USE_DECISION_MODEL = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_USE_DECISION_MODEL"
ENV_MENTAL_MODEL_DELTA_USE_DECISION_MODEL = "HINDSIGHT_API_MENTAL_MODEL_DELTA_USE_DECISION_MODEL"
ENV_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES = "HINDSIGHT_API_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES"
ENV_REFLECT_MAX_CONTEXT_TOKENS = "HINDSIGHT_API_REFLECT_MAX_CONTEXT_TOKENS"
ENV_REFLECT_WALL_TIMEOUT = "HINDSIGHT_API_REFLECT_WALL_TIMEOUT"
ENV_REFLECT_MISSION = "HINDSIGHT_API_REFLECT_MISSION"
ENV_REFLECT_SOURCE_FACTS_MAX_TOKENS = "HINDSIGHT_API_REFLECT_SOURCE_FACTS_MAX_TOKENS"
ENV_REFLECT_MAX_COMPLETION_TOKENS = "HINDSIGHT_API_REFLECT_MAX_COMPLETION_TOKENS"
ENV_REFLECT_KB_SEARCH_MEDIA_TYPES = "HINDSIGHT_API_REFLECT_KB_SEARCH_MEDIA_TYPES"
ENV_REFLECT_KB_SEARCH_IMAGES = "HINDSIGHT_API_REFLECT_KB_SEARCH_IMAGES"
ENV_REFLECT_KB_SEARCH_MAX_IMAGES = "HINDSIGHT_API_REFLECT_KB_SEARCH_MAX_IMAGES"
ENV_REFLECT_KB_SEARCH_APPLY_TAGS = "HINDSIGHT_API_REFLECT_KB_SEARCH_APPLY_TAGS"
ENV_REFLECT_KB_SEARCH_BUDGET = "HINDSIGHT_API_REFLECT_KB_SEARCH_BUDGET"
ENV_RECALL_INCLUDE_CHUNKS = "HINDSIGHT_API_RECALL_INCLUDE_CHUNKS"
ENV_RECALL_PREFER_OBSERVATIONS = "HINDSIGHT_API_RECALL_PREFER_OBSERVATIONS"
ENV_RECALL_MAX_TOKENS = "HINDSIGHT_API_RECALL_MAX_TOKENS"
ENV_RECALL_CHUNKS_MAX_TOKENS = "HINDSIGHT_API_RECALL_CHUNKS_MAX_TOKENS"

# Recall pipeline stages. Each arm of recall costs latency, and a bank whose
# content has no temporal or relational structure pays for stages it cannot use
# (e.g. a chunk-extraction bank used as plain retrieval). These switch the
# individual stages off; per-bank, so one bank can run lean without changing how
# the rest of the deployment recalls.
ENV_ENABLE_TEXT_SEARCH = "HINDSIGHT_API_ENABLE_TEXT_SEARCH"
ENV_ENABLE_TEMPORAL_RETRIEVAL = "HINDSIGHT_API_ENABLE_TEMPORAL_RETRIEVAL"
ENV_ENABLE_GRAPH_RETRIEVAL = "HINDSIGHT_API_ENABLE_GRAPH_RETRIEVAL"
ENV_ENABLE_RERANKING = "HINDSIGHT_API_ENABLE_RERANKING"

# Recall budget mapping (budget enum -> thinking_budget integer)
ENV_RECALL_BUDGET_FUNCTION = "HINDSIGHT_API_RECALL_BUDGET_FUNCTION"
ENV_RECALL_BUDGET_FIXED_LOW = "HINDSIGHT_API_RECALL_BUDGET_FIXED_LOW"
ENV_RECALL_BUDGET_FIXED_MID = "HINDSIGHT_API_RECALL_BUDGET_FIXED_MID"
ENV_RECALL_BUDGET_FIXED_HIGH = "HINDSIGHT_API_RECALL_BUDGET_FIXED_HIGH"
ENV_RECALL_BUDGET_ADAPTIVE_LOW = "HINDSIGHT_API_RECALL_BUDGET_ADAPTIVE_LOW"
ENV_RECALL_BUDGET_ADAPTIVE_MID = "HINDSIGHT_API_RECALL_BUDGET_ADAPTIVE_MID"
ENV_RECALL_BUDGET_ADAPTIVE_HIGH = "HINDSIGHT_API_RECALL_BUDGET_ADAPTIVE_HIGH"
ENV_RECALL_BUDGET_MIN = "HINDSIGHT_API_RECALL_BUDGET_MIN"
ENV_RECALL_BUDGET_MAX = "HINDSIGHT_API_RECALL_BUDGET_MAX"

# Recall candidate gating (per-source cap + BM25 score floor)
ENV_BM25_MIN_SCORE = "HINDSIGHT_API_BM25_MIN_SCORE"
ENV_BM25_MAX_QUERY_TERMS = "HINDSIGHT_API_BM25_MAX_QUERY_TERMS"
ENV_BM25_SELECTIVE_TERMS = "HINDSIGHT_API_BM25_SELECTIVE_TERMS"
ENV_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ = "HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ"
ENV_RECALL_MAX_CANDIDATES_PER_SOURCE = "HINDSIGHT_API_RECALL_MAX_CANDIDATES_PER_SOURCE"
# Per-strategy recall boost. Prioritises specific retrieval arms (semantic,
# bm25, graph, temporal) on recall via a human priority level — e.g.
# "graph:high" to strongly favour graph hits, or "graph:high,semantic:low".
# Valid levels: low | medium | high. The level (not a raw number) is the knob
# because the boost is applied on two different score scales — see
# engine/search/recall_boost.py for the level -> magnitude mapping and rationale.
# Empty disables the feature.
ENV_RECALL_STRATEGY_BOOSTS = "HINDSIGHT_API_RECALL_STRATEGY_BOOSTS"

# Recency decay used by recall reranking (engine/search/reranking.py). The decay
# function maps a memory's age onto a freshness signal that nudges its final
# ranking via a small multiplicative boost. "linear" (default) preserves the
# historical behaviour; "exponential" decays by half-life; "none" disables it.
ENV_RECENCY_DECAY_FUNCTION = "HINDSIGHT_API_RECENCY_DECAY_FUNCTION"
ENV_RECENCY_DECAY_LINEAR_WINDOW_DAYS = "HINDSIGHT_API_RECENCY_DECAY_LINEAR_WINDOW_DAYS"
ENV_RECENCY_DECAY_HALFLIFE_DAYS = "HINDSIGHT_API_RECENCY_DECAY_HALFLIFE_DAYS"
ENV_RECENCY_ALPHA = "HINDSIGHT_API_RECENCY_ALPHA"

# Audit log settings
# AUDIT_LOG_ENABLED is the deployment-wide default and is overridable per bank
# (and per tenant) through the bank config API, so auditing can be turned on for
# individual banks without enabling it everywhere.
ENV_AUDIT_LOG_ENABLED = "HINDSIGHT_API_AUDIT_LOG_ENABLED"
ENV_AUDIT_LOG_ACTIONS = "HINDSIGHT_API_AUDIT_LOG_ACTIONS"
ENV_AUDIT_LOG_RETENTION_DAYS = "HINDSIGHT_API_AUDIT_LOG_RETENTION_DAYS"

# Retain reliability settings
ENV_FAIL_ON_EXTRACTION_ERRORS = "HINDSIGHT_API_FAIL_ON_EXTRACTION_ERRORS"

# LLM request tracing settings
ENV_LLM_TRACE_ENABLED = "HINDSIGHT_API_LLM_TRACE_ENABLED"
ENV_LLM_TRACE_SCOPES = "HINDSIGHT_API_LLM_TRACE_SCOPES"
ENV_LLM_TRACE_EXCLUDE_SCOPES = "HINDSIGHT_API_LLM_TRACE_EXCLUDE_SCOPES"
ENV_LLM_TRACE_RETENTION_DAYS = "HINDSIGHT_API_LLM_TRACE_RETENTION_DAYS"
ENV_LLM_TRACE_MAX_CHARS = "HINDSIGHT_API_LLM_TRACE_MAX_CHARS"
ENV_LLM_TRACE_DELETE_WITH_DOCUMENT = "HINDSIGHT_API_LLM_TRACE_DELETE_WITH_DOCUMENT"

# Background maintenance settings
ENV_CONSOLIDATION_RECONCILE_INTERVAL_SECONDS = "HINDSIGHT_API_CONSOLIDATION_RECONCILE_INTERVAL_SECONDS"
ENV_MENTAL_MODEL_REFRESH_TICK_SECONDS = "HINDSIGHT_API_MENTAL_MODEL_REFRESH_TICK_SECONDS"
ENV_RETENTION_SWEEP_INTERVAL_SECONDS = "HINDSIGHT_API_RETENTION_SWEEP_INTERVAL_SECONDS"
ENV_OPERATION_CLEANUP_INTERVAL_SECONDS = "HINDSIGHT_API_OPERATION_CLEANUP_INTERVAL_SECONDS"
ENV_ATTACHMENT_SWEEP_INTERVAL_SECONDS = "HINDSIGHT_API_ATTACHMENT_SWEEP_INTERVAL_SECONDS"
ENV_MAINTENANCE_START_JITTER_SECONDS = "HINDSIGHT_API_MAINTENANCE_START_JITTER_SECONDS"
ENV_VECTOR_INDEX_MIN_ROWS = "HINDSIGHT_API_VECTOR_INDEX_MIN_ROWS"
ENV_VECTOR_INDEX_MAINTENANCE_MIN_INTERVAL_SECONDS = "HINDSIGHT_API_VECTOR_INDEX_MAINTENANCE_MIN_INTERVAL_SECONDS"

# Disposition settings
ENV_DISPOSITION_SKEPTICISM = "HINDSIGHT_API_DISPOSITION_SKEPTICISM"
ENV_DISPOSITION_LITERALISM = "HINDSIGHT_API_DISPOSITION_LITERALISM"
ENV_DISPOSITION_EMPATHY = "HINDSIGHT_API_DISPOSITION_EMPATHY"

# Default values
DEFAULT_DATABASE_BACKEND = "postgresql"
DEFAULT_DATABASE_URL = "pg0"
DEFAULT_DATABASE_SCHEMA = "public"
DEFAULT_LLM_PROVIDER = "openai"

# Provider-specific default models
PROVIDER_DEFAULT_MODELS = {
    "openai": "gpt-5-nano",
    "openai-responses": "gpt-5.6",
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-3.8-flash",
    "groq": "openai/gpt-oss-120b",
    "minimax": "MiniMax-M3",
    "deepseek": "deepseek-v4-flash",
    "zai": "glm-5.3-flash",
    "opencode-go": "deepseek-v4-flash",
    "atlas": "deepseek-ai/deepseek-v4-pro",
    "meta": "muse-spark-1.3",
    "ollama": "gemma3:12b",
    "ollama-cloud": "gemma3:12b",
    "llamacpp": "gemma-4-e2b-it",
    "lmstudio": "local-model",
    "vertexai": "google/gemini-3.1-flash-lite",
    "openai-codex": "gpt-5.6-luna",
    "chatgpt": "gpt-6-luna",
    "claude-code": "claude-sonnet-5-5",
    "cursor": "auto",
    "antigravity": "gemini-3.8-flash-low",
    "github-copilot": "gpt-5.6-terra",
    "mock": "mock-model",
    "none": "none",
    "litellm": "gpt-5-nano",
    "bedrock": "us.amazon.nova-2-lite-v1:0",
    "volcano": "doubao-pro-32k",
    "openrouter": "qwen/qwen3.5-9b",
    "requesty": "openai/gpt-5-nano",
    "fireworks": "accounts/fireworks/models/deepseek-v4-flash",
    "nous": "deepseek/deepseek-v4-flash",
    "xai-oauth": "grok-4.5",
}
DEFAULT_LLM_MODEL = "gpt-5-nano"  # Fallback if provider not in table
# Built-in llama.cpp defaults
DEFAULT_LLAMACPP_GPU_LAYERS = -1  # -1 = offload all layers to GPU (Metal/CUDA)
DEFAULT_LLAMACPP_CONTEXT_SIZE = 8192
DEFAULT_LLAMACPP_CHAT_FORMAT = None  # None = auto-detect from GGUF metadata
DEFAULT_LLAMACPP_NO_GRAMMAR = False  # True = disable JSON grammar enforcement (faster but less reliable)
DEFAULT_LLAMACPP_EXTRA_ARGS = None  # Space-separated extra CLI args for llama.cpp server

# True = ask schema-capable backends to grammar-enforce structured output via
# json_schema strict (OpenAI-compatible, LiteLLM; Gemini already enforces its
# native response_schema). Default False keeps the soft "schema-in-prompt +
# json_object" path, which weaker self-hosted instruction-followers can violate
# (prose preambles, markdown fences, invalid JSON) — wedging retain/consolidation
# on parse retries.
DEFAULT_LLM_STRICT_SCHEMA = False

# True = the backend accepts the JSON Schema ``pattern`` keyword in a
# structured-output schema. Retain uses it to constrain occurred_start /
# occurred_end to an ISO timestamp, which stops a grammar-constrained model from
# reasoning inside the timestamp string and burning its whole completion budget.
# Default False because provider support is narrow and failure is a hard 400 at
# request time, not a degraded response: Bedrock validates schemas against an
# allowlist that does not include ``pattern`` and rejects the request outright,
# and OpenAI errors on any unsupported keyword when ``strict`` is set. Backends that neither enforce
# nor reject it (native Anthropic tool schemas) gain nothing from it either --
# only grammar-constrained backends that accept it do, so it is opt-in.
DEFAULT_LLM_SUPPORTS_STRING_PATTERN = False

# True = give LiteLLM-backed providers the structured-output schema in the prompt and
# parse the reply, instead of the OpenAI-style ``response_format``. Needed where the
# backend rejects the response_format route outright — notably Bedrock Claude, whose
# Converse layer refuses the translated ``outputConfig`` ("Extra inputs are not
# permitted", issue #3300). It used to send the schema as a single forced function
# tool, which Bedrock accepted; Hindsight sends no tools any more
# (providers/tools_via_schema.py), and the prompt is what every CLI provider already uses. Verified region-dependent:
# ap-southeast-2 / au.* rejects it, us-east-1 / us.* accepts it, so this is opt-in
# rather than keyed off the provider. Default False keeps ``response_format``, which
# every other LiteLLM backend handles natively.
DEFAULT_LLM_STRUCTURED_OUTPUT_IN_PROMPT = False

DEFAULT_LLM_MAX_CONCURRENT = 32
DEFAULT_LLM_MAX_RETRIES = 3  # Max retry attempts for LLM API calls
DEFAULT_LLM_INITIAL_BACKOFF = 1.0  # Initial backoff in seconds for retry exponential backoff
DEFAULT_LLM_MAX_BACKOFF = 60.0  # Max backoff cap in seconds for retry exponential backoff
DEFAULT_LLM_TIMEOUT = 120.0  # seconds
# Connect-phase ceiling, capped separately from the total request timeout. The SDKs take a
# bare float as "all four httpx phases", so passing llm_timeout alone silently raises the
# connect timeout from the OpenAI SDK's own 5 s default to the full request budget: an
# endpoint that never completes the TCP/TLS handshake then burns the whole llm_timeout
# instead of failing in seconds (issue #3881). Effective value is min(this, llm_timeout).
DEFAULT_LLM_CONNECT_TIMEOUT = 10.0  # seconds
# Level for the `httpx` and `httpcore` loggers. Default WARNING keeps per-request noise out
# of normal operation; DEBUG makes httpcore name the exact phase a stalled request is stuck
# in (connect_tcp / send_request_headers / receive_response_headers), which is the one
# instrument that tells a hung LLM call apart from a slow one (issue #3881).
DEFAULT_LLM_HTTP_LOG_LEVEL = "WARNING"
# Reflect's own per-request deadline, applied when neither HINDSIGHT_API_REFLECT_LLM_TIMEOUT
# nor an explicit HINDSIGHT_API_LLM_TIMEOUT is set. Deliberately below DEFAULT_LLM_TIMEOUT:
# reflect is the one interactive operation — a caller is holding an HTTP request open — and
# it makes several sequential LLM calls, so a per-call deadline equal to the whole global
# budget lets ONE stalled call outlive the caller. Retain and consolidation run in the
# background against a queue and keep the 120s, where the deadline is there to stop runaway
# generation rather than to keep a request responsive.
#
# 30s is chosen against the *retry ladder*, not against a single call: a stalled attempt is
# retried (see _TIMEOUT_RETRIES in providers/gemini_llm.py), so what has to fit inside a
# caller's patience is deadline x attempts, and 30x3 = 90s does. A first pass at 60s did not:
# CI logs showed reflect calls answering in 1-4s but stalling on roughly a quarter of
# attempts, so two stalls in a row landed right back on 120s. The headroom over a healthy
# call is still an order of magnitude.
DEFAULT_REFLECT_LLM_TIMEOUT = 30.0  # seconds
DEFAULT_LLM_SEND_BANK_AS_USER = False  # Opt-in: tag provider calls with user=<bank_id>

# Codex credentials directory (None = CODEX_HOME, else ~/.codex)
DEFAULT_LLM_CODEX_HOME = None

# chatgpt credentials directory (None = ~/.hindsight/chatgpt)
DEFAULT_LLM_CHATGPT_HOME = None

# claude-code settings file (None = the CLI loads no settings file)
DEFAULT_LLM_CLAUDE_CODE_SETTINGS = None

# Vertex AI defaults
DEFAULT_LLM_VERTEXAI_PROJECT_ID = None  # Required for Vertex AI
DEFAULT_LLM_VERTEXAI_REGION = "us-central1"
DEFAULT_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY = None  # Optional, uses ADC if not set

# Gemini safety settings defaults
DEFAULT_LLM_GEMINI_SAFETY_SETTINGS = None  # None = use Gemini default safety settings

DEFAULT_EMBEDDINGS_PROVIDER = "local"
DEFAULT_EMBEDDINGS_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDINGS_LOCAL_FORCE_CPU = False  # Force CPU mode for local embeddings
DEFAULT_EMBEDDINGS_LOCAL_TRUST_REMOTE_CODE = False  # Security: disabled by default, required for some models
DEFAULT_EMBEDDINGS_LOCAL_MAX_CONCURRENT = 4  # Threads that run the local model; each keeps its own native pools (#6110)
DEFAULT_EMBEDDINGS_ONNX_MODEL_ID = "intfloat/multilingual-e5-small"
DEFAULT_EMBEDDINGS_ONNX_FILE = "onnx/model.onnx"
DEFAULT_EMBEDDINGS_ONNX_MAX_TOKENS = 512
DEFAULT_EMBEDDINGS_ONNX_POOLING = "mean"
DEFAULT_EMBEDDINGS_ONNX_NORMALIZE = True
# Empty by default: most hosted embedding models are symmetric, so prefixing is opt-in
# for asymmetric models (E5, embeddinggemma, ...) served behind a plain text-in endpoint.
DEFAULT_EMBEDDINGS_QUERY_PREFIX = ""
DEFAULT_EMBEDDINGS_PASSAGE_PREFIX = ""
DEFAULT_EMBEDDINGS_ONNX_QUERY_PREFIX = "query: "
DEFAULT_EMBEDDINGS_ONNX_PASSAGE_PREFIX = "passage: "
# Texts per ONNX forward pass. The provider runs in-process, so this is the only thing
# bounding the activation tensor a caller can trigger; 32 matches TEI and the reranker.
DEFAULT_EMBEDDINGS_ONNX_BATCH_SIZE = 32
DEFAULT_EMBEDDINGS_ONNX_CPU_MEM_ARENA = False  # Disable ONNX CPU memory arena to bound RSS
DEFAULT_EMBEDDINGS_ONNX_DEVICE = "cpu"
DEFAULT_EMBEDDINGS_ONNX_CUDA_DEVICE_ID = 0
DEFAULT_EMBEDDINGS_OPENAI_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDINGS_OPENAI_BATCH_SIZE = 100
# Texts per TEI /embed request, and the unit the client fans out over (see
# DEFAULT_EMBEDDINGS_MAX_CONCURRENT_REQUESTS). 32 is also TEI's own default
# --max-client-batch-size, and that is a hard validation error rather than a soft cap, so
# raising this above the server's value fails the request instead of being clamped.
#
# A sweep on bge-small/L4 at ~430-token inputs put batch 8 at 8 in-flight requests
# slightly ahead of batch 32 (2,080 vs 1,904 texts/s, and 30ms p50 against 140ms), and
# #4039 proposed lowering the default on that basis. Left at 32: a ~9% edge measured on
# one model, one accelerator and one input length is too thin to change the request
# profile of every existing TEI deployment, and the concurrency knob below is where the
# throughput actually came from. Lower it per-deployment if a sweep on your own hardware
# says so.
DEFAULT_EMBEDDINGS_TEI_BATCH_SIZE = 32
# Embedding requests a remote provider issues concurrently for one encode() call. This
# is what actually buys embedder throughput: the same TEI server measured 903 texts/s at
# one in-flight request and 2,080 at eight. Bounded here rather than at the caller
# because the right value is a property of the embedding service.
DEFAULT_EMBEDDINGS_MAX_CONCURRENT_REQUESTS = 8
# Embedding retry defaults: 4 retries (5 attempts total) with 0.5s -> 4s exponential
# backoff, plus a 15s ceiling on the time any single encode() call may spend retrying
# so a synchronous recall degrades to a slow response instead of a long stall.
DEFAULT_EMBEDDINGS_MAX_RETRIES = 4
DEFAULT_EMBEDDINGS_INITIAL_BACKOFF = 0.5
DEFAULT_EMBEDDINGS_MAX_BACKOFF = 4.0
DEFAULT_EMBEDDINGS_RETRY_BUDGET = 15.0
# Reranker retry defaults: 3 retries (4 attempts) with 0.5s -> 4s exponential backoff
# and a 10s ceiling on the time one rerank may spend retrying. Tighter than the
# embedding budget because rerank runs after retrieval has already spent time on the
# same request, and its failure mode is a degraded ranking rather than no answer.
DEFAULT_RERANKER_MAX_RETRIES = 3
DEFAULT_RERANKER_INITIAL_BACKOFF = 0.5
DEFAULT_RERANKER_MAX_BACKOFF = 4.0
DEFAULT_RERANKER_RETRY_BUDGET = 10.0
DEFAULT_EMBEDDINGS_GEMINI_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDINGS_GEMINI_OUTPUT_DIMENSIONALITY = 768
DEFAULT_EMBEDDINGS_GEMINI_FORCE_IPV4 = False
DEFAULT_EMBEDDINGS_GEMINI_BATCH_SIZE = 100
DEFAULT_EMBEDDING_DIMENSION = 384

DEFAULT_RERANKER_PROVIDER = "local"
DEFAULT_RERANKER_SEND_BANK_AS_HEADER = False
DEFAULT_RERANKER_LOCAL_MODEL = "hindsight-ai/hs-rerank-1"
DEFAULT_RERANKER_LOCAL_FORCE_CPU = False  # Force CPU mode for local reranker
DEFAULT_RERANKER_LOCAL_MAX_CONCURRENT = 4  # Limit concurrent CPU-bound reranking to prevent thrashing
DEFAULT_RERANKER_LOCAL_TRUST_REMOTE_CODE = (
    False  # Security: disabled by default, required for some models like jina-reranker-v2
)
DEFAULT_RERANKER_LOCAL_FP16 = False  # FP16 inference: opt-in; faster on CUDA, halves memory on CPU
DEFAULT_RERANKER_LOCAL_BUCKET_BATCHING = False  # Length-sorted bucket batching: opt-in, 36-54% speedup
DEFAULT_RERANKER_LOCAL_BATCH_SIZE = 32  # Batch size for local reranker predict() calls
# Wall-clock ceiling for scoring ONE recall's candidates on an in-process model.
# Deliberately far above any healthy rerank (the shipped MiniLM scores 300 pairs in
# well under a second): this is the valve that stops a mis-sized local model from
# turning one recall into an hours-long compute (#4696), not a latency target.
# 0 disables the ceiling.
DEFAULT_RERANKER_LOCAL_TIMEOUT = 300.0
DEFAULT_RERANKER_TEI_BATCH_SIZE = 128
DEFAULT_RERANKER_TEI_MAX_CONCURRENT = 8
DEFAULT_RERANKER_TEI_HTTP_TIMEOUT = 30.0  # HTTP timeout for TEI reranker requests (seconds)
# HTTP timeout (seconds) for remote rerank providers. Defaults match the previous
# hardcoded constructor defaults so unset envs keep current behavior.
DEFAULT_RERANKER_COHERE_TIMEOUT = 60.0
# In-flight rerank requests per process. Excess requests queue locally, so the request
# timeout measures server time rather than time spent behind other recalls.
DEFAULT_RERANKER_COHERE_MAX_CONCURRENT = 16
DEFAULT_RERANKER_OPENROUTER_TIMEOUT = 60.0
DEFAULT_RERANKER_ZEROENTROPY_TIMEOUT = 60.0
DEFAULT_RERANKER_SILICONFLOW_TIMEOUT = 60.0
DEFAULT_RERANKER_NVIDIA_TIMEOUT = 60.0
DEFAULT_RERANKER_TYPESAFE_TIMEOUT = 60.0
DEFAULT_RERANKER_ALIBABA_TIMEOUT = 60.0
DEFAULT_RERANKER_LITELLM_TIMEOUT = 60.0
DEFAULT_RERANKER_LITELLM_SDK_TIMEOUT = 60.0
DEFAULT_RERANKER_GOOGLE_TIMEOUT = 60.0
DEFAULT_RERANKER_MAX_CANDIDATES = 300
# 0 = unset → the reranker cap falls back to DEFAULT_RERANKER_MAX_CANDIDATES for that budget level.
DEFAULT_RERANKER_MAX_CANDIDATES_LOW = 0
DEFAULT_RERANKER_MAX_CANDIDATES_MID = 0
DEFAULT_RERANKER_MAX_CANDIDATES_HIGH = 0
DEFAULT_SEMANTIC_MIN_SIMILARITY = 0.3
DEFAULT_GRAPH_SEED_MIN_SIMILARITY = 0.3
DEFAULT_TEMPORAL_SEMANTIC_MIN_SIMILARITY = 0.1
DEFAULT_SEMANTIC_LINK_MIN_SIMILARITY = 0.7
# Minimum BM25 score a row must exceed to enter fusion. 0.0 gates out
# zero-score (non-matching) rows on backends — notably VectorChord — whose
# operator ranks every document rather than pre-filtering to term matches.
DEFAULT_BM25_MIN_SCORE = 0.0
# Native tsvector BM25 caps the OR tsquery built from normalized query tokens.
# Native ranking has no IDF and re-ranks every `@@` match, so an uncapped long
# query over common terms scans and ranks a large fraction of the bank and can
# time out. When the query has more tokens than this cap, the most selective
# terms (lowest tenant-wide document frequency, from pg_stats) are kept and the
# rest dropped. 0 restores the historical uncapped behavior.
DEFAULT_BM25_MAX_QUERY_TERMS = 16
# Whether the cap above selects terms by pg_stats document frequency (keep the
# most selective) rather than by position (keep the first N). True is strictly
# better for recall at no extra cost when stats exist; set False to opt out of
# the catalog read and cap by position instead. Ignored when the cap is 0.
DEFAULT_BM25_SELECTIVE_TERMS = True
# Drop native BM25 query terms whose tenant-wide document frequency (share of
# rows containing the term, from pg_stats) is above this ceiling, whatever the
# query length — the cap above only prunes queries longer than the cap, so a
# short query of common words still matches (and ts_rank_cd-ranks) a large share
# of the bank and can push PostgreSQL off the GIN index (#6953). The rarest term
# is always kept so the query never goes empty. 1.0 keeps every term (off).
DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ = 1.0
# Per-source candidate cap applied to each retrieval arm (semantic, BM25, graph,
# temporal) before RRF, so a single over-expanding backend cannot fill the
# reranker's global candidate budget on its own. 0 disables the cap.
DEFAULT_RECALL_MAX_CANDIDATES_PER_SOURCE = 0
# Per-strategy recall boost, as a comma-separated "strategy:level" list (e.g.
# "graph:high,semantic:low"). Empty disables the feature. See
# ENV_RECALL_STRATEGY_BOOSTS for the full rationale.
DEFAULT_RECALL_STRATEGY_BOOSTS = ""
# Recency decay shape used by recall reranking. "linear" reproduces the
# historical straight-line decay; defaults below keep behaviour unchanged.
RECENCY_DECAY_FUNCTIONS = ("linear", "exponential", "none")
DEFAULT_RECENCY_DECAY_FUNCTION = "linear"
# Linear: days over which freshness decays from 1.0 to its 0.1 floor.
DEFAULT_RECENCY_DECAY_LINEAR_WINDOW_DAYS = 365.0
# Exponential: age (days) at which the recency signal is neutral (0.5).
DEFAULT_RECENCY_DECAY_HALFLIFE_DAYS = 90.0
# How much recency can move a recall score: at most ±(alpha/2). 0.2 → ±10%.
DEFAULT_RECENCY_ALPHA = 0.2
# Retrieval arms that can be boosted; mirrors fusion.py source_names.
RECALL_STRATEGY_NAMES = ("semantic", "bm25", "graph", "temporal")
# User-facing priority levels. Kept in sync with recall_boost.BOOST_LEVELS by a
# guard test; defined here (not imported) so config stays free of the heavy
# engine.search import graph.
RECALL_BOOST_LEVELS = ("low", "medium", "high")
# Level applied when a strategy is listed without one (e.g. "graph" or "graph:").
DEFAULT_RECALL_BOOST_LEVEL = "medium"


_KB_MEDIA_TYPES = ("document", "image", "audio", "video", "text")


def _parse_kb_media_types(raw: str | None, env: str = ENV_KB_DISABLED_MEDIA_TYPES) -> frozenset[str]:
    names = frozenset(n.strip().lower() for n in (raw or "").split(",") if n.strip())
    unknown = names - set(_KB_MEDIA_TYPES)
    if unknown:
        raise ValueError(
            f"{env}: unknown media types {', '.join(sorted(unknown))} (expected some of {', '.join(_KB_MEDIA_TYPES)})"
        )
    return names


def _parse_kb_size_limits(raw: str | None) -> dict[str, int]:
    """HINDSIGHT_API_KB_MAX_FILE_MB_BY_MEDIA_TYPE: ``video=2000,image=50`` -> {"video": 2000, "image": 50}."""
    limits: dict[str, int] = {}
    for part in (raw or "").split(","):
        if not part.strip():
            continue
        name, _, value = part.partition("=")
        name = name.strip().lower()
        if name not in _KB_MEDIA_TYPES or not value.strip().isdigit() or int(value) < 1:
            raise ValueError(
                f"{ENV_KB_MAX_FILE_MB_BY_MEDIA_TYPE}: expected <media type>=<MB> pairs with media types among "
                f"{', '.join(_KB_MEDIA_TYPES)}, got {part.strip()!r}"
            )
        limits[name] = int(value)
    return limits


def _parse_reflect_kb_search_budget(raw: str | None) -> str:
    budget = (raw or DEFAULT_REFLECT_KB_SEARCH_BUDGET).strip().lower()
    if budget not in ("low", "mid", "high"):
        raise ValueError(f"{ENV_REFLECT_KB_SEARCH_BUDGET}: expected low, mid or high, got {raw!r}")
    return budget


def _parse_ingest_strategies(raw: str | None) -> dict | None:
    """HINDSIGHT_API_KB_INGEST_STRATEGIES: a JSON object of strategy name -> its file-type mapping (an object)."""
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or not all(isinstance(v, dict) for v in parsed.values()):
        raise ValueError(f"{ENV_KB_INGEST_STRATEGIES} must be a JSON object of strategy name -> file-type mapping")
    return parsed


def _parse_strategy_boosts(raw: str | None) -> dict[str, str]:
    """Parse a "strategy:level,strategy:level" string into a boost map.

    A strategy listed without a level (``"graph"`` or ``"graph:"``) defaults to
    ``medium``. Only the strategies you list are boosted; any strategy you omit
    keeps its normal, unboosted weight. Unknown strategy names, unknown levels,
    and malformed entries are skipped with a warning so a typo degrades to a
    no-op boost rather than breaking recall.
    """
    if not raw or not raw.strip():
        return {}
    boosts: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, _sep, level = entry.partition(":")
        name = name.strip().lower()
        level = level.strip().lower() or DEFAULT_RECALL_BOOST_LEVEL
        if name not in RECALL_STRATEGY_NAMES:
            logger.warning(
                "Ignoring unknown recall strategy %r in boost (valid: %s)", name, ", ".join(RECALL_STRATEGY_NAMES)
            )
            continue
        if level not in RECALL_BOOST_LEVELS:
            logger.warning(
                "Ignoring unknown recall boost level %r for %r (valid: %s)",
                level,
                name,
                ", ".join(RECALL_BOOST_LEVELS),
            )
            continue
        boosts[name] = level
    return boosts


DEFAULT_RERANKER_FLASHRANK_MODEL = "ms-marco-MiniLM-L-12-v2"  # Best balance of speed and quality
DEFAULT_RERANKER_FLASHRANK_CACHE_DIR = None  # Use default cache directory
DEFAULT_RERANKER_FLASHRANK_CPU_MEM_ARENA = False  # Disable ONNX CPU memory arena to bound RSS
# Passages per FlashRank forward pass. A single pass allocates attention tensors
# sized batch * heads * seq^2, so an unbatched rerank of a full candidate pool
# costs gigabytes and can OOM the container (issue #3355). Matches the local
# reranker's default batch size.
DEFAULT_RERANKER_FLASHRANK_BATCH_SIZE = 32
# ONNX reranker. The model defaults to the local provider's, whose HF repo ships onnx/model.onnx.
DEFAULT_RERANKER_ONNX_FILE = "onnx/model.onnx"
DEFAULT_RERANKER_ONNX_MAX_TOKENS = 512
DEFAULT_RERANKER_ONNX_BATCH_SIZE = 32  # Pairs per forward pass; bounds peak memory like FlashRank's
DEFAULT_RERANKER_ONNX_THREADS = 0  # Threads per pass; 0 = the native thread cap (OMP_NUM_THREADS)
# One pass at a time: a pass already spreads over every thread, so a second concurrent
# one adds contention, not throughput, and the CPU ceiling stays `threads` cores.
DEFAULT_RERANKER_ONNX_MAX_CONCURRENT = 1
DEFAULT_RERANKER_ONNX_CPU_MEM_ARENA = False  # Arena never shrinks; off keeps RSS bounded

DEFAULT_EMBEDDINGS_COHERE_MODEL = "embed-english-v3.0"
DEFAULT_RERANKER_COHERE_MODEL = "rerank-english-v3.0"

# OpenRouter defaults
DEFAULT_EMBEDDINGS_OPENROUTER_MODEL = "perplexity/pplx-embed-v1-0.6b"
DEFAULT_RERANKER_OPENROUTER_MODEL = "cohere/rerank-v3.5"
DEFAULT_RERANKER_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/rerank"

# Requesty defaults
DEFAULT_EMBEDDINGS_REQUESTY_MODEL = "openai/text-embedding-3-small"

# ZeroEntropy defaults
DEFAULT_EMBEDDINGS_ZEROENTROPY_MODEL = "zembed-1"
# Shared between embeddings (zembed-1) and reranker (zerank-*) — the host is the same.
DEFAULT_ZEROENTROPY_BASE_URL = "https://api.zeroentropy.dev"
# ZeroEntropy's API default is 2560, but Hindsight defaults to 1280 so the
# provider works with pgvector HNSW's 2000-dimension index limit out of the box.
DEFAULT_EMBEDDINGS_ZEROENTROPY_DIMENSIONS = 1280
DEFAULT_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT = "float"
DEFAULT_EMBEDDINGS_ZEROENTROPY_LATENCY = None
DEFAULT_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE = 100

DEFAULT_RERANKER_ZEROENTROPY_MODEL = "zerank-2"

DEFAULT_RERANKER_SILICONFLOW_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANKER_SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

# The model id is part of the reranking path, so it keeps its "nvidia/" namespace.
DEFAULT_RERANKER_NVIDIA_MODEL = "nvidia/llama-nemotron-rerank-vl-1b-v2"
DEFAULT_RERANKER_NVIDIA_BASE_URL = "https://ai.api.nvidia.com/v1"
# The hosted ranking API rejects more than 512 passages per request.
DEFAULT_RERANKER_NVIDIA_BATCH_SIZE = 512
DEFAULT_RERANKER_NVIDIA_MAX_CONCURRENT = 8

DEFAULT_EMBEDDINGS_NVIDIA_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"
DEFAULT_EMBEDDINGS_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
# The model's native size is 2048; 1024 (a Matryoshka step it accepts) keeps the
# provider inside pgvector HNSW's 2000-dimension index limit out of the box.
DEFAULT_EMBEDDINGS_NVIDIA_DIMENSIONS = 1024
DEFAULT_EMBEDDINGS_NVIDIA_BATCH_SIZE = 100

DEFAULT_RERANKER_TYPESAFE_MODEL = "jev-latest"
DEFAULT_RERANKER_TYPESAFE_BASE_URL = "https://api.typesafe.ai"
# Hindsight Inference: embeddings (OpenAI-compatible /v1/embeddings), reranking (Cohere-style
# /v1/rerank) and the decision model (System One). hs-rerank-1 reranks and hs-decide-1-flash decides.
# Keys come from the provider's own *_HINDSIGHT_API_KEY or `hindsight-admin cloud login`.
HINDSIGHT_INFERENCE_URL = "https://inference.hindsight.ai"
DEFAULT_EMBEDDINGS_HINDSIGHT_MODEL = "hs-embed-1"
DEFAULT_RERANKER_HINDSIGHT_MODEL = "hs-rerank-1"
DEFAULT_RERANKER_TYPESAFE_MAX_CONCURRENT = 24
# Off by default: dropping changes what recall returns, so it is opt-in.
DEFAULT_RERANKER_TYPESAFE_PRUNE_CANDIDATES = False

DEFAULT_RERANKER_ALIBABA_MODEL = "qwen3-rerank"

DEFAULT_RERANKER_GOOGLE_MODEL = "semantic-ranker-default-004"

DecisionModelOperation = Literal["recall", "reflect", "consolidation"]
DECISION_MODEL_OPERATIONS: tuple[DecisionModelOperation, ...] = ("recall", "reflect", "consolidation")


@dataclass(frozen=True)
class _DecisionProviderDefaults:
    model: str
    #: None when the URL is per account and must be configured (Cloudflare).
    base_url: str | None
    #: The vocabulary the model counts its window in; None when unknown, which counts
    #: with HINDSIGHT_API_TOKENIZER_ENCODING.
    tokenizer: str | None = None
    #: Most tokens one request may carry, sized for the model's window; None takes
    #: DEFAULT_DECISION_MODEL_MAX_REQUEST_TOKENS.
    max_request_tokens: int | None = None
    #: ``base_url`` fits each request to the window of the model serving it, so on that URL the
    #: client does not split by tokens. Any other URL (the model served on your own vLLM) does not.
    default_url_fits_requests: bool = False


# "none": no decision model; operations that could use one keep their LLM-only path.
# hindsight, typesafe and cloudflare speak the System One API; openai has its own Decisions API.
# hindsight is Hindsight Inference: its key comes from HINDSIGHT_API_DECISION_MODEL_API_KEY or,
# when unset, from `hindsight-admin cloud login`. Hindsight Inference fits each request to the
# window of the model that serves it and merges the answers, so the whole pool goes in one request.
# It used to split at 54k tokens there too, counted on the whole JSON body: about twice the text the
# model reads, so pools that fit were sent as 2+ calls (#6489). The 54k still applies on a custom URL,
# where nothing fits the request: hs-decide-1-flash has a 64k window, and the margin is for counting
# it with o200k_base, not its own vocabulary.
DECISION_MODEL_PROVIDER_DEFAULTS = {
    "hindsight": _DecisionProviderDefaults(
        model="hs-decide-1-flash",
        base_url=HINDSIGHT_INFERENCE_URL,
        max_request_tokens=54_000,
        default_url_fits_requests=True,
    ),
    "typesafe": _DecisionProviderDefaults(model="jev-latest", base_url="https://api.typesafe.ai", tokenizer="jev"),
    "cloudflare": _DecisionProviderDefaults(model="clef", base_url=None),
    "openai": _DecisionProviderDefaults(model="gpt-6-luna", base_url="https://api.openai.com"),
}
DECISION_MODEL_PROVIDERS = ("none", *DECISION_MODEL_PROVIDER_DEFAULTS)
# Providers whose endpoint is System One itself (<base_url>/v1/systemone): the ones reflect's
# decision-orchestrated mode runs on (MemoryEngine._reflect_decision_model).
SYSTEM_ONE_DECISION_MODEL_PROVIDERS = frozenset({"hindsight", "typesafe"})
DEFAULT_DECISION_MODEL_PROVIDER = "none"
DEFAULT_DECISION_MODEL_TIMEOUT = 60.0
DEFAULT_DECISION_MODEL_MAX_CONCURRENT = 24
# Most tokens one request may carry, counted on the whole JSON body. It follows the context
# window of the model the endpoint serves (32k for jev-latest), less a margin: the endpoint
# counted 14% more than o200k_base on the same body (42.3k vs 37.3k, 95.2k vs 83.5k), so 26k
# here was about 29.6k there. Counted in HINDSIGHT_API_DECISION_MODEL_TOKENIZER ('jev' for
# typesafe) the gap is smaller, and the margin is headroom for that estimate's error. A request has to hold the state and at least one question,
# hence the floor.
DEFAULT_DECISION_MODEL_MAX_REQUEST_TOKENS = 26_000
# Off: images on System One are a preview ("TypeSafe-Danger-Zone-Images"), and an endpoint or
# model that does not take them would fail every request that carries one.
DEFAULT_DECISION_MODEL_VISION = False
MIN_DECISION_MODEL_MAX_REQUEST_TOKENS = 1_000
# Off by default: dropping candidates changes what recall returns, so it is opt-in.
DEFAULT_RECALL_DECISION_MODEL_PRUNE = False
# Off by default: it costs one more decision-model request per recall.
DEFAULT_RECALL_DECISION_MODEL_DEDUP = False
# Off by default: a recall ranked by the cross-encoder instead is a quieter, worse answer, so a
# failing decision model fails the recall unless the operator chose the fallback.
DEFAULT_RECALL_DECISION_MODEL_FALLBACK = False


def _decision_model_env(operation: str, setting: str) -> str:
    """Env var for one operation's decision-model override, e.g. HINDSIGHT_API_REFLECT_DECISION_MODEL_API_KEY."""
    return f"HINDSIGHT_API_{operation.upper()}_DECISION_MODEL_{setting}"


# Vector extension (pgvector, vchord, pgvectorscale, or AlloyDB ScaNN)
DEFAULT_VECTOR_EXTENSION = "pgvector"  # Options: "pgvector", "vchord", "pgvectorscale", "scann"
# Let an ANN scan resume until the query's LIMIT is met, instead of stopping when its
# first candidate list drains. Off, a recall can never retrieve more rows than the
# candidate list holds (pgvector: hnsw.ef_search, 200), so a larger recall budget
# widens the SQL and changes nothing. On is the intended behaviour; this exists as an
# operational kill switch, because turning it off restores exactly the previous
# retrieval depth without a deploy.
DEFAULT_ANN_ITERATIVE_SCAN = True
# Ceiling on how many tuples one resumed scan may visit. Bounds both the CPU a
# selective query can spend resuming (the filters that thin a result are applied after
# the index scan, so a selective one resumes repeatedly) and the scan's memory, which
# pgvector otherwise caps at work_mem * hnsw.scan_mem_multiplier. Measured at this
# value the memory ceiling is never approached — squeezing work_mem to 256kB changes
# neither rows nor latency — so this is the knob that governs the cost, not work_mem.
# Lower it to trade retrieval depth back for latency; the initial scan is not counted,
# so even 1 leaves the pre-existing behaviour intact. pgvector's own default is 20000.
DEFAULT_ANN_MAX_SCAN_TUPLES = 4000

# Text search extension (native PostgreSQL, vchord BM25, Timescale pg_textsearch,
# pgroonga, or ParadeDB pg_search). Unused by banks with enable_text_search off.
# Every PostgreSQL full-text backend `build_bm25_arm` dispatches on. Exported so
# tests can enumerate the family rather than hardcoding a copy that drifts — a
# backend added here but forgotten in one of the arm builders is exactly how
# `min_scores.keyword` became a no-op on four of them (#3882).
VALID_TEXT_SEARCH_EXTENSIONS = ("native", "vchord", "pg_textsearch", "pgroonga", "pg_search")
DEFAULT_TEXT_SEARCH_EXTENSION = "native"

# PostgreSQL text search dictionary used by the native tsvector backend. Only
# affects text_search_extension == "native"; other backends use their own
# tokenizers (vchord: llmlingua2, pg_textsearch: hardcoded english,
# pgroonga: TokenBigram polyglot, pg_search: per-field Tantivy tokenizer).
DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE = "english"
DEFAULT_TEXT_SEARCH_EXTENSION_PG_SEARCH_TOKENIZER = ""
DEFAULT_TEXT_SEARCH_EXTENSION_PG_SEARCH_FUNCTION_SCHEMA = "paradedb"

# LiteLLM defaults
DEFAULT_LITELLM_API_BASE = "http://localhost:4000"
DEFAULT_EMBEDDINGS_LITELLM_MODEL = "text-embedding-3-small"
DEFAULT_RERANKER_LITELLM_MODEL = "cohere/rerank-english-v3.0"
# Per-candidate truncation before rerank, applied to every provider. Off by default;
# set it to the model's context window (or lower, to bound request size on a CPU-only
# rerank server).
DEFAULT_RERANKER_MAX_TOKENS_PER_CANDIDATE: int | None = None

# LiteLLM SDK defaults
DEFAULT_EMBEDDINGS_LITELLM_SDK_MODEL = "cohere/embed-english-v3.0"
DEFAULT_EMBEDDINGS_LITELLM_SDK_ENCODING_FORMAT = "float"
# Per-text input truncation (tokens, see ENV_TOKENIZER_ENCODING), applied to every
# embeddings provider before the text leaves the process. 8192 is the input limit of
# essentially every remote embedding model in use (OpenAI text-embedding-3-*, Bedrock
# Titan V2, Cohere v3, a stock llama.cpp context), and those reject an oversized input
# with a permanent 400 instead of truncating it server-side the way SentenceTransformers
# does — which failed the owning task for good (#2501, #4165). Set the env var to the
# model's real limit if it differs, or to 0 to send text uncapped.
DEFAULT_EMBEDDINGS_MAX_INPUT_TOKENS: int | None = 8192
DEFAULT_RERANKER_LITELLM_SDK_MODEL = "cohere/rerank-english-v3.0"

# Vocabulary used for every token count and chunk boundary in the engine. Server-level:
# these counts back budgets that stand in for a model's context window, and a bank that
# counted differently from its neighbours would make those budgets incomparable.
# o200k_base is what current OpenAI models tokenize with; set cl100k_base to restore the
# counts Hindsight produced before this default changed. See engine/token_encoding.py.
ENV_TOKENIZER_ENCODING = "HINDSIGHT_API_TOKENIZER_ENCODING"
DEFAULT_TOKENIZER_ENCODING = "o200k_base"

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8888
DEFAULT_BASE_PATH = ""  # Empty string = root path
DEFAULT_LOG_LEVEL = "info"
DEFAULT_LOG_FORMAT = "text"  # Options: "text", "json"
DEFAULT_WORKERS = 1
DEFAULT_ACCESS_LOG = False
DEFAULT_XAI_OAUTH_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
DEFAULT_XAI_OAUTH_SCOPE = "openid profile email offline_access grok-cli:access api:access"
DEFAULT_XAI_OAUTH_REFRESH_SKEW_SECONDS = 60.0
DEFAULT_XAI_OAUTH_REFRESH_TIMEOUT_SECONDS = 20.0
DEFAULT_XAI_OAUTH_BASE_URL = "https://api.x.ai/v1"
DEFAULT_XAI_OAUTH_DEBUG_HEADERS = False
# Long enough that a fold has a real chance to drain the backlog — retrying into a
# still-full store just sheds again and burns the claim — and short enough that a
# cleared backlog is not left waiting. Deferrals do not count against max_retries.
DEFAULT_BACKPRESSURE_DEFER_SECONDS = 120
DEFAULT_MCP_ENABLED = True
DEFAULT_MCP_ENABLED_TOOLS: list[str] | None = None  # None = all tools enabled
DEFAULT_MCP_STATELESS = False  # False = stateful (supports SSE/GET); True = stateless (POST-only)
DEFAULT_MCP_INSTRUCTIONS = None
# Text sent to MCP clients as the server instructions of the initialize response, so a
# connecting agent learns how to use the bank without a hand-pasted prompt. Per bank.
DEFAULT_MCP_SERVER_INSTRUCTIONS = None
# Upper bound on mcp_server_instructions. Clients place the text in the model's context on
# every connection, so it is kept to a size a system prompt can carry.
MCP_SERVER_INSTRUCTIONS_MAX_CHARS = 4000
DEFAULT_ENABLE_BANK_CONFIG_API = True
# Dry-run extraction is a preview tool that makes a real LLM call but stores nothing. Enabled by
# default; set HINDSIGHT_API_ENABLE_DRY_RUN_EXTRACT=false to remove the endpoint (e.g. to cap
# provider cost/abuse on untrusted deployments).
DEFAULT_ENABLE_DRY_RUN_EXTRACT = True
# The per-bank LLM connectivity probe makes a real provider call, so it's OFF by
# default (cost/abuse concerns) and must be explicitly enabled to expose the endpoint.
DEFAULT_ENABLE_BANK_LLM_HEALTH = False
DEFAULT_DEFAULT_BANK_TEMPLATE: dict | None = None  # BankTemplateManifest dict applied to newly-created banks
DEFAULT_GRAPH_RETRIEVER = "link_expansion"
DEFAULT_RECALL_MAX_CONCURRENT = 32  # Max concurrent recall operations per worker

# Admission-control defaults. These are PER WORKER PROCESS: with `--workers N` the
# process budget is N x the value here.
#
# Sized for the reference shape of 2 vCPU / 2 workers.
#
# `in_flight` does NOT set capacity -- capacity is cores / cpu-per-request, and a
# c=1024 sweep measured throughput flat at 40-45 rps whether the limit was 8, 16 or
# 24 per worker. What it sets is queue depth, and hence the latency of an ADMITTED
# request: client latency ~= MAX_WAIT_MS + in_flight_total / throughput. Measured at
# c=1024 (2 workers, untuned): 8/worker -> 1.4s p50, 16 -> 1.8s, 24 -> 2.3s,
# 32 -> 3.3s.
#
# It is bounded on BOTH sides, which is why the smallest value is not the best one:
#
#   floor    in_flight >= target_rps * service_time / workers
#            Too low throttles I/O-bound work. A recall that waits 500ms on a slow
#            embedding provider can only run in_flight/0.5s per second, so 8 permits
#            would cap a worker at 16 rps -- well under what its CPU could serve.
#   ceiling  in_flight <= target_latency * throughput / workers
#            Too high just rebuilds the unbounded queue this exists to prevent.
#
# 16 sits between them for the reference shape: ~1.8s p50 under extreme overload
# (vs 12.8s with no admission control) while leaving headroom for providers slower
# than the benchmark's. Raise it if provider latency is high, lower it if latency
# matters more than peak throughput.
#
# It is expressed PER CORE so a bigger machine is not throttled to a small box's
# queue depth: the reference shape is 2 vCPU / 2 workers, i.e. one core per worker,
# where this yields the measured 16. `admission_in_flight_for` applies it to the
# CPU budget this process actually has (cgroup quota, not os.cpu_count()).
DEFAULT_ADMISSION_RECALL_IN_FLIGHT_PER_CORE = 16
DEFAULT_ADMISSION_RECALL_MAX_IN_FLIGHT = 0  # 0 = derive from cores; set to override
# 30s, not 1s. The SDKs are patient (the Python client defaults to a 300s request
# timeout) so a long queue is observable rather than wasted, and a queued request
# whose client disconnects releases its place immediately -- so patience costs
# nothing when nobody is still listening. This absorbs a burst instead of refusing
# it. Under *sustained* overload it is still bufferbloat: the queue fills to the
# deadline and the back of it is refused anyway, just later. Lower it if the traffic
# is persistently over capacity rather than spiky.
DEFAULT_ADMISSION_RECALL_MAX_WAIT_MS = 30000
# Reflect is LLM-bound: seconds of wall time, little CPU, and already capped
# downstream by the per-operation LLM semaphore, so the admission lane only needs to
# stop an unbounded queue forming in front of it. A shorter wait than recall: a
# reflect already takes seconds, so queueing another 30s on top rarely helps anyone.
DEFAULT_ADMISSION_REFLECT_IN_FLIGHT_PER_CORE = 16
DEFAULT_ADMISSION_REFLECT_MAX_IN_FLIGHT = 0
DEFAULT_ADMISSION_REFLECT_MAX_WAIT_MS = 5000
# Synchronous retain runs extraction inline; async retain returns as soon as the
# operation is queued, so this only bites on the synchronous path.
DEFAULT_ADMISSION_RETAIN_IN_FLIGHT_PER_CORE = 32
DEFAULT_ADMISSION_RETAIN_MAX_IN_FLIGHT = 0
DEFAULT_ADMISSION_RETAIN_MAX_WAIT_MS = 2000
# Knowledge-bank search is a read like recall (embed the query, search, maybe rerank),
# so it gets recall's depth and patience.
DEFAULT_ADMISSION_KB_SEARCH_IN_FLIGHT_PER_CORE = 16
DEFAULT_ADMISSION_KB_SEARCH_MAX_IN_FLIGHT = 0
DEFAULT_ADMISSION_KB_SEARCH_MAX_WAIT_MS = 30000
DEFAULT_RECALL_CONNECTION_BUDGET = 4  # Max concurrent DB connections per recall operation
DEFAULT_RECALL_MAX_QUERY_TOKENS = 500  # Maximum tokens allowed in recall query
DEFAULT_RECALL_DIAGNOSTIC_PHASES = True  # Record the subset (diagnostic=true) recall phase metrics
DEFAULT_RECALL_TRACE_RERANKER_PROVIDER = False  # Name the reranker that scored a recall in its trace
DEFAULT_RECALL_PHASE_SAMPLE_EVERY = 1  # Record 1 in N recall-phase observations; 1 records every one
DEFAULT_GZIP_MIN_SIZE = 1024  # Min response bytes to gzip; negative disables compression
DEFAULT_LOOP_LAG_REPORT_SECONDS = 0.0  # Event-loop lag probe report interval; 0 disables it
DEFAULT_LOOP_LAG_METRIC = False  # Record every event-loop lag sample as a histogram
DEFAULT_METRICS_WORKER_LABEL = False  # /metrics covers every worker, labelled api_worker=<slot>
DEFAULT_LINK_EXPANSION_PER_ENTITY_LIMIT = 200  # Max target units per entity in graph expansion
DEFAULT_LINK_EXPANSION_TIMEOUT = 10.0  # Timeout (seconds) for entity expansion query
# The bank's own row (name/disposition/mission) and its config, cached per process so a
# store-owned retain -- which writes nothing to Postgres -- need not hold a pooled connection
# just to re-read them. 30s, not 60: this is read on the WRITE path, so a stale bank config is
# felt sooner than stale stats, and the reads it saves recur per sub-batch rather than per poll.
# 0 disables. See engine/bank_info_cache.py for what staleness this does and does not permit.
# Hold a retain's document-body writes and issue them as ONE store call at the end, instead of
# writing each document as its slices arrive.
#
# Whether this wins depends entirely on what a store round trip costs, so it is a deployment
# setting and not a constant. Against a local store (~8 ms per RPC) writing as we go is FASTER --
# one large call serialises what independent writes overlap. Against a deployed store whose
# objects are in S3 (~466 ms per write RPC) the round trips dominate and the batch wins.
#
# It is off by default because it weakens what the incremental write guarantees: a retain
# interrupted after its memories commit but before the batch lands leaves those memories with no
# body. Writing as we go bounds that loss to half of what had accumulated.
DEFAULT_RETAIN_BATCH_DOCUMENT_WRITES = False
DEFAULT_BANK_INFO_CACHE_TTL_SECONDS = 30.0
DEFAULT_BANK_INFO_CACHE_MAX_ENTRIES = 2048  # LRU bound across (schema, bank) keys
# Alias -> canonical bank id, cached per process. Unlike the caches above this one ROUTES a
# request, so it gets its own knob rather than borrowing theirs: raising the info-cache TTL to
# save reads must not silently widen how long a deleted alias keeps serving traffic. It also
# caches misses, which bank_info_cache deliberately does not -- nearly every request names a real
# bank and would otherwise pay a lookup that can only ever answer "not an alias". The cost is that
# a newly added alias takes up to the TTL to work on pods other than the one that added it.
# 10s, not 30: a phased migration adds an alias and immediately points traffic at it.
# 0 disables the cache and reads on every call.
DEFAULT_BANK_ALIAS_CACHE_TTL_SECONDS = 10.0
DEFAULT_BANK_ALIAS_CACHE_MAX_ENTRIES = 2048  # LRU bound across (schema, alias) keys
DEFAULT_BANK_STATS_CACHE_TTL_SECONDS = 60.0  # TTL for get_bank_stats result cache; 0 disables
DEFAULT_BANK_STATS_CACHE_MAX_ENTRIES = 1024  # LRU bound across (schema, bank) keys

# Retain settings
DEFAULT_RETAIN_MAX_COMPLETION_TOKENS = 64000  # Max tokens for fact extraction LLM call
DEFAULT_RETAIN_CHUNK_SIZE = 3000  # Max chars per chunk for fact extraction
# Tokens of each neighbouring chunk shown to extraction as read-only context (0 = off, #6645)
DEFAULT_RETAIN_CHUNK_CONTEXT_TOKENS = 0
DEFAULT_RETAIN_EXTRACT_CAUSAL_LINKS = True  # Extract causal links between facts
# Let a fact leave when/where/who/why empty instead of filling them with "N/A" (#4457).
# Off by default because it is not free: the four fields become `string | null` and the
# prompt stops naming a placeholder, and on a capable model that measurably changes what
# comes back -- with `why` droppable, "the user asked me to refactor X" is emitted as its
# own world fact instead of riding along as the agent fact's rationale. That is a
# defensible reading, but it is a different one, so existing deployments keep today's
# behaviour and operators opt in. Worth turning on for a small local model under strict
# structured output, where "must emit a string" is what produces invented dates.
#
# Server-level, not per-bank: it decides how the extraction prompt and schema are built
# for the whole process, and the deployments that want it are the ones running one weak
# model everywhere, not a single bank on an otherwise capable server.
DEFAULT_RETAIN_OPTIONAL_FACT_DIMENSIONS = False
DEFAULT_RETAIN_EXTRACTION_MODE = "concise"  # Extraction mode: "concise", "verbose", or "custom"
RETAIN_EXTRACTION_MODES = ("concise", "verbose", "custom", "verbatim", "chunks")  # Allowed extraction modes
DEFAULT_RETAIN_MISSION = None  # Declarative spec of what to retain (injected into any extraction mode)
DEFAULT_RETAIN_CUSTOM_INSTRUCTIONS = None  # Custom extraction guidelines (only used when mode="custom")
DEFAULT_RETAIN_DEFAULT_STRATEGY = None  # Default strategy name (None = no strategy override)
DEFAULT_RETAIN_STRATEGIES: dict | None = None  # Named retain strategies (dict of name → config overrides)
DEFAULT_RETAIN_CHUNK_BATCH_SIZE = (
    100  # Max chunks per streaming batch. Each chunk produces ~17 facts, so 100 chunks = ~1700 facts/batch.
)
# Inline retain images. 20MB is above every mainstream provider's own per-image
# ceiling (Anthropic ~5MB, OpenAI ~20MB), so the provider's limit binds first for
# a legitimate image while an obviously abusive upload is refused at the ingress.
DEFAULT_RETAIN_ATTACHMENT_MAX_SIZE_MB = 20  # Max decoded size of a single inline image
DEFAULT_RETAIN_ATTACHMENT_MAX_COUNT = 50  # Max images in one retain item
# What one image "costs" against retain_chunk_size. A chunk's budget is measured in
# characters of text, but an image consumes model context too, so an image-bearing
# chunk must carry proportionally less prose or the extraction call overflows.
#
# Deliberately well under DEFAULT_RETAIN_CHUNK_SIZE (3000) rather than at an image's
# true token cost, which would exceed the whole budget and put every image in a chunk
# of its own. That would defeat the point: the value of an inline image is that the
# model sees it *with* the sentence that introduces it. Half the budget leaves room
# for an image plus the prose either side of it. A bank that lowers retain_chunk_size
# below this is not an error — the chunker clamps the cost to the budget, so the
# image still fits, just with less room for prose beside it.
DEFAULT_RETAIN_IMAGE_CHUNK_COST_CHARS = 1500
# Hard cap regardless of the cost budget: many small images could otherwise fit one
# chunk and still blow past a provider's per-request image limit.
DEFAULT_RETAIN_MAX_ATTACHMENTS_PER_CHUNK = 8
# Bytes of extracted-but-unwritten state one retain operation may hold, as a hard ceiling
# on top of the chunk count above. The count alone is not a memory bound — a chunk carries
# however many facts the extractor found in it — so this is what a worker can actually be
# sized against: peak per retain is roughly this, whatever the document. Budget for
# WORKER_MAX_SLOTS concurrent retains when setting it. 0 disables it and restores the
# count-only bound.
DEFAULT_RETAIN_MEMORY_BUDGET_MB = 128
DEFAULT_RETAIN_BATCH_TOKENS = 10_000  # ~40KB of text  # Max chars per sub-batch for async retain auto-splitting
DEFAULT_RETAIN_ENTITY_LOOKUP = "trigram"  # "full" or "trigram"
DEFAULT_RETAIN_ENTITY_RESOLUTION_BATCH_SIZE = 100  # Unique entity names per pg_trgm candidate lookup query
# Candidates scored per entity mention. The fuzzy probe pre-ranks by real similarity
# (pg_trgm / Jaro-Winkler) and keeps only the best N; below the top ~100 the scoring
# signal is noise, while the cost is a synchronous SequenceMatcher call per candidate.
DEFAULT_RETAIN_ENTITY_RESOLUTION_MAX_CANDIDATES = 200
DEFAULT_RETAIN_BATCH_ENABLED = False  # Use LLM Batch API for fact extraction (only when async=True)
DEFAULT_LLM_PROMPT_CACHE_ENABLED = True  # Reuse the fixed system prefix via provider prompt caching
DEFAULT_LLM_DEBUG_DUMP_4XX = False  # Log the exact request behind any LLM 4xx (diagnostic, off by default)
DEFAULT_RETAIN_BATCH_POLL_INTERVAL_SECONDS = 60  # Batch API polling interval in seconds

# File storage defaults
DEFAULT_FILE_STORAGE_TYPE = "native"  # PostgreSQL BYTEA storage
DEFAULT_FILE_PARSER = "markitdown"  # Default parser fallback chain (comma-separated, e.g. "iris,markitdown")
DEFAULT_FILE_PARSER_ALLOWLIST = None  # Allowlist of parsers clients may request (None = all registered parsers)
DEFAULT_FILE_PARSER_MARKITDOWN_OCR_ENABLED = False
DEFAULT_FILE_PARSER_MARKITDOWN_OCR_PROMPT = """You are a precise OCR transcription engine.

Transcribe only the visible text in the image. Do not describe the image, summarize it, translate it, infer missing content, or add commentary. Preserve the original language, wording, numbers, punctuation, capitalization, and reading order. Reconstruct headings, lists, key-value fields, stamps, and tables as clean Markdown when the layout is clear. If text is unreadable or uncertain, write [unclear] for that span. Return only the extracted Markdown."""
DEFAULT_FILE_CONVERSION_MAX_BATCH_SIZE_MB = 100  # Max total batch size in MB (all files combined)
DEFAULT_FILE_CONVERSION_MAX_BATCH_SIZE = 10  # Max files per batch upload
# Knowledge banks: one embedder per server, its modalities deciding which media types can be ingested
# (knowledge/embedders.py). Multimodal: "local" (EmbeddingGemma 2 in-process), "gemini" / "vertex"
# (Gemini Embedding 2), "voyage" (text, image, video), "cohere" (text, image), "openai" (any compatible
# server). Text only: "text", any memory-bank embeddings provider (see EMBEDDINGS_SIDE_KB_TEXT).
DEFAULT_KB_EMBEDDINGS_PROVIDER = "local"
DEFAULT_KB_EMBEDDINGS_LOCAL_MODEL = "google/embeddinggemma-2"
DEFAULT_KB_EMBEDDINGS_GEMINI_MODEL = "gemini-embedding-2"
DEFAULT_KB_EMBEDDINGS_VOYAGE_MODEL = "voyage-multimodal-3.5"
DEFAULT_KB_EMBEDDINGS_COHERE_MODEL = "embed-v4.0"
DEFAULT_KB_EMBEDDINGS_BATCH_SIZE = 32  # 8 left a GPU embedder idle between requests; 64 ran fine on dev
# Requests to a remote knowledge embedder in flight at once from this process, across every ingest
# batch and search. Each batch already caps its own, but a worker runs many batches, and their sum is
# what the embedder (and any proxy in front of it) sees: past what it takes, it answers 429 and the
# requests only come back later. 0 removes the cap.
DEFAULT_KB_EMBEDDINGS_MAX_IN_FLIGHT = 16
# Tokens of hits one knowledge rerank request holds on a mid or high budget (a low one holds at most
# DEFAULT_KB_RERANKER_LOW_TOKENS). The hits go in search order while they fit, so this is how deep the
# rerank goes. On ViDoRe V3 with a listwise decision-model reranker and a 262k-token window, 120k beat
# 60k and 200k (markdown hr nDCG@10 72.55 / 73.12 / 72.75) and two requests of 120k (72.61). A reranker
# with a smaller window splits what it is sent, or refuses it: lower this to its window.
DEFAULT_KB_RERANKER_MAX_TOKENS = 120_000
DEFAULT_KB_RERANKER_LOW_TOKENS = 26_000
DEFAULT_KB_IMAGE_TOKENS = 280  # EmbeddingGemma 2 vision token budget per image (70..1120)
DEFAULT_KB_MAX_FILE_MB = 500
# Pillow's own refusal threshold (2 x its 89 MP decompression-bomb warning): a 5 MB PNG can be 30000 x 30000
# pixels, and decoding it is memory by pixels (3-4 bytes each, twice over while converting), not by file size.
DEFAULT_KB_MAX_IMAGE_MEGAPIXELS = 178
# The most memory (address space) one worker process converting an Office file or rendering a PDF may take;
# 0 sizes it from the machine: half the container's memory limit (or of the RAM) plus 1 GB, a worker's own
# footprint at rest. A 42 KB .xls that declares 16.7M cells grew a worker until the container ran out.
DEFAULT_KB_WORKER_MEMORY_MB = 0
DEFAULT_KB_MAX_MEDIA_SECONDS = 7200  # 2h of audio/video per file
# Cutting a video costs CPU by its frames and their pixels, not by its length or size: a 500 MB file can hold
# two hours of 4K at 60 fps, eight times the work of two hours of 1080p at 30. The limit is the work of
# this many seconds of 1080p 30 fps video (media.py); 0 turns it off.
DEFAULT_KB_MAX_VIDEO_WORK_SECONDS = 7200
DEFAULT_KB_MAX_PDF_PAGES = 2000
DEFAULT_KB_AUDIO_WINDOW_SECONDS = 60
DEFAULT_KB_VIDEO_WINDOW_SECONDS = 30
DEFAULT_KB_MEDIA_OVERLAP_SECONDS = 5
DEFAULT_KB_PDF_PAGE_PIXELS = 1536  # Longest side of a rendered PDF page
# A PDF page's score = (1 - w) * image score + w * best text score (its chunks, sentences, page text).
# 0.6 was best on ViDoRe V3 before sentence vectors (PDF_GEMMA.md). With them, ViDoRe hr peaks at 0.7-0.8 on
# both EmbeddingGemma 2 and Gemini Embedding 2 and is flat over 0.6-0.8: one value that holds across models.
DEFAULT_KB_PDF_TEXT_WEIGHT = 0.7
# Three sharper horizontal band crops per PDF page as extra vectors: +0.4 nDCG@10 for half the ingest speed.
DEFAULT_KB_PDF_BANDS = False
# Keyword match weight, fused for every query with a word rare enough in the bank (PDF_GEMMA.md: 0.2 best).
DEFAULT_KB_KEYWORD_WEIGHT = 0.2
# Structure-aware passages. 128 was best on LegalBench-RAG at a fixed budget of returned text (CHUNKING.md);
# 256 beat it on every benchmark launch uses (EmbeddingGemma 2): SciFact 83.7 -> 84.2 nDCG@10,
# EnterpriseRAG search 66.1 -> 67.6 (recall@10 77.1 -> 81.5), with half the passages. 512 led on
# SciFact alone (85.6) and lost 3 points on EnterpriseRAG's per-category mean. 512 again with each text
# titled by its opening and its best documents scored whole: LegalBench-RAG recall@5 80.9 -> 86.1 on its
# first 50 questions per set (mergers 46.4 -> 60.7: a clause is no longer cut in two). EnterpriseRAG and
# SciFact not yet rerun at 512 with these.
DEFAULT_KB_TEXT_PASSAGE_TOKENS = 512
# An async knowledge ingest is split into child operations of about this many bytes of stored files,
# each its own worker task, so one big upload spreads across every free slot. Bytes, because the
# passage count is only known once a file is split; a file over the budget is a child on its own.
# A batch's memory is bounded by the budget below, not by its size, so a child can be big: 1 MiB is
# ~3,000 text passages, or a few PDFs.
DEFAULT_KB_INGEST_CHILD_BYTES = 1024 * 1024
# Bytes of cut-but-uncommitted passages (text, files, vectors) one knowledge ingest batch may hold, as
# RETAIN_MEMORY_BUDGET_MB bounds a retain: at the budget the batch commits what it has and waits. One
# document is always held whole (its passages are replaced in one write), so a single document over the
# budget still goes through. Budget for WORKER_MAX_SLOTS concurrent batches. 0 turns it off.
DEFAULT_KB_INGEST_MEMORY_BUDGET_MB = 128
DEFAULT_ENABLE_FILE_UPLOAD_API = True  # Enable file upload endpoint
DEFAULT_FILE_DELETE_AFTER_RETAIN = True  # Delete file bytes after retain (saves storage)
DEFAULT_STORE_DOCUMENT_TEXT = True  # Persist raw source text in documents.original_text / chunks.chunk_text
DEFAULT_DEFAULT_TIMEZONE = "UTC"  # IANA zone a retain timestamp with no UTC offset is read in

# Document transfer defaults (export/import enabled by default; gated independently)
DEFAULT_ENABLE_DOCUMENT_EXPORT_API = True
DEFAULT_ENABLE_DOCUMENT_IMPORT_API = True
# Off, the knowledge bank HTTP routes answer 404, reflect ignores linked knowledge banks and the UI
# hides them.
DEFAULT_ENABLE_KB = True

# Observations defaults (consolidated knowledge from facts)
DEFAULT_ENABLE_OBSERVATIONS = True  # Observations enabled by default
DEFAULT_ENABLE_AUTO_CONSOLIDATION = True  # Auto-consolidation after retain enabled by default
# When a decision model is set up for consolidation, it settles restatements and chatter before
# the LLM call; every other fact reaches the LLM, which alone writes observation text.
DEFAULT_CONSOLIDATION_USE_DECISION_MODEL = True
DEFAULT_ENABLE_OBSERVATION_HISTORY = True  # Observation history tracking enabled by default
DEFAULT_ENABLE_MENTAL_MODEL_HISTORY = True  # Mental model history tracking enabled by default
# Floor on how often an *automatic* mental-model refresh may run: a triggered refresh
# that arrives less than this many seconds after the model's last one is parked until
# the window expires instead of rebuilding the document immediately. 0 (the default)
# keeps the historical behaviour — every trigger refreshes at once. Explicit refreshes
# (API/MCP/control plane) ignore it entirely. Per-model
# `trigger.min_refresh_interval_seconds` overrides this.
DEFAULT_MENTAL_MODEL_MIN_REFRESH_INTERVAL_SECONDS = 0
# Trigger fields layered over the engine's built-in page default
# (MemoryEngine.PAGE_DEFAULT_TRIGGER) when a page is created; a request's
# own trigger still wins. JSON object, e.g. {"refresh_cron": "0 * * * *"}.
DEFAULT_PAGE_DEFAULT_TRIGGER: dict | None = None
# Reflect options applied whenever a reflect request leaves them unset, e.g.
# {"reflect_search_observations_max_tokens": 3000}. Fields are those of ReflectDefaultOptions;
# an explicit request value always wins. Mental-model refreshes do not read it (they use their trigger).
DEFAULT_REFLECT_DEFAULT_OPTIONS: dict | None = None
# History (mental-model refresh snapshots and observation update snapshots) lives in
# the dedicated mental_model_history / observation_history tables, one row per change.
# On every write we insert the new entry and delete the oldest rows beyond the cap,
# so the per-item history can never grow unboundedly (the old single-JSONB-column
# design hit Postgres's hard 256MB jsonb limit -> SQLSTATE 54000 and stuck rows).
# 50 preserves enough recent history for meaningful audit / rollback per item.
# A cap <= 0 removes the trim (unbounded growth) — to turn history OFF use the
# enable_* flag, not a zero cap.
DEFAULT_MENTAL_MODEL_HISTORY_MAX_ENTRIES = 50
DEFAULT_OBSERVATION_HISTORY_MAX_ENTRIES = 50
DEFAULT_CONSOLIDATION_MAX_ATTEMPTS = 3  # Outer retry attempts for consolidation LLM batch calls
# Runs a provider outage may stop on one memory before it is marked failed (#7025 follow-up)
DEFAULT_CONSOLIDATION_MAX_OUTAGE_RETRIES = 5
DEFAULT_CONSOLIDATION_BATCH_SIZE = 50  # Memories to load per batch (internal memory optimization)
DEFAULT_CONSOLIDATION_MAX_MEMORIES_PER_ROUND = (
    100  # Max memories per consolidation round (0 = unlimited). Limits how long one bank holds a worker slot.
)
DEFAULT_CONSOLIDATION_LLM_BATCH_SIZE = 8  # Facts per LLM call (1 = no batching; >1 = batch mode)
# Cosine >= this between a newly-created or freshly-updated observation and an existing one
# triggers a focused 1-by-1 LLM "merge or keep" pass (the LLM reads both, so numbers/negation/
# entities are respected). Enabled by default; set to 1.0 to disable. Postgres only — the merge
# path uses Postgres-only SQL, so consolidation skips it on Oracle regardless of this value.
DEFAULT_CONSOLIDATION_DEDUP_THRESHOLD = 0.97
DEFAULT_CONSOLIDATION_LLM_PARALLELISM = (
    4  # Max tag groups consolidated concurrently per op. Locks on overlapping write
    # scopes degrade to sequential automatically; matches retain_max_concurrent.
)
DEFAULT_CONSOLIDATION_MAX_TOKENS = 512  # Max tokens for recall when finding related observations
# Unset by default: the key is omitted from the LLM call so every provider keeps its current implicit output
# budget — 100% backwards compatible. Operators on providers with a low hidden default (notably Bedrock imported
# models, which cap at 4096 and truncate structured consolidation JSON) set this explicitly to fix #1939.
DEFAULT_CONSOLIDATION_MAX_COMPLETION_TOKENS = None
DEFAULT_CONSOLIDATION_RECALL_BUDGET = "low"  # Budget level for consolidation recall (low/mid/high)
DEFAULT_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS = (
    4096  # Total token budget for source facts in consolidation recall (-1 = unlimited)
)
DEFAULT_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS_PER_OBSERVATION = (
    256  # Max tokens of source facts per observation in consolidation prompt (-1 = unlimited)
)
DEFAULT_OBSERVATIONS_MISSION = None  # Declarative spec of what observations are for this bank
DEFAULT_MAX_OBSERVATIONS_PER_SCOPE = -1  # Max observations per tag scope (-1 = unlimited)
# DEPRECATED — use DEFAULT_CONSOLIDATION_STRATEGIES below, which carries the
# mission too. Still honoured, and still consulted after the strategies.
# Per-scope overrides of the cap above: list of {"scope": [tag-globs], "limit": int}.
# First rule whose pattern exact-covers a scope's tags wins; else the default above.
DEFAULT_OBSERVATION_SCOPE_LIMITS: list | None = None
# observation_scopes applied to a retained item that declares none. None keeps the
# historical behaviour (combined: each memory's own tag set).
DEFAULT_DEFAULT_OBSERVATION_SCOPES: str | list | None = None
# Per-scope consolidation settings: list of
# {"scopes": [{"tags": [tag-globs], "tags_match": "all"|"exact"}, ...], "observations_mission": str, ...}
# (each setting optional). A strategy claims a scope when ANY of its patterns
# exact-covers it. The first claiming strategy wins, whole: unset values come
# from the bank-wide ones, never from a later strategy. Supersedes
# DEFAULT_OBSERVATION_SCOPE_LIMITS. Lets one bank be federated across
# user/team/company scopes where the shared scope consolidates under a different
# brief (e.g. "record only generalized trends, name no one").
DEFAULT_CONSOLIDATION_STRATEGIES: list | None = None

# Database migrations
DEFAULT_RUN_MIGRATIONS_ON_STARTUP = True
# "true" | "false" — see ENV_MIGRATION_ISOLATION.
DEFAULT_MIGRATION_ISOLATION = "false"
MIGRATION_ISOLATION_CHOICES = ("true", "false")
# Number of tenant schemas to migrate concurrently. Each schema runs in its own
# process (Alembic's command.upgrade() is not thread-safe); within a schema the
# work is always sequential. 1 = fully sequential (the safe default).
DEFAULT_MIGRATION_CONCURRENCY = 1

# Database connection pool
DEFAULT_DB_POOL_MIN_SIZE = 5
DEFAULT_DB_POOL_MAX_SIZE = 100
DEFAULT_DB_COMMAND_TIMEOUT = 60  # seconds
DEFAULT_DB_ACQUIRE_TIMEOUT = 30  # seconds
DEFAULT_DB_POOL_SLOW_ACQUIRE_THRESHOLD_SECONDS = 0.05  # 0 disables the warning
DEFAULT_DB_STATEMENT_TIMEOUT = 600  # seconds (Postgres statement_timeout applied on every pool connection; 0 disables)
# Optional cap on Postgres planner parallelism for this process's pool
# connections (SET max_parallel_workers_per_gather). None leaves the server
# default untouched. Setting 0 on background-worker processes keeps bulk
# maintenance queries (consolidation, graph upkeep) from fanning out across
# cores that latency-sensitive foreground traffic is sharing — parallel
# workers buy latency, which background work doesn't need, at the cost of
# concurrent CPU footprint, which multi-tenant primaries do care about.
DEFAULT_DB_MAX_PARALLEL_WORKERS_PER_GATHER: int | None = None
# Whether the per-connection session setup (statement_timeout, hnsw.ef_search,
# pg_trgm.similarity_threshold, max_parallel_workers_per_gather, and the vchord
# search_path) is re-applied on every pool acquire, not just when a connection is
# first opened.
#
# True (default) is the correct setting behind a transaction-mode pooler, where an
# acquire may be linked to a server connection that never saw the init callback.
# On a direct connection it is now redundant: the pool no longer sends asyncpg's
# release-time RESET ALL (see engine/db/postgresql.py), so the GUCs the callback
# applied survive into the next acquire. Kept on by default because the pooled
# topology is the one that breaks without it.
#
# Set False only when those settings are already pinned server-side — ALTER ROLE
# / ALTER DATABASE ... SET — because RESET ALL then restores them to exactly the
# values we would have re-sent, and the re-apply is a wasted round trip on every
# acquire. Behind a transaction-mode pooler that round trip is also its own
# server-side transaction, which is what made it visible as commit-rate burn in
# #3499. Note that on the vchord text-search backend the set includes
# search_path (bm25_catalog, tokenizer_catalog): unlike the tuning GUCs, losing
# that one fails recall outright ('type "bm25vector" does not exist') rather
# than degrading it, so pin it too before turning this off.
DEFAULT_DB_SESSION_SETUP_ON_ACQUIRE = True
# pg_trgm similarity threshold applied on every pool connection (SET
# pg_trgm.similarity_threshold). Governs how close a name must be for the `%`
# operator to treat it as a candidate during entity resolution. Never applied below
# ENTITY_MERGE_MIN_SIMILARITY (see HindsightConfig.entity_trgm_probe_threshold). It used to
# default to 0.15 while the merge floor is 0.3, so about half the candidates were fetched,
# scored and always discarded (#5367). Raise it above the floor to look at fewer, closer names.
DEFAULT_ENTITY_TRGM_SIMILARITY_THRESHOLD = 0.3
# pg_trgm similarity at/above which two brand-new names created by the SAME retain are merged
# into one entity (in-batch dedup — surface-form variants that would otherwise each create a
# distinct row). pg_trgm ignores non-alphanumerics, so decoration variants score ~1.0 and
# case/suffix variants ~0.75, while genuinely distinct names sit far lower (~0.30); 0.5 sits in
# that gap. This is a *merge* cutoff — deliberately stricter than the recall-only
# ENTITY_TRGM_SIMILARITY_THRESHOLD above. Raise it toward 1.0 to merge only near-identical forms.
DEFAULT_ENTITY_INTRABATCH_MERGE_SIMILARITY = 0.5
# Minimum pg_trgm similarity a name must have with an EXISTING entity before that entity can
# be reused for it. The composite resolution score (name + co-occurrence + recency) has no
# floor of its own, so without this a name a candidate probe merely admitted could still be
# merged onto purely because the bank had seen it recently alongside the same entities —
# attributing a new person's facts to an unrelated entity (#3751). Applied as a gate, not as a
# replacement for the name score, so anything that merges above it is unaffected. Also the
# lowest threshold the pg_trgm probe runs at; below the stricter same-batch fold-in cutoff
# (ENTITY_INTRABATCH_MERGE_SIMILARITY, 0.5). Lower it for corpora of very short names, where
# trigram similarity is unavoidably low ("Jon"/"John" is 0.29); raise it to merge only clear
# surface variants.
DEFAULT_ENTITY_MERGE_MIN_SIMILARITY = 0.3
DEFAULT_MODEL_INIT_TIMEOUT = 300  # seconds (cap on startup model/connection init; covers first-time downloads)

# Worker configuration (distributed task processing)
DEFAULT_WORKER_ENABLED = True  # API runs worker by default (standalone mode)
DEFAULT_WORKER_ID = None  # Will use hostname if not specified
DEFAULT_WORKER_POLL_INTERVAL_MS = 500  # Poll database every 500ms
DEFAULT_WORKER_MAX_RETRIES = 3  # Max retries before marking task failed
DEFAULT_WORKER_TASK_RETRY_BACKOFF_SECONDS = 60  # Seconds between retries on transient task failure
DEFAULT_WORKER_HTTP_PORT = 8889  # HTTP port for worker metrics/health
DEFAULT_WORKER_MAX_SLOTS = 10  # Total concurrent tasks per worker
# How long shutdown waits for in-flight tasks before cancelling them and handing their
# rows back to 'pending'. Counted from SIGTERM. Drain + ~5s cancel + ~2s release must fit
# the platform's grace period; 20s fits Kubernetes' default 30s (#6021).
DEFAULT_WORKER_SHUTDOWN_DRAIN_SECONDS = 20.0
# Terminal rows keep their payload and metadata for one coherent debug/retry TTL.
# Zero retention days disables automatic pruning entirely, and is the default:
# operation history is a user-visible audit trail, so bounding it is an opt-in
# policy decision rather than something an upgrade silently applies.
DEFAULT_OPERATION_RETENTION_DAYS = 0
DEFAULT_OPERATION_CLEANUP_BATCH_SIZE = 1000
DEFAULT_RETAIN_MAX_CONCURRENT = 4  # Max concurrent retain DB phases (HNSW reads + writes). Limits I/O contention.
# Sub-batches of ONE document processed at a time. Most of a sub-batch is a store round-trip, so
# overlapping a few hides that wait. 1 keeps the splitter exactly one slice ahead of the work,
# which is what bounds how much of a large document is resident; raise it knowingly.
DEFAULT_RETAIN_SUBBATCH_CONCURRENCY = 1
# The retain write phase, for a bank whose store owns the write path. The limit above exists to
# stop concurrent HNSW index work thrashing the SQL store; a store that keeps its own index has no
# such contention, so that number is the wrong bound for it — but not no bound, since the phase
# still holds a decoded batch while it runs.
DEFAULT_RETAIN_STORE_MAX_CONCURRENT = 16
# Wall-clock ceiling for one retain task in the worker (0 disables). This is a
# deadlock/wedge backstop, not a latency target: a retain that blocks forever on
# a lock, an LLM permit or a queue put would otherwise hold its worker slot until
# the process restarts, and 'processing' is neither retryable nor cancellable
# through the API. Set well above any healthy retain so it only ever fires on a
# genuine wedge — the per-attempt LLM timeout and the retry budget already bound
# the normal slow path.
DEFAULT_RETAIN_WALL_TIMEOUT = 3600  # seconds (1 hour)
# Ceiling on how long one consolidation task may run *without making progress*
# (0 disables). Unlike retain's ceiling this is an idle timeout, not a cap on total
# runtime: consolidation is a loop over batches that each commit their own memories,
# and every committed batch restarts the clock. A bank with a large backlog is
# therefore never cut short — only a job that has genuinely stalled is. The default
# is still longer than retain's because a single batch is LLM-heavy.
DEFAULT_CONSOLIDATION_WALL_TIMEOUT = 7200  # seconds (2 hours)

# Reflect agent settings
DEFAULT_REFLECT_MAX_ITERATIONS = 10  # Max tool call iterations before forcing response
# Whether reflect (and, separately, a page refresh) is decision-orchestrated when a
# reflect decision model is set up: the retrieval layers run in parallel rounds and the decision
# model prunes the evidence and judges when it is enough, in place of the LLM's per-layer turns.
# On by default, so setting up a decision model is what turns it on; a bank can opt out.
DEFAULT_REFLECT_USE_DECISION_MODEL = True
DEFAULT_MENTAL_MODEL_REFRESH_USE_DECISION_MODEL = True
# A delta refresh asks the decision model which new memories could change the page, in place of reflect.
DEFAULT_MENTAL_MODEL_DELTA_USE_DECISION_MODEL = True
# Above this many new memories a delta refresh searches instead of asking about each: every
# question is one decision-model request carrying the whole page.
DEFAULT_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES = 200
DEFAULT_REFLECT_MAX_CONTEXT_TOKENS = 100_000  # Max accumulated context tokens before forcing final prompt
DEFAULT_REFLECT_WALL_TIMEOUT = 300  # Wall-clock timeout in seconds for the entire reflect operation (5 minutes)
DEFAULT_REFLECT_SOURCE_FACTS_MAX_TOKENS = -1  # Token budget for source facts in search_observations (-1 = disabled)
# Transport-level output cap (max_completion_tokens) for reflect's final synthesis.
# None = uncapped: the model runs to a natural stop and the desired page length is
# governed by a prompt directive + the post-hoc rewrite, NOT by truncating the
# provider call. This decouples the mental-model/reflect ``max_tokens`` (a page-length
# target) from the raw provider budget, which on thinking models is consumed by
# reasoning tokens and would otherwise cut pages off mid-word (#3365). Set an integer
# only if you want a hard cost ceiling on the synthesis call.
DEFAULT_REFLECT_MAX_COMPLETION_TOKENS: int | None = None
# Reflect's search of the knowledge banks a memory bank links (config `knowledge_banks`).
# The media types it may return; None = all of them.
DEFAULT_REFLECT_KB_SEARCH_MEDIA_TYPES: list[str] | None = None
# Show the model the picture behind an image or PDF-page hit, when it can read images.
DEFAULT_REFLECT_KB_SEARCH_IMAGES = True
# The most pictures one search hands the model: each costs input tokens.
DEFAULT_REFLECT_KB_SEARCH_MAX_IMAGES = 4
# Filter the knowledge search by the reflect's tags, tags_match and tag_groups, as its memories are.
DEFAULT_REFLECT_KB_SEARCH_APPLY_TAGS = True
# How deep that search ranks before its token budget picks (the public search's `budget`): low, mid or high.
DEFAULT_REFLECT_KB_SEARCH_BUDGET = "mid"
DEFAULT_RECALL_INCLUDE_CHUNKS = True  # Whether internal recall (e.g. mental model refresh) returns raw chunks
DEFAULT_RECALL_PREFER_OBSERVATIONS = False  # Default for recall prefer_observations when the request omits it
DEFAULT_RECALL_MAX_TOKENS = 2048  # Token budget for facts returned by internal recall
DEFAULT_RECALL_CHUNKS_MAX_TOKENS = 1000  # Token budget for raw chunks returned by internal recall

# Recall pipeline stages — all on by default, so recall behaviour is unchanged
# unless a bank opts out.
# The keyword arm. False leaves recall as pure vector search — the arm's SQL, its
# query tokenization and its pg_stats term-selection lookup are all skipped, not
# merely filtered to nothing.
DEFAULT_ENABLE_TEXT_SEARCH = True
DEFAULT_ENABLE_TEMPORAL_RETRIEVAL = True  # Temporal retrieval arm + the date-aware query analysis feeding it
DEFAULT_ENABLE_GRAPH_RETRIEVAL = True  # Entity/link graph traversal arm
DEFAULT_ENABLE_RERANKING = True  # Cross-encoder rerank of the fused candidates

# Recall budget mapping
# "fixed": thinking_budget = recall_budget_fixed_<level> (preserves legacy behavior)
# "adaptive": thinking_budget = round(max_tokens * recall_budget_adaptive_<level>),
#             clamped to [recall_budget_min, recall_budget_max]
# How recall finds the dates in a query: text2date (a small multilingual model, numpy only) or
# dateparser (the previous path: dateparser plus hand-written rules).
QUERY_ANALYZERS = ("text2date", "dateparser")
DEFAULT_QUERY_ANALYZER = "text2date"
RECALL_BUDGET_FUNCTIONS = ("fixed", "adaptive")
DEFAULT_RECALL_BUDGET_FUNCTION = "fixed"
DEFAULT_RECALL_BUDGET_FIXED_LOW = 100
DEFAULT_RECALL_BUDGET_FIXED_MID = 300
DEFAULT_RECALL_BUDGET_FIXED_HIGH = 1000
# Adaptive defaults chosen to roughly match fixed defaults at max_tokens=4096
DEFAULT_RECALL_BUDGET_ADAPTIVE_LOW = 0.025
DEFAULT_RECALL_BUDGET_ADAPTIVE_MID = 0.075
DEFAULT_RECALL_BUDGET_ADAPTIVE_HIGH = 0.25
DEFAULT_RECALL_BUDGET_MIN = 20  # Floor for the adaptive function
DEFAULT_RECALL_BUDGET_MAX = 2000  # Ceiling for the adaptive function

# Disposition defaults (None = not set, fall back to bank DB value or 3)
DEFAULT_DISPOSITION_SKEPTICISM = None
DEFAULT_DISPOSITION_LITERALISM = None
DEFAULT_DISPOSITION_EMPATHY = None

# OpenTelemetry tracing configuration
DEFAULT_OTEL_TRACES_ENABLED = False  # Disabled by default for backward compatibility
DEFAULT_OTEL_SERVICE_NAME = "hindsight-api"
DEFAULT_OTEL_DEPLOYMENT_ENVIRONMENT = "development"
DEFAULT_METRICS_INCLUDE_BANK_ID = False  # Disabled by default to avoid high-cardinality OTel metric growth
DEFAULT_METRICS_BACKLOG_ENABLED = False  # Disabled by default: runs periodic per-schema COUNT queries
DEFAULT_METRICS_INCLUDE_TENANT = False  # Disabled by default to avoid high-cardinality OTel metric growth

# Runtime-stall observability defaults. Both are cheap and on by default: the
# watchdog is a single background thread pinging the loop; the DB-pool acquire
# timing is a monotonic() delta per acquire. They turn a failing liveness probe
# from "pod restarted, cause unknown" into a logged root cause (blocked loop vs
# pool exhaustion).
DEFAULT_LOOP_WATCHDOG_ENABLED = True
DEFAULT_LOOP_WATCHDOG_STALL_THRESHOLD_MS = 1000  # log a stall once the loop is unresponsive this long
DEFAULT_LOOP_WATCHDOG_POLL_INTERVAL_MS = 250  # how often the watchdog thread pings the loop
DEFAULT_DB_ACQUIRE_WARN_THRESHOLD_MS = 1000  # log a warning when a pool acquire waits this long

# Audit log defaults
DEFAULT_AUDIT_LOG_ENABLED = False  # Disabled by default
DEFAULT_AUDIT_LOG_ACTIONS = ""  # Empty = audit all eligible actions
DEFAULT_AUDIT_LOG_RETENTION_DAYS = -1  # -1 = keep forever

# Retain reliability defaults
DEFAULT_FAIL_ON_EXTRACTION_ERRORS = (
    False  # Preserve existing behavior: retain completes even if some chunks fail extraction
)

# LLM request tracing defaults
DEFAULT_LLM_TRACE_ENABLED = True  # Enabled by default
DEFAULT_LLM_TRACE_SCOPES = ""  # Empty = trace all call scopes
DEFAULT_LLM_TRACE_EXCLUDE_SCOPES = ""  # Empty = exclude nothing
DEFAULT_LLM_TRACE_RETENTION_DAYS = 1  # Retain trace rows for 1 day by default
DEFAULT_LLM_TRACE_MAX_CHARS = 50000  # Truncate stored input/output beyond this many chars
DEFAULT_LLM_TRACE_DELETE_WITH_DOCUMENT = False  # Keep a deleted document's trace rows until the retention sweep

# Background maintenance defaults
# Periodic reconcile that re-schedules consolidation for banks with eligible-but-unscheduled
# facts (e.g. after a consolidation operation failed terminally and left them unscheduled).
# 0 disables the reconcile sweep.
DEFAULT_CONSOLIDATION_RECONCILE_INTERVAL_SECONDS = 300

# How often the maintenance loop checks for cron-scheduled mental models that are
# due for a refresh. This is the *check* cadence; the actual schedule is the
# per-model cron expression in the mental model's trigger. 0 disables the sweep.
#
# Discovery is one cross-tenant round-trip that probes every schema holding a
# mental_models table, so its cost scales with tenant count while the models it
# looks for are rare. Five minutes keeps that cost proportionate; the floor it
# imposes on cron granularity (a `* * * * *` schedule fires every 5 minutes, not
# every minute) is why it stays tunable.
DEFAULT_MENTAL_MODEL_REFRESH_TICK_SECONDS = 300

# How often the audit_log / llm_requests retention sweeps run. Retention windows
# are measured in days, so this only sets how promptly expired rows disappear.
DEFAULT_RETENTION_SWEEP_INTERVAL_SECONDS = 3600

# How often terminal async_operations rows past their retention are pruned. One
# bounded batch per tenant schema per run, so this also sets the drain rate for a
# backlog (batch size: HINDSIGHT_API_OPERATION_CLEANUP_BATCH_SIZE). Like the
# retention sweeps it deletes rows whose retention is counted in days, so a slow
# cadence costs nothing but avoids a per-tick cross-tenant probe. 0 disables it.
DEFAULT_OPERATION_CLEANUP_INTERVAL_SECONDS = 900

# How often attachments their document does not reference are deleted — the images
# and files of a retain that failed after the API stored them. It looks only at the
# attachments stored in the past week, so a daily run touches each one a handful of
# times. 0 disables it.
DEFAULT_ATTACHMENT_SWEEP_INTERVAL_SECONDS = 86400

# Upper bound on the random delay applied before a process runs its first
# maintenance tick. Every job is due on the first tick, so without this a fleet
# started together (deploy, rolling restart) runs every sweep in every process at
# the same instant. 0 disables the jitter (deterministic start).
DEFAULT_MAINTENANCE_START_JITTER_SECONDS = 60

# Rows a (bank, fact_type) partition needs before it gets its own partial vector
# index. These indexes live on the *shared* memory_units table: PostgreSQL locks
# and builds an IndexOptInfo for every index on a relation at plan time, and
# opens every one of them for each DML statement, so one bank's index is a cost
# paid by every other bank in the deployment. Three per bank exhausts the lock
# table at a few thousand banks (issue #3485).
#
# 0 is the default and turns the threshold OFF: all three indexes are created in
# the bank-create transaction (instant — the bank is empty) and dropped when the
# bank is deleted, which is exactly the behaviour that predates the threshold. No
# vector_index_maintenance operation is ever submitted and no write pays a
# coverage check.
#
# Deployments holding thousands of banks set a positive value — above it ANN
# wins, and below it PostgreSQL answers the same query from the
# (bank_id, fact_type) B-tree plus a top-N sort, which is exact rather than
# approximate *and* faster, because sorting a few thousand rows by distance costs
# less than descending an ANN graph. 10_000 is a reasonable starting point (it is
# also ScaNN's own build floor, SCANN_MIN_ROWS_FOR_AUTO_INDEX).
DEFAULT_VECTOR_INDEX_MIN_ROWS = 0

# A partition that falls back below MIN_ROWS * this ratio loses its index. The
# gap between the build and drop thresholds is hysteresis: with a single
# boundary, consolidation pruning a bank back and forth across it would rebuild
# and drop the same ANN index on alternating writes. Unused at the default
# threshold of 0, where coverage is not row-dependent at all.
VECTOR_INDEX_DROP_RATIO = 0.5

# Shortest gap between two vector_index_maintenance operations for one bank. Only
# consulted once the pre-check has found real work, so a converged bank never
# pays for it. Index DDL is the expensive thing this guards: a partition
# oscillating across the threshold asks for an ANN build or drop on every
# crossing, and a build that keeps failing leaves the plan non-empty so every
# subsequent write re-queues it. Ignored by the job's own hand-off, whose purpose
# is to re-check immediately when the bank moved under it. Unused at the default
# threshold of 0, where the operation does not exist.
DEFAULT_VECTOR_INDEX_MAINTENANCE_MIN_INTERVAL_SECONDS = 900

# Default MCP tool descriptions (can be customized via env vars)
DEFAULT_MCP_RETAIN_DESCRIPTION = """Store important information to long-term memory.

Use this tool PROACTIVELY whenever the user shares:
- Personal facts, preferences, or interests
- Important events or milestones
- User history, experiences, or background
- Decisions, opinions, or stated preferences
- Goals, plans, or future intentions
- Relationships or people mentioned
- Work context, projects, or responsibilities"""

DEFAULT_MCP_RECALL_DESCRIPTION = """Search memories to provide personalized, context-aware responses.

Use this tool PROACTIVELY to:
- Check user's preferences before making suggestions
- Recall user's history to provide continuity
- Remember user's goals and context
- Personalize responses based on past interactions"""

# Default embedding dimension (used by initial migration, adjusted at runtime)
EMBEDDING_DIMENSION = DEFAULT_EMBEDDING_DIMENSION

# Webhook configuration defaults
DEFAULT_WEBHOOK_URL = None  # None = no global webhook configured
DEFAULT_WEBHOOK_SECRET = None  # None = no signing
DEFAULT_WEBHOOK_EVENT_TYPES = "consolidation.completed"  # Comma-separated; default = all supported events
DEFAULT_WEBHOOK_ALLOWED_HOSTS: list[str] = []  # Empty = public destinations only (private ranges blocked)
DEFAULT_WEBHOOK_EXPOSE_RESPONSE_BODY = False  # Don't return raw upstream bodies to API callers


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging.

    Outputs logs in JSON format with a 'severity' field that cloud logging
    systems (GCP, AWS CloudWatch, etc.) can parse to correctly categorize log levels.
    """

    SEVERITY_MAP = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        logging.WARNING: "WARNING",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRITICAL",
    }

    def __init__(self, allowed_fields: frozenset[str] | None = None):
        super().__init__()
        self._allowed_fields = allowed_fields

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "severity": self.SEVERITY_MAP.get(record.levelno, "DEFAULT"),
            "message": record.getMessage(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "logger": record.name,
        }

        # Imported here because schema_context reads the config default.
        from hindsight_api.schema_context import _current_schema

        tenant = _current_schema.get()
        if tenant:
            log_entry["tenant"] = tenant

        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        if self._allowed_fields is not None:
            log_entry = {k: v for k, v in log_entry.items() if k in self._allowed_fields}

        return json.dumps(log_entry)


def _parse_str_list(value: str) -> list[str]:
    """Parse a comma-separated string into a non-empty list of stripped tokens."""
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_positive_int(name: str, raw: str | None, default: int) -> int:
    """
    Parse an env var that must be a positive integer (>= 1).

    Falls back to ``default`` when unset/empty. Raises ValueError on non-integer
    or non-positive values so misconfiguration fails fast instead of triggering
    infinite loops or zero-step range() calls downstream.
    """
    if raw is None or raw == "":
        return default
    try:
        parsed = int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from e
    if parsed < 1:
        raise ValueError(f"{name} must be >= 1, got {parsed}")
    return parsed


def _parse_non_negative_int(name: str, raw: str | None, default: int) -> int:
    """Parse an env var that must be an integer >= 0."""
    if raw is None or raw == "":
        return default
    try:
        parsed = int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from e
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0, got {parsed}")
    return parsed


def _parse_optional_positive_int(name: str, raw: str | None) -> int | None:
    """Parse an optional env var that must be a positive integer when set."""
    if raw is None or raw == "":
        return None
    return _parse_positive_int(name, raw, 1)


def _parse_optional_non_negative_int(name: str, raw: str | None) -> int | None:
    """
    Parse an optional env var that must be a non-negative integer when set.

    Unlike ``_parse_optional_positive_int``, 0 is a meaningful value here —
    e.g. ``max_parallel_workers_per_gather = 0`` disables planner parallelism
    entirely. Unset/empty means "no opinion" (None).
    """
    if raw is None or raw == "":
        return None
    try:
        parsed = int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from e
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0, got {parsed}")
    return parsed


def _parse_non_negative_float(name: str, raw: str | None, default: float) -> float:
    """Parse an env var that must be a non-negative number of seconds (>= 0)."""
    if raw is None or raw == "":
        return default
    try:
        parsed = float(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be a number, got {raw!r}") from e
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0, got {parsed}")
    return parsed


def _validate_retain_chunking_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def validate_retain_chunking_config(
    retain_chunk_size: Any,
    retain_structured_chunk_size: Any,
    *,
    retain_chunk_size_name: str = "retain_chunk_size",
    retain_structured_chunk_size_name: str = "retain_structured_chunk_size",
) -> None:
    """Validate retain chunking size fields.

    Defaults emit field-style names ("retain_chunk_size") so API/PATCH callers
    don't have to override them. The startup validator (HindsightConfig.validate)
    overrides to env-style names ("HINDSIGHT_API_RETAIN_CHUNK_SIZE") for env
    misconfig errors.
    """
    _validate_retain_chunking_int(retain_chunk_size_name, retain_chunk_size)
    if retain_structured_chunk_size is None:
        return
    _validate_retain_chunking_int(
        retain_structured_chunk_size_name,
        retain_structured_chunk_size,
    )


def validate_retain_image_chunking_config(
    retain_max_attachments_per_chunk: Any,
    *,
    retain_max_attachments_per_chunk_name: str = "retain_max_attachments_per_chunk",
) -> None:
    """Validate the hierarchical inline-image chunking field.

    Named like :func:`validate_retain_chunking_config`, and called from the same
    places, so a bank/tenant override is rejected at write time rather than
    surfacing as a broken retain later.

    There used to be a second field here, ``retain_image_chunk_cost_chars``,
    charging each image a slice of ``retain_chunk_size``. It is gone: the chunk
    size is a budget for *text*, and spending it on images split an article's
    "here are the screenshots:" away from the screenshots — the exact adjacency
    the feature exists to preserve. The real constraint is how many images one
    request may carry, which is this field.
    """
    _validate_retain_chunking_int(retain_max_attachments_per_chunk_name, retain_max_attachments_per_chunk)


def validate_retain_completion_token_budget(
    *,
    llm_provider: str,
    retain_max_completion_tokens: int,
    retain_chunk_size: int,
    retain_llm_model: str | None = None,
    llm_model: str | None = None,
    retain_llm_provider: str | None = None,
    retain_max_completion_tokens_name: str = "retain_max_completion_tokens",
    retain_chunk_size_name: str = "retain_chunk_size",
) -> None:
    """Validate that retain LLM output capacity exceeds the configured chunk size."""
    if llm_provider == "none" or retain_max_completion_tokens > retain_chunk_size:
        return
    raise ValueError(
        f"Invalid configuration: {retain_max_completion_tokens_name} "
        f"({retain_max_completion_tokens}) must be greater than "
        f"{retain_chunk_size_name} ({retain_chunk_size}). "
        f"\n\nYou have two options to fix this:"
        f"\n  1. Increase {retain_max_completion_tokens_name} to a value > {retain_chunk_size}"
        f"\n  2. Use a model that supports at least {retain_max_completion_tokens} output tokens"
        f"\n     (current model: {retain_llm_model or llm_model}, "
        f"provider: {retain_llm_provider or llm_provider})"
    )


def _parse_optional_choice(name: str, raw: str | None, allowed: frozenset[str]) -> str | None:
    """Parse an optional string env var constrained to a small allowlist."""
    if raw is None or raw == "":
        return None
    normalized = raw.lower()
    if normalized not in allowed:
        values = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of {values}, got {raw!r}")
    return normalized


def _validate_extraction_mode(mode: str) -> str:
    """Validate and normalize extraction mode."""
    mode_lower = mode.lower()
    if mode_lower not in RETAIN_EXTRACTION_MODES:
        logger.warning(
            f"Invalid extraction mode '{mode}', must be one of {RETAIN_EXTRACTION_MODES}. "
            f"Defaulting to '{DEFAULT_RETAIN_EXTRACTION_MODE}'."
        )
        return DEFAULT_RETAIN_EXTRACTION_MODE
    return mode_lower


def _validate_default_timezone(name: str) -> str:
    """Return ``name`` if it is a known IANA zone, else fall back to UTC with a warning."""
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning(
            f"Invalid {ENV_DEFAULT_TIMEZONE} '{name}', must be an IANA zone name such as 'Europe/Rome'. "
            f"Defaulting to '{DEFAULT_DEFAULT_TIMEZONE}'."
        )
        return DEFAULT_DEFAULT_TIMEZONE
    return name


def _validate_query_analyzer(name: str) -> str:
    """Validate and normalize the recall query analyzer."""
    name_lower = name.strip().lower()
    if name_lower not in QUERY_ANALYZERS:
        logger.warning(
            f"Invalid query analyzer '{name}', must be one of {QUERY_ANALYZERS}. "
            f"Defaulting to '{DEFAULT_QUERY_ANALYZER}'."
        )
        return DEFAULT_QUERY_ANALYZER
    return name_lower


def _validate_recall_budget_function(function: str) -> str:
    """Validate and normalize recall budget function."""
    function_lower = function.lower()
    if function_lower not in RECALL_BUDGET_FUNCTIONS:
        logger.warning(
            f"Invalid recall budget function '{function}', must be one of {RECALL_BUDGET_FUNCTIONS}. "
            f"Defaulting to '{DEFAULT_RECALL_BUDGET_FUNCTION}'."
        )
        return DEFAULT_RECALL_BUDGET_FUNCTION
    return function_lower


def _validate_recency_decay_function(function: str) -> str:
    """Validate and normalize the recency decay function."""
    function_lower = function.lower()
    if function_lower not in RECENCY_DECAY_FUNCTIONS:
        logger.warning(
            f"Invalid recency decay function '{function}', must be one of {RECENCY_DECAY_FUNCTIONS}. "
            f"Defaulting to '{DEFAULT_RECENCY_DECAY_FUNCTION}'."
        )
        return DEFAULT_RECENCY_DECAY_FUNCTION
    return function_lower


def _parse_bank_priority(raw: str) -> dict[str, int]:
    """Parse ``bank-pattern:priority,...`` into ``{pattern: priority}``.

    ``*`` in a pattern is kept as-is here; the SQL layer converts it to ``%``
    for LIKE matching.  A bare ``*`` key is the catch-all default for unlisted
    banks.  Returns an empty dict when *raw* is blank.
    """
    result: dict[str, int] = {}
    raw = raw.strip()
    if not raw:
        return result
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"Invalid bank priority entry '{entry}': expected 'bank-pattern:priority'")
        pattern, priority_str = entry.rsplit(":", 1)
        pattern = pattern.strip()
        priority_str = priority_str.strip()
        if not pattern:
            raise ValueError(f"Empty bank pattern in entry '{entry}'")
        try:
            priority = int(priority_str)
        except ValueError:
            raise ValueError(f"Invalid priority '{priority_str}' in entry '{entry}': must be an integer") from None
        if priority < 1:
            raise ValueError(f"Priority must be >= 1, got {priority} in entry '{entry}'")
        result[pattern] = priority
    return result


def _get_default_model_for_provider(provider: str) -> str:
    """Get the default model for a given provider."""
    return PROVIDER_DEFAULT_MODELS.get(provider.lower(), DEFAULT_LLM_MODEL)


def _resolve_reflect_llm_timeout() -> float | None:
    """Reflect's per-request LLM deadline, or ``None`` to inherit ``llm_timeout``.

    Three cases, in order:

    * ``HINDSIGHT_API_REFLECT_LLM_TIMEOUT`` set — the operator said what reflect gets.
    * ``HINDSIGHT_API_LLM_TIMEOUT`` set — the operator chose a global deadline
      deliberately, so reflect inherits it rather than being quietly capped below it.
    * neither — ``DEFAULT_REFLECT_LLM_TIMEOUT``, which is shorter than the global
      default because reflect answers a waiting caller (see that constant).

    The middle case is why this is not simply a different default on the field: the
    per-operation overrides mean "inherit unless set", and silently ignoring an
    explicit global would be the more surprising behaviour of the two.
    """
    explicit = os.getenv(ENV_REFLECT_LLM_TIMEOUT)
    if explicit:
        return float(explicit)
    if os.getenv(ENV_LLM_TIMEOUT):
        return None
    return DEFAULT_REFLECT_LLM_TIMEOUT


def _env_int(env_var: str) -> int | None:
    """An optional integer setting, or None when the variable is unset or empty.

    Reads the variable ONCE. The idiom this replaces -- ``int(os.getenv(X)) if os.getenv(X) else
    None`` -- reads it twice, so the conversion is not guarded by the check it looks guarded by:
    the two calls are independent, and nothing ties the value that was tested to the value that
    is converted.
    """
    raw = os.getenv(env_var)
    return int(raw) if raw else None


def _env_int_or(env_var: str, default: int | None) -> int | None:
    """`_env_int` with a caller-supplied fallback. Reads the variable once, same reason.

    The fallback is itself optional: several of these settings use None to mean "fall back to
    the per-bank value in the database" rather than to a number.
    """
    raw = os.getenv(env_var)
    return int(raw) if raw else default


def _env_str_list(env_var: str) -> list[str] | None:
    """A comma-separated list setting, or None when unset. Single read, as `_env_int`."""
    raw = os.getenv(env_var)
    return _parse_str_list(raw) if raw else None


def _env_float(env_var: str) -> float | None:
    """An optional float setting, or None when the variable is unset or empty. See `_env_int`."""
    raw = os.getenv(env_var)
    return float(raw) if raw else None


def _env_default_model(provider_env: str) -> str | None:
    """The provider's default model, or None when no provider is configured.

    Same single-read rule as `_env_int`: the provider name that is tested is the one passed on.
    """
    provider = os.getenv(provider_env)
    return _get_default_model_for_provider(provider) if provider else None


def _parse_llm_router_config(env_var: str) -> dict | None:
    """
    Parse a LiteLLM Router configuration from a JSON env var.

    The value is forwarded verbatim to ``litellm.Router(**config)``. We only
    check that it parses as JSON; LiteLLM Router is authoritative about the
    shape (``model_list``, ``fallbacks``, ``routing_strategy``, …). See
    https://docs.litellm.ai/docs/routing.
    """
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid {env_var}: invalid JSON: {e}") from e


@dataclass
class LLMMemberConfig:
    """One extra LLM in a multi-LLM chain, configured via indexed env vars.

    Mirrors the subset of LLM settings an indexed member supports
    (``HINDSIGHT_API_<OP>LLM_<n>_*``). The unindexed config remains the primary
    member (index 0); these describe members 1..N.

    ``timeout`` and ``max_retries`` are per-member overrides of the operation's
    request policy. Left unset (the default) a member inherits the operation
    value exactly as before, so an existing chain behaves identically.
    """

    provider: str
    api_key: str | None
    model: str
    # Defaulted so an LLM request extension can build one from just the fields it sets;
    # the env parser always passes every field.
    base_url: str | None = None
    reasoning_effort: str | None = None
    extra_body: dict | None = None
    default_headers: dict | None = None
    bedrock_service_tier: str | None = None
    gemini_service_tier: str | None = None
    cache_affinity: str | None = None
    codex_home: str | None = None
    vertexai_project_id: str | None = None
    vertexai_region: str | None = None
    vertexai_service_account_key: str | None = None
    litellmrouter_config: dict | None = None
    timeout: float | None = None
    max_retries: int | None = None


# Valid multi-LLM strategy modes.
LLM_STRATEGY_FAILOVER = "failover"
LLM_STRATEGY_ROUND_ROBIN = "round-robin"
LLM_STRATEGY_METADATA = "metadata"
_VALID_LLM_STRATEGY_MODES = (LLM_STRATEGY_FAILOVER, LLM_STRATEGY_ROUND_ROBIN, LLM_STRATEGY_METADATA)


class LLMMetadataRoute(BaseModel):
    """Send a retain item whose ``metadata[key] == value`` to member ``member``.

    Matching is on the string form of the item's value, because retain metadata
    is free-form JSON and a route read from an env var is always a string.

    Strict and closed on purpose: this is parsed straight from operator-supplied
    JSON, where ``{"member": true}`` is a typo rather than member 1, and a
    misspelled key (``"membr"``) must fail loudly instead of leaving the route
    pointed at the default member.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    key: str = Field(min_length=1)
    value: str
    member: int = Field(ge=0)


class LLMStrategyConfig(BaseModel):
    """How to route a request across the members of a multi-LLM chain.

    ``mode`` is "failover" (try members in order), "round-robin" (rotate the
    starting member per request, then fall through the rest on error) or
    "metadata" (pick the member from the retained item's own metadata).
    ``weights`` is round-robin only: positive integers, one per member (primary
    first), giving an unbalanced rotation; ``None`` means uniform. ``routes`` is
    metadata only: the first route matching an item wins, and an item matching
    none uses the primary. ``cooldown_seconds`` moves a member that just failed
    to the back of the order for that long, doubling if it fails again once
    that is over (capped at an hour) and clearing on its next success; ``0`` turns it off.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    mode: str
    weights: list[int] | None = None
    routes: list[LLMMetadataRoute] | None = None
    cooldown_seconds: int = Field(default=60, ge=0)

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, mode: str) -> str:
        if mode not in _VALID_LLM_STRATEGY_MODES:
            raise ValueError(
                f"Invalid LLM strategy mode {mode!r}. Must be one of: {', '.join(_VALID_LLM_STRATEGY_MODES)}."
            )
        return mode

    @model_validator(mode="after")
    def _validate_mode_specific_fields(self) -> "LLMStrategyConfig":
        """``weights`` and ``routes`` each belong to exactly one mode.

        Rejecting the wrong pairing matters more than it looks: a ``routes`` list
        under "failover" would otherwise be accepted and never consulted, which
        reads as the routes silently not working.
        """
        if self.weights is not None:
            if self.mode != LLM_STRATEGY_ROUND_ROBIN:
                raise ValueError(f"LLM strategy 'weights' is only valid with mode '{LLM_STRATEGY_ROUND_ROBIN}'.")
            if not self.weights or any(weight <= 0 for weight in self.weights):
                raise ValueError("LLM strategy 'weights' must be a non-empty list of positive integers.")

        if self.mode == LLM_STRATEGY_METADATA:
            if not self.routes:
                raise ValueError(f"LLM strategy 'routes' must be a non-empty list with mode '{LLM_STRATEGY_METADATA}'.")
        elif self.routes is not None:
            raise ValueError(f"LLM strategy 'routes' is only valid with mode '{LLM_STRATEGY_METADATA}'.")
        return self


def _parse_llm_strategy(raw: str | None) -> LLMStrategyConfig | None:
    """Parse a multi-LLM strategy from a JSON env var.

    Returns ``None`` when unset. Shape and per-field rules live on
    :class:`LLMStrategyConfig` / :class:`LLMMetadataRoute`, so this only decodes
    the JSON and restates pydantic's complaint in terms of the env var. Any
    malformed input raises ``ValueError`` so misconfiguration fails fast at
    startup rather than silently degrading.
    """
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid {ENV_LLM_STRATEGY}: invalid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid LLM strategy: expected a JSON object, got {type(parsed).__name__}")

    try:
        return LLMStrategyConfig.model_validate(parsed)
    except ValidationError as e:
        raise ValueError(f"Invalid {ENV_LLM_STRATEGY}: {_format_validation_error(e)}") from e


def _format_validation_error(error: ValidationError) -> str:
    """Flatten a ``ValidationError`` into one operator-readable line.

    The default rendering spans several lines and names the model, neither of
    which helps someone reading a startup crash caused by an env var. Keep the
    field path (``routes.0.member``) — with nested routes it is the only thing
    that says *which* entry is wrong.
    """
    details = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"])
        # Messages raised by our own validators arrive prefixed by pydantic.
        message = detail["msg"].removeprefix("Value error, ")
        details.append(f"{location}: {message}" if location else message)
    return "; ".join(details)


def _parse_llm_members(prefix: str) -> list[LLMMemberConfig]:
    """Parse indexed extra-LLM members for an operation env prefix.

    ``prefix`` is the operation segment in the env name: ``""`` (global),
    ``"RETAIN_"``, ``"REFLECT_"``, ``"CONSOLIDATION_"`` or
    ``"MENTAL_MODEL_REFRESH_"``. Members are read from
    ``HINDSIGHT_API_{prefix}LLM_{n}_PROVIDER`` for n = 1, 2, ... and scanning
    stops at the first index whose ``_PROVIDER`` is unset (so indices must be
    contiguous from 1). ``MODEL`` defaults to the provider's default model.

    ``_TIMEOUT`` and ``_MAX_RETRIES`` are optional per-member overrides of the
    operation's request policy; unset means inherit it.
    """
    from .provider_auth import requires_api_key

    members: list[LLMMemberConfig] = []
    index = 1
    while True:
        base = f"HINDSIGHT_API_{prefix}LLM_{index}_"
        provider = os.getenv(base + "PROVIDER")
        if not provider:
            break

        api_key = os.getenv(base + "API_KEY") or None
        if not api_key and requires_api_key(provider):
            raise ValueError(
                f"{base}API_KEY is required for provider '{provider}' (member {index} of the multi-LLM chain)."
            )

        gemini_service_tier = os.getenv(base + "GEMINI_SERVICE_TIER")
        members.append(
            LLMMemberConfig(
                provider=provider,
                api_key=api_key,
                model=os.getenv(base + "MODEL") or _get_default_model_for_provider(provider),
                base_url=os.getenv(base + "BASE_URL") or None,
                reasoning_effort=os.getenv(base + "REASONING_EFFORT") or None,
                extra_body=json.loads(os.getenv(base + "EXTRA_BODY", "null")),
                default_headers=json.loads(os.getenv(base + "DEFAULT_HEADERS", "null")),
                cache_affinity=os.getenv(base + "CACHE_AFFINITY") or None,
                bedrock_service_tier=os.getenv(base + "BEDROCK_SERVICE_TIER") or None,
                gemini_service_tier=(
                    parse_gemini_service_tier(gemini_service_tier) if provider.lower() == "gemini" else None
                ),
                codex_home=os.getenv(base + "CODEX_HOME") or None,
                vertexai_project_id=os.getenv(base + "VERTEXAI_PROJECT_ID") or None,
                vertexai_region=os.getenv(base + "VERTEXAI_REGION") or None,
                vertexai_service_account_key=os.getenv(base + "VERTEXAI_SERVICE_ACCOUNT_KEY") or None,
                litellmrouter_config=_parse_llm_router_config(base + "LITELLMROUTER_CONFIG"),
                timeout=_member_opt_float(base, "TIMEOUT", None),
                max_retries=_member_opt_int(base, "MAX_RETRIES", None),
            )
        )
        index += 1

    return members


@dataclass
class OnnxRerankerConfig:
    """Settings of the ``onnx`` reranker provider, read from ``{prefix}ONNX_*``."""

    model_id: str
    model_path: str | None
    tokenizer_name_or_path: str | None
    file: str
    max_tokens: int
    batch_size: int
    threads: int
    max_concurrent: int
    cpu_mem_arena: bool
    timeout: float

    @classmethod
    def from_env(cls, base: str) -> "OnnxRerankerConfig":
        """Read one member's settings; the primary and indexed members differ only in ``base``."""
        return cls(
            model_id=_member_str(base, "ONNX_MODEL_ID", DEFAULT_RERANKER_LOCAL_MODEL),
            model_path=_member_opt_str(base, "ONNX_MODEL_PATH"),
            tokenizer_name_or_path=_member_opt_str(base, "ONNX_TOKENIZER_NAME_OR_PATH"),
            file=_member_str(base, "ONNX_FILE", DEFAULT_RERANKER_ONNX_FILE),
            max_tokens=_member_int(base, "ONNX_MAX_TOKENS", DEFAULT_RERANKER_ONNX_MAX_TOKENS),
            batch_size=_member_int(base, "ONNX_BATCH_SIZE", DEFAULT_RERANKER_ONNX_BATCH_SIZE),
            threads=_member_int(base, "ONNX_THREADS", DEFAULT_RERANKER_ONNX_THREADS),
            max_concurrent=_member_int(base, "ONNX_MAX_CONCURRENT", DEFAULT_RERANKER_ONNX_MAX_CONCURRENT),
            cpu_mem_arena=_member_bool(base, "ONNX_CPU_MEM_ARENA", DEFAULT_RERANKER_ONNX_CPU_MEM_ARENA),
            timeout=_member_float(base, "ONNX_TIMEOUT", DEFAULT_RERANKER_LOCAL_TIMEOUT),
        )


@dataclass
class RerankerMemberConfig:
    """One reranker in the failover chain.

    Member 0 is the **primary**: the unindexed ``HINDSIGHT_API_RERANKER_*``
    settings, built by :meth:`HindsightConfig.reranker_chain`. Members 1..N come
    from ``HINDSIGHT_API_RERANKER_<n>_*`` and are read in isolation — an indexed
    member inherits nothing from the primary and nothing from the shared provider
    keys (``HINDSIGHT_API_COHERE_API_KEY`` and friends), so every setting it needs
    must be spelled out with its own index. Settings left unset fall back to the
    same built-in defaults the primary uses.

    The fields mirror the ``reranker_*`` fields of :class:`HindsightConfig`, minus
    the chain-level ones (``max_candidates``, ``send_bank_as_header``) which stay
    global.
    """

    index: int
    provider: str
    # Provider-agnostic per-candidate token cap; None disables truncation.
    max_tokens_per_candidate: int | None
    # local
    local_model: str
    local_force_cpu: bool
    local_max_concurrent: int
    local_trust_remote_code: bool
    local_fp16: bool
    local_bucket_batching: bool
    local_batch_size: int
    local_timeout: float
    # tei
    tei_url: str | None
    tei_batch_size: int
    tei_max_concurrent: int
    tei_http_timeout: float
    # cohere
    cohere_api_key: str | None
    cohere_model: str
    cohere_base_url: str | None
    cohere_timeout: float
    cohere_max_concurrent: int
    # openrouter
    openrouter_api_key: str | None
    openrouter_model: str
    openrouter_base_url: str
    openrouter_timeout: float
    # flashrank
    flashrank_model: str
    flashrank_cache_dir: str | None
    flashrank_cpu_mem_arena: bool
    flashrank_batch_size: int
    onnx: OnnxRerankerConfig
    # litellm (proxy)
    litellm_api_base: str
    litellm_api_key: str | None
    litellm_model: str
    litellm_timeout: float
    # litellm-sdk
    litellm_sdk_api_key: str | None
    litellm_sdk_model: str
    litellm_sdk_api_base: str | None
    litellm_sdk_timeout: float
    # zeroentropy
    zeroentropy_api_key: str | None
    zeroentropy_model: str
    zeroentropy_base_url: str | None
    zeroentropy_timeout: float
    # siliconflow
    siliconflow_api_key: str | None
    siliconflow_model: str
    siliconflow_base_url: str
    siliconflow_timeout: float
    # nvidia
    nvidia_api_key: str | None
    nvidia_model: str
    nvidia_base_url: str
    nvidia_timeout: float
    nvidia_batch_size: int
    nvidia_max_concurrent: int
    # typesafe
    typesafe_api_key: str | None
    typesafe_model: str
    typesafe_base_url: str
    typesafe_timeout: float
    typesafe_max_concurrent: int
    typesafe_prune_candidates: bool
    # alibaba
    alibaba_api_key: str | None
    alibaba_model: str
    alibaba_timeout: float
    # google
    google_model: str
    google_project_id: str | None
    google_service_account_key: str | None
    google_timeout: float
    # hindsight (None: the key `hindsight-admin cloud login` saved)
    hindsight_api_key: str | None

    def env_name(self, suffix: str) -> str:
        """The env var this member reads ``suffix`` from, for error messages.

        ``"TEI_URL"`` → ``HINDSIGHT_API_RERANKER_TEI_URL`` for the primary and
        ``HINDSIGHT_API_RERANKER_1_TEI_URL`` for member 1.
        """
        infix = "" if self.index == 0 else f"{self.index}_"
        return f"HINDSIGHT_API_RERANKER_{infix}{suffix}"


def _member_str(base: str, suffix: str, default: str) -> str:
    """Read an indexed reranker setting as a string, falling back to ``default``."""
    return os.getenv(base + suffix) or default


def _member_opt_str(base: str, suffix: str) -> str | None:
    """Read an optional indexed reranker setting (empty string reads as unset)."""
    return os.getenv(base + suffix) or None


def _member_bool(base: str, suffix: str, default: bool) -> bool:
    raw = os.getenv(base + suffix)
    return default if raw is None else raw.strip().lower() in ("true", "1", "yes")


def _member_int(base: str, suffix: str, default: int) -> int:
    raw = os.getenv(base + suffix)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {base}{suffix}: expected an integer, got {raw!r}") from e


def _member_opt_int(base: str, suffix: str, default: int | None) -> int | None:
    raw = os.getenv(base + suffix)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {base}{suffix}: expected an integer, got {raw!r}") from e


def _member_opt_float(base: str, suffix: str, default: float | None) -> float | None:
    raw = os.getenv(base + suffix)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {base}{suffix}: expected a number, got {raw!r}") from e


def _member_float(base: str, suffix: str, default: float) -> float:
    raw = os.getenv(base + suffix)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {base}{suffix}: expected a number, got {raw!r}") from e


def _parse_reranker_members() -> list[RerankerMemberConfig]:
    """Parse the indexed reranker fallback members.

    Members are read from ``HINDSIGHT_API_RERANKER_{n}_PROVIDER`` for n = 1, 2, ...
    and scanning stops at the first index whose ``_PROVIDER`` is unset (so indices
    must be contiguous from 1), mirroring :func:`_parse_llm_members`. Every other
    setting of member ``n`` carries the same index. Provider-specific requirements
    (a TEI URL, an API key, ...) are validated when the chain is built, so the
    error names the exact indexed variable that is missing.
    """
    members: list[RerankerMemberConfig] = []
    index = 1
    while True:
        base = f"HINDSIGHT_API_RERANKER_{index}_"
        provider = os.getenv(base + "PROVIDER")
        if not provider:
            break
        members.append(
            RerankerMemberConfig(
                index=index,
                provider=provider,
                # Generic name, falling back to the deprecated LiteLLM-specific alias.
                max_tokens_per_candidate=_member_opt_int(
                    base,
                    "MAX_TOKENS_PER_CANDIDATE",
                    _member_opt_int(base, "LITELLM_MAX_TOKENS_PER_DOC", DEFAULT_RERANKER_MAX_TOKENS_PER_CANDIDATE),
                ),
                local_model=_member_str(base, "LOCAL_MODEL", DEFAULT_RERANKER_LOCAL_MODEL),
                local_force_cpu=_member_bool(base, "LOCAL_FORCE_CPU", DEFAULT_RERANKER_LOCAL_FORCE_CPU),
                local_max_concurrent=_member_int(base, "LOCAL_MAX_CONCURRENT", DEFAULT_RERANKER_LOCAL_MAX_CONCURRENT),
                local_trust_remote_code=_member_bool(
                    base, "LOCAL_TRUST_REMOTE_CODE", DEFAULT_RERANKER_LOCAL_TRUST_REMOTE_CODE
                ),
                local_fp16=_member_bool(base, "LOCAL_FP16", DEFAULT_RERANKER_LOCAL_FP16),
                local_bucket_batching=_member_bool(
                    base, "LOCAL_BUCKET_BATCHING", DEFAULT_RERANKER_LOCAL_BUCKET_BATCHING
                ),
                local_batch_size=_member_int(base, "LOCAL_BATCH_SIZE", DEFAULT_RERANKER_LOCAL_BATCH_SIZE),
                local_timeout=_member_float(base, "LOCAL_TIMEOUT", DEFAULT_RERANKER_LOCAL_TIMEOUT),
                tei_url=_member_opt_str(base, "TEI_URL"),
                tei_batch_size=_member_int(base, "TEI_BATCH_SIZE", DEFAULT_RERANKER_TEI_BATCH_SIZE),
                tei_max_concurrent=_member_int(base, "TEI_MAX_CONCURRENT", DEFAULT_RERANKER_TEI_MAX_CONCURRENT),
                tei_http_timeout=_member_float(base, "TEI_HTTP_TIMEOUT", DEFAULT_RERANKER_TEI_HTTP_TIMEOUT),
                cohere_api_key=_member_opt_str(base, "COHERE_API_KEY"),
                cohere_model=_member_str(base, "COHERE_MODEL", DEFAULT_RERANKER_COHERE_MODEL),
                cohere_base_url=_member_opt_str(base, "COHERE_BASE_URL"),
                cohere_timeout=_member_float(base, "COHERE_TIMEOUT", DEFAULT_RERANKER_COHERE_TIMEOUT),
                cohere_max_concurrent=_member_int(
                    base, "COHERE_MAX_CONCURRENT", DEFAULT_RERANKER_COHERE_MAX_CONCURRENT
                ),
                openrouter_api_key=_member_opt_str(base, "OPENROUTER_API_KEY"),
                openrouter_model=_member_str(base, "OPENROUTER_MODEL", DEFAULT_RERANKER_OPENROUTER_MODEL),
                openrouter_base_url=_member_str(base, "OPENROUTER_BASE_URL", DEFAULT_RERANKER_OPENROUTER_BASE_URL),
                openrouter_timeout=_member_float(base, "OPENROUTER_TIMEOUT", DEFAULT_RERANKER_OPENROUTER_TIMEOUT),
                flashrank_model=_member_str(base, "FLASHRANK_MODEL", DEFAULT_RERANKER_FLASHRANK_MODEL),
                flashrank_cache_dir=_member_opt_str(base, "FLASHRANK_CACHE_DIR"),
                flashrank_cpu_mem_arena=_member_bool(
                    base, "FLASHRANK_CPU_MEM_ARENA", DEFAULT_RERANKER_FLASHRANK_CPU_MEM_ARENA
                ),
                flashrank_batch_size=_member_int(base, "FLASHRANK_BATCH_SIZE", DEFAULT_RERANKER_FLASHRANK_BATCH_SIZE),
                onnx=OnnxRerankerConfig.from_env(base),
                litellm_api_base=_member_str(base, "LITELLM_API_BASE", DEFAULT_LITELLM_API_BASE),
                litellm_api_key=_member_opt_str(base, "LITELLM_API_KEY"),
                litellm_model=_member_str(base, "LITELLM_MODEL", DEFAULT_RERANKER_LITELLM_MODEL),
                litellm_timeout=_member_float(base, "LITELLM_TIMEOUT", DEFAULT_RERANKER_LITELLM_TIMEOUT),
                litellm_sdk_api_key=_member_opt_str(base, "LITELLM_SDK_API_KEY"),
                litellm_sdk_model=_member_str(base, "LITELLM_SDK_MODEL", DEFAULT_RERANKER_LITELLM_SDK_MODEL),
                litellm_sdk_api_base=_member_opt_str(base, "LITELLM_SDK_API_BASE"),
                litellm_sdk_timeout=_member_float(base, "LITELLM_SDK_TIMEOUT", DEFAULT_RERANKER_LITELLM_SDK_TIMEOUT),
                zeroentropy_api_key=_member_opt_str(base, "ZEROENTROPY_API_KEY"),
                zeroentropy_model=_member_str(base, "ZEROENTROPY_MODEL", DEFAULT_RERANKER_ZEROENTROPY_MODEL),
                zeroentropy_base_url=_member_opt_str(base, "ZEROENTROPY_BASE_URL"),
                zeroentropy_timeout=_member_float(base, "ZEROENTROPY_TIMEOUT", DEFAULT_RERANKER_ZEROENTROPY_TIMEOUT),
                siliconflow_api_key=_member_opt_str(base, "SILICONFLOW_API_KEY"),
                siliconflow_model=_member_str(base, "SILICONFLOW_MODEL", DEFAULT_RERANKER_SILICONFLOW_MODEL),
                siliconflow_base_url=_member_str(base, "SILICONFLOW_BASE_URL", DEFAULT_RERANKER_SILICONFLOW_BASE_URL),
                siliconflow_timeout=_member_float(base, "SILICONFLOW_TIMEOUT", DEFAULT_RERANKER_SILICONFLOW_TIMEOUT),
                nvidia_api_key=_member_opt_str(base, "NVIDIA_API_KEY"),
                nvidia_model=_member_str(base, "NVIDIA_MODEL", DEFAULT_RERANKER_NVIDIA_MODEL),
                nvidia_base_url=_member_str(base, "NVIDIA_BASE_URL", DEFAULT_RERANKER_NVIDIA_BASE_URL),
                nvidia_timeout=_member_float(base, "NVIDIA_TIMEOUT", DEFAULT_RERANKER_NVIDIA_TIMEOUT),
                nvidia_batch_size=_member_int(base, "NVIDIA_BATCH_SIZE", DEFAULT_RERANKER_NVIDIA_BATCH_SIZE),
                nvidia_max_concurrent=_member_int(
                    base, "NVIDIA_MAX_CONCURRENT", DEFAULT_RERANKER_NVIDIA_MAX_CONCURRENT
                ),
                typesafe_api_key=_member_opt_str(base, "TYPESAFE_API_KEY"),
                hindsight_api_key=_member_opt_str(base, "HINDSIGHT_API_KEY"),
                typesafe_model=_member_str(base, "TYPESAFE_MODEL", DEFAULT_RERANKER_TYPESAFE_MODEL),
                typesafe_base_url=_member_str(base, "TYPESAFE_BASE_URL", DEFAULT_RERANKER_TYPESAFE_BASE_URL),
                typesafe_timeout=_member_float(base, "TYPESAFE_TIMEOUT", DEFAULT_RERANKER_TYPESAFE_TIMEOUT),
                typesafe_max_concurrent=_member_int(
                    base, "TYPESAFE_MAX_CONCURRENT", DEFAULT_RERANKER_TYPESAFE_MAX_CONCURRENT
                ),
                typesafe_prune_candidates=_member_bool(
                    base, "TYPESAFE_PRUNE_CANDIDATES", DEFAULT_RERANKER_TYPESAFE_PRUNE_CANDIDATES
                ),
                alibaba_api_key=_member_opt_str(base, "ALIBABA_API_KEY"),
                alibaba_model=_member_str(base, "ALIBABA_MODEL", DEFAULT_RERANKER_ALIBABA_MODEL),
                alibaba_timeout=_member_float(base, "ALIBABA_TIMEOUT", DEFAULT_RERANKER_ALIBABA_TIMEOUT),
                google_model=_member_str(base, "GOOGLE_MODEL", DEFAULT_RERANKER_GOOGLE_MODEL),
                google_project_id=_member_opt_str(base, "GOOGLE_PROJECT_ID"),
                google_service_account_key=_member_opt_str(base, "GOOGLE_SERVICE_ACCOUNT_KEY"),
                google_timeout=_member_float(base, "GOOGLE_TIMEOUT", DEFAULT_RERANKER_GOOGLE_TIMEOUT),
            )
        )
        index += 1

    return members


def _parse_default_bank_template(raw: str | None) -> dict | None:
    """
    Parse HINDSIGHT_API_DEFAULT_BANK_TEMPLATE as JSON.

    The env var holds a BankTemplateManifest (JSON object) applied verbatim to
    every newly-created bank. Full Pydantic validation is deferred to bank
    creation time (to avoid pulling API models into config.py), but we fail
    fast here if the value is not valid JSON or not a JSON object.
    """
    if raw is None or raw.strip() == "":
        return DEFAULT_DEFAULT_BANK_TEMPLATE
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid {ENV_DEFAULT_BANK_TEMPLATE}: expected a JSON object, got invalid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid {ENV_DEFAULT_BANK_TEMPLATE}: expected a JSON object, got {type(parsed).__name__}")
    return parsed


def admission_in_flight_for(explicit: int, per_core: int, workers: int) -> int:
    """Resolve an admission lane's in-flight limit.

    Three cases, because "derive" and "off" both need to be expressible:

    * ``explicit > 0``  -- use it verbatim;
    * ``explicit == 0`` -- derive from the CPU budget (the default);
    * ``explicit < 0``  -- disable the lane, so the operation is never gated.

    Otherwise the limit is
    derived from the CPU budget this process actually has, divided by the number of
    worker processes sharing it -- the limit is PER WORKER, so a 4-core box running
    4 workers gets the same per-worker depth as a 1-core box running 1.

    Deriving beats a fixed number because the right depth scales with the machine:
    queue depth trades latency against the risk of throttling I/O-bound work, and
    both sides of that trade move with core count. It is deliberately floored at
    ``per_core`` so a fractional-core deployment still admits enough concurrent work
    to keep its CPU busy while requests wait on embeddings or an LLM.
    """
    if explicit > 0:
        return explicit
    if explicit < 0:
        # Negative is the kill switch. It cannot be 0, because 0 is what "derive"
        # has to mean for an unset env var.
        return 0
    from ._thread_limits import available_cpu_count

    cores_per_worker = available_cpu_count() / max(1, workers)
    return max(per_core, round(per_core * cores_per_worker))


@dataclass(frozen=True)
class DecisionModelConfig:
    """One operation's decision model, with its overrides already applied over the global setup."""

    provider: str
    api_key: str
    model: str
    base_url: str
    timeout: float
    max_concurrent: int
    #: None: the endpoint fits requests itself, so they are split only to stay under its body-size limit.
    max_request_tokens: int | None
    #: The vocabulary ``max_request_tokens`` and the reranker's caps are counted in; None
    #: counts with HINDSIGHT_API_TOKENIZER_ENCODING.
    tokenizer: str | None = None
    #: Whether it is shown pictures (HINDSIGHT_API_DECISION_MODEL_VISION), for every operation.
    vision: bool = False


# Every embeddings variable a side may override, so a misspelt override fails loudly.
_EMBEDDINGS_ENV_NAMES = frozenset(
    value
    for name, value in dict(globals()).items()
    if name.startswith("ENV_EMBEDDINGS_") and isinstance(value, str) and value.startswith(_ENV_EMBEDDINGS_PREFIX)
)


class _Getenv(Protocol):
    """``os.getenv``'s shape: a default makes the result non-None."""

    @overload
    def __call__(self, name: str, /) -> str | None: ...
    @overload
    def __call__(self, name: str, default: str, /) -> str: ...


def _embeddings_side_env_prefix(side: str) -> str:
    """``HINDSIGHT_API_QUERY_EMBEDDINGS_`` / ``HINDSIGHT_API_PASSAGE_EMBEDDINGS_``."""
    return f"HINDSIGHT_API_{side}_EMBEDDINGS_"


def _scoped_embeddings_getenv(side: str) -> _Getenv:
    """An ``os.getenv`` that prefers a side's own variable over the main embeddings one.

    Only ``HINDSIGHT_API_EMBEDDINGS_*`` names are scoped. The shared-key fallbacks the
    embeddings fields also consult (``HINDSIGHT_API_LLM_API_KEY``, ``COHERE_API_KEY``, ...)
    stay process-wide, so a side inherits them exactly like the main config does.
    """
    prefix = _embeddings_side_env_prefix(side)

    @overload
    def getenv(name: str, /) -> str | None: ...
    @overload
    def getenv(name: str, default: str, /) -> str: ...
    def getenv(name: str, default: str | None = None, /) -> str | None:
        if name.startswith(_ENV_EMBEDDINGS_PREFIX):
            scoped = os.environ.get(prefix + name.removeprefix(_ENV_EMBEDDINGS_PREFIX))
            if scoped is not None:
                return scoped
        return os.getenv(name, default)

    return getenv


@dataclass
class HindsightConfig:
    """Configuration container for Hindsight API."""

    # Database
    database_backend: Literal["postgresql", "oracle"]
    database_url: str
    # Optional read-replica URL for recall queries. When set, the engine opens
    # a second pool and routes recall SELECTs through it.
    read_database_url: str | None
    read_db_pool_min_size: int
    read_db_pool_max_size: int
    migration_database_url: str | None
    # ``module.path:function`` naming an async callable with asyncpg.connect's
    # signature. Every new physical connection goes through it, so rotated or
    # short-lived credentials (RDS IAM, Secrets Manager rotation) are picked up
    # without a restart (#6163).
    database_connect_hook: str | None
    database_schema: str
    vector_extension: str  # "pgvector", "vchord", "pgvectorscale", or "scann"
    ann_iterative_scan: bool
    ann_max_scan_tuples: int
    text_search_extension: str  # "native", "vchord", "pg_textsearch", "pgroonga", or "pg_search"
    # PostgreSQL text search dictionary for the "native" backend (ignored by
    # other backends). Only the "native" backend reads this field; pgroonga
    # uses TokenBigram, vchord uses llmlingua2, pg_textsearch hardcodes english,
    # pg_search uses Tantivy per-field tokenizers.
    text_search_extension_native_language: str
    # ParadeDB pg_search tokenizer used when building BM25 indexes. Empty keeps
    # ParadeDB's default tokenizer.
    text_search_extension_pg_search_tokenizer: str
    # ParadeDB pg_search function schema (default: "paradedb", e.g. "pgsearch"
    # for certain managed PostgreSQL distributions).
    text_search_extension_pg_search_function_schema: str
    # How recall finds the dates in a query: "text2date" (default) or "dateparser".
    query_analyzer: str
    # Restrict dateparser's language detection in the recall temporal analyzer
    # (comma-separated ISO codes, e.g. "en" or "en,zh"). Empty keeps full
    # auto-detection across all 200+ locales. Restricting is much faster and
    # avoids locale misdetection on known-language corpora, but explicit dates
    # in unlisted locales will then misparse rather than return no constraint.
    query_analyzer_languages: list[str] | None
    # When set, every LLM-generated artifact (retain facts, consolidation
    # observations, reflect responses) is forced into this language regardless
    # of the source content. Unset preserves source language.
    llm_output_language: str | None

    # LLM (default, used as fallback for per-operation config)
    llm_provider: str
    llm_api_key: str | None
    llm_model: str
    llm_base_url: str | None
    llm_max_concurrent: int
    llm_max_retries: int
    llm_initial_backoff: float
    llm_max_backoff: float
    llm_timeout: float
    llm_connect_timeout: float
    llm_http_log_level: str
    # None when unset, and unset means no provider sends a reasoning parameter at all —
    # each model runs at its own default effort. A configured value is a statement about
    # the deployment and is sent as given (issue #3449).
    llm_reasoning_effort: str | None
    llm_groq_service_tier: str  # Groq: "on_demand", "flex", or "auto"
    llm_openai_service_tier: str | None  # OpenAI: None (default) or "flex" (50% cheaper)
    llm_bedrock_service_tier: str | None  # Bedrock: None (default), "flex", "priority", or "reserved"
    llm_gemini_service_tier: str | None  # Gemini: None (default) or "flex" (50% cheaper)
    llm_extra_body: (
        dict | None
    )  # Extra body params merged into OpenAI-compatible API calls (e.g. {"chat_template_kwargs": {"enable_thinking": true}})
    llm_default_headers: (
        dict | None
    )  # Custom headers passed as default_headers to provider SDK clients (e.g. {"X-Component-Id": "hindsight"} for proxies / request tracing)
    # Backend prompt-cache pinning for the OpenAI-compatible providers and Fireworks:
    # "none" (default),
    # "xai_conv_id", "openai_prompt_cache_key" or "auto". Static (server-level) like the
    # two fields above -- it is a transport detail of the configured endpoint, not a
    # per-bank behaviour. See ENV_LLM_CACHE_AFFINITY and engine/cache_affinity.py.
    llm_cache_affinity: str | None
    llm_strict_schema: bool  # Grammar-enforce structured output via the provider's strongest schema mode (see DEFAULT_LLM_STRICT_SCHEMA)
    # Per-operation strict-schema overrides. Resolved from the per-operation env
    # var, falling back to llm_strict_schema's global env var. See
    # ENV_LLM_STRICT_SCHEMA and _resolve_operation_strict_schema.
    llm_strict_schema_retain: bool
    llm_strict_schema_reflect: bool
    llm_strict_schema_consolidation: bool
    # Reflect's tool turns (every loop turn and the closing ``done``). Held to the schema
    # unless HINDSIGHT_API_LLM_STRICT_SCHEMA_REFLECT says false: they always were, and small
    # models need it to follow a forced turn, so the global default (false) does not reach
    # them. A model that runs away under the grammar is taken off it with that flag (#6673).
    llm_strict_schema_reflect_tool_turns: bool = field(default=True, kw_only=True)
    llm_supports_string_pattern: bool = field(
        default=DEFAULT_LLM_SUPPORTS_STRING_PATTERN,
        kw_only=True,
    )  # Whether structured-output schemas accept JSON Schema pattern
    llm_structured_output_in_prompt: bool = field(
        default=DEFAULT_LLM_STRUCTURED_OUTPUT_IN_PROMPT,
        kw_only=True,
    )  # LiteLLM-backed providers: the structured-output schema in the prompt, not response_format
    # Tags outbound OpenAI-compatible LLM + embedding calls with `user=<bank_id>` for
    # per-bank cost attribution. Downstream cost gateways (OpenRouter usage accounting,
    # LiteLLM, Helicone) key attribution on the OpenAI `user` field. Opt-in; never
    # overrides a `user` the caller already set.
    llm_send_bank_as_user: bool
    # Optional native Ollama context window override. Unset lets Ollama use the
    # model/server default instead of forcing a Hindsight-wide value.
    llm_ollama_num_ctx: int | None = field(default=None, kw_only=True)
    # Tri-state override for "can this LLM read images?". None defers to the
    # provider's own answer; True/False overrides it. See ENV_LLM_VISION.
    llm_vision: bool | None = field(default=None, kw_only=True)
    # Per-model versions of llm_vision: the model that reads retain attachments, and reflect's.
    # None falls back to llm_vision. See ENV_VLM_VISION.
    vlm_vision: bool | None = field(default=None, kw_only=True)
    reflect_llm_vision: bool | None = field(default=None, kw_only=True)
    # Tri-state override for "mark the prompt for the cache?" on LiteLLM. None defers to the
    # model name. See ENV_LLM_LITELLM_PROMPT_CACHE.
    llm_litellm_prompt_cache: bool | None = field(default=None, kw_only=True)
    # Tri-state override for "does the backend honour json_object?". None defers to
    # the provider's default. See ENV_LLM_OPENAI_COMPATIBLE_JSON_MODE.
    llm_openai_compatible_json_mode: bool | None = field(default=None, kw_only=True)
    # Enforce the schema instead of json_object on the soft path. See ENV_LLM_OPENAI_COMPATIBLE_ENFORCE_SCHEMA.
    llm_openai_compatible_enforce_schema: bool = field(default=False, kw_only=True)
    # Retain's own override of llm_openai_compatible_json_mode. See ENV_RETAIN_LLM_OPENAI_COMPATIBLE_JSON_MODE.
    retain_llm_openai_compatible_json_mode: bool | None = field(default=None, kw_only=True)

    # Per-operation sampling temperature. None means the temperature parameter is
    # omitted from the call (for models that reject explicit temperatures). See
    # ENV_LLM_TEMPERATURE and _resolve_operation_temperature.
    llm_temperature_verification: float | None
    llm_temperature_retain: float | None
    llm_temperature_reflect: float | None
    llm_temperature_consolidation: float | None
    llm_temperature_mental_model_refresh: float | None

    # LiteLLM Router chain (provider-specific; consumed by the "litellmrouter" provider).
    # List of deployment dicts evaluated in order with fallback on transient errors.
    # Each entry: {"provider": str, "model": str, "api_key": str | None, "base_url": str | None}.
    # Treated as a credential field because entries embed api keys.
    llm_litellmrouter_config: dict | None

    # Codex credentials directory for the primary LLM. Server-level only (not
    # bank-configurable): it is a filesystem path to a credential store, so
    # accepting it over the config API would let a bank point the server at an
    # arbitrary file.
    llm_codex_home: str | None

    # chatgpt credential directory (None = ~/.hindsight/chatgpt). Server-level
    # only, for the same reason as llm_codex_home.
    llm_chatgpt_home: str | None

    # claude-code settings file passed to the spawned CLI (None = none). Server-level
    # only: an apiKeyHelper in it runs a command, so a bank must not point at one.
    llm_claude_code_settings: str | None

    # Vertex AI configuration
    llm_vertexai_project_id: str | None
    llm_vertexai_region: str
    llm_vertexai_service_account_key: str | None

    # Gemini safety settings (None = use Gemini defaults; list of dicts with category/threshold)
    llm_gemini_safety_settings: list | None

    # Gemini prompt caching toggle. When True, retain extraction reuses a
    # CachedContent prefix for its system prompt + response schema.
    llm_prompt_cache_enabled: bool

    # Opt-in diagnostic: log the exact request behind any LLM 4xx. Off by default;
    # server-level only (not per-bank overridable). See engine/providers/llm_debug.py.
    llm_debug_dump_4xx: bool

    # Built-in llama.cpp configuration (for provider=llamacpp)
    llamacpp_model_path: str | None  # Path to GGUF file (None = auto-download default)
    llamacpp_gpu_layers: int  # -1 = all layers on GPU, 0 = CPU only
    llamacpp_context_size: int  # Context window size
    llamacpp_chat_format: str | None  # Chat template format (None = auto-detect from GGUF)
    llamacpp_no_grammar: bool  # Disable JSON grammar enforcement (faster, less reliable)
    llamacpp_extra_args: str | None  # Space-separated extra CLI args for llama.cpp server

    # Per-operation LLM configuration (None = use default LLM config)
    retain_llm_provider: str | None
    retain_llm_api_key: str | None
    retain_llm_model: str | None
    retain_llm_base_url: str | None

    # Vision slot, used only for chunks carrying an attachment. Each falls back
    # to the corresponding retain_llm_* value, so leaving these unset reproduces
    # the previous behaviour exactly.
    vlm_provider: str | None
    vlm_api_key: str | None
    vlm_model: str | None
    vlm_base_url: str | None
    vlm_reasoning_effort: str | None
    vlm_extra_body: dict | None
    vlm_cache_affinity: str | None
    vlm_timeout: float | None
    vlm_max_retries: int | None
    vlm_initial_backoff: float | None
    vlm_max_backoff: float | None
    retain_llm_max_concurrent: int | None
    retain_llm_max_retries: int | None
    retain_llm_initial_backoff: float | None
    retain_llm_max_backoff: float | None
    retain_llm_timeout: float | None
    retain_llm_litellmrouter_config: dict | None
    retain_llm_reasoning_effort: str | None
    retain_llm_extra_body: dict | None
    retain_llm_cache_affinity: str | None

    # Fireworks AI batch inference (static, server-level)
    fireworks_account_id: str | None
    fireworks_batch_base_url: str
    fireworks_batch_max_wait_seconds: int

    reflect_llm_provider: str | None
    reflect_llm_api_key: str | None
    reflect_llm_model: str | None
    reflect_llm_base_url: str | None
    reflect_llm_max_concurrent: int | None
    reflect_llm_max_retries: int | None
    reflect_llm_initial_backoff: float | None
    reflect_llm_max_backoff: float | None
    reflect_llm_timeout: float | None
    reflect_llm_litellmrouter_config: dict | None
    reflect_llm_reasoning_effort: str | None
    reflect_llm_extra_body: dict | None
    reflect_llm_cache_affinity: str | None

    consolidation_llm_provider: str | None
    consolidation_llm_api_key: str | None
    consolidation_llm_model: str | None
    consolidation_llm_base_url: str | None
    consolidation_llm_max_concurrent: int | None
    consolidation_llm_max_retries: int | None
    consolidation_llm_initial_backoff: float | None
    consolidation_llm_max_backoff: float | None
    consolidation_llm_timeout: float | None
    consolidation_llm_litellmrouter_config: dict | None
    consolidation_llm_reasoning_effort: str | None
    consolidation_llm_extra_body: dict | None
    consolidation_llm_cache_affinity: str | None

    # Automatic mental-model refresh. Every field is None unless its own
    # HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_* var is set; unset means the refresh
    # runs on the reflect config (see MemoryEngine, issue #4463).
    mental_model_refresh_llm_provider: str | None
    mental_model_refresh_llm_api_key: str | None
    mental_model_refresh_llm_model: str | None
    mental_model_refresh_llm_base_url: str | None
    mental_model_refresh_llm_max_concurrent: int | None
    mental_model_refresh_llm_max_retries: int | None
    mental_model_refresh_llm_initial_backoff: float | None
    mental_model_refresh_llm_max_backoff: float | None
    mental_model_refresh_llm_timeout: float | None
    mental_model_refresh_llm_litellmrouter_config: dict | None
    mental_model_refresh_llm_reasoning_effort: str | None
    mental_model_refresh_llm_extra_body: dict | None
    mental_model_refresh_llm_cache_affinity: str | None

    # Embeddings
    embeddings_provider: str
    # Provider-agnostic per-input token cap; None disables truncation.
    embeddings_max_input_tokens: int | None
    embeddings_local_model: str
    embeddings_local_force_cpu: bool
    embeddings_local_trust_remote_code: bool
    embeddings_local_max_concurrent: int
    embeddings_onnx_model_id: str
    embeddings_onnx_model_path: str | None
    embeddings_onnx_tokenizer_name_or_path: str | None
    embeddings_onnx_file: str
    embeddings_onnx_dimensions: int | None
    embeddings_onnx_max_tokens: int
    embeddings_onnx_pooling: str
    embeddings_onnx_normalize: bool
    embeddings_onnx_query_prefix: str
    embeddings_onnx_passage_prefix: str
    embeddings_onnx_output_name: str | None
    embeddings_onnx_batch_size: int
    embeddings_onnx_cpu_mem_arena: bool
    embeddings_onnx_device: str
    embeddings_onnx_cuda_device_id: int
    embeddings_tei_url: str | None
    embeddings_openai_api_key: str | None
    embeddings_openai_model: str
    embeddings_openai_base_url: str | None
    embeddings_cohere_api_key: str | None
    embeddings_cohere_model: str
    embeddings_cohere_base_url: str | None
    embeddings_cohere_output_dimensions: int | None
    embeddings_openrouter_api_key: str | None
    embeddings_openrouter_model: str
    embeddings_requesty_api_key: str | None
    embeddings_requesty_model: str
    embeddings_litellm_api_base: str
    embeddings_litellm_api_key: str | None
    embeddings_litellm_model: str
    embeddings_litellm_dimensions: int | None
    embeddings_litellm_sdk_api_key: str | None
    embeddings_litellm_sdk_model: str
    # Bedrock only: the real invoke target (e.g. an application inference profile
    # ARN) when it differs from the model string LiteLLM uses to pick the payload
    # shape. None means "invoke the configured model".
    embeddings_litellm_sdk_model_id: str | None
    embeddings_litellm_sdk_api_base: str | None
    embeddings_litellm_sdk_output_dimensions: int | None
    embeddings_litellm_sdk_encoding_format: str | None
    # Gemini/Vertex AI embeddings
    embeddings_gemini_api_key: str | None
    embeddings_gemini_model: str
    embeddings_gemini_output_dimensionality: int | None
    embeddings_gemini_force_ipv4: bool
    embeddings_vertexai_project_id: str | None
    embeddings_vertexai_region: str | None
    embeddings_vertexai_service_account_key: str | None

    # Reranker
    reranker_provider: str
    # Provider-agnostic per-candidate token cap; None disables truncation.
    reranker_max_tokens_per_candidate: int | None
    reranker_send_bank_as_header: bool
    reranker_local_model: str
    reranker_local_force_cpu: bool
    reranker_local_max_concurrent: int
    reranker_local_trust_remote_code: bool
    reranker_local_fp16: bool
    reranker_local_bucket_batching: bool
    reranker_local_batch_size: int
    reranker_local_timeout: float
    reranker_tei_url: str | None
    reranker_tei_batch_size: int
    reranker_tei_max_concurrent: int
    reranker_tei_http_timeout: float
    reranker_max_candidates: int
    # Per-budget override of reranker_max_candidates (0 = fall back to reranker_max_candidates).
    reranker_max_candidates_low: int
    reranker_max_candidates_mid: int
    reranker_max_candidates_high: int
    semantic_min_similarity: float
    graph_seed_min_similarity: float
    temporal_semantic_min_similarity: float
    semantic_link_min_similarity: float
    bm25_min_score: float
    recall_max_candidates_per_source: int
    recall_strategy_boosts: dict[str, str]
    recency_decay_function: str
    recency_decay_linear_window_days: float
    recency_decay_halflife_days: float
    recency_alpha: float
    reranker_cohere_api_key: str | None
    reranker_cohere_model: str
    reranker_cohere_base_url: str | None
    reranker_cohere_timeout: float
    reranker_cohere_max_concurrent: int
    reranker_openrouter_api_key: str | None
    reranker_openrouter_model: str
    reranker_openrouter_base_url: str
    reranker_openrouter_timeout: float
    reranker_litellm_api_base: str
    reranker_litellm_api_key: str | None
    reranker_litellm_model: str
    reranker_litellm_timeout: float
    reranker_litellm_sdk_api_key: str | None
    reranker_litellm_sdk_model: str
    reranker_litellm_sdk_api_base: str | None
    reranker_litellm_sdk_timeout: float
    reranker_zeroentropy_api_key: str | None
    reranker_zeroentropy_model: str
    reranker_zeroentropy_base_url: str | None
    reranker_zeroentropy_timeout: float
    reranker_siliconflow_api_key: str | None
    reranker_siliconflow_model: str
    reranker_siliconflow_base_url: str
    reranker_siliconflow_timeout: float
    reranker_nvidia_api_key: str | None
    reranker_nvidia_model: str
    reranker_nvidia_base_url: str
    reranker_nvidia_timeout: float
    reranker_nvidia_batch_size: int
    reranker_nvidia_max_concurrent: int
    reranker_typesafe_api_key: str | None
    reranker_typesafe_model: str
    reranker_typesafe_base_url: str
    reranker_typesafe_timeout: float
    reranker_typesafe_max_concurrent: int
    reranker_typesafe_prune_candidates: bool
    reranker_alibaba_api_key: str | None
    reranker_alibaba_model: str
    reranker_alibaba_timeout: float
    reranker_google_model: str
    reranker_google_project_id: str | None
    reranker_google_service_account_key: str | None
    reranker_google_timeout: float

    # Server
    # None when unset. The bind default is applied by the CLI, which also needs to
    # tell "operator chose a host" from "took the default" — daemon mode narrows an
    # unstated host to loopback but must honour one the operator actually set.
    host: str | None
    port: int
    base_path: str
    log_level: str
    workers: int
    access_log: bool
    daemon_log: str | None  # None = ~/.hindsight/daemon.log
    profile: str | None  # Raw JSON; parsed by hindsight_api.profiling
    mcp_auth_token: str | None
    file_storage_extension: str | None  # "module.path:ClassName"
    backpressure_defer_seconds: int
    xai_oauth_token_path: str | None  # None = ~/.hindsight/xai_oauth.json
    xai_oauth_client_id: str
    xai_oauth_scope: str
    xai_oauth_refresh_timeout_seconds: float
    xai_oauth_refresh_skew_seconds: float
    # None when unset: the provider only treats this as a deployment-wide override of the
    # caller's base_url when the operator actually set it.
    xai_oauth_base_url: str | None
    xai_oauth_debug_headers: bool
    log_format: str
    log_json_fields: list[str] | None  # None = all fields; explicit list = allowlist
    mcp_enabled: bool
    mcp_enabled_tools: list[str] | None  # None = all tools; explicit list = allowlist
    mcp_stateless: bool  # True = stateless HTTP (POST-only); False = stateful (supports GET/SSE)
    mcp_instructions: str | None  # Additional instructions appended to retain/recall MCP tool descriptions
    enable_bank_config_api: bool
    enable_bank_llm_health: bool
    enable_dry_run_extract: bool
    # Default bank template (static, server-level only). When set, the manifest is applied
    # to every newly-created bank, overriding the env/config defaults for any fields it sets.
    default_bank_template: dict | None

    # Tokenization (server-level; see ENV_TOKENIZER_ENCODING)
    tokenizer_encoding: str

    # Recall
    graph_retriever: str
    recall_max_concurrent: int
    admission_recall_max_in_flight: int
    admission_recall_max_wait_seconds: float
    admission_reflect_max_in_flight: int
    admission_reflect_max_wait_seconds: float
    admission_retain_max_in_flight: int
    admission_retain_max_wait_seconds: float
    admission_kb_search_max_in_flight: int
    admission_kb_search_max_wait_seconds: float
    recall_connection_budget: int
    recall_max_query_tokens: int
    recall_diagnostic_phases: bool
    recall_trace_reranker_provider: bool
    recall_phase_sample_every: int
    gzip_min_size: int
    loop_lag_report_seconds: float
    loop_lag_metric: bool
    metrics_worker_label: bool
    link_expansion_per_entity_limit: int
    link_expansion_timeout: float
    retain_batch_document_writes: bool
    bank_info_cache_ttl_seconds: float
    bank_info_cache_max_entries: int
    bank_alias_cache_ttl_seconds: float
    bank_alias_cache_max_entries: int
    bank_stats_cache_ttl_seconds: float
    bank_stats_cache_max_entries: int

    # Retain settings
    retain_max_completion_tokens: int
    retain_chunk_size: int
    retain_structured_chunk_size: int | None
    retain_chunk_context_tokens: int
    retain_extract_causal_links: bool
    retain_optional_fact_dimensions: bool
    retain_extraction_mode: str
    retain_mission: str | None
    retain_custom_instructions: str | None
    retain_default_strategy: str | None
    retain_strategies: dict | None
    retain_batch_tokens: int
    retain_batch_enabled: bool
    retain_batch_poll_interval_seconds: int
    retain_entity_lookup: str  # "full" or "trigram"
    retain_entity_resolution_batch_size: int  # Unique entity names per pg_trgm candidate lookup query
    retain_entity_resolution_max_candidates: int  # Max candidates scored per entity mention
    retain_chunk_batch_size: int  # Max chunks per streaming batch (0 = disabled)
    retain_memory_budget_mb: int  # Max MB of in-flight extraction state per retain (0 = disabled)
    retain_attachment_max_size_mb: int  # Max decoded size of one inline retain image (static)
    retain_attachment_max_count: int  # Max inline images in one retain item (static)
    retain_max_attachments_per_chunk: int  # Hard cap on images in a single extraction chunk

    # File storage (static - server-level only)
    file_storage_type: str  # "native" (PostgreSQL) or "s3" (S3-compatible)
    file_storage_s3_bucket: str | None  # S3 bucket name (required for s3 storage)
    file_storage_s3_region: str | None  # S3 region (optional, uses SDK default)
    file_storage_s3_endpoint: str | None  # S3 endpoint URL (for MinIO, R2, etc.)
    file_storage_s3_access_key_id: str | None  # S3 access key (optional, uses env/IAM)
    file_storage_s3_secret_access_key: str | None  # S3 secret key (optional, uses env/IAM)
    file_storage_gcs_bucket: str | None  # GCS bucket name (required for gcs storage)
    file_storage_gcs_service_account_key: str | None  # GCS service account key JSON (optional, uses ADC)
    file_storage_azure_container: str | None  # Azure container name (required for azure storage)
    file_storage_azure_account_name: str | None  # Azure storage account name
    file_storage_azure_account_key: str | None  # Azure storage account key
    file_parser: list[str]  # Ordered fallback chain of parsers (e.g. ["iris", "markitdown"])
    file_parser_allowlist: list[str] | None  # Parsers clients may request (None = all registered)
    file_parser_iris_token: str | None  # Vectorize API token for iris parser (VECTORIZE_TOKEN)
    file_parser_iris_org_id: str | None  # Vectorize org ID for iris parser (VECTORIZE_ORG_ID)
    file_parser_llama_parse_api_key: str | None  # LlamaCloud API key for llama_parse parser
    file_conversion_max_batch_size_mb: int  # Max total batch size in MB (all files combined)
    file_conversion_max_batch_size: int  # Max files per request
    enable_file_upload_api: bool
    file_delete_after_retain: bool
    store_document_text: bool  # When False, store NULL original_text / empty chunk_text
    default_timezone: str  # IANA zone for retain times with no UTC offset, and for times shown to the LLM
    enable_document_export_api: bool
    enable_document_import_api: bool
    enable_kb: bool

    # Observations settings (consolidated knowledge from facts)
    enable_observations: bool
    enable_auto_consolidation: bool
    consolidation_use_decision_model: bool
    enable_observation_history: bool
    observation_history_max_entries: int
    enable_mental_model_history: bool
    mental_model_history_max_entries: int
    mental_model_min_refresh_interval_seconds: int
    page_default_trigger: dict | None
    consolidation_batch_size: int
    consolidation_dedup_threshold: float
    consolidation_max_memories_per_round: int
    consolidation_llm_batch_size: int
    consolidation_llm_parallelism: int
    consolidation_max_tokens: int
    consolidation_max_completion_tokens: int | None
    consolidation_recall_budget: str
    consolidation_source_facts_max_tokens: int
    consolidation_source_facts_max_tokens_per_observation: int
    consolidation_max_attempts: int
    consolidation_max_outage_retries: int
    observations_mission: str | None
    max_observations_per_scope: int
    # Per-scope observation caps overriding max_observations_per_scope.
    # Raw JSON shape: [{"scope": ["run_*", "shared"], "limit": 1}, ...]
    # DEPRECATED — superseded by consolidation_strategies below, which carries
    # the mission too. Still honoured, consulted after the strategies.
    observation_scope_limits: list | None
    # observation_scopes for retained items that declare none (mode string, or list[list[str]] with optional globs)
    default_observation_scopes: str | list | None
    # Per-scope consolidation settings (mission / observation cap).
    # Raw JSON shape: [{"scopes": [{"tags": ["company:*"]}], "observations_mission": "...",
    #                   "max_observations_per_scope": 20}, ...]
    # Supersedes observation_scope_limits; parsed in
    # engine.consolidation.consolidator._parse_consolidation_strategies.
    consolidation_strategies: list | None

    # Entity labels (controlled vocabulary of key:value classification labels extracted at retain time)
    # List of label group dicts: [{key, description, type, optional, values: [{value, description}]}]
    entity_labels: list | None
    # Whether to extract regular named entities alongside entity labels (default: True)
    # When False: only label entities are extracted (or no entities at all if no labels configured)
    entities_allow_free_form: bool

    # Memory Defense policy (dict matching DefensePolicy schema — validated on write)
    # None = Memory Defense disabled / not configured for this bank
    memory_defense: dict | None

    # Reflect agent settings
    reflect_mission: str | None
    reflect_source_facts_max_tokens: int
    reflect_default_options: dict | None

    # Recall pipeline stages (per-bank; all default True)
    enable_text_search: bool
    enable_temporal_retrieval: bool
    enable_graph_retrieval: bool
    enable_reranking: bool

    # Default for REST/MCP recall's prefer_observations when the request omits it
    recall_prefer_observations: bool

    # Recall settings (used by internal recall, e.g. during mental model refresh)
    recall_include_chunks: bool
    recall_max_tokens: int
    recall_chunks_max_tokens: int

    # Recall budget mapping: how the Budget enum (LOW/MID/HIGH) maps to thinking_budget integer.
    # function="fixed": use the recall_budget_fixed_* values directly (legacy behavior).
    # function="adaptive": compute round(max_tokens * recall_budget_adaptive_*),
    #                      clamped to [recall_budget_min, recall_budget_max].
    recall_budget_function: str
    recall_budget_fixed_low: int
    recall_budget_fixed_mid: int
    recall_budget_fixed_high: int
    recall_budget_adaptive_low: float
    recall_budget_adaptive_mid: float
    recall_budget_adaptive_high: float
    recall_budget_min: int
    recall_budget_max: int

    # Disposition settings (hierarchical - can be overridden per bank; None = fall back to DB)
    disposition_skepticism: int | None
    disposition_literalism: int | None
    disposition_empathy: int | None

    # Optimization flags
    skip_llm_verification: bool

    # Database migrations
    run_migrations_on_startup: bool
    migration_isolation: str
    migration_concurrency: int

    # Database connection pool
    db_pool_min_size: int
    db_pool_max_size: int
    db_command_timeout: int
    db_acquire_timeout: int
    db_pool_slow_acquire_threshold_seconds: float
    db_statement_timeout: int
    db_max_parallel_workers_per_gather: int | None
    db_session_setup_on_acquire: bool
    entity_trgm_similarity_threshold: float
    entity_intrabatch_merge_similarity: float
    entity_merge_min_similarity: float
    model_init_timeout: float

    # Worker configuration (distributed task processing)
    worker_enabled: bool
    worker_id: str | None
    worker_poll_interval_ms: int
    worker_max_retries: int
    worker_task_retry_backoff_seconds: int
    worker_http_port: int
    worker_max_slots: int
    worker_shutdown_drain_seconds: float
    worker_slot_reservations: dict[str, int]
    worker_consolidation_bank_priority: dict[str, int]
    operation_retention_days: int
    operation_cleanup_batch_size: int
    retain_max_concurrent: int
    retain_subbatch_concurrency: int
    retain_store_max_concurrent: int
    retain_wall_timeout: int
    consolidation_wall_timeout: int

    # Reflect agent settings
    reflect_max_iterations: int
    reflect_use_decision_model: bool
    mental_model_refresh_use_decision_model: bool
    mental_model_delta_use_decision_model: bool
    mental_model_delta_gate_max_memories: int
    reflect_max_context_tokens: int
    reflect_wall_timeout: int
    reflect_max_completion_tokens: int | None

    # OpenTelemetry tracing configuration
    otel_traces_enabled: bool
    otel_exporter_otlp_endpoint: str | None
    otel_exporter_otlp_headers: str | None
    # None when unset, so a caller can tell "operator chose a name" from "nobody said".
    # The API default is applied at the point of use (see tracing.initialize_tracing_from_config),
    # which is also where a per-process default like "hindsight-worker" gets its chance.
    otel_service_name: str | None
    otel_deployment_environment: str
    metrics_include_bank_id: bool
    metrics_backlog_enabled: bool
    metrics_include_tenant: bool

    # Runtime-stall observability (static, server-level only)
    loop_watchdog_enabled: bool
    loop_watchdog_stall_threshold_ms: int
    loop_watchdog_poll_interval_ms: int
    db_acquire_warn_threshold_ms: int

    # Audit log configuration
    # audit_log_enabled is hierarchical (env -> tenant -> bank): a deployment can
    # audit some banks and not others. The actions allowlist and retention window
    # stay static (server-level): retention is a global sweep with no bank scope.
    audit_log_enabled: bool  # Whether audit logging is on (overridable per bank)
    audit_log_actions: list[str]  # Allowlist of action types (empty = all)
    audit_log_retention_days: int  # -1 = keep forever, >0 = delete after N days

    # Retain reliability configuration (static - server-level only)
    # When True, a retain operation that accumulated any fact-extraction errors is
    # marked 'failed' instead of 'completed', surfacing silent fact loss to clients.
    fail_on_extraction_errors: bool

    # LLM request tracing configuration (static - server-level only)
    llm_trace_enabled: bool  # Master switch for per-bank LLM request tracing
    llm_trace_scopes: list[str]  # Allowlist of call scopes to trace (empty = all)
    llm_trace_exclude_scopes: list[str]  # Call scopes never traced; wins over the allowlist
    llm_trace_retention_days: int  # -1 = keep forever, >0 = delete after N days
    llm_trace_max_chars: int  # Truncate stored input/output beyond this many chars
    llm_trace_delete_with_document: bool  # Deleting a document also deletes the trace rows that quote it

    # Background maintenance configuration (static - server-level only)
    # Interval for the periodic sweep that re-schedules consolidation for banks with
    # eligible-but-unscheduled facts. 0 = disabled.
    consolidation_reconcile_interval_seconds: int
    # How often the maintenance loop checks for cron-scheduled mental models due for
    # refresh (the per-model schedule lives in the mental model trigger). 0 = disabled.
    mental_model_refresh_tick_seconds: int
    # Rows a (bank, fact_type) needs before it gets its own partial vector index.
    # 0 (default) = threshold off: indexes are created with the bank, as they were
    # before the threshold existed, and no maintenance operation runs.
    vector_index_min_rows: int
    # Shortest gap between two vector_index_maintenance operations for one bank.
    # Unused while vector_index_min_rows is 0.
    vector_index_maintenance_min_interval_seconds: int

    # Webhook configuration (static - server-level only, not per-bank)
    webhook_url: str | None  # Global webhook URL (None = disabled)
    webhook_secret: str | None  # HMAC signing secret (None = unsigned)
    webhook_event_types: list[str]  # Event types to deliver globally

    # Defaulted fields (source-compatible additions — existing direct constructor callers keep working).
    # Keep at the end of the dataclass; Python forbids non-default fields after default fields.
    embeddings_openai_batch_size: int = DEFAULT_EMBEDDINGS_OPENAI_BATCH_SIZE
    embeddings_tei_batch_size: int = DEFAULT_EMBEDDINGS_TEI_BATCH_SIZE
    embeddings_max_concurrent_requests: int = DEFAULT_EMBEDDINGS_MAX_CONCURRENT_REQUESTS
    embeddings_gemini_batch_size: int = DEFAULT_EMBEDDINGS_GEMINI_BATCH_SIZE
    embeddings_openai_dimensions: int | None = None
    embeddings_openai_extra_body: dict | None = None
    embeddings_query_prefix: str = DEFAULT_EMBEDDINGS_QUERY_PREFIX
    embeddings_passage_prefix: str = DEFAULT_EMBEDDINGS_PASSAGE_PREFIX
    embeddings_zeroentropy_api_key: str | None = None
    embeddings_zeroentropy_model: str = DEFAULT_EMBEDDINGS_ZEROENTROPY_MODEL
    embeddings_zeroentropy_base_url: str = DEFAULT_ZEROENTROPY_BASE_URL
    embeddings_zeroentropy_dimensions: int = DEFAULT_EMBEDDINGS_ZEROENTROPY_DIMENSIONS
    embeddings_zeroentropy_encoding_format: str = DEFAULT_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT
    embeddings_zeroentropy_batch_size: int = DEFAULT_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE
    embeddings_zeroentropy_latency: str | None = DEFAULT_EMBEDDINGS_ZEROENTROPY_LATENCY
    # hindsight: None falls back to the key `hindsight-admin cloud login` saved.
    embeddings_hindsight_api_key: str | None = None
    # Per-side embeddings configs (see EMBEDDINGS_SIDE_QUERY). None means the side uses the
    # main embeddings config above. Static: a vector space is a deployment-wide choice.
    query_embeddings: "HindsightConfig | None" = None
    passage_embeddings: "HindsightConfig | None" = None
    reranker_hindsight_api_key: str | None = None
    embeddings_nvidia_api_key: str | None = None
    embeddings_nvidia_model: str = DEFAULT_EMBEDDINGS_NVIDIA_MODEL
    embeddings_nvidia_base_url: str = DEFAULT_EMBEDDINGS_NVIDIA_BASE_URL
    embeddings_nvidia_dimensions: int = DEFAULT_EMBEDDINGS_NVIDIA_DIMENSIONS
    embeddings_nvidia_batch_size: int = DEFAULT_EMBEDDINGS_NVIDIA_BATCH_SIZE
    file_parser_markitdown_ocr_enabled: bool = DEFAULT_FILE_PARSER_MARKITDOWN_OCR_ENABLED
    file_parser_markitdown_ocr_api_key: str | None = None
    file_parser_markitdown_ocr_base_url: str | None = None
    file_parser_markitdown_ocr_model: str | None = None
    file_parser_markitdown_ocr_prompt: str = DEFAULT_FILE_PARSER_MARKITDOWN_OCR_PROMPT
    file_parser_markitdown_ocr_default_headers: dict | None = None

    # Multi-LLM chains (static, server-level). Index 0 of each chain is the
    # corresponding unindexed/base LLM config above; these hold the extra indexed
    # members and the routing strategy. Per-op members fall back to the global
    # members when unset (see MemoryEngine._build_llm). Credential fields (members
    # embed api_keys/base_urls).
    llm_members: list[LLMMemberConfig] = field(default_factory=list)
    llm_strategy: LLMStrategyConfig | None = None
    retain_llm_members: list[LLMMemberConfig] = field(default_factory=list)
    retain_llm_strategy: LLMStrategyConfig | None = None
    reflect_llm_members: list[LLMMemberConfig] = field(default_factory=list)
    reflect_llm_strategy: LLMStrategyConfig | None = None
    consolidation_llm_members: list[LLMMemberConfig] = field(default_factory=list)
    consolidation_llm_strategy: LLMStrategyConfig | None = None
    mental_model_refresh_llm_members: list[LLMMemberConfig] = field(default_factory=list)
    mental_model_refresh_llm_strategy: LLMStrategyConfig | None = None

    # Reranker failover chain (static, server-level). Index 0 is the unindexed
    # reranker config above; these are the extra HINDSIGHT_API_RERANKER_<n>_*
    # members tried, in order, when a member fails. Credential field (members
    # embed api_keys/base_urls).
    reranker_members: list[RerankerMemberConfig] = field(default_factory=list)
    bm25_max_query_terms: int = DEFAULT_BM25_MAX_QUERY_TERMS
    bm25_selective_terms: bool = DEFAULT_BM25_SELECTIVE_TERMS
    text_search_extension_native_max_term_doc_freq: float = DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ

    # Webhook SSRF hardening (static, server-level only — deliberately NOT
    # per-bank configurable: a tenant must not be able to re-open the private
    # ranges or turn response-body exfiltration back on for itself).
    webhook_allowed_hosts: list[str] = field(default_factory=list)
    webhook_expose_response_body: bool = DEFAULT_WEBHOOK_EXPOSE_RESPONSE_BODY

    # Headers forwarded to extensions via RequestContext.extra_headers (static,
    # server-level only — deliberately NOT per-bank configurable: a tenant must
    # not be able to widen the set of request headers its own extension code
    # sees). Stored lower-cased; empty means no header is ever forwarded.
    extension_passthrough_headers: list[str] = field(default_factory=list)

    # Background maintenance cadences (static, server-level only). Each sweep's
    # discovery is one cross-tenant round-trip that probes every schema holding
    # the relevant table, so its cost scales with tenant count and the cadence is
    # the lever a large deployment tunes. 0 disables the job.
    retention_sweep_interval_seconds: int = DEFAULT_RETENTION_SWEEP_INTERVAL_SECONDS
    operation_cleanup_interval_seconds: int = DEFAULT_OPERATION_CLEANUP_INTERVAL_SECONDS
    attachment_sweep_interval_seconds: int = DEFAULT_ATTACHMENT_SWEEP_INTERVAL_SECONDS
    maintenance_start_jitter_seconds: int = DEFAULT_MAINTENANCE_START_JITTER_SECONDS

    # Retry/backoff applied to remote embedding API calls (see engine/remote_retry.py's RetryPolicy).
    embeddings_max_retries: int = DEFAULT_EMBEDDINGS_MAX_RETRIES
    embeddings_initial_backoff: float = DEFAULT_EMBEDDINGS_INITIAL_BACKOFF
    embeddings_max_backoff: float = DEFAULT_EMBEDDINGS_MAX_BACKOFF
    embeddings_retry_budget: float = DEFAULT_EMBEDDINGS_RETRY_BUDGET

    # Retry/backoff applied to remote reranker API calls (see engine/remote_retry.py's RetryPolicy).
    reranker_max_retries: int = DEFAULT_RERANKER_MAX_RETRIES
    reranker_initial_backoff: float = DEFAULT_RERANKER_INITIAL_BACKOFF
    reranker_max_backoff: float = DEFAULT_RERANKER_MAX_BACKOFF
    reranker_retry_budget: float = DEFAULT_RERANKER_RETRY_BUDGET

    # Decision model: the global setup, then per-operation overrides (None = use the global
    # value). Read through decision_model_config(), never field by field.
    decision_model_provider: str = DEFAULT_DECISION_MODEL_PROVIDER
    decision_model_api_key: str | None = None
    decision_model_model: str | None = None
    decision_model_base_url: str | None = None
    decision_model_timeout: float = DEFAULT_DECISION_MODEL_TIMEOUT
    decision_model_max_concurrent: int = DEFAULT_DECISION_MODEL_MAX_CONCURRENT
    # None: the provider's default (DecisionModelConfig.max_request_tokens holds the resolved value).
    decision_model_max_request_tokens: int | None = None
    #: Whether the decision model is shown pictures (reflect's knowledge-bank pictures, when it
    #: asks "is this enough?"). Server-wide, for the System One providers only.
    decision_model_vision: bool = DEFAULT_DECISION_MODEL_VISION
    decision_model_tokenizer: str | None = None
    recall_decision_model_provider: str | None = None
    recall_decision_model_api_key: str | None = None
    recall_decision_model_model: str | None = None
    recall_decision_model_base_url: str | None = None
    # Recall defaults for a request that omits them, per bank: the decision reranker drops the
    # candidates it judges no help (prune), and the ones repeating a better-ranked one (dedup).
    recall_decision_model_prune: bool = DEFAULT_RECALL_DECISION_MODEL_PRUNE
    recall_decision_model_dedup: bool = DEFAULT_RECALL_DECISION_MODEL_DEDUP
    # Server-wide (one reranker serves every bank): when the decision model fails a recall's
    # ranking, rank it with the configured HINDSIGHT_API_RERANKER_* chain instead.
    recall_decision_model_fallback: bool = DEFAULT_RECALL_DECISION_MODEL_FALLBACK
    reflect_decision_model_provider: str | None = None
    reflect_decision_model_api_key: str | None = None
    reflect_decision_model_model: str | None = None
    reflect_decision_model_base_url: str | None = None
    consolidation_decision_model_provider: str | None = None
    consolidation_decision_model_api_key: str | None = None
    consolidation_decision_model_model: str | None = None
    consolidation_decision_model_base_url: str | None = None
    # Knowledge banks (static, server-level: one embedding space per server)
    kb_embeddings_provider: str = DEFAULT_KB_EMBEDDINGS_PROVIDER
    kb_embeddings_model: str | None = None  # None: the provider's default
    kb_embeddings_api_key: str | None = None
    kb_embeddings_dimensions: int | None = None  # None: the model's native size
    kb_embeddings_base_url: str | None = None  # openai provider: the server's /v1 URL
    kb_embeddings_modalities: str = "text,image"  # openai provider: what the remote model embeds
    kb_embeddings_device: str | None = None  # None: auto (cuda, mps, cpu)
    kb_embeddings_batch_size: int = DEFAULT_KB_EMBEDDINGS_BATCH_SIZE
    kb_embeddings_max_in_flight: int = DEFAULT_KB_EMBEDDINGS_MAX_IN_FLIGHT
    kb_reranker_url: str | None = None
    kb_reranker_api_key: str | None = None
    kb_reranker_model: str | None = None
    kb_reranker_max_tokens: int = DEFAULT_KB_RERANKER_MAX_TOKENS
    # The encoding the reranker counts its window in; None: HINDSIGHT_API_TOKENIZER_ENCODING.
    kb_reranker_tokenizer: str | None = None
    # Send image and PDF page hits as pictures (with their text); off: by their text only, for a
    # reranker that reads no images.
    kb_reranker_images: bool = True
    # Also send the picture of a search by an image as the rerank query (an image object, not a string);
    # needs kb_reranker_images. Off: the query goes as its text, and a search with no text is not reranked.
    kb_reranker_query_images: bool = False
    # What a search that leaves enable_reranking unset gets; false: only an explicit true reranks.
    kb_enable_reranking: bool = True
    kb_disabled_media_types: frozenset[str] = frozenset()
    #: The "text" knowledge provider's own embeddings config (HINDSIGHT_API_KB_TEXT_EMBEDDINGS_*),
    #: or None to use the memory banks' embedder.
    kb_text_embeddings: "HindsightConfig | None" = None
    kb_image_tokens: int = DEFAULT_KB_IMAGE_TOKENS
    kb_max_file_mb: int = DEFAULT_KB_MAX_FILE_MB
    #: Per media type, in place of kb_max_file_mb (server-only, like it: a bank cannot raise either).
    kb_max_file_mb_by_media_type: dict[str, int] = field(default_factory=dict)
    kb_max_image_megapixels: int = DEFAULT_KB_MAX_IMAGE_MEGAPIXELS
    kb_worker_memory_mb: int = DEFAULT_KB_WORKER_MEMORY_MB
    kb_max_media_seconds: int = DEFAULT_KB_MAX_MEDIA_SECONDS
    kb_max_video_work_seconds: int = DEFAULT_KB_MAX_VIDEO_WORK_SECONDS
    kb_max_pdf_pages: int = DEFAULT_KB_MAX_PDF_PAGES
    kb_audio_window_seconds: int = DEFAULT_KB_AUDIO_WINDOW_SECONDS
    kb_video_window_seconds: int = DEFAULT_KB_VIDEO_WINDOW_SECONDS
    kb_media_overlap_seconds: int = DEFAULT_KB_MEDIA_OVERLAP_SECONDS
    kb_pdf_page_pixels: int = DEFAULT_KB_PDF_PAGE_PIXELS
    kb_pdf_text_weight: float = DEFAULT_KB_PDF_TEXT_WEIGHT
    kb_pdf_bands: bool = DEFAULT_KB_PDF_BANDS
    kb_keyword_weight: float = DEFAULT_KB_KEYWORD_WEIGHT
    kb_text_passage_tokens: int = DEFAULT_KB_TEXT_PASSAGE_TOKENS
    kb_ingest_child_bytes: int = DEFAULT_KB_INGEST_CHILD_BYTES
    kb_ingest_memory_budget_mb: int = DEFAULT_KB_INGEST_MEMORY_BUDGET_MB
    kb_store_extension: str | None = None
    kb_ingest_strategies: dict | None = None
    kb_ingest_default_strategy: str | None = None
    # Per bank: the knowledge banks a memory bank's reflect reads, as the authority
    knowledge_banks: list[str] | None = None
    # How reflect searches those knowledge banks (see DEFAULT_REFLECT_KB_SEARCH_*). Media types and
    # tags are per bank; the pictures are the server's: what a model is shown costs the operator.
    reflect_kb_search_media_types: list[str] | None = DEFAULT_REFLECT_KB_SEARCH_MEDIA_TYPES
    reflect_kb_search_apply_tags: bool = DEFAULT_REFLECT_KB_SEARCH_APPLY_TAGS
    reflect_kb_search_images: bool = DEFAULT_REFLECT_KB_SEARCH_IMAGES
    reflect_kb_search_max_images: int = DEFAULT_REFLECT_KB_SEARCH_MAX_IMAGES
    reflect_kb_search_budget: str = DEFAULT_REFLECT_KB_SEARCH_BUDGET
    # Per bank: the instructions an MCP client receives in the initialize response (None = none)
    mcp_server_instructions: str | None = DEFAULT_MCP_SERVER_INSTRUCTIONS

    # Class-level sets for configuration categorization

    # CREDENTIAL_FIELDS: Never exposed via API, never configurable per-tenant/bank
    _CREDENTIAL_FIELDS = {
        # API Keys
        "llm_api_key",
        "retain_llm_api_key",
        "vlm_api_key",
        "reflect_llm_api_key",
        "consolidation_llm_api_key",
        "mental_model_refresh_llm_api_key",
        # LiteLLM Router chains — entries embed api_keys and base_urls
        "llm_litellmrouter_config",
        "retain_llm_litellmrouter_config",
        "reflect_llm_litellmrouter_config",
        "consolidation_llm_litellmrouter_config",
        "mental_model_refresh_llm_litellmrouter_config",
        # Multi-LLM chains — members embed api_keys and base_urls
        "llm_members",
        "retain_llm_members",
        "reflect_llm_members",
        "consolidation_llm_members",
        "mental_model_refresh_llm_members",
        # Reranker failover chain — members embed api_keys and base_urls
        "reranker_members",
        # Base URLs (could expose infrastructure)
        "llm_base_url",
        "retain_llm_base_url",
        "vlm_base_url",
        "reflect_llm_base_url",
        "consolidation_llm_base_url",
        "mental_model_refresh_llm_base_url",
        "embeddings_tei_base_url",
        "reranker_tei_base_url",
        "reranker_cohere_base_url",
        "reranker_openrouter_base_url",
        "embeddings_zeroentropy_base_url",
        "embeddings_nvidia_base_url",
        "reranker_zeroentropy_base_url",
        "reranker_siliconflow_base_url",
        "reranker_nvidia_base_url",
        "reranker_typesafe_base_url",
        # Service Account Keys
        "llm_vertexai_service_account_key",
        "embeddings_vertexai_service_account_key",
        "reranker_google_service_account_key",
        # Embeddings API keys
        "embeddings_gemini_api_key",
        "embeddings_openai_api_key",
        "embeddings_zeroentropy_api_key",
        "embeddings_nvidia_api_key",
        "embeddings_hindsight_api_key",
        "reranker_hindsight_api_key",
        # File storage credentials
        "file_storage_s3_access_key_id",
        "file_storage_s3_secret_access_key",
        "file_storage_gcs_service_account_key",
        "file_storage_azure_account_key",
        # File parser credentials
        "file_parser_markitdown_ocr_api_key",
        "file_parser_markitdown_ocr_base_url",
        "file_parser_iris_token",
        "file_parser_llama_parse_api_key",
        # Legacy MCP bearer token, checked ahead of the tenant extension's own auth.
        "mcp_auth_token",
        # xai-oauth: the client id and the token-store path both describe how this
        # deployment authenticates, and the store path points at a file holding a grant.
        "xai_oauth_client_id",
        "xai_oauth_token_path",
        "xai_oauth_base_url",
        # Decision model keys and endpoints, global and per operation
        "decision_model_api_key",
        "decision_model_base_url",
        "recall_decision_model_api_key",
        "recall_decision_model_base_url",
        "reflect_decision_model_api_key",
        "reflect_decision_model_base_url",
        "consolidation_decision_model_api_key",
        "consolidation_decision_model_base_url",
        # Knowledge-bank reranker key and endpoint
        "kb_reranker_api_key",
        "kb_reranker_url",
        # chatgpt: points at a directory holding an OAuth grant.
        "llm_chatgpt_home",
        # claude-code: a settings file whose apiKeyHelper mints the auth key.
        "llm_claude_code_settings",
    }

    # CONFIGURABLE_FIELDS: Safe behavioral settings that can be customized per-tenant/bank
    # These fields are manually tagged as safe to expose and modify.
    # Excludes credentials, infrastructure config, provider/model selection, and performance tuning.
    _CONFIGURABLE_FIELDS = {
        # MCP tool access control
        "mcp_enabled_tools",
        # Instructions sent to MCP clients when they connect to the bank
        "mcp_server_instructions",
        # Audit logging on/off, per bank. The actions allowlist and retention
        # window remain server-level and are deliberately not configurable.
        "audit_log_enabled",
        # Persist raw source text (documents.original_text / chunks.chunk_text).
        # Per-bank so a data-minimizing bank can keep only derived facts while
        # others retain the raw source for expansion/re-extraction.
        "store_document_text",
        # The zone a retain timestamp with no UTC offset is read in. Per bank, since
        # one server can hold banks for users in different zones.
        "default_timezone",
        # Retention settings (behavioral)
        "retain_chunk_size",
        "retain_structured_chunk_size",
        "retain_extraction_mode",
        "retain_mission",
        "retain_custom_instructions",
        "retain_default_strategy",
        "retain_strategies",
        "retain_chunk_batch_size",
        # How many images one extraction chunk may carry. Shapes extraction the
        # same way retain_chunk_size does, so a bank ingesting screenshot-heavy
        # documents can tune it.
        "retain_max_attachments_per_chunk",
        # Entity labels (controlled vocabulary for entity classification)
        "entity_labels",
        "entities_allow_free_form",
        # Recall pipeline stages
        "enable_text_search",
        "enable_temporal_retrieval",
        "enable_graph_retrieval",
        "enable_reranking",
        # Consolidation settings
        "enable_observations",
        "enable_auto_consolidation",
        "consolidation_use_decision_model",
        "consolidation_llm_batch_size",
        "consolidation_llm_parallelism",
        "consolidation_max_memories_per_round",
        "consolidation_source_facts_max_tokens",
        "consolidation_source_facts_max_tokens_per_observation",
        "observations_mission",
        "max_observations_per_scope",
        "observation_scope_limits",
        "default_observation_scopes",
        "consolidation_strategies",
        # Mental model settings
        "mental_model_min_refresh_interval_seconds",
        "page_default_trigger",
        # Reflect settings
        "reflect_mission",
        "reflect_use_decision_model",
        "mental_model_refresh_use_decision_model",
        "mental_model_delta_use_decision_model",
        "reflect_source_facts_max_tokens",
        "reflect_default_options",
        # Recall settings (used by internal recall, e.g. mental model refresh)
        "recall_include_chunks",
        "recall_prefer_observations",
        "recall_decision_model_prune",
        "recall_decision_model_dedup",
        "recall_max_tokens",
        "recall_chunks_max_tokens",
        # Recall budget mapping (Budget enum -> thinking_budget integer)
        "recall_budget_function",
        "recall_budget_fixed_low",
        "recall_budget_fixed_mid",
        "recall_budget_fixed_high",
        "recall_budget_adaptive_low",
        "recall_budget_adaptive_mid",
        "recall_budget_adaptive_high",
        "recall_budget_min",
        "recall_budget_max",
        # Disposition settings
        "disposition_skepticism",
        "disposition_literalism",
        "disposition_empathy",
        # Gemini safety settings (controls content filtering for Gemini/VertexAI providers)
        "llm_gemini_safety_settings",
        # Memory Defense policy (validated against DefensePolicy schema on write)
        "memory_defense",
        # Knowledge banks a memory bank reads as authoritative documents
        "knowledge_banks",
        "reflect_kb_search_media_types",
        "reflect_kb_search_apply_tags",
    }

    @property
    def entity_trgm_probe_threshold(self) -> float:
        """The pg_trgm threshold the entity probe actually runs at: never below the merge floor,
        since a candidate under it can never be merged and would only cost work (#5367)."""
        return max(self.entity_trgm_similarity_threshold, self.entity_merge_min_similarity)

    @property
    def file_conversion_max_batch_size_bytes(self) -> int:
        """Get maximum total batch size in bytes."""
        return self.file_conversion_max_batch_size_mb * 1024 * 1024

    @property
    def retain_attachment_max_size_bytes(self) -> int:
        """Maximum decoded size of a single inline retain image, in bytes."""
        return self.retain_attachment_max_size_mb * 1024 * 1024

    def reranker_chain(self) -> list[RerankerMemberConfig]:
        """The reranker failover chain: the primary (index 0) plus indexed members.

        The primary mirrors the unindexed ``reranker_*`` fields, so it keeps their
        shared-key fallbacks (``HINDSIGHT_API_COHERE_API_KEY``,
        ``HINDSIGHT_API_LLM_VERTEXAI_PROJECT_ID``, ...). Indexed members do not —
        see :class:`RerankerMemberConfig`. A chain of length 1 means no fallback is
        configured, which is the default.
        """
        primary = RerankerMemberConfig(
            index=0,
            provider=self.reranker_provider,
            max_tokens_per_candidate=self.reranker_max_tokens_per_candidate,
            local_model=self.reranker_local_model,
            local_force_cpu=self.reranker_local_force_cpu,
            local_max_concurrent=self.reranker_local_max_concurrent,
            local_trust_remote_code=self.reranker_local_trust_remote_code,
            local_fp16=self.reranker_local_fp16,
            local_bucket_batching=self.reranker_local_bucket_batching,
            local_batch_size=self.reranker_local_batch_size,
            local_timeout=self.reranker_local_timeout,
            tei_url=self.reranker_tei_url,
            tei_batch_size=self.reranker_tei_batch_size,
            tei_max_concurrent=self.reranker_tei_max_concurrent,
            tei_http_timeout=self.reranker_tei_http_timeout,
            cohere_api_key=self.reranker_cohere_api_key,
            cohere_model=self.reranker_cohere_model,
            cohere_base_url=self.reranker_cohere_base_url,
            cohere_timeout=self.reranker_cohere_timeout,
            cohere_max_concurrent=self.reranker_cohere_max_concurrent,
            openrouter_api_key=self.reranker_openrouter_api_key,
            openrouter_model=self.reranker_openrouter_model,
            openrouter_base_url=self.reranker_openrouter_base_url,
            openrouter_timeout=self.reranker_openrouter_timeout,
            # flashrank has no HindsightConfig fields — it is read from the env directly
            flashrank_model=os.environ.get(ENV_RERANKER_FLASHRANK_MODEL, DEFAULT_RERANKER_FLASHRANK_MODEL),
            flashrank_cache_dir=os.environ.get(ENV_RERANKER_FLASHRANK_CACHE_DIR, DEFAULT_RERANKER_FLASHRANK_CACHE_DIR),
            flashrank_cpu_mem_arena=os.environ.get(
                ENV_RERANKER_FLASHRANK_CPU_MEM_ARENA, str(DEFAULT_RERANKER_FLASHRANK_CPU_MEM_ARENA)
            ).lower()
            in ("true", "1", "yes"),
            # Tolerate a set-but-empty value the way _member_int does — an unset
            # `VAR=` in a compose/env file must fall back, not fail config load.
            flashrank_batch_size=int(
                os.environ.get(ENV_RERANKER_FLASHRANK_BATCH_SIZE, "").strip() or DEFAULT_RERANKER_FLASHRANK_BATCH_SIZE
            ),
            # onnx, like flashrank, has no HindsightConfig fields — read from the env directly
            onnx=OnnxRerankerConfig.from_env("HINDSIGHT_API_RERANKER_"),
            litellm_api_base=self.reranker_litellm_api_base,
            litellm_api_key=self.reranker_litellm_api_key,
            litellm_model=self.reranker_litellm_model,
            litellm_timeout=self.reranker_litellm_timeout,
            litellm_sdk_api_key=self.reranker_litellm_sdk_api_key,
            litellm_sdk_model=self.reranker_litellm_sdk_model,
            litellm_sdk_api_base=self.reranker_litellm_sdk_api_base,
            litellm_sdk_timeout=self.reranker_litellm_sdk_timeout,
            zeroentropy_api_key=self.reranker_zeroentropy_api_key,
            zeroentropy_model=self.reranker_zeroentropy_model,
            zeroentropy_base_url=self.reranker_zeroentropy_base_url,
            zeroentropy_timeout=self.reranker_zeroentropy_timeout,
            siliconflow_api_key=self.reranker_siliconflow_api_key,
            siliconflow_model=self.reranker_siliconflow_model,
            siliconflow_base_url=self.reranker_siliconflow_base_url,
            siliconflow_timeout=self.reranker_siliconflow_timeout,
            nvidia_api_key=self.reranker_nvidia_api_key,
            nvidia_model=self.reranker_nvidia_model,
            nvidia_base_url=self.reranker_nvidia_base_url,
            nvidia_timeout=self.reranker_nvidia_timeout,
            nvidia_batch_size=self.reranker_nvidia_batch_size,
            nvidia_max_concurrent=self.reranker_nvidia_max_concurrent,
            typesafe_api_key=self.reranker_typesafe_api_key,
            hindsight_api_key=self.reranker_hindsight_api_key,
            typesafe_model=self.reranker_typesafe_model,
            typesafe_base_url=self.reranker_typesafe_base_url,
            typesafe_timeout=self.reranker_typesafe_timeout,
            typesafe_max_concurrent=self.reranker_typesafe_max_concurrent,
            typesafe_prune_candidates=self.reranker_typesafe_prune_candidates,
            alibaba_api_key=self.reranker_alibaba_api_key,
            alibaba_model=self.reranker_alibaba_model,
            alibaba_timeout=self.reranker_alibaba_timeout,
            google_model=self.reranker_google_model,
            google_project_id=self.reranker_google_project_id,
            google_service_account_key=self.reranker_google_service_account_key,
            google_timeout=self.reranker_google_timeout,
        )
        return [primary, *self.reranker_members]

    @classmethod
    def get_configurable_fields(cls) -> set[str]:
        """
        Get set of field names that are configurable per-tenant/bank via API.

        Configurable fields are manually tagged behavioral settings that are safe
        to expose and modify (e.g., retain_chunk_size, custom_instructions).
        Excludes credentials, infrastructure config, and provider/model selection.

        Returns:
            Set of configurable field names
        """
        return cls._CONFIGURABLE_FIELDS.copy()

    @classmethod
    def get_credential_fields(cls) -> set[str]:
        """
        Get set of field names that are credentials (NEVER exposed via API).

        Credential fields include API keys, base URLs, and service account keys.
        These must never be returned in API responses or accepted in updates.

        Returns:
            Set of credential field names
        """
        return cls._CREDENTIAL_FIELDS.copy()

    @classmethod
    def get_hierarchical_fields(cls) -> set[str]:
        """
        DEPRECATED: Use get_configurable_fields() instead.

        Kept for backward compatibility during migration.
        """
        return cls.get_configurable_fields()

    @classmethod
    def get_static_fields(cls) -> set[str]:
        """
        Get set of field names that are static (server-level only).

        Static fields are infrastructure-level settings that cannot vary
        per tenant or bank. These include database config, API port, worker settings, etc.
        Also includes credential fields which are never configurable.

        Returns:
            Set of static field names
        """
        # Get all field names from dataclass
        all_fields = {f.name for f in fields(cls)}
        # Static fields = all fields - configurable fields
        return all_fields - cls._CONFIGURABLE_FIELDS

    def validate(self) -> None:
        """Validate configuration values and raise errors for invalid combinations."""
        for operation in DECISION_MODEL_OPERATIONS:
            self.decision_model_config(operation)  # raises on an unknown provider or a missing key
        if self.kb_reranker_url and not self.kb_reranker_model:
            raise ValueError(f"{ENV_KB_RERANKER_MODEL} is required when {ENV_KB_RERANKER_URL} is set")
        # Validate vector_extension
        validate_extension(self.vector_extension)

        if self.ann_iterative_scan and self.ann_max_scan_tuples < 1:
            raise ValueError(
                f"Invalid ann_max_scan_tuples: {self.ann_max_scan_tuples}. Must be >= 1 when "
                f"iterative ANN scans are enabled (set {ENV_ANN_ITERATIVE_SCAN}=false to disable them)"
            )

        # pg_trgm requires the similarity threshold in (0, 1]. Fail fast here
        # rather than let an out-of-range value raise on every pool connection's
        # setup (which would leave the API unable to serve any request).
        if not (0.0 < self.entity_trgm_similarity_threshold <= 1.0):
            raise ValueError(
                f"Invalid entity_trgm_similarity_threshold: {self.entity_trgm_similarity_threshold}. "
                "Must be greater than 0 and at most 1."
            )
        if not (0.0 <= self.recency_alpha <= 1.0):
            raise ValueError(f"Invalid recency_alpha: {self.recency_alpha}. Must be between 0 and 1.")
        if not (0.0 < self.entity_intrabatch_merge_similarity <= 1.0):
            raise ValueError(
                f"Invalid entity_intrabatch_merge_similarity: {self.entity_intrabatch_merge_similarity}. "
                "Must be greater than 0 and at most 1."
            )
        if not (0.0 < self.entity_merge_min_similarity <= 1.0):
            raise ValueError(
                f"Invalid entity_merge_min_similarity: {self.entity_merge_min_similarity}. "
                "Must be greater than 0 and at most 1."
            )

        # Validate text_search_extension
        if self.text_search_extension not in VALID_TEXT_SEARCH_EXTENSIONS:
            raise ValueError(
                f"Invalid text_search_extension: {self.text_search_extension}. "
                f"Must be one of: {', '.join(VALID_TEXT_SEARCH_EXTENSIONS)}"
            )

        # Validate text_search_extension_native_language as a PG identifier.
        # Embedded directly into raw SQL via to_tsvector('<lang>', ...), so we
        # reject anything that isn't a plain identifier to prevent injection.
        # Intentionally permissive about which dictionaries exist — users may
        # install custom ones like zhparser; we only check shape here. PG
        # raises a clear error at query time if the dictionary is missing.
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", self.text_search_extension_native_language):
            raise ValueError(
                f"Invalid text_search_extension_native_language: "
                f"{self.text_search_extension_native_language!r}. Must be a valid PostgreSQL identifier "
                f"(letters, digits, underscores; not starting with a digit). Examples: 'english', "
                f"'french', 'simple', 'zhparser'."
            )

        # Validate text_search_extension_pg_search_function_schema as a PG identifier.
        # Embedded directly into raw SQL via <schema>.score(...) etc., so we
        # reject anything that isn't a plain identifier to prevent injection.
        # Empty/whitespace values fall back to the default ("paradedb").
        schema = (self.text_search_extension_pg_search_function_schema or "").strip().lower()
        if not schema:
            self.text_search_extension_pg_search_function_schema = (
                DEFAULT_TEXT_SEARCH_EXTENSION_PG_SEARCH_FUNCTION_SCHEMA
            )
        elif not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", schema):
            raise ValueError(
                f"Invalid text_search_extension_pg_search_function_schema: "
                f"{self.text_search_extension_pg_search_function_schema!r}. Must be a valid PostgreSQL identifier "
                f"(letters, digits, underscores; not starting with a digit). Examples: 'paradedb', 'pgsearch'."
            )
        else:
            self.text_search_extension_pg_search_function_schema = schema

        self.text_search_extension_pg_search_tokenizer = normalize_pg_search_tokenizer(
            self.text_search_extension_pg_search_tokenizer
        )

        for field_name in (
            "semantic_min_similarity",
            "graph_seed_min_similarity",
            "temporal_semantic_min_similarity",
            "semantic_link_min_similarity",
            "text_search_extension_native_max_term_doc_freq",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid {field_name}: {value}. Must be between 0.0 and 1.0")

        if self.bm25_max_query_terms < 0:
            raise ValueError(f"Invalid bm25_max_query_terms: {self.bm25_max_query_terms}. Must be >= 0")

        # Validate bedrock_service_tier
        valid_bedrock_tiers = (None, "flex", "priority", "reserved")
        if self.llm_bedrock_service_tier not in valid_bedrock_tiers:
            raise ValueError(
                f"Invalid HINDSIGHT_API_LLM_BEDROCK_SERVICE_TIER: "
                f"{self.llm_bedrock_service_tier!r}. Must be one of: "
                f"{', '.join(t for t in valid_bedrock_tiers if t is not None)}. "
                f"Note: 'standard' is not a valid Bedrock service tier -- use unset for default tier."
            )

        # Validate gemini_service_tier
        self.llm_gemini_service_tier = parse_gemini_service_tier(self.llm_gemini_service_tier)

        # When LLM provider is "none", force chunks-only mode and disable LLM-dependent features
        if self.llm_provider == "none":
            self.retain_extraction_mode = "chunks"
            self.enable_observations = False
            logger.info(
                "LLM provider set to 'none': forcing retain_extraction_mode='chunks', "
                "disabling observations/consolidation. Reflect will return HTTP 400."
            )

        validate_retain_chunking_config(
            self.retain_chunk_size,
            self.retain_structured_chunk_size,
            retain_chunk_size_name="HINDSIGHT_API_RETAIN_CHUNK_SIZE",
            retain_structured_chunk_size_name="HINDSIGHT_API_RETAIN_STRUCTURED_CHUNK_SIZE",
        )

        validate_retain_image_chunking_config(
            self.retain_max_attachments_per_chunk,
            retain_max_attachments_per_chunk_name=ENV_RETAIN_MAX_ATTACHMENTS_PER_CHUNK,
        )

        # The two ingress size caps are static, so they are only ever env-sourced.
        _validate_retain_chunking_int(ENV_RETAIN_ATTACHMENT_MAX_SIZE_MB, self.retain_attachment_max_size_mb)
        _validate_retain_chunking_int(ENV_RETAIN_ATTACHMENT_MAX_COUNT, self.retain_attachment_max_count)

        validate_retain_completion_token_budget(
            llm_provider=self.llm_provider,
            retain_max_completion_tokens=self.retain_max_completion_tokens,
            retain_chunk_size=self.retain_chunk_size,
            retain_llm_model=self.retain_llm_model,
            llm_model=self.llm_model,
            retain_llm_provider=self.retain_llm_provider,
            retain_max_completion_tokens_name="HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS",
            retain_chunk_size_name="HINDSIGHT_API_RETAIN_CHUNK_SIZE",
        )

        # Warn if local ML dependencies are missing when configured.
        # Don't hard-fail here — the actual ImportError fires at model init time
        # with a clear message. This early warning catches it before startup proceeds.
        # The main embeddings provider builds nothing when both sides replace it.
        main_embeddings = self.embeddings_provider
        if self.query_embeddings is not None and self.passage_embeddings is not None:
            main_embeddings = ""
        if main_embeddings == "local" or self.reranker_provider == "local":
            # find_spec, not import: importing sentence_transformers pulls in torch and costs
            # ~15 s, which every process (even `--help`) would pay just to run this check.
            if importlib.util.find_spec("sentence_transformers") is None:
                missing = []
                if main_embeddings == "local":
                    missing.append("embeddings")
                if self.reranker_provider == "local":
                    missing.append("reranker")
                logger.warning(
                    "Local ML provider configured for %s, but 'sentence-transformers' "
                    "is not installed. The API will fail at startup. Either:\n"
                    "  1. Install local ML deps: pip install hindsight-api[local-ml]\n"
                    "  2. Use a remote provider instead:\n"
                    "     HINDSIGHT_API_EMBEDDINGS_PROVIDER=openai (or gemini, tei)\n"
                    "     HINDSIGHT_API_RERANKER_PROVIDER=rrf (or tei)",
                    " and ".join(missing),
                )

        if main_embeddings == "onnx":
            if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("transformers") is None:
                logger.warning(
                    "ONNX embeddings provider configured, but 'onnxruntime' and/or "
                    "'transformers' is not installed. The API will fail at model init time. Either:\n"
                    "  1. Install ONNX deps: pip install hindsight-api-slim[local-onnx]\n"
                    "  2. Use a different embeddings provider, e.g. HINDSIGHT_API_EMBEDDINGS_PROVIDER=local "
                    "or openai"
                )

        # Validate that sum of per-operation slot reservations does not exceed max_slots
        total_reserved = sum(self.worker_slot_reservations.values())
        if total_reserved > self.worker_max_slots:
            reservation_details = ", ".join(f"{k}={v}" for k, v in self.worker_slot_reservations.items() if v > 0)
            raise ValueError(
                f"Sum of per-operation slot reservations ({total_reserved}: {reservation_details}) "
                f"exceeds worker_max_slots ({self.worker_max_slots}). "
                f"Reduce reservations or increase HINDSIGHT_API_WORKER_MAX_SLOTS."
            )

        if self.operation_retention_days < 0:
            raise ValueError(f"{ENV_OPERATION_RETENTION_DAYS} must be >= 0, got {self.operation_retention_days}")
        if self.operation_cleanup_batch_size < 1:
            raise ValueError(
                f"{ENV_OPERATION_CLEANUP_BATCH_SIZE} must be >= 1, got {self.operation_cleanup_batch_size}"
            )

    @classmethod
    def from_env(cls) -> "HindsightConfig":
        """Create configuration from environment variables."""
        config = cls._read_env(os.getenv)
        # Sides first: when both replace the main embeddings config, its provider never
        # embeds anything, and validate() skips its dependency checks.
        config.query_embeddings = cls._embeddings_side_from_env(EMBEDDINGS_SIDE_QUERY)
        config.passage_embeddings = cls._embeddings_side_from_env(EMBEDDINGS_SIDE_PASSAGE)
        config.kb_text_embeddings = cls._embeddings_side_from_env(EMBEDDINGS_SIDE_KB_TEXT)
        config.validate()
        return config

    @classmethod
    def _embeddings_side_from_env(cls, side: str) -> "HindsightConfig | None":
        """The config one embeddings side builds its backend from, or None when the side is unset.

        The whole config is read again with the side's scoped lookup. Only the embeddings
        fields read through ``getenv`` (see ``_read_env``), so everything else matches the
        main config, and a side goes through the same parsers, validation and legacy-key
        fallbacks as the main embeddings config — it cannot drift from it. Validated too, so
        a side switched to `local` or `onnx` gets the missing-dependency check the main
        config would (a shared condition, like a local reranker, may then warn twice).

        A side is on as soon as any of its variables is set, even to an empty string: once
        on, an empty value overrides (clears) the main one, e.g. a prefix for one side only.
        A variable that names no embeddings setting is refused rather than ignored, so a
        typo cannot quietly build a second copy of the main backend.
        """
        prefix = _embeddings_side_env_prefix(side)
        names = [name for name in os.environ if name.startswith(prefix)]
        if not names:
            return None
        unknown = sorted(
            n for n in names if _ENV_EMBEDDINGS_PREFIX + n.removeprefix(prefix) not in _EMBEDDINGS_ENV_NAMES
        )
        if unknown:
            raise ValueError(
                f"Unknown {side.lower()} embeddings variable(s) {', '.join(unknown)}: each must be "
                f"{prefix}<X> for an existing {_ENV_EMBEDDINGS_PREFIX}<X>"
            )
        try:
            side_config = cls._read_env(_scoped_embeddings_getenv(side))
            side_config.validate()
        except ValueError as e:
            # The parsers name the main variable; say which side's override it came from.
            raise ValueError(f"{e} (read for the {side.lower()} embeddings side, {prefix}*)") from e
        return side_config

    @classmethod
    def _read_env(cls, getenv: _Getenv) -> "HindsightConfig":
        """Build the config from the environment; the ``embeddings_*`` fields read through ``getenv``."""
        # Get provider first to determine default model
        llm_provider = os.getenv(ENV_LLM_PROVIDER, DEFAULT_LLM_PROVIDER)
        llm_model = os.getenv(ENV_LLM_MODEL) or _get_default_model_for_provider(llm_provider)

        # Parse per-type worker slot reservations (floors) once.
        worker_slot_reservations = _parse_worker_slot_reservations()

        # Resolved once: the mental-model refresh temperature inherits it when unset.
        llm_temperature_consolidation = _resolve_operation_temperature(
            ENV_LLM_TEMPERATURE_CONSOLIDATION, DEFAULT_LLM_TEMPERATURE_CONSOLIDATION
        )

        config = cls(
            # Database
            # `.lower()` returns a plain `str`; the field declares the two backends it accepts,
            # and an unknown value is rejected by that field rather than here.
            database_backend=cast(
                'Literal["postgresql", "oracle"]',
                os.getenv(ENV_DATABASE_BACKEND, DEFAULT_DATABASE_BACKEND).lower(),
            ),
            database_url=os.getenv(ENV_DATABASE_URL, DEFAULT_DATABASE_URL),
            read_database_url=os.getenv(ENV_READ_DATABASE_URL) or None,
            read_db_pool_min_size=int(os.getenv(ENV_READ_DB_POOL_MIN_SIZE, str(DEFAULT_DB_POOL_MIN_SIZE))),
            read_db_pool_max_size=int(os.getenv(ENV_READ_DB_POOL_MAX_SIZE, str(DEFAULT_DB_POOL_MAX_SIZE))),
            migration_database_url=os.getenv(ENV_MIGRATION_DATABASE_URL) or None,
            database_connect_hook=os.getenv(ENV_DATABASE_CONNECT_HOOK) or None,
            database_schema=os.getenv(ENV_DATABASE_SCHEMA, DEFAULT_DATABASE_SCHEMA),
            vector_extension=os.getenv(ENV_VECTOR_EXTENSION, DEFAULT_VECTOR_EXTENSION).lower(),
            ann_iterative_scan=_parse_boolean_env(ENV_ANN_ITERATIVE_SCAN, DEFAULT_ANN_ITERATIVE_SCAN),
            ann_max_scan_tuples=_parse_non_negative_int(
                ENV_ANN_MAX_SCAN_TUPLES, os.getenv(ENV_ANN_MAX_SCAN_TUPLES), DEFAULT_ANN_MAX_SCAN_TUPLES
            ),
            text_search_extension=os.getenv(ENV_TEXT_SEARCH_EXTENSION, DEFAULT_TEXT_SEARCH_EXTENSION).lower(),
            text_search_extension_native_language=os.getenv(
                ENV_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE,
                DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE,
            ).lower(),
            text_search_extension_pg_search_tokenizer=os.getenv(
                ENV_TEXT_SEARCH_EXTENSION_PG_SEARCH_TOKENIZER,
                DEFAULT_TEXT_SEARCH_EXTENSION_PG_SEARCH_TOKENIZER,
            ),
            text_search_extension_pg_search_function_schema=os.getenv(
                ENV_TEXT_SEARCH_EXTENSION_PG_SEARCH_FUNCTION_SCHEMA,
                DEFAULT_TEXT_SEARCH_EXTENSION_PG_SEARCH_FUNCTION_SCHEMA,
            ),
            query_analyzer=_validate_query_analyzer(os.getenv(ENV_QUERY_ANALYZER, DEFAULT_QUERY_ANALYZER)),
            query_analyzer_languages=(
                [code.strip().lower() for code in raw.split(",") if code.strip()] or None
                if (raw := os.getenv(ENV_QUERY_ANALYZER_LANGUAGES, "").strip())
                else None
            ),
            llm_output_language=(os.getenv(ENV_LLM_OUTPUT_LANGUAGE) or None),
            # LLM
            llm_provider=llm_provider,
            llm_api_key=os.getenv(ENV_LLM_API_KEY),
            llm_model=llm_model,
            llm_base_url=os.getenv(ENV_LLM_BASE_URL) or None,
            llm_max_concurrent=int(os.getenv(ENV_LLM_MAX_CONCURRENT, str(DEFAULT_LLM_MAX_CONCURRENT))),
            llm_max_retries=int(os.getenv(ENV_LLM_MAX_RETRIES, str(DEFAULT_LLM_MAX_RETRIES))),
            llm_initial_backoff=float(os.getenv(ENV_LLM_INITIAL_BACKOFF, str(DEFAULT_LLM_INITIAL_BACKOFF))),
            llm_max_backoff=float(os.getenv(ENV_LLM_MAX_BACKOFF, str(DEFAULT_LLM_MAX_BACKOFF))),
            llm_timeout=float(os.getenv(ENV_LLM_TIMEOUT, str(DEFAULT_LLM_TIMEOUT))),
            llm_connect_timeout=float(os.getenv(ENV_LLM_CONNECT_TIMEOUT, str(DEFAULT_LLM_CONNECT_TIMEOUT))),
            llm_http_log_level=os.getenv(ENV_LLM_HTTP_LOG_LEVEL, DEFAULT_LLM_HTTP_LOG_LEVEL),
            llm_reasoning_effort=os.getenv(ENV_LLM_REASONING_EFFORT) or None,
            llm_groq_service_tier=os.getenv(ENV_LLM_GROQ_SERVICE_TIER, DEFAULT_LLM_GROQ_SERVICE_TIER),
            llm_openai_service_tier=os.getenv(ENV_LLM_OPENAI_SERVICE_TIER, DEFAULT_LLM_OPENAI_SERVICE_TIER),
            llm_bedrock_service_tier=os.getenv(ENV_LLM_BEDROCK_SERVICE_TIER) or None,
            llm_gemini_service_tier=(
                parse_gemini_service_tier(os.getenv(ENV_LLM_GEMINI_SERVICE_TIER) or DEFAULT_LLM_GEMINI_SERVICE_TIER)
                if llm_provider.lower() == "gemini"
                else None
            ),
            llm_extra_body=json.loads(os.getenv(ENV_LLM_EXTRA_BODY, "null")),
            llm_default_headers=json.loads(os.getenv(ENV_LLM_DEFAULT_HEADERS, "null")),
            llm_cache_affinity=os.getenv(ENV_LLM_CACHE_AFFINITY, DEFAULT_LLM_CACHE_AFFINITY) or None,
            llm_strict_schema=os.getenv(ENV_LLM_STRICT_SCHEMA, str(DEFAULT_LLM_STRICT_SCHEMA)).lower() in ("true", "1"),
            llm_strict_schema_retain=_resolve_operation_strict_schema(ENV_LLM_STRICT_SCHEMA_RETAIN),
            llm_strict_schema_reflect=_resolve_operation_strict_schema(ENV_LLM_STRICT_SCHEMA_REFLECT),
            llm_strict_schema_consolidation=_resolve_operation_strict_schema(ENV_LLM_STRICT_SCHEMA_CONSOLIDATION),
            llm_strict_schema_reflect_tool_turns=os.getenv(ENV_LLM_STRICT_SCHEMA_REFLECT, "true").strip().lower()
            in ("true", "1"),
            llm_supports_string_pattern=_parse_boolean_env(
                ENV_LLM_SUPPORTS_STRING_PATTERN,
                DEFAULT_LLM_SUPPORTS_STRING_PATTERN,
            ),
            llm_structured_output_in_prompt=_parse_boolean_env(
                ENV_LLM_STRUCTURED_OUTPUT_IN_PROMPT,
                DEFAULT_LLM_STRUCTURED_OUTPUT_IN_PROMPT,
            ),
            llm_send_bank_as_user=os.getenv(ENV_LLM_SEND_BANK_AS_USER, str(DEFAULT_LLM_SEND_BANK_AS_USER)).lower()
            in ("true", "1"),
            llm_vision=_parse_tristate_bool(ENV_LLM_VISION, os.getenv(ENV_LLM_VISION)),
            vlm_vision=_parse_tristate_bool(ENV_VLM_VISION, os.getenv(ENV_VLM_VISION)),
            reflect_llm_vision=_parse_tristate_bool(ENV_REFLECT_LLM_VISION, os.getenv(ENV_REFLECT_LLM_VISION)),
            llm_litellm_prompt_cache=_parse_tristate_bool(
                ENV_LLM_LITELLM_PROMPT_CACHE, os.getenv(ENV_LLM_LITELLM_PROMPT_CACHE)
            ),
            llm_openai_compatible_json_mode=_parse_tristate_bool(
                ENV_LLM_OPENAI_COMPATIBLE_JSON_MODE, os.getenv(ENV_LLM_OPENAI_COMPATIBLE_JSON_MODE)
            ),
            llm_openai_compatible_enforce_schema=os.getenv(ENV_LLM_OPENAI_COMPATIBLE_ENFORCE_SCHEMA, "false").lower()
            in ("true", "1"),
            retain_llm_openai_compatible_json_mode=_parse_tristate_bool(
                ENV_RETAIN_LLM_OPENAI_COMPATIBLE_JSON_MODE, os.getenv(ENV_RETAIN_LLM_OPENAI_COMPATIBLE_JSON_MODE)
            ),
            llm_ollama_num_ctx=_parse_optional_positive_int(
                ENV_LLM_OLLAMA_NUM_CTX,
                os.getenv(ENV_LLM_OLLAMA_NUM_CTX),
            ),
            llm_temperature_verification=_resolve_operation_temperature(
                ENV_LLM_TEMPERATURE_VERIFICATION, DEFAULT_LLM_TEMPERATURE_VERIFICATION
            ),
            llm_temperature_retain=_resolve_operation_temperature(
                ENV_LLM_TEMPERATURE_RETAIN, DEFAULT_LLM_TEMPERATURE_RETAIN
            ),
            llm_temperature_reflect=_resolve_operation_temperature(
                ENV_LLM_TEMPERATURE_REFLECT, DEFAULT_LLM_TEMPERATURE_REFLECT
            ),
            llm_temperature_consolidation=llm_temperature_consolidation,
            llm_temperature_mental_model_refresh=_resolve_inherited_temperature(
                ENV_LLM_TEMPERATURE_MENTAL_MODEL_REFRESH, llm_temperature_consolidation
            ),
            llm_litellmrouter_config=_parse_llm_router_config(ENV_LLM_LITELLMROUTER_CONFIG),
            # Codex (ChatGPT OAuth) credentials directory
            llm_codex_home=os.getenv(ENV_LLM_CODEX_HOME) or DEFAULT_LLM_CODEX_HOME,
            llm_chatgpt_home=os.getenv(ENV_LLM_CHATGPT_HOME, "").strip() or DEFAULT_LLM_CHATGPT_HOME,
            llm_claude_code_settings=os.getenv(ENV_LLM_CLAUDE_CODE_SETTINGS, "").strip()
            or DEFAULT_LLM_CLAUDE_CODE_SETTINGS,
            # Vertex AI
            llm_vertexai_project_id=os.getenv(ENV_LLM_VERTEXAI_PROJECT_ID) or DEFAULT_LLM_VERTEXAI_PROJECT_ID,
            llm_vertexai_region=os.getenv(ENV_LLM_VERTEXAI_REGION, DEFAULT_LLM_VERTEXAI_REGION),
            llm_vertexai_service_account_key=os.getenv(ENV_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY)
            or DEFAULT_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY,
            # Gemini safety settings (JSON-encoded list of {category, threshold} dicts)
            llm_gemini_safety_settings=json.loads(os.getenv(ENV_LLM_GEMINI_SAFETY_SETTINGS, "null")),
            llm_prompt_cache_enabled=os.getenv(
                ENV_LLM_PROMPT_CACHE_ENABLED, str(DEFAULT_LLM_PROMPT_CACHE_ENABLED)
            ).lower()
            in ("1", "true", "yes", "on"),
            llm_debug_dump_4xx=os.getenv(ENV_LLM_DEBUG_DUMP_4XX, str(DEFAULT_LLM_DEBUG_DUMP_4XX)).lower()
            in ("1", "true", "yes", "on"),
            # Built-in llama.cpp configuration
            llamacpp_model_path=os.getenv(ENV_LLAMACPP_MODEL_PATH) or None,
            llamacpp_gpu_layers=int(os.getenv(ENV_LLAMACPP_GPU_LAYERS, str(DEFAULT_LLAMACPP_GPU_LAYERS))),
            llamacpp_context_size=int(os.getenv(ENV_LLAMACPP_CONTEXT_SIZE, str(DEFAULT_LLAMACPP_CONTEXT_SIZE))),
            llamacpp_chat_format=os.getenv(ENV_LLAMACPP_CHAT_FORMAT) or DEFAULT_LLAMACPP_CHAT_FORMAT,
            llamacpp_no_grammar=os.getenv(ENV_LLAMACPP_NO_GRAMMAR, str(DEFAULT_LLAMACPP_NO_GRAMMAR)).lower()
            in ("true", "1"),
            llamacpp_extra_args=os.getenv(ENV_LLAMACPP_EXTRA_ARGS) or DEFAULT_LLAMACPP_EXTRA_ARGS,
            # Per-operation LLM config (None = use default)
            retain_llm_provider=os.getenv(ENV_RETAIN_LLM_PROVIDER) or None,
            retain_llm_api_key=os.getenv(ENV_RETAIN_LLM_API_KEY) or None,
            retain_llm_model=os.getenv(ENV_RETAIN_LLM_MODEL) or _env_default_model(ENV_RETAIN_LLM_PROVIDER),
            retain_llm_base_url=os.getenv(ENV_RETAIN_LLM_BASE_URL) or None,
            vlm_provider=os.getenv(ENV_VLM_PROVIDER) or None,
            vlm_api_key=os.getenv(ENV_VLM_API_KEY) or None,
            vlm_model=os.getenv(ENV_VLM_MODEL) or _env_default_model(ENV_VLM_PROVIDER),
            vlm_base_url=os.getenv(ENV_VLM_BASE_URL) or None,
            vlm_reasoning_effort=os.getenv(ENV_VLM_REASONING_EFFORT) or None,
            vlm_extra_body=json.loads(os.getenv(ENV_VLM_EXTRA_BODY, "null")),
            vlm_cache_affinity=os.getenv(ENV_VLM_CACHE_AFFINITY) or None,
            vlm_timeout=_env_float(ENV_VLM_TIMEOUT),
            vlm_max_retries=_env_int(ENV_VLM_MAX_RETRIES),
            vlm_initial_backoff=_env_float(ENV_VLM_INITIAL_BACKOFF),
            vlm_max_backoff=_env_float(ENV_VLM_MAX_BACKOFF),
            fireworks_account_id=os.getenv(ENV_FIREWORKS_ACCOUNT_ID) or None,
            fireworks_batch_base_url=os.getenv(ENV_FIREWORKS_BATCH_BASE_URL) or DEFAULT_FIREWORKS_BATCH_BASE_URL,
            fireworks_batch_max_wait_seconds=int(
                os.getenv(ENV_FIREWORKS_BATCH_MAX_WAIT_SECONDS, str(DEFAULT_FIREWORKS_BATCH_MAX_WAIT_SECONDS))
            ),
            retain_llm_max_concurrent=_env_int(ENV_RETAIN_LLM_MAX_CONCURRENT),
            retain_llm_max_retries=_env_int(ENV_RETAIN_LLM_MAX_RETRIES),
            retain_llm_initial_backoff=_env_float(ENV_RETAIN_LLM_INITIAL_BACKOFF),
            retain_llm_max_backoff=_env_float(ENV_RETAIN_LLM_MAX_BACKOFF),
            retain_llm_timeout=_env_float(ENV_RETAIN_LLM_TIMEOUT),
            retain_llm_litellmrouter_config=_parse_llm_router_config(ENV_RETAIN_LLM_LITELLMROUTER_CONFIG),
            retain_llm_reasoning_effort=os.getenv(ENV_RETAIN_LLM_REASONING_EFFORT) or None,
            retain_llm_extra_body=json.loads(os.getenv(ENV_RETAIN_LLM_EXTRA_BODY, "null")),
            retain_llm_cache_affinity=os.getenv(ENV_RETAIN_LLM_CACHE_AFFINITY) or None,
            reflect_llm_provider=os.getenv(ENV_REFLECT_LLM_PROVIDER) or None,
            reflect_llm_api_key=os.getenv(ENV_REFLECT_LLM_API_KEY) or None,
            reflect_llm_model=os.getenv(ENV_REFLECT_LLM_MODEL) or _env_default_model(ENV_REFLECT_LLM_PROVIDER),
            reflect_llm_base_url=os.getenv(ENV_REFLECT_LLM_BASE_URL) or None,
            reflect_llm_max_concurrent=_env_int(ENV_REFLECT_LLM_MAX_CONCURRENT),
            reflect_llm_max_retries=_env_int(ENV_REFLECT_LLM_MAX_RETRIES),
            reflect_llm_initial_backoff=_env_float(ENV_REFLECT_LLM_INITIAL_BACKOFF),
            reflect_llm_max_backoff=_env_float(ENV_REFLECT_LLM_MAX_BACKOFF),
            reflect_llm_timeout=_resolve_reflect_llm_timeout(),
            reflect_llm_litellmrouter_config=_parse_llm_router_config(ENV_REFLECT_LLM_LITELLMROUTER_CONFIG),
            reflect_llm_reasoning_effort=os.getenv(ENV_REFLECT_LLM_REASONING_EFFORT) or None,
            reflect_llm_extra_body=json.loads(os.getenv(ENV_REFLECT_LLM_EXTRA_BODY, "null")),
            reflect_llm_cache_affinity=os.getenv(ENV_REFLECT_LLM_CACHE_AFFINITY) or None,
            consolidation_llm_provider=os.getenv(ENV_CONSOLIDATION_LLM_PROVIDER) or None,
            consolidation_llm_api_key=os.getenv(ENV_CONSOLIDATION_LLM_API_KEY) or None,
            consolidation_llm_model=os.getenv(ENV_CONSOLIDATION_LLM_MODEL)
            or _env_default_model(ENV_CONSOLIDATION_LLM_PROVIDER),
            consolidation_llm_base_url=os.getenv(ENV_CONSOLIDATION_LLM_BASE_URL) or None,
            consolidation_llm_max_concurrent=_env_int(ENV_CONSOLIDATION_LLM_MAX_CONCURRENT),
            consolidation_llm_max_retries=_env_int(ENV_CONSOLIDATION_LLM_MAX_RETRIES),
            consolidation_llm_initial_backoff=_env_float(ENV_CONSOLIDATION_LLM_INITIAL_BACKOFF),
            consolidation_llm_max_backoff=_env_float(ENV_CONSOLIDATION_LLM_MAX_BACKOFF),
            consolidation_llm_timeout=_env_float(ENV_CONSOLIDATION_LLM_TIMEOUT),
            consolidation_llm_litellmrouter_config=_parse_llm_router_config(ENV_CONSOLIDATION_LLM_LITELLMROUTER_CONFIG),
            consolidation_llm_reasoning_effort=os.getenv(ENV_CONSOLIDATION_LLM_REASONING_EFFORT) or None,
            consolidation_llm_extra_body=json.loads(os.getenv(ENV_CONSOLIDATION_LLM_EXTRA_BODY, "null")),
            consolidation_llm_cache_affinity=os.getenv(ENV_CONSOLIDATION_LLM_CACHE_AFFINITY) or None,
            mental_model_refresh_llm_provider=os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_PROVIDER) or None,
            mental_model_refresh_llm_api_key=os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_API_KEY) or None,
            mental_model_refresh_llm_model=os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_MODEL)
            or _env_default_model(ENV_MENTAL_MODEL_REFRESH_LLM_PROVIDER),
            mental_model_refresh_llm_base_url=os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_BASE_URL) or None,
            mental_model_refresh_llm_max_concurrent=_env_int(ENV_MENTAL_MODEL_REFRESH_LLM_MAX_CONCURRENT),
            mental_model_refresh_llm_max_retries=_env_int(ENV_MENTAL_MODEL_REFRESH_LLM_MAX_RETRIES),
            mental_model_refresh_llm_initial_backoff=_env_float(ENV_MENTAL_MODEL_REFRESH_LLM_INITIAL_BACKOFF),
            mental_model_refresh_llm_max_backoff=_env_float(ENV_MENTAL_MODEL_REFRESH_LLM_MAX_BACKOFF),
            mental_model_refresh_llm_timeout=_env_float(ENV_MENTAL_MODEL_REFRESH_LLM_TIMEOUT),
            mental_model_refresh_llm_litellmrouter_config=_parse_llm_router_config(
                ENV_MENTAL_MODEL_REFRESH_LLM_LITELLMROUTER_CONFIG
            ),
            mental_model_refresh_llm_reasoning_effort=os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_REASONING_EFFORT) or None,
            mental_model_refresh_llm_extra_body=json.loads(os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_EXTRA_BODY, "null")),
            mental_model_refresh_llm_cache_affinity=os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_CACHE_AFFINITY) or None,
            # Multi-LLM chains (indexed members + routing strategy)
            llm_members=_parse_llm_members(""),
            llm_strategy=_parse_llm_strategy(os.getenv(ENV_LLM_STRATEGY)),
            retain_llm_members=_parse_llm_members("RETAIN_"),
            retain_llm_strategy=_parse_llm_strategy(os.getenv(ENV_RETAIN_LLM_STRATEGY)),
            reflect_llm_members=_parse_llm_members("REFLECT_"),
            reflect_llm_strategy=_parse_llm_strategy(os.getenv(ENV_REFLECT_LLM_STRATEGY)),
            consolidation_llm_members=_parse_llm_members("CONSOLIDATION_"),
            consolidation_llm_strategy=_parse_llm_strategy(os.getenv(ENV_CONSOLIDATION_LLM_STRATEGY)),
            mental_model_refresh_llm_members=_parse_llm_members("MENTAL_MODEL_REFRESH_"),
            mental_model_refresh_llm_strategy=_parse_llm_strategy(os.getenv(ENV_MENTAL_MODEL_REFRESH_LLM_STRATEGY)),
            # Embeddings
            embeddings_provider=getenv(ENV_EMBEDDINGS_PROVIDER, DEFAULT_EMBEDDINGS_PROVIDER),
            # Generic name, falling back to the deprecated LiteLLM-SDK-specific alias.
            # 0 (or any non-positive value) means "no cap" — the only way to opt out
            # now that the default is a real limit rather than None.
            embeddings_max_input_tokens=(int(v) if int(v) > 0 else None)
            if (v := getenv(ENV_EMBEDDINGS_MAX_INPUT_TOKENS) or getenv(ENV_EMBEDDINGS_LITELLM_SDK_MAX_INPUT_TOKENS))
            else DEFAULT_EMBEDDINGS_MAX_INPUT_TOKENS,
            embeddings_local_model=getenv(ENV_EMBEDDINGS_LOCAL_MODEL, DEFAULT_EMBEDDINGS_LOCAL_MODEL),
            embeddings_local_force_cpu=getenv(
                ENV_EMBEDDINGS_LOCAL_FORCE_CPU, str(DEFAULT_EMBEDDINGS_LOCAL_FORCE_CPU)
            ).lower()
            in ("true", "1"),
            embeddings_local_trust_remote_code=getenv(
                ENV_EMBEDDINGS_LOCAL_TRUST_REMOTE_CODE, str(DEFAULT_EMBEDDINGS_LOCAL_TRUST_REMOTE_CODE)
            ).lower()
            in ("true", "1"),
            embeddings_local_max_concurrent=int(
                getenv(ENV_EMBEDDINGS_LOCAL_MAX_CONCURRENT, str(DEFAULT_EMBEDDINGS_LOCAL_MAX_CONCURRENT))
            ),
            embeddings_onnx_model_id=getenv(ENV_EMBEDDINGS_ONNX_MODEL_ID, DEFAULT_EMBEDDINGS_ONNX_MODEL_ID),
            embeddings_onnx_model_path=getenv(ENV_EMBEDDINGS_ONNX_MODEL_PATH) or None,
            embeddings_onnx_tokenizer_name_or_path=getenv(ENV_EMBEDDINGS_ONNX_TOKENIZER_NAME_OR_PATH) or None,
            embeddings_onnx_file=getenv(ENV_EMBEDDINGS_ONNX_FILE, DEFAULT_EMBEDDINGS_ONNX_FILE),
            embeddings_onnx_dimensions=_parse_optional_positive_int(
                ENV_EMBEDDINGS_ONNX_DIMENSIONS,
                getenv(ENV_EMBEDDINGS_ONNX_DIMENSIONS),
            ),
            embeddings_onnx_max_tokens=_parse_positive_int(
                ENV_EMBEDDINGS_ONNX_MAX_TOKENS,
                getenv(ENV_EMBEDDINGS_ONNX_MAX_TOKENS),
                DEFAULT_EMBEDDINGS_ONNX_MAX_TOKENS,
            ),
            embeddings_onnx_pooling=_parse_optional_choice(
                ENV_EMBEDDINGS_ONNX_POOLING,
                getenv(ENV_EMBEDDINGS_ONNX_POOLING),
                frozenset({"mean", "cls"}),
            )
            or DEFAULT_EMBEDDINGS_ONNX_POOLING,
            embeddings_onnx_normalize=getenv(
                ENV_EMBEDDINGS_ONNX_NORMALIZE, str(DEFAULT_EMBEDDINGS_ONNX_NORMALIZE)
            ).lower()
            in ("true", "1"),
            embeddings_onnx_query_prefix=getenv(ENV_EMBEDDINGS_ONNX_QUERY_PREFIX, DEFAULT_EMBEDDINGS_ONNX_QUERY_PREFIX),
            embeddings_onnx_passage_prefix=getenv(
                ENV_EMBEDDINGS_ONNX_PASSAGE_PREFIX, DEFAULT_EMBEDDINGS_ONNX_PASSAGE_PREFIX
            ),
            embeddings_onnx_output_name=getenv(ENV_EMBEDDINGS_ONNX_OUTPUT_NAME) or None,
            embeddings_onnx_batch_size=_parse_positive_int(
                ENV_EMBEDDINGS_ONNX_BATCH_SIZE,
                getenv(ENV_EMBEDDINGS_ONNX_BATCH_SIZE),
                DEFAULT_EMBEDDINGS_ONNX_BATCH_SIZE,
            ),
            embeddings_onnx_cpu_mem_arena=getenv(
                ENV_EMBEDDINGS_ONNX_CPU_MEM_ARENA, str(DEFAULT_EMBEDDINGS_ONNX_CPU_MEM_ARENA)
            ).lower()
            == "true",
            embeddings_onnx_device=_parse_optional_choice(
                ENV_EMBEDDINGS_ONNX_DEVICE,
                getenv(ENV_EMBEDDINGS_ONNX_DEVICE),
                frozenset({"cpu", "cuda"}),
            )
            or DEFAULT_EMBEDDINGS_ONNX_DEVICE,
            embeddings_onnx_cuda_device_id=_parse_non_negative_int(
                ENV_EMBEDDINGS_ONNX_CUDA_DEVICE_ID,
                getenv(ENV_EMBEDDINGS_ONNX_CUDA_DEVICE_ID),
                DEFAULT_EMBEDDINGS_ONNX_CUDA_DEVICE_ID,
            ),
            embeddings_tei_url=getenv(ENV_EMBEDDINGS_TEI_URL),
            # Falls back to the shared LLM key, the way every other OpenAI-compatible
            # embeddings provider here does: one key configured once covers both.
            embeddings_openai_api_key=(getenv(ENV_EMBEDDINGS_OPENAI_API_KEY) or getenv(ENV_LLM_API_KEY)),
            embeddings_openai_model=getenv(ENV_EMBEDDINGS_OPENAI_MODEL, DEFAULT_EMBEDDINGS_OPENAI_MODEL),
            embeddings_openai_base_url=getenv(ENV_EMBEDDINGS_OPENAI_BASE_URL) or None,
            embeddings_openai_batch_size=_parse_positive_int(
                ENV_EMBEDDINGS_OPENAI_BATCH_SIZE,
                getenv(ENV_EMBEDDINGS_OPENAI_BATCH_SIZE),
                DEFAULT_EMBEDDINGS_OPENAI_BATCH_SIZE,
            ),
            embeddings_tei_batch_size=_parse_positive_int(
                ENV_EMBEDDINGS_TEI_BATCH_SIZE,
                getenv(ENV_EMBEDDINGS_TEI_BATCH_SIZE),
                DEFAULT_EMBEDDINGS_TEI_BATCH_SIZE,
            ),
            embeddings_max_concurrent_requests=_parse_positive_int(
                ENV_EMBEDDINGS_MAX_CONCURRENT_REQUESTS,
                getenv(ENV_EMBEDDINGS_MAX_CONCURRENT_REQUESTS),
                DEFAULT_EMBEDDINGS_MAX_CONCURRENT_REQUESTS,
            ),
            embeddings_openai_dimensions=_parse_optional_positive_int(
                ENV_EMBEDDINGS_OPENAI_DIMENSIONS,
                getenv(ENV_EMBEDDINGS_OPENAI_DIMENSIONS),
            ),
            embeddings_openai_extra_body=json.loads(getenv(ENV_EMBEDDINGS_OPENAI_EXTRA_BODY, "null")),
            embeddings_query_prefix=getenv(ENV_EMBEDDINGS_QUERY_PREFIX, DEFAULT_EMBEDDINGS_QUERY_PREFIX),
            embeddings_passage_prefix=getenv(ENV_EMBEDDINGS_PASSAGE_PREFIX, DEFAULT_EMBEDDINGS_PASSAGE_PREFIX),
            embeddings_max_retries=_parse_non_negative_int(
                ENV_EMBEDDINGS_MAX_RETRIES,
                getenv(ENV_EMBEDDINGS_MAX_RETRIES),
                DEFAULT_EMBEDDINGS_MAX_RETRIES,
            ),
            embeddings_initial_backoff=_parse_non_negative_float(
                ENV_EMBEDDINGS_INITIAL_BACKOFF,
                getenv(ENV_EMBEDDINGS_INITIAL_BACKOFF),
                DEFAULT_EMBEDDINGS_INITIAL_BACKOFF,
            ),
            embeddings_max_backoff=_parse_non_negative_float(
                ENV_EMBEDDINGS_MAX_BACKOFF,
                getenv(ENV_EMBEDDINGS_MAX_BACKOFF),
                DEFAULT_EMBEDDINGS_MAX_BACKOFF,
            ),
            embeddings_retry_budget=_parse_non_negative_float(
                ENV_EMBEDDINGS_RETRY_BUDGET,
                getenv(ENV_EMBEDDINGS_RETRY_BUDGET),
                DEFAULT_EMBEDDINGS_RETRY_BUDGET,
            ),
            reranker_max_retries=_parse_non_negative_int(
                ENV_RERANKER_MAX_RETRIES,
                os.getenv(ENV_RERANKER_MAX_RETRIES),
                DEFAULT_RERANKER_MAX_RETRIES,
            ),
            reranker_initial_backoff=_parse_non_negative_float(
                ENV_RERANKER_INITIAL_BACKOFF,
                os.getenv(ENV_RERANKER_INITIAL_BACKOFF),
                DEFAULT_RERANKER_INITIAL_BACKOFF,
            ),
            reranker_max_backoff=_parse_non_negative_float(
                ENV_RERANKER_MAX_BACKOFF,
                os.getenv(ENV_RERANKER_MAX_BACKOFF),
                DEFAULT_RERANKER_MAX_BACKOFF,
            ),
            reranker_retry_budget=_parse_non_negative_float(
                ENV_RERANKER_RETRY_BUDGET,
                os.getenv(ENV_RERANKER_RETRY_BUDGET),
                DEFAULT_RERANKER_RETRY_BUDGET,
            ),
            # Cohere embeddings (with backward-compatible fallback to shared API key)
            embeddings_cohere_api_key=getenv(ENV_EMBEDDINGS_COHERE_API_KEY) or getenv(ENV_COHERE_API_KEY),
            embeddings_cohere_model=getenv(ENV_EMBEDDINGS_COHERE_MODEL, DEFAULT_EMBEDDINGS_COHERE_MODEL),
            embeddings_cohere_base_url=getenv(ENV_EMBEDDINGS_COHERE_BASE_URL) or None,
            embeddings_cohere_output_dimensions=int(v)
            if (v := getenv(ENV_EMBEDDINGS_COHERE_OUTPUT_DIMENSIONS))
            else None,
            # OpenRouter embeddings (with fallback to shared OpenRouter key, then LLM key)
            embeddings_openrouter_api_key=getenv(ENV_EMBEDDINGS_OPENROUTER_API_KEY)
            or getenv(ENV_OPENROUTER_API_KEY)
            or getenv(ENV_LLM_API_KEY),
            embeddings_openrouter_model=getenv(ENV_EMBEDDINGS_OPENROUTER_MODEL, DEFAULT_EMBEDDINGS_OPENROUTER_MODEL),
            # Requesty embeddings (with fallback to shared Requesty key, then LLM key)
            embeddings_requesty_api_key=getenv(ENV_EMBEDDINGS_REQUESTY_API_KEY)
            or getenv(ENV_REQUESTY_API_KEY)
            or getenv(ENV_LLM_API_KEY),
            embeddings_requesty_model=getenv(ENV_EMBEDDINGS_REQUESTY_MODEL, DEFAULT_EMBEDDINGS_REQUESTY_MODEL),
            # ZeroEntropy embeddings
            embeddings_zeroentropy_api_key=getenv(ENV_EMBEDDINGS_ZEROENTROPY_API_KEY) or getenv("ZEROENTROPY_API_KEY"),
            embeddings_zeroentropy_model=getenv(ENV_EMBEDDINGS_ZEROENTROPY_MODEL, DEFAULT_EMBEDDINGS_ZEROENTROPY_MODEL),
            embeddings_zeroentropy_base_url=getenv(ENV_EMBEDDINGS_ZEROENTROPY_BASE_URL, DEFAULT_ZEROENTROPY_BASE_URL),
            embeddings_zeroentropy_dimensions=_parse_positive_int(
                ENV_EMBEDDINGS_ZEROENTROPY_DIMENSIONS,
                getenv(ENV_EMBEDDINGS_ZEROENTROPY_DIMENSIONS),
                DEFAULT_EMBEDDINGS_ZEROENTROPY_DIMENSIONS,
            ),
            embeddings_zeroentropy_encoding_format=_parse_optional_choice(
                ENV_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT,
                getenv(ENV_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT),
                frozenset({"float", "base64"}),
            )
            or DEFAULT_EMBEDDINGS_ZEROENTROPY_ENCODING_FORMAT,
            embeddings_zeroentropy_latency=_parse_optional_choice(
                ENV_EMBEDDINGS_ZEROENTROPY_LATENCY,
                getenv(ENV_EMBEDDINGS_ZEROENTROPY_LATENCY),
                frozenset({"fast", "slow"}),
            ),
            embeddings_zeroentropy_batch_size=_parse_positive_int(
                ENV_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE,
                getenv(ENV_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE),
                DEFAULT_EMBEDDINGS_ZEROENTROPY_BATCH_SIZE,
            ),
            # NVIDIA NIM embeddings
            embeddings_nvidia_api_key=getenv(ENV_EMBEDDINGS_NVIDIA_API_KEY),
            embeddings_nvidia_model=getenv(ENV_EMBEDDINGS_NVIDIA_MODEL, DEFAULT_EMBEDDINGS_NVIDIA_MODEL),
            embeddings_nvidia_base_url=getenv(ENV_EMBEDDINGS_NVIDIA_BASE_URL, DEFAULT_EMBEDDINGS_NVIDIA_BASE_URL),
            embeddings_nvidia_dimensions=_parse_positive_int(
                ENV_EMBEDDINGS_NVIDIA_DIMENSIONS,
                getenv(ENV_EMBEDDINGS_NVIDIA_DIMENSIONS),
                DEFAULT_EMBEDDINGS_NVIDIA_DIMENSIONS,
            ),
            embeddings_nvidia_batch_size=_parse_positive_int(
                ENV_EMBEDDINGS_NVIDIA_BATCH_SIZE,
                getenv(ENV_EMBEDDINGS_NVIDIA_BATCH_SIZE),
                DEFAULT_EMBEDDINGS_NVIDIA_BATCH_SIZE,
            ),
            # LiteLLM embeddings (with backward-compatible fallback to shared config)
            embeddings_litellm_api_base=getenv(ENV_EMBEDDINGS_LITELLM_API_BASE)
            or getenv(ENV_LITELLM_API_BASE, DEFAULT_LITELLM_API_BASE),
            embeddings_litellm_api_key=getenv(ENV_EMBEDDINGS_LITELLM_API_KEY) or getenv(ENV_LITELLM_API_KEY),
            embeddings_litellm_model=getenv(ENV_EMBEDDINGS_LITELLM_MODEL, DEFAULT_EMBEDDINGS_LITELLM_MODEL),
            embeddings_litellm_dimensions=_parse_optional_positive_int(
                ENV_EMBEDDINGS_LITELLM_DIMENSIONS,
                getenv(ENV_EMBEDDINGS_LITELLM_DIMENSIONS),
            ),
            # LiteLLM SDK embeddings (direct API access)
            embeddings_litellm_sdk_api_key=getenv(ENV_EMBEDDINGS_LITELLM_SDK_API_KEY),
            embeddings_litellm_sdk_model=getenv(ENV_EMBEDDINGS_LITELLM_SDK_MODEL, DEFAULT_EMBEDDINGS_LITELLM_SDK_MODEL),
            embeddings_litellm_sdk_model_id=getenv(ENV_EMBEDDINGS_LITELLM_SDK_MODEL_ID) or None,
            embeddings_litellm_sdk_api_base=getenv(ENV_EMBEDDINGS_LITELLM_SDK_API_BASE) or None,
            embeddings_litellm_sdk_output_dimensions=int(v)
            if (v := getenv(ENV_EMBEDDINGS_LITELLM_SDK_OUTPUT_DIMENSIONS))
            else None,
            embeddings_litellm_sdk_encoding_format=getenv(
                ENV_EMBEDDINGS_LITELLM_SDK_ENCODING_FORMAT, DEFAULT_EMBEDDINGS_LITELLM_SDK_ENCODING_FORMAT
            ),
            # Gemini/Vertex AI embeddings (with fallback to LLM keys)
            embeddings_gemini_api_key=getenv(ENV_EMBEDDINGS_GEMINI_API_KEY) or getenv(ENV_LLM_API_KEY),
            embeddings_gemini_model=getenv(ENV_EMBEDDINGS_GEMINI_MODEL, DEFAULT_EMBEDDINGS_GEMINI_MODEL),
            embeddings_gemini_output_dimensionality=int(
                getenv(
                    ENV_EMBEDDINGS_GEMINI_OUTPUT_DIMENSIONALITY,
                    str(DEFAULT_EMBEDDINGS_GEMINI_OUTPUT_DIMENSIONALITY),
                )
            ),
            embeddings_gemini_force_ipv4=getenv(
                ENV_EMBEDDINGS_GEMINI_FORCE_IPV4,
                str(DEFAULT_EMBEDDINGS_GEMINI_FORCE_IPV4),
            ).lower()
            in ("true", "1"),
            embeddings_gemini_batch_size=_parse_positive_int(
                ENV_EMBEDDINGS_GEMINI_BATCH_SIZE,
                getenv(ENV_EMBEDDINGS_GEMINI_BATCH_SIZE),
                DEFAULT_EMBEDDINGS_GEMINI_BATCH_SIZE,
            ),
            embeddings_vertexai_project_id=getenv(ENV_EMBEDDINGS_VERTEXAI_PROJECT_ID)
            or getenv(ENV_LLM_VERTEXAI_PROJECT_ID),
            embeddings_vertexai_region=getenv(ENV_EMBEDDINGS_VERTEXAI_REGION) or getenv(ENV_LLM_VERTEXAI_REGION),
            embeddings_vertexai_service_account_key=getenv(ENV_EMBEDDINGS_VERTEXAI_SERVICE_ACCOUNT_KEY)
            or getenv(ENV_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY),
            # Reranker
            reranker_provider=os.getenv(ENV_RERANKER_PROVIDER, DEFAULT_RERANKER_PROVIDER),
            # Generic name, falling back to the deprecated LiteLLM-specific alias.
            reranker_max_tokens_per_candidate=int(v)
            if (
                v := os.getenv(ENV_RERANKER_MAX_TOKENS_PER_CANDIDATE)
                or os.getenv(ENV_RERANKER_LITELLM_MAX_TOKENS_PER_DOC)
            )
            else DEFAULT_RERANKER_MAX_TOKENS_PER_CANDIDATE,
            reranker_send_bank_as_header=os.getenv(
                ENV_RERANKER_SEND_BANK_AS_HEADER,
                str(DEFAULT_RERANKER_SEND_BANK_AS_HEADER),
            ).lower()
            in ("true", "1"),
            reranker_local_model=os.getenv(ENV_RERANKER_LOCAL_MODEL, DEFAULT_RERANKER_LOCAL_MODEL),
            reranker_local_force_cpu=os.getenv(
                ENV_RERANKER_LOCAL_FORCE_CPU, str(DEFAULT_RERANKER_LOCAL_FORCE_CPU)
            ).lower()
            in ("true", "1"),
            reranker_local_max_concurrent=int(
                os.getenv(ENV_RERANKER_LOCAL_MAX_CONCURRENT, str(DEFAULT_RERANKER_LOCAL_MAX_CONCURRENT))
            ),
            reranker_local_trust_remote_code=os.getenv(
                ENV_RERANKER_LOCAL_TRUST_REMOTE_CODE, str(DEFAULT_RERANKER_LOCAL_TRUST_REMOTE_CODE)
            ).lower()
            in ("true", "1"),
            reranker_local_fp16=os.getenv(ENV_RERANKER_LOCAL_FP16, str(DEFAULT_RERANKER_LOCAL_FP16)).lower()
            in ("true", "1"),
            reranker_local_bucket_batching=os.getenv(
                ENV_RERANKER_LOCAL_BUCKET_BATCHING, str(DEFAULT_RERANKER_LOCAL_BUCKET_BATCHING)
            ).lower()
            in ("true", "1"),
            reranker_local_batch_size=int(
                os.getenv(ENV_RERANKER_LOCAL_BATCH_SIZE, str(DEFAULT_RERANKER_LOCAL_BATCH_SIZE))
            ),
            reranker_local_timeout=float(os.getenv(ENV_RERANKER_LOCAL_TIMEOUT, str(DEFAULT_RERANKER_LOCAL_TIMEOUT))),
            reranker_tei_url=os.getenv(ENV_RERANKER_TEI_URL),
            reranker_tei_batch_size=int(os.getenv(ENV_RERANKER_TEI_BATCH_SIZE, str(DEFAULT_RERANKER_TEI_BATCH_SIZE))),
            reranker_tei_max_concurrent=int(
                os.getenv(ENV_RERANKER_TEI_MAX_CONCURRENT, str(DEFAULT_RERANKER_TEI_MAX_CONCURRENT))
            ),
            reranker_tei_http_timeout=float(
                os.getenv(ENV_RERANKER_TEI_HTTP_TIMEOUT, str(DEFAULT_RERANKER_TEI_HTTP_TIMEOUT))
            ),
            reranker_max_candidates=int(os.getenv(ENV_RERANKER_MAX_CANDIDATES, str(DEFAULT_RERANKER_MAX_CANDIDATES))),
            reranker_max_candidates_low=int(
                os.getenv(ENV_RERANKER_MAX_CANDIDATES_LOW, str(DEFAULT_RERANKER_MAX_CANDIDATES_LOW))
            ),
            reranker_max_candidates_mid=int(
                os.getenv(ENV_RERANKER_MAX_CANDIDATES_MID, str(DEFAULT_RERANKER_MAX_CANDIDATES_MID))
            ),
            reranker_max_candidates_high=int(
                os.getenv(ENV_RERANKER_MAX_CANDIDATES_HIGH, str(DEFAULT_RERANKER_MAX_CANDIDATES_HIGH))
            ),
            semantic_min_similarity=float(os.getenv(ENV_SEMANTIC_MIN_SIMILARITY, str(DEFAULT_SEMANTIC_MIN_SIMILARITY))),
            graph_seed_min_similarity=float(
                os.getenv(ENV_GRAPH_SEED_MIN_SIMILARITY, str(DEFAULT_GRAPH_SEED_MIN_SIMILARITY))
            ),
            temporal_semantic_min_similarity=float(
                os.getenv(ENV_TEMPORAL_SEMANTIC_MIN_SIMILARITY, str(DEFAULT_TEMPORAL_SEMANTIC_MIN_SIMILARITY))
            ),
            semantic_link_min_similarity=float(
                os.getenv(ENV_SEMANTIC_LINK_MIN_SIMILARITY, str(DEFAULT_SEMANTIC_LINK_MIN_SIMILARITY))
            ),
            bm25_min_score=float(os.getenv(ENV_BM25_MIN_SCORE, str(DEFAULT_BM25_MIN_SCORE))),
            bm25_max_query_terms=_parse_non_negative_int(
                ENV_BM25_MAX_QUERY_TERMS,
                os.getenv(ENV_BM25_MAX_QUERY_TERMS),
                DEFAULT_BM25_MAX_QUERY_TERMS,
            ),
            bm25_selective_terms=_parse_boolean_env(ENV_BM25_SELECTIVE_TERMS, DEFAULT_BM25_SELECTIVE_TERMS),
            text_search_extension_native_max_term_doc_freq=_parse_non_negative_float(
                ENV_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ,
                os.getenv(ENV_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ),
                DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_MAX_TERM_DOC_FREQ,
            ),
            recall_max_candidates_per_source=int(
                os.getenv(ENV_RECALL_MAX_CANDIDATES_PER_SOURCE, str(DEFAULT_RECALL_MAX_CANDIDATES_PER_SOURCE))
            ),
            recall_strategy_boosts=_parse_strategy_boosts(
                os.getenv(ENV_RECALL_STRATEGY_BOOSTS, DEFAULT_RECALL_STRATEGY_BOOSTS)
            ),
            recency_decay_function=_validate_recency_decay_function(
                os.getenv(ENV_RECENCY_DECAY_FUNCTION, DEFAULT_RECENCY_DECAY_FUNCTION)
            ),
            recency_decay_linear_window_days=float(
                os.getenv(ENV_RECENCY_DECAY_LINEAR_WINDOW_DAYS, str(DEFAULT_RECENCY_DECAY_LINEAR_WINDOW_DAYS))
            ),
            recency_decay_halflife_days=float(
                os.getenv(ENV_RECENCY_DECAY_HALFLIFE_DAYS, str(DEFAULT_RECENCY_DECAY_HALFLIFE_DAYS))
            ),
            recency_alpha=float(os.getenv(ENV_RECENCY_ALPHA, str(DEFAULT_RECENCY_ALPHA))),
            # Cohere reranker (with backward-compatible fallback to shared API key)
            reranker_cohere_api_key=os.getenv(ENV_RERANKER_COHERE_API_KEY) or os.getenv(ENV_COHERE_API_KEY),
            reranker_cohere_model=os.getenv(ENV_RERANKER_COHERE_MODEL, DEFAULT_RERANKER_COHERE_MODEL),
            reranker_cohere_base_url=os.getenv(ENV_RERANKER_COHERE_BASE_URL) or None,
            reranker_cohere_timeout=float(os.getenv(ENV_RERANKER_COHERE_TIMEOUT, str(DEFAULT_RERANKER_COHERE_TIMEOUT))),
            reranker_cohere_max_concurrent=int(
                os.getenv(ENV_RERANKER_COHERE_MAX_CONCURRENT, str(DEFAULT_RERANKER_COHERE_MAX_CONCURRENT))
            ),
            # OpenRouter reranker (with fallback to shared OpenRouter key, then LLM key)
            reranker_openrouter_api_key=os.getenv(ENV_RERANKER_OPENROUTER_API_KEY)
            or os.getenv(ENV_OPENROUTER_API_KEY)
            or os.getenv(ENV_LLM_API_KEY),
            reranker_openrouter_model=os.getenv(ENV_RERANKER_OPENROUTER_MODEL, DEFAULT_RERANKER_OPENROUTER_MODEL),
            reranker_openrouter_base_url=os.getenv(
                ENV_RERANKER_OPENROUTER_BASE_URL, DEFAULT_RERANKER_OPENROUTER_BASE_URL
            ),
            reranker_openrouter_timeout=float(
                os.getenv(ENV_RERANKER_OPENROUTER_TIMEOUT, str(DEFAULT_RERANKER_OPENROUTER_TIMEOUT))
            ),
            # LiteLLM reranker (with backward-compatible fallback to shared config)
            reranker_litellm_api_base=os.getenv(ENV_RERANKER_LITELLM_API_BASE)
            or os.getenv(ENV_LITELLM_API_BASE, DEFAULT_LITELLM_API_BASE),
            reranker_litellm_api_key=os.getenv(ENV_RERANKER_LITELLM_API_KEY) or os.getenv(ENV_LITELLM_API_KEY),
            reranker_litellm_model=os.getenv(ENV_RERANKER_LITELLM_MODEL, DEFAULT_RERANKER_LITELLM_MODEL),
            reranker_litellm_timeout=float(
                os.getenv(ENV_RERANKER_LITELLM_TIMEOUT, str(DEFAULT_RERANKER_LITELLM_TIMEOUT))
            ),
            # LiteLLM SDK reranker (direct API access)
            reranker_litellm_sdk_api_key=os.getenv(ENV_RERANKER_LITELLM_SDK_API_KEY),
            reranker_litellm_sdk_model=os.getenv(ENV_RERANKER_LITELLM_SDK_MODEL, DEFAULT_RERANKER_LITELLM_SDK_MODEL),
            reranker_litellm_sdk_api_base=os.getenv(ENV_RERANKER_LITELLM_SDK_API_BASE) or None,
            reranker_litellm_sdk_timeout=float(
                os.getenv(ENV_RERANKER_LITELLM_SDK_TIMEOUT, str(DEFAULT_RERANKER_LITELLM_SDK_TIMEOUT))
            ),
            # ZeroEntropy reranker
            reranker_zeroentropy_api_key=os.getenv(ENV_RERANKER_ZEROENTROPY_API_KEY),
            reranker_zeroentropy_model=os.getenv(ENV_RERANKER_ZEROENTROPY_MODEL, DEFAULT_RERANKER_ZEROENTROPY_MODEL),
            reranker_zeroentropy_base_url=os.getenv(ENV_RERANKER_ZEROENTROPY_BASE_URL) or None,
            reranker_zeroentropy_timeout=float(
                os.getenv(ENV_RERANKER_ZEROENTROPY_TIMEOUT, str(DEFAULT_RERANKER_ZEROENTROPY_TIMEOUT))
            ),
            # SiliconFlow reranker (Cohere-compatible /rerank endpoint)
            reranker_siliconflow_api_key=os.getenv(ENV_RERANKER_SILICONFLOW_API_KEY),
            reranker_siliconflow_model=os.getenv(ENV_RERANKER_SILICONFLOW_MODEL, DEFAULT_RERANKER_SILICONFLOW_MODEL),
            reranker_siliconflow_base_url=os.getenv(
                ENV_RERANKER_SILICONFLOW_BASE_URL, DEFAULT_RERANKER_SILICONFLOW_BASE_URL
            ),
            reranker_siliconflow_timeout=float(
                os.getenv(ENV_RERANKER_SILICONFLOW_TIMEOUT, str(DEFAULT_RERANKER_SILICONFLOW_TIMEOUT))
            ),
            # NVIDIA NIM reranker (native /retrieval/<model>/reranking endpoint)
            reranker_nvidia_api_key=os.getenv(ENV_RERANKER_NVIDIA_API_KEY),
            reranker_nvidia_model=os.getenv(ENV_RERANKER_NVIDIA_MODEL, DEFAULT_RERANKER_NVIDIA_MODEL),
            reranker_nvidia_base_url=os.getenv(ENV_RERANKER_NVIDIA_BASE_URL, DEFAULT_RERANKER_NVIDIA_BASE_URL),
            reranker_nvidia_timeout=float(os.getenv(ENV_RERANKER_NVIDIA_TIMEOUT, str(DEFAULT_RERANKER_NVIDIA_TIMEOUT))),
            reranker_nvidia_batch_size=_parse_positive_int(
                ENV_RERANKER_NVIDIA_BATCH_SIZE,
                os.getenv(ENV_RERANKER_NVIDIA_BATCH_SIZE),
                DEFAULT_RERANKER_NVIDIA_BATCH_SIZE,
            ),
            reranker_nvidia_max_concurrent=_parse_positive_int(
                ENV_RERANKER_NVIDIA_MAX_CONCURRENT,
                os.getenv(ENV_RERANKER_NVIDIA_MAX_CONCURRENT),
                DEFAULT_RERANKER_NVIDIA_MAX_CONCURRENT,
            ),
            # TypeSafe reranker
            reranker_typesafe_api_key=os.getenv(ENV_RERANKER_TYPESAFE_API_KEY),
            reranker_hindsight_api_key=os.getenv(ENV_RERANKER_HINDSIGHT_API_KEY) or None,
            embeddings_hindsight_api_key=getenv(ENV_EMBEDDINGS_HINDSIGHT_API_KEY) or None,
            reranker_typesafe_model=os.getenv(ENV_RERANKER_TYPESAFE_MODEL, DEFAULT_RERANKER_TYPESAFE_MODEL),
            reranker_typesafe_base_url=os.getenv(ENV_RERANKER_TYPESAFE_BASE_URL, DEFAULT_RERANKER_TYPESAFE_BASE_URL),
            reranker_typesafe_timeout=float(
                os.getenv(ENV_RERANKER_TYPESAFE_TIMEOUT, str(DEFAULT_RERANKER_TYPESAFE_TIMEOUT))
            ),
            reranker_typesafe_max_concurrent=int(
                os.getenv(ENV_RERANKER_TYPESAFE_MAX_CONCURRENT, "").strip() or DEFAULT_RERANKER_TYPESAFE_MAX_CONCURRENT
            ),
            reranker_typesafe_prune_candidates=_parse_boolean_env(
                ENV_RERANKER_TYPESAFE_PRUNE_CANDIDATES, DEFAULT_RERANKER_TYPESAFE_PRUNE_CANDIDATES
            ),
            # Alibaba Cloud DashScope reranker
            reranker_alibaba_api_key=os.getenv(ENV_RERANKER_ALIBABA_API_KEY),
            reranker_alibaba_model=os.getenv(ENV_RERANKER_ALIBABA_MODEL, DEFAULT_RERANKER_ALIBABA_MODEL),
            reranker_alibaba_timeout=float(
                os.getenv(ENV_RERANKER_ALIBABA_TIMEOUT, str(DEFAULT_RERANKER_ALIBABA_TIMEOUT))
            ),
            # Google Discovery Engine reranker (with fallback to LLM Vertex AI keys)
            reranker_google_model=os.getenv(ENV_RERANKER_GOOGLE_MODEL, DEFAULT_RERANKER_GOOGLE_MODEL),
            reranker_google_project_id=os.getenv(ENV_RERANKER_GOOGLE_PROJECT_ID)
            or os.getenv(ENV_LLM_VERTEXAI_PROJECT_ID),
            reranker_google_service_account_key=os.getenv(ENV_RERANKER_GOOGLE_SERVICE_ACCOUNT_KEY)
            or os.getenv(ENV_LLM_VERTEXAI_SERVICE_ACCOUNT_KEY),
            reranker_google_timeout=float(os.getenv(ENV_RERANKER_GOOGLE_TIMEOUT, str(DEFAULT_RERANKER_GOOGLE_TIMEOUT))),
            reranker_members=_parse_reranker_members(),
            # Decision model
            decision_model_provider=os.getenv(ENV_DECISION_MODEL_PROVIDER) or DEFAULT_DECISION_MODEL_PROVIDER,
            decision_model_api_key=os.getenv(ENV_DECISION_MODEL_API_KEY) or None,
            decision_model_model=os.getenv(ENV_DECISION_MODEL_MODEL) or None,
            decision_model_base_url=os.getenv(ENV_DECISION_MODEL_BASE_URL) or None,
            decision_model_timeout=float(os.getenv(ENV_DECISION_MODEL_TIMEOUT) or DEFAULT_DECISION_MODEL_TIMEOUT),
            decision_model_max_concurrent=int(
                os.getenv(ENV_DECISION_MODEL_MAX_CONCURRENT) or DEFAULT_DECISION_MODEL_MAX_CONCURRENT
            ),
            decision_model_max_request_tokens=(
                int(max_request_tokens)
                if (max_request_tokens := os.getenv(ENV_DECISION_MODEL_MAX_REQUEST_TOKENS))
                else None
            ),
            decision_model_tokenizer=os.getenv(ENV_DECISION_MODEL_TOKENIZER) or None,
            decision_model_vision=os.getenv(ENV_DECISION_MODEL_VISION, str(DEFAULT_DECISION_MODEL_VISION)).lower()
            == "true",
            # Typed as Any: a splat of str values is otherwise checked against every keyword
            # parameter, including the non-str ones (query_embeddings, ...).
            **cast(
                "dict[str, Any]",
                {
                    f"{operation}_decision_model_{setting.lower()}": os.getenv(_decision_model_env(operation, setting))
                    or None
                    for operation in DECISION_MODEL_OPERATIONS
                    for setting in ("PROVIDER", "API_KEY", "MODEL", "BASE_URL")
                },
            ),
            recall_decision_model_prune=_parse_boolean_env(
                ENV_RECALL_DECISION_MODEL_PRUNE, DEFAULT_RECALL_DECISION_MODEL_PRUNE
            ),
            recall_decision_model_dedup=_parse_boolean_env(
                ENV_RECALL_DECISION_MODEL_DEDUP, DEFAULT_RECALL_DECISION_MODEL_DEDUP
            ),
            recall_decision_model_fallback=_parse_boolean_env(
                ENV_RECALL_DECISION_MODEL_FALLBACK, DEFAULT_RECALL_DECISION_MODEL_FALLBACK
            ),
            # Server
            host=os.getenv(ENV_HOST) or None,
            port=int(os.getenv(ENV_PORT, DEFAULT_PORT)),
            base_path=os.getenv(ENV_BASE_PATH, DEFAULT_BASE_PATH),
            log_level=os.getenv(ENV_LOG_LEVEL, DEFAULT_LOG_LEVEL),
            workers=int(os.getenv(ENV_WORKERS, str(DEFAULT_WORKERS))),
            # "yes"/"on" have always been accepted here; keep the vocabulary rather than
            # turn a working deployment's value into a start-up error.
            access_log=os.getenv(ENV_ACCESS_LOG, "").lower() in ("1", "true", "yes", "on") or DEFAULT_ACCESS_LOG,
            daemon_log=os.getenv(ENV_DAEMON_LOG) or None,
            profile=os.getenv(ENV_PROFILE, "").strip() or None,
            mcp_auth_token=os.getenv(ENV_MCP_AUTH_TOKEN) or None,
            file_storage_extension=os.getenv(ENV_FILE_STORAGE_EXTENSION) or None,
            backpressure_defer_seconds=int(
                os.getenv(ENV_BACKPRESSURE_DEFER_SECONDS, str(DEFAULT_BACKPRESSURE_DEFER_SECONDS))
            ),
            xai_oauth_token_path=os.getenv(ENV_XAI_OAUTH_TOKEN_PATH, "").strip() or None,
            xai_oauth_client_id=os.getenv(ENV_XAI_OAUTH_CLIENT_ID, "").strip() or DEFAULT_XAI_OAUTH_CLIENT_ID,
            xai_oauth_scope=os.getenv(ENV_XAI_OAUTH_SCOPE, "").strip() or DEFAULT_XAI_OAUTH_SCOPE,
            xai_oauth_refresh_timeout_seconds=_parse_float_env(
                ENV_XAI_OAUTH_REFRESH_TIMEOUT_SECONDS, DEFAULT_XAI_OAUTH_REFRESH_TIMEOUT_SECONDS
            ),
            xai_oauth_refresh_skew_seconds=_parse_float_env(
                ENV_XAI_OAUTH_REFRESH_SKEW_SECONDS, DEFAULT_XAI_OAUTH_REFRESH_SKEW_SECONDS
            ),
            xai_oauth_base_url=(os.getenv(ENV_XAI_OAUTH_BASE_URL, "").strip() or None),
            xai_oauth_debug_headers=os.getenv(ENV_XAI_OAUTH_DEBUG_HEADERS, str(DEFAULT_XAI_OAUTH_DEBUG_HEADERS)).lower()
            == "true",
            log_format=os.getenv(ENV_LOG_FORMAT, DEFAULT_LOG_FORMAT).lower(),
            log_json_fields=_parse_str_list(os.getenv(ENV_LOG_JSON_FIELDS, "")) or None,
            mcp_enabled=os.getenv(ENV_MCP_ENABLED, str(DEFAULT_MCP_ENABLED)).lower() == "true",
            mcp_enabled_tools=[t.strip() for t in os.getenv(ENV_MCP_ENABLED_TOOLS).split(",") if t.strip()]
            if os.getenv(ENV_MCP_ENABLED_TOOLS)
            else DEFAULT_MCP_ENABLED_TOOLS,
            mcp_stateless=os.getenv(ENV_MCP_STATELESS, str(DEFAULT_MCP_STATELESS)).lower() == "true",
            mcp_instructions=os.getenv(ENV_MCP_INSTRUCTIONS) or DEFAULT_MCP_INSTRUCTIONS,
            enable_bank_llm_health=os.getenv(ENV_ENABLE_BANK_LLM_HEALTH, str(DEFAULT_ENABLE_BANK_LLM_HEALTH)).lower()
            == "true",
            enable_bank_config_api=os.getenv(ENV_ENABLE_BANK_CONFIG_API, str(DEFAULT_ENABLE_BANK_CONFIG_API)).lower()
            == "true",
            enable_dry_run_extract=os.getenv(ENV_ENABLE_DRY_RUN_EXTRACT, str(DEFAULT_ENABLE_DRY_RUN_EXTRACT)).lower()
            == "true",
            default_bank_template=_parse_default_bank_template(os.getenv(ENV_DEFAULT_BANK_TEMPLATE)),
            # Tokenization
            tokenizer_encoding=os.getenv(ENV_TOKENIZER_ENCODING, DEFAULT_TOKENIZER_ENCODING),
            # Recall
            graph_retriever=os.getenv(ENV_GRAPH_RETRIEVER, DEFAULT_GRAPH_RETRIEVER),
            recall_max_concurrent=int(os.getenv(ENV_RECALL_MAX_CONCURRENT, str(DEFAULT_RECALL_MAX_CONCURRENT))),
            admission_recall_max_in_flight=admission_in_flight_for(
                int(os.getenv(ENV_ADMISSION_RECALL_MAX_IN_FLIGHT, str(DEFAULT_ADMISSION_RECALL_MAX_IN_FLIGHT))),
                DEFAULT_ADMISSION_RECALL_IN_FLIGHT_PER_CORE,
                int(os.getenv(ENV_WORKERS, "1")),
            ),
            admission_recall_max_wait_seconds=float(
                os.getenv(ENV_ADMISSION_RECALL_MAX_WAIT_MS, str(DEFAULT_ADMISSION_RECALL_MAX_WAIT_MS))
            )
            / 1000.0,
            admission_reflect_max_in_flight=admission_in_flight_for(
                int(os.getenv(ENV_ADMISSION_REFLECT_MAX_IN_FLIGHT, str(DEFAULT_ADMISSION_REFLECT_MAX_IN_FLIGHT))),
                DEFAULT_ADMISSION_REFLECT_IN_FLIGHT_PER_CORE,
                int(os.getenv(ENV_WORKERS, "1")),
            ),
            admission_reflect_max_wait_seconds=float(
                os.getenv(ENV_ADMISSION_REFLECT_MAX_WAIT_MS, str(DEFAULT_ADMISSION_REFLECT_MAX_WAIT_MS))
            )
            / 1000.0,
            admission_retain_max_in_flight=admission_in_flight_for(
                int(os.getenv(ENV_ADMISSION_RETAIN_MAX_IN_FLIGHT, str(DEFAULT_ADMISSION_RETAIN_MAX_IN_FLIGHT))),
                DEFAULT_ADMISSION_RETAIN_IN_FLIGHT_PER_CORE,
                int(os.getenv(ENV_WORKERS, "1")),
            ),
            admission_retain_max_wait_seconds=float(
                os.getenv(ENV_ADMISSION_RETAIN_MAX_WAIT_MS, str(DEFAULT_ADMISSION_RETAIN_MAX_WAIT_MS))
            )
            / 1000.0,
            admission_kb_search_max_in_flight=admission_in_flight_for(
                int(
                    os.getenv(
                        ENV_ADMISSION_KB_SEARCH_MAX_IN_FLIGHT,
                        str(DEFAULT_ADMISSION_KB_SEARCH_MAX_IN_FLIGHT),
                    )
                ),
                DEFAULT_ADMISSION_KB_SEARCH_IN_FLIGHT_PER_CORE,
                int(os.getenv(ENV_WORKERS, "1")),
            ),
            admission_kb_search_max_wait_seconds=float(
                os.getenv(ENV_ADMISSION_KB_SEARCH_MAX_WAIT_MS, str(DEFAULT_ADMISSION_KB_SEARCH_MAX_WAIT_MS))
            )
            / 1000.0,
            recall_connection_budget=int(
                os.getenv(ENV_RECALL_CONNECTION_BUDGET, str(DEFAULT_RECALL_CONNECTION_BUDGET))
            ),
            recall_max_query_tokens=int(os.getenv(ENV_RECALL_MAX_QUERY_TOKENS, str(DEFAULT_RECALL_MAX_QUERY_TOKENS))),
            recall_diagnostic_phases=os.getenv(
                ENV_RECALL_DIAGNOSTIC_PHASES, str(DEFAULT_RECALL_DIAGNOSTIC_PHASES)
            ).lower()
            in ("true", "1", "yes"),
            recall_trace_reranker_provider=os.getenv(
                ENV_RECALL_TRACE_RERANKER_PROVIDER, str(DEFAULT_RECALL_TRACE_RERANKER_PROVIDER)
            ).lower()
            in ("true", "1", "yes"),
            recall_phase_sample_every=max(
                1, int(os.getenv(ENV_RECALL_PHASE_SAMPLE_EVERY, str(DEFAULT_RECALL_PHASE_SAMPLE_EVERY)))
            ),
            gzip_min_size=int(os.getenv(ENV_GZIP_MIN_SIZE, str(DEFAULT_GZIP_MIN_SIZE))),
            loop_lag_report_seconds=float(os.getenv(ENV_LOOP_LAG_REPORT_SECONDS, str(DEFAULT_LOOP_LAG_REPORT_SECONDS))),
            loop_lag_metric=_parse_boolean_env(ENV_LOOP_LAG_METRIC, DEFAULT_LOOP_LAG_METRIC),
            metrics_worker_label=_parse_boolean_env(ENV_METRICS_WORKER_LABEL, DEFAULT_METRICS_WORKER_LABEL),
            link_expansion_per_entity_limit=int(
                os.getenv(ENV_LINK_EXPANSION_PER_ENTITY_LIMIT, str(DEFAULT_LINK_EXPANSION_PER_ENTITY_LIMIT))
            ),
            link_expansion_timeout=float(os.getenv(ENV_LINK_EXPANSION_TIMEOUT, str(DEFAULT_LINK_EXPANSION_TIMEOUT))),
            retain_batch_document_writes=os.getenv(
                ENV_RETAIN_BATCH_DOCUMENT_WRITES, str(DEFAULT_RETAIN_BATCH_DOCUMENT_WRITES)
            ).lower()
            in ("1", "true", "yes"),
            bank_info_cache_ttl_seconds=float(
                os.getenv(ENV_BANK_INFO_CACHE_TTL_SECONDS, str(DEFAULT_BANK_INFO_CACHE_TTL_SECONDS))
            ),
            bank_info_cache_max_entries=int(
                os.getenv(ENV_BANK_INFO_CACHE_MAX_ENTRIES, str(DEFAULT_BANK_INFO_CACHE_MAX_ENTRIES))
            ),
            bank_alias_cache_ttl_seconds=float(
                os.getenv(ENV_BANK_ALIAS_CACHE_TTL_SECONDS, str(DEFAULT_BANK_ALIAS_CACHE_TTL_SECONDS))
            ),
            bank_alias_cache_max_entries=int(
                os.getenv(ENV_BANK_ALIAS_CACHE_MAX_ENTRIES, str(DEFAULT_BANK_ALIAS_CACHE_MAX_ENTRIES))
            ),
            bank_stats_cache_ttl_seconds=float(
                os.getenv(ENV_BANK_STATS_CACHE_TTL_SECONDS, str(DEFAULT_BANK_STATS_CACHE_TTL_SECONDS))
            ),
            bank_stats_cache_max_entries=int(
                os.getenv(ENV_BANK_STATS_CACHE_MAX_ENTRIES, str(DEFAULT_BANK_STATS_CACHE_MAX_ENTRIES))
            ),
            # Optimization flags
            skip_llm_verification=os.getenv(ENV_SKIP_LLM_VERIFICATION, "false").lower() == "true",
            # Retain settings
            retain_max_completion_tokens=int(
                os.getenv(ENV_RETAIN_MAX_COMPLETION_TOKENS, str(DEFAULT_RETAIN_MAX_COMPLETION_TOKENS))
            ),
            retain_chunk_size=int(os.getenv(ENV_RETAIN_CHUNK_SIZE, str(DEFAULT_RETAIN_CHUNK_SIZE))),
            retain_structured_chunk_size=_parse_optional_positive_int(
                ENV_RETAIN_STRUCTURED_CHUNK_SIZE,
                os.getenv(ENV_RETAIN_STRUCTURED_CHUNK_SIZE),
            ),
            retain_chunk_context_tokens=int(
                os.getenv(ENV_RETAIN_CHUNK_CONTEXT_TOKENS, str(DEFAULT_RETAIN_CHUNK_CONTEXT_TOKENS))
            ),
            retain_extract_causal_links=os.getenv(
                ENV_RETAIN_EXTRACT_CAUSAL_LINKS, str(DEFAULT_RETAIN_EXTRACT_CAUSAL_LINKS)
            ).lower()
            == "true",
            retain_optional_fact_dimensions=_parse_boolean_env(
                ENV_RETAIN_OPTIONAL_FACT_DIMENSIONS,
                DEFAULT_RETAIN_OPTIONAL_FACT_DIMENSIONS,
            ),
            retain_extraction_mode=_validate_extraction_mode(
                os.getenv(ENV_RETAIN_EXTRACTION_MODE, DEFAULT_RETAIN_EXTRACTION_MODE)
            ),
            retain_mission=os.getenv(ENV_RETAIN_MISSION) or DEFAULT_RETAIN_MISSION,
            retain_custom_instructions=os.getenv(ENV_RETAIN_CUSTOM_INSTRUCTIONS) or DEFAULT_RETAIN_CUSTOM_INSTRUCTIONS,
            retain_default_strategy=os.getenv(ENV_RETAIN_DEFAULT_STRATEGY) or DEFAULT_RETAIN_DEFAULT_STRATEGY,
            retain_strategies=DEFAULT_RETAIN_STRATEGIES,
            retain_batch_tokens=int(os.getenv(ENV_RETAIN_BATCH_TOKENS, str(DEFAULT_RETAIN_BATCH_TOKENS))),
            retain_entity_lookup=os.getenv(ENV_RETAIN_ENTITY_LOOKUP, DEFAULT_RETAIN_ENTITY_LOOKUP),
            retain_entity_resolution_batch_size=_parse_positive_int(
                ENV_RETAIN_ENTITY_RESOLUTION_BATCH_SIZE,
                os.getenv(ENV_RETAIN_ENTITY_RESOLUTION_BATCH_SIZE),
                DEFAULT_RETAIN_ENTITY_RESOLUTION_BATCH_SIZE,
            ),
            retain_entity_resolution_max_candidates=_parse_positive_int(
                ENV_RETAIN_ENTITY_RESOLUTION_MAX_CANDIDATES,
                os.getenv(ENV_RETAIN_ENTITY_RESOLUTION_MAX_CANDIDATES),
                DEFAULT_RETAIN_ENTITY_RESOLUTION_MAX_CANDIDATES,
            ),
            retain_batch_enabled=os.getenv(ENV_RETAIN_BATCH_ENABLED, str(DEFAULT_RETAIN_BATCH_ENABLED)).lower()
            == "true",
            retain_batch_poll_interval_seconds=int(
                os.getenv(ENV_RETAIN_BATCH_POLL_INTERVAL_SECONDS, str(DEFAULT_RETAIN_BATCH_POLL_INTERVAL_SECONDS))
            ),
            retain_chunk_batch_size=int(os.getenv(ENV_RETAIN_CHUNK_BATCH_SIZE, str(DEFAULT_RETAIN_CHUNK_BATCH_SIZE))),
            retain_memory_budget_mb=int(os.getenv(ENV_RETAIN_MEMORY_BUDGET_MB, str(DEFAULT_RETAIN_MEMORY_BUDGET_MB))),
            retain_attachment_max_size_mb=int(
                os.getenv(ENV_RETAIN_ATTACHMENT_MAX_SIZE_MB, str(DEFAULT_RETAIN_ATTACHMENT_MAX_SIZE_MB))
            ),
            retain_attachment_max_count=int(
                os.getenv(ENV_RETAIN_ATTACHMENT_MAX_COUNT, str(DEFAULT_RETAIN_ATTACHMENT_MAX_COUNT))
            ),
            retain_max_attachments_per_chunk=int(
                os.getenv(ENV_RETAIN_MAX_ATTACHMENTS_PER_CHUNK, str(DEFAULT_RETAIN_MAX_ATTACHMENTS_PER_CHUNK))
            ),
            # File storage
            file_storage_type=os.getenv(ENV_FILE_STORAGE_TYPE, DEFAULT_FILE_STORAGE_TYPE),
            file_storage_s3_bucket=os.getenv(ENV_FILE_STORAGE_S3_BUCKET) or None,
            file_storage_s3_region=os.getenv(ENV_FILE_STORAGE_S3_REGION) or None,
            file_storage_s3_endpoint=os.getenv(ENV_FILE_STORAGE_S3_ENDPOINT) or None,
            file_storage_s3_access_key_id=os.getenv(ENV_FILE_STORAGE_S3_ACCESS_KEY_ID) or None,
            file_storage_s3_secret_access_key=os.getenv(ENV_FILE_STORAGE_S3_SECRET_ACCESS_KEY) or None,
            file_storage_gcs_bucket=os.getenv(ENV_FILE_STORAGE_GCS_BUCKET) or None,
            file_storage_gcs_service_account_key=os.getenv(ENV_FILE_STORAGE_GCS_SERVICE_ACCOUNT_KEY) or None,
            file_storage_azure_container=os.getenv(ENV_FILE_STORAGE_AZURE_CONTAINER) or None,
            file_storage_azure_account_name=os.getenv(ENV_FILE_STORAGE_AZURE_ACCOUNT_NAME) or None,
            file_storage_azure_account_key=os.getenv(ENV_FILE_STORAGE_AZURE_ACCOUNT_KEY) or None,
            file_parser=_parse_str_list(os.getenv(ENV_FILE_PARSER, DEFAULT_FILE_PARSER)),
            file_parser_allowlist=_env_str_list(ENV_FILE_PARSER_ALLOWLIST),
            file_parser_markitdown_ocr_enabled=os.getenv(
                ENV_FILE_PARSER_MARKITDOWN_OCR_ENABLED,
                str(DEFAULT_FILE_PARSER_MARKITDOWN_OCR_ENABLED),
            ).lower()
            in ("1", "true", "yes", "on"),
            file_parser_markitdown_ocr_api_key=os.getenv(ENV_FILE_PARSER_MARKITDOWN_OCR_API_KEY) or None,
            file_parser_markitdown_ocr_base_url=os.getenv(ENV_FILE_PARSER_MARKITDOWN_OCR_BASE_URL) or None,
            file_parser_markitdown_ocr_model=os.getenv(ENV_FILE_PARSER_MARKITDOWN_OCR_MODEL) or None,
            file_parser_markitdown_ocr_prompt=os.getenv(
                ENV_FILE_PARSER_MARKITDOWN_OCR_PROMPT,
                DEFAULT_FILE_PARSER_MARKITDOWN_OCR_PROMPT,
            ),
            file_parser_markitdown_ocr_default_headers=json.loads(
                os.getenv(ENV_FILE_PARSER_MARKITDOWN_OCR_DEFAULT_HEADERS, "null")
            ),
            file_parser_iris_token=os.getenv(ENV_FILE_PARSER_IRIS_TOKEN) or None,
            file_parser_iris_org_id=os.getenv(ENV_FILE_PARSER_IRIS_ORG_ID) or None,
            file_parser_llama_parse_api_key=os.getenv(ENV_FILE_PARSER_LLAMA_PARSE_API_KEY) or None,
            file_conversion_max_batch_size_mb=int(
                os.getenv(ENV_FILE_CONVERSION_MAX_BATCH_SIZE_MB, str(DEFAULT_FILE_CONVERSION_MAX_BATCH_SIZE_MB))
            ),
            file_conversion_max_batch_size=int(
                os.getenv(ENV_FILE_CONVERSION_MAX_BATCH_SIZE, str(DEFAULT_FILE_CONVERSION_MAX_BATCH_SIZE))
            ),
            kb_embeddings_provider=os.getenv(ENV_KB_EMBEDDINGS_PROVIDER, DEFAULT_KB_EMBEDDINGS_PROVIDER).lower(),
            kb_embeddings_model=os.getenv(ENV_KB_EMBEDDINGS_MODEL) or None,
            kb_embeddings_api_key=os.getenv(ENV_KB_EMBEDDINGS_API_KEY) or None,
            kb_embeddings_dimensions=int(os.environ[ENV_KB_EMBEDDINGS_DIMENSIONS])
            if os.getenv(ENV_KB_EMBEDDINGS_DIMENSIONS)
            else None,
            kb_embeddings_device=os.getenv(ENV_KB_EMBEDDINGS_DEVICE) or None,
            kb_embeddings_base_url=os.getenv(ENV_KB_EMBEDDINGS_BASE_URL) or None,
            kb_embeddings_modalities=os.getenv(ENV_KB_EMBEDDINGS_MODALITIES, "text,image").lower(),
            kb_embeddings_batch_size=int(
                os.getenv(ENV_KB_EMBEDDINGS_BATCH_SIZE, str(DEFAULT_KB_EMBEDDINGS_BATCH_SIZE))
            ),
            kb_embeddings_max_in_flight=int(
                os.getenv(ENV_KB_EMBEDDINGS_MAX_IN_FLIGHT, str(DEFAULT_KB_EMBEDDINGS_MAX_IN_FLIGHT))
            ),
            kb_reranker_url=os.getenv(ENV_KB_RERANKER_URL) or None,
            kb_reranker_api_key=os.getenv(ENV_KB_RERANKER_API_KEY) or None,
            kb_reranker_model=os.getenv(ENV_KB_RERANKER_MODEL) or None,
            kb_reranker_max_tokens=int(os.getenv(ENV_KB_RERANKER_MAX_TOKENS, str(DEFAULT_KB_RERANKER_MAX_TOKENS))),
            kb_reranker_tokenizer=os.getenv(ENV_KB_RERANKER_TOKENIZER) or None,
            kb_reranker_images=_parse_boolean_env(ENV_KB_RERANKER_IMAGES, True),
            kb_reranker_query_images=_parse_boolean_env(ENV_KB_RERANKER_QUERY_IMAGES, False),
            kb_enable_reranking=_parse_boolean_env(ENV_KB_ENABLE_RERANKING, True),
            kb_image_tokens=int(os.getenv(ENV_KB_IMAGE_TOKENS, str(DEFAULT_KB_IMAGE_TOKENS))),
            kb_disabled_media_types=_parse_kb_media_types(os.getenv(ENV_KB_DISABLED_MEDIA_TYPES)),
            kb_max_file_mb=int(os.getenv(ENV_KB_MAX_FILE_MB, str(DEFAULT_KB_MAX_FILE_MB))),
            kb_max_file_mb_by_media_type=_parse_kb_size_limits(os.getenv(ENV_KB_MAX_FILE_MB_BY_MEDIA_TYPE)),
            kb_max_image_megapixels=int(os.getenv(ENV_KB_MAX_IMAGE_MEGAPIXELS, str(DEFAULT_KB_MAX_IMAGE_MEGAPIXELS))),
            kb_worker_memory_mb=int(os.getenv(ENV_KB_WORKER_MEMORY_MB, str(DEFAULT_KB_WORKER_MEMORY_MB))),
            kb_max_media_seconds=int(os.getenv(ENV_KB_MAX_MEDIA_SECONDS, str(DEFAULT_KB_MAX_MEDIA_SECONDS))),
            kb_max_video_work_seconds=int(
                os.getenv(ENV_KB_MAX_VIDEO_WORK_SECONDS, str(DEFAULT_KB_MAX_VIDEO_WORK_SECONDS))
            ),
            kb_max_pdf_pages=int(os.getenv(ENV_KB_MAX_PDF_PAGES, str(DEFAULT_KB_MAX_PDF_PAGES))),
            kb_audio_window_seconds=int(os.getenv(ENV_KB_AUDIO_WINDOW_SECONDS, str(DEFAULT_KB_AUDIO_WINDOW_SECONDS))),
            kb_video_window_seconds=int(os.getenv(ENV_KB_VIDEO_WINDOW_SECONDS, str(DEFAULT_KB_VIDEO_WINDOW_SECONDS))),
            kb_media_overlap_seconds=int(
                os.getenv(ENV_KB_MEDIA_OVERLAP_SECONDS, str(DEFAULT_KB_MEDIA_OVERLAP_SECONDS))
            ),
            kb_pdf_page_pixels=int(os.getenv(ENV_KB_PDF_PAGE_PIXELS, str(DEFAULT_KB_PDF_PAGE_PIXELS))),
            kb_keyword_weight=float(os.getenv(ENV_KB_KEYWORD_WEIGHT, str(DEFAULT_KB_KEYWORD_WEIGHT))),
            kb_pdf_bands=os.getenv(ENV_KB_PDF_BANDS, str(DEFAULT_KB_PDF_BANDS)).lower() == "true",
            kb_pdf_text_weight=float(os.getenv(ENV_KB_PDF_TEXT_WEIGHT, str(DEFAULT_KB_PDF_TEXT_WEIGHT))),
            kb_text_passage_tokens=int(os.getenv(ENV_KB_TEXT_PASSAGE_TOKENS, str(DEFAULT_KB_TEXT_PASSAGE_TOKENS))),
            kb_ingest_child_bytes=int(os.getenv(ENV_KB_INGEST_CHILD_BYTES, str(DEFAULT_KB_INGEST_CHILD_BYTES))),
            kb_ingest_memory_budget_mb=int(
                os.getenv(ENV_KB_INGEST_MEMORY_BUDGET_MB, str(DEFAULT_KB_INGEST_MEMORY_BUDGET_MB))
            ),
            kb_store_extension=os.getenv(ENV_KB_STORE_EXTENSION) or None,
            kb_ingest_strategies=_parse_ingest_strategies(os.getenv(ENV_KB_INGEST_STRATEGIES)),
            kb_ingest_default_strategy=os.getenv(ENV_KB_INGEST_DEFAULT_STRATEGY) or None,
            knowledge_banks=None,  # per bank only (bank config); no server-wide default
            reflect_kb_search_media_types=sorted(
                _parse_kb_media_types(os.getenv(ENV_REFLECT_KB_SEARCH_MEDIA_TYPES), ENV_REFLECT_KB_SEARCH_MEDIA_TYPES)
            )
            or DEFAULT_REFLECT_KB_SEARCH_MEDIA_TYPES,
            reflect_kb_search_images=os.getenv(
                ENV_REFLECT_KB_SEARCH_IMAGES, str(DEFAULT_REFLECT_KB_SEARCH_IMAGES)
            ).lower()
            == "true",
            reflect_kb_search_budget=_parse_reflect_kb_search_budget(os.getenv(ENV_REFLECT_KB_SEARCH_BUDGET)),
            mcp_server_instructions=os.getenv(ENV_MCP_SERVER_INSTRUCTIONS) or DEFAULT_MCP_SERVER_INSTRUCTIONS,
            reflect_kb_search_max_images=int(
                os.getenv(ENV_REFLECT_KB_SEARCH_MAX_IMAGES, str(DEFAULT_REFLECT_KB_SEARCH_MAX_IMAGES))
            ),
            reflect_kb_search_apply_tags=os.getenv(
                ENV_REFLECT_KB_SEARCH_APPLY_TAGS, str(DEFAULT_REFLECT_KB_SEARCH_APPLY_TAGS)
            ).lower()
            == "true",
            enable_file_upload_api=os.getenv(ENV_ENABLE_FILE_UPLOAD_API, str(DEFAULT_ENABLE_FILE_UPLOAD_API)).lower()
            == "true",
            file_delete_after_retain=os.getenv(
                ENV_FILE_DELETE_AFTER_RETAIN, str(DEFAULT_FILE_DELETE_AFTER_RETAIN)
            ).lower()
            == "true",
            store_document_text=os.getenv(ENV_STORE_DOCUMENT_TEXT, str(DEFAULT_STORE_DOCUMENT_TEXT)).lower() == "true",
            default_timezone=_validate_default_timezone(os.getenv(ENV_DEFAULT_TIMEZONE, DEFAULT_DEFAULT_TIMEZONE)),
            enable_document_export_api=os.getenv(
                ENV_ENABLE_DOCUMENT_EXPORT_API, str(DEFAULT_ENABLE_DOCUMENT_EXPORT_API)
            ).lower()
            == "true",
            enable_document_import_api=os.getenv(
                ENV_ENABLE_DOCUMENT_IMPORT_API, str(DEFAULT_ENABLE_DOCUMENT_IMPORT_API)
            ).lower()
            == "true",
            enable_kb=os.getenv(ENV_ENABLE_KB, str(DEFAULT_ENABLE_KB)).lower() == "true",
            # Observations settings (consolidated knowledge from facts)
            enable_observations=os.getenv(ENV_ENABLE_OBSERVATIONS, str(DEFAULT_ENABLE_OBSERVATIONS)).lower() == "true",
            enable_auto_consolidation=os.getenv(
                ENV_ENABLE_AUTO_CONSOLIDATION, str(DEFAULT_ENABLE_AUTO_CONSOLIDATION)
            ).lower()
            == "true",
            consolidation_use_decision_model=os.getenv(
                ENV_CONSOLIDATION_USE_DECISION_MODEL, str(DEFAULT_CONSOLIDATION_USE_DECISION_MODEL)
            ).lower()
            == "true",
            enable_observation_history=os.getenv(
                ENV_ENABLE_OBSERVATION_HISTORY, str(DEFAULT_ENABLE_OBSERVATION_HISTORY)
            ).lower()
            == "true",
            observation_history_max_entries=int(
                os.getenv(
                    ENV_OBSERVATION_HISTORY_MAX_ENTRIES,
                    str(DEFAULT_OBSERVATION_HISTORY_MAX_ENTRIES),
                )
            ),
            enable_mental_model_history=os.getenv(
                ENV_ENABLE_MENTAL_MODEL_HISTORY, str(DEFAULT_ENABLE_MENTAL_MODEL_HISTORY)
            ).lower()
            == "true",
            mental_model_history_max_entries=int(
                os.getenv(
                    ENV_MENTAL_MODEL_HISTORY_MAX_ENTRIES,
                    str(DEFAULT_MENTAL_MODEL_HISTORY_MAX_ENTRIES),
                )
            ),
            # Tolerate a set-but-empty value the way the reranker's _member_int does: this
            # ships commented out in .env.example, so an uncommented-but-unfilled `VAR=`
            # in a compose/env file must fall back to the default, not fail config load.
            mental_model_min_refresh_interval_seconds=max(
                0,
                int(
                    os.getenv(ENV_MENTAL_MODEL_MIN_REFRESH_INTERVAL_SECONDS, "").strip()
                    or DEFAULT_MENTAL_MODEL_MIN_REFRESH_INTERVAL_SECONDS
                ),
            ),
            page_default_trigger=json.loads(
                (os.getenv(ENV_PAGE_DEFAULT_TRIGGER) or os.getenv(ENV_PAGE_DEFAULT_TRIGGER_DEPRECATED) or "").strip()
                or "null"
            )
            or DEFAULT_PAGE_DEFAULT_TRIGGER,
            consolidation_batch_size=int(
                os.getenv(ENV_CONSOLIDATION_BATCH_SIZE, str(DEFAULT_CONSOLIDATION_BATCH_SIZE))
            ),
            consolidation_max_memories_per_round=int(
                os.getenv(
                    ENV_CONSOLIDATION_MAX_MEMORIES_PER_ROUND,
                    str(DEFAULT_CONSOLIDATION_MAX_MEMORIES_PER_ROUND),
                )
            ),
            consolidation_dedup_threshold=float(
                os.getenv(ENV_CONSOLIDATION_DEDUP_THRESHOLD, str(DEFAULT_CONSOLIDATION_DEDUP_THRESHOLD))
            ),
            consolidation_llm_batch_size=int(
                os.getenv(ENV_CONSOLIDATION_LLM_BATCH_SIZE, str(DEFAULT_CONSOLIDATION_LLM_BATCH_SIZE))
            ),
            consolidation_llm_parallelism=max(
                1,
                int(
                    os.getenv(
                        ENV_CONSOLIDATION_LLM_PARALLELISM,
                        str(DEFAULT_CONSOLIDATION_LLM_PARALLELISM),
                    )
                ),
            ),
            consolidation_max_tokens=int(
                os.getenv(ENV_CONSOLIDATION_MAX_TOKENS, str(DEFAULT_CONSOLIDATION_MAX_TOKENS))
            ),
            consolidation_max_completion_tokens=(
                _env_int_or(ENV_CONSOLIDATION_MAX_COMPLETION_TOKENS, DEFAULT_CONSOLIDATION_MAX_COMPLETION_TOKENS)
            ),
            consolidation_recall_budget=os.getenv(ENV_CONSOLIDATION_RECALL_BUDGET, DEFAULT_CONSOLIDATION_RECALL_BUDGET),
            consolidation_source_facts_max_tokens=int(
                os.getenv(ENV_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS, str(DEFAULT_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS))
            ),
            consolidation_source_facts_max_tokens_per_observation=int(
                os.getenv(
                    ENV_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS_PER_OBSERVATION,
                    str(DEFAULT_CONSOLIDATION_SOURCE_FACTS_MAX_TOKENS_PER_OBSERVATION),
                )
            ),
            consolidation_max_attempts=int(
                os.getenv(ENV_CONSOLIDATION_MAX_ATTEMPTS, str(DEFAULT_CONSOLIDATION_MAX_ATTEMPTS))
            ),
            # At least 1: 1 marks a fact failed on its first outage, as before #7025.
            consolidation_max_outage_retries=max(
                1, int(os.getenv(ENV_CONSOLIDATION_MAX_OUTAGE_RETRIES, str(DEFAULT_CONSOLIDATION_MAX_OUTAGE_RETRIES)))
            ),
            observations_mission=os.getenv(ENV_OBSERVATIONS_MISSION) or DEFAULT_OBSERVATIONS_MISSION,
            max_observations_per_scope=int(
                os.getenv(ENV_MAX_OBSERVATIONS_PER_SCOPE, str(DEFAULT_MAX_OBSERVATIONS_PER_SCOPE))
            ),
            observation_scope_limits=json.loads(os.getenv(ENV_OBSERVATION_SCOPE_LIMITS, "null"))
            or DEFAULT_OBSERVATION_SCOPE_LIMITS,
            default_observation_scopes=_parse_observation_scopes_env(os.getenv(ENV_DEFAULT_OBSERVATION_SCOPES))
            or DEFAULT_DEFAULT_OBSERVATION_SCOPES,
            consolidation_strategies=json.loads(os.getenv(ENV_CONSOLIDATION_STRATEGIES, "null"))
            or DEFAULT_CONSOLIDATION_STRATEGIES,
            entity_labels=None,
            entities_allow_free_form=True,
            memory_defense=None,
            # Database migrations
            run_migrations_on_startup=os.getenv(ENV_RUN_MIGRATIONS_ON_STARTUP, "true").lower() == "true",
            migration_isolation=_parse_migration_isolation(),
            migration_concurrency=int(os.getenv(ENV_MIGRATION_CONCURRENCY, str(DEFAULT_MIGRATION_CONCURRENCY))),
            # Database connection pool
            db_pool_min_size=int(os.getenv(ENV_DB_POOL_MIN_SIZE, str(DEFAULT_DB_POOL_MIN_SIZE))),
            db_pool_max_size=int(os.getenv(ENV_DB_POOL_MAX_SIZE, str(DEFAULT_DB_POOL_MAX_SIZE))),
            db_command_timeout=int(os.getenv(ENV_DB_COMMAND_TIMEOUT, str(DEFAULT_DB_COMMAND_TIMEOUT))),
            db_acquire_timeout=int(os.getenv(ENV_DB_ACQUIRE_TIMEOUT, str(DEFAULT_DB_ACQUIRE_TIMEOUT))),
            db_pool_slow_acquire_threshold_seconds=float(
                os.getenv(
                    ENV_DB_POOL_SLOW_ACQUIRE_THRESHOLD_SECONDS, str(DEFAULT_DB_POOL_SLOW_ACQUIRE_THRESHOLD_SECONDS)
                )
            ),
            db_statement_timeout=int(os.getenv(ENV_DB_STATEMENT_TIMEOUT, str(DEFAULT_DB_STATEMENT_TIMEOUT))),
            db_max_parallel_workers_per_gather=_parse_optional_non_negative_int(
                ENV_DB_MAX_PARALLEL_WORKERS_PER_GATHER,
                os.getenv(ENV_DB_MAX_PARALLEL_WORKERS_PER_GATHER),
            ),
            db_session_setup_on_acquire=_parse_boolean_env(
                ENV_DB_SESSION_SETUP_ON_ACQUIRE, DEFAULT_DB_SESSION_SETUP_ON_ACQUIRE
            ),
            entity_trgm_similarity_threshold=float(
                os.getenv(ENV_ENTITY_TRGM_SIMILARITY_THRESHOLD, str(DEFAULT_ENTITY_TRGM_SIMILARITY_THRESHOLD))
            ),
            entity_intrabatch_merge_similarity=float(
                os.getenv(ENV_ENTITY_INTRABATCH_MERGE_SIMILARITY, str(DEFAULT_ENTITY_INTRABATCH_MERGE_SIMILARITY))
            ),
            entity_merge_min_similarity=float(
                os.getenv(ENV_ENTITY_MERGE_MIN_SIMILARITY, str(DEFAULT_ENTITY_MERGE_MIN_SIMILARITY))
            ),
            model_init_timeout=float(os.getenv(ENV_MODEL_INIT_TIMEOUT, str(DEFAULT_MODEL_INIT_TIMEOUT))),
            # Worker configuration
            worker_enabled=os.getenv(ENV_WORKER_ENABLED, str(DEFAULT_WORKER_ENABLED)).lower() == "true",
            worker_id=os.getenv(ENV_WORKER_ID) or DEFAULT_WORKER_ID,
            worker_poll_interval_ms=int(os.getenv(ENV_WORKER_POLL_INTERVAL_MS, str(DEFAULT_WORKER_POLL_INTERVAL_MS))),
            worker_max_retries=int(os.getenv(ENV_WORKER_MAX_RETRIES, str(DEFAULT_WORKER_MAX_RETRIES))),
            worker_task_retry_backoff_seconds=int(
                os.getenv(
                    ENV_WORKER_TASK_RETRY_BACKOFF_SECONDS,
                    str(DEFAULT_WORKER_TASK_RETRY_BACKOFF_SECONDS),
                )
            ),
            worker_http_port=int(os.getenv(ENV_WORKER_HTTP_PORT, str(DEFAULT_WORKER_HTTP_PORT))),
            worker_max_slots=int(os.getenv(ENV_WORKER_MAX_SLOTS, str(DEFAULT_WORKER_MAX_SLOTS))),
            worker_shutdown_drain_seconds=float(
                os.getenv(ENV_WORKER_SHUTDOWN_DRAIN_SECONDS, str(DEFAULT_WORKER_SHUTDOWN_DRAIN_SECONDS))
            ),
            worker_slot_reservations=worker_slot_reservations,
            worker_consolidation_bank_priority=_parse_bank_priority(
                os.getenv(ENV_WORKER_CONSOLIDATION_BANK_PRIORITY, "")
            ),
            operation_retention_days=_parse_non_negative_int(
                ENV_OPERATION_RETENTION_DAYS,
                os.getenv(ENV_OPERATION_RETENTION_DAYS),
                DEFAULT_OPERATION_RETENTION_DAYS,
            ),
            operation_cleanup_batch_size=_parse_positive_int(
                ENV_OPERATION_CLEANUP_BATCH_SIZE,
                os.getenv(ENV_OPERATION_CLEANUP_BATCH_SIZE),
                DEFAULT_OPERATION_CLEANUP_BATCH_SIZE,
            ),
            retain_max_concurrent=int(os.getenv(ENV_RETAIN_MAX_CONCURRENT, str(DEFAULT_RETAIN_MAX_CONCURRENT))),
            retain_subbatch_concurrency=int(
                os.getenv(ENV_RETAIN_SUBBATCH_CONCURRENCY, str(DEFAULT_RETAIN_SUBBATCH_CONCURRENCY))
            ),
            retain_store_max_concurrent=int(
                os.getenv(ENV_RETAIN_STORE_MAX_CONCURRENT, str(DEFAULT_RETAIN_STORE_MAX_CONCURRENT))
            ),
            retain_wall_timeout=int(os.getenv(ENV_RETAIN_WALL_TIMEOUT, str(DEFAULT_RETAIN_WALL_TIMEOUT))),
            consolidation_wall_timeout=int(
                os.getenv(ENV_CONSOLIDATION_WALL_TIMEOUT, str(DEFAULT_CONSOLIDATION_WALL_TIMEOUT))
            ),
            # Reflect agent settings
            reflect_max_iterations=int(os.getenv(ENV_REFLECT_MAX_ITERATIONS, str(DEFAULT_REFLECT_MAX_ITERATIONS))),
            reflect_use_decision_model=os.getenv(
                ENV_REFLECT_USE_DECISION_MODEL, str(DEFAULT_REFLECT_USE_DECISION_MODEL)
            ).lower()
            == "true",
            mental_model_refresh_use_decision_model=os.getenv(
                ENV_MENTAL_MODEL_REFRESH_USE_DECISION_MODEL, str(DEFAULT_MENTAL_MODEL_REFRESH_USE_DECISION_MODEL)
            ).lower()
            == "true",
            mental_model_delta_use_decision_model=os.getenv(
                ENV_MENTAL_MODEL_DELTA_USE_DECISION_MODEL, str(DEFAULT_MENTAL_MODEL_DELTA_USE_DECISION_MODEL)
            ).lower()
            == "true",
            mental_model_delta_gate_max_memories=_parse_positive_int(
                ENV_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES,
                os.getenv(ENV_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES),
                DEFAULT_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES,
            ),
            reflect_max_context_tokens=int(
                os.getenv(ENV_REFLECT_MAX_CONTEXT_TOKENS, str(DEFAULT_REFLECT_MAX_CONTEXT_TOKENS))
            ),
            reflect_wall_timeout=int(os.getenv(ENV_REFLECT_WALL_TIMEOUT, str(DEFAULT_REFLECT_WALL_TIMEOUT))),
            reflect_mission=os.getenv(ENV_REFLECT_MISSION) or None,
            reflect_source_facts_max_tokens=int(
                os.getenv(ENV_REFLECT_SOURCE_FACTS_MAX_TOKENS, str(DEFAULT_REFLECT_SOURCE_FACTS_MAX_TOKENS))
            ),
            reflect_default_options=json.loads(os.getenv(ENV_REFLECT_DEFAULT_OPTIONS, "").strip() or "null")
            or DEFAULT_REFLECT_DEFAULT_OPTIONS,
            reflect_max_completion_tokens=(
                _env_int_or(ENV_REFLECT_MAX_COMPLETION_TOKENS, DEFAULT_REFLECT_MAX_COMPLETION_TOKENS)
            ),
            enable_text_search=os.getenv(ENV_ENABLE_TEXT_SEARCH, str(DEFAULT_ENABLE_TEXT_SEARCH)).lower()
            in ("true", "1", "yes"),
            enable_temporal_retrieval=os.getenv(
                ENV_ENABLE_TEMPORAL_RETRIEVAL, str(DEFAULT_ENABLE_TEMPORAL_RETRIEVAL)
            ).lower()
            in ("true", "1", "yes"),
            enable_graph_retrieval=os.getenv(ENV_ENABLE_GRAPH_RETRIEVAL, str(DEFAULT_ENABLE_GRAPH_RETRIEVAL)).lower()
            in ("true", "1", "yes"),
            enable_reranking=os.getenv(ENV_ENABLE_RERANKING, str(DEFAULT_ENABLE_RERANKING)).lower()
            in ("true", "1", "yes"),
            recall_prefer_observations=os.getenv(
                ENV_RECALL_PREFER_OBSERVATIONS, str(DEFAULT_RECALL_PREFER_OBSERVATIONS)
            ).lower()
            in ("true", "1", "yes"),
            recall_include_chunks=os.getenv(ENV_RECALL_INCLUDE_CHUNKS, str(DEFAULT_RECALL_INCLUDE_CHUNKS)).lower()
            in ("true", "1", "yes"),
            recall_max_tokens=int(os.getenv(ENV_RECALL_MAX_TOKENS, str(DEFAULT_RECALL_MAX_TOKENS))),
            recall_chunks_max_tokens=int(
                os.getenv(ENV_RECALL_CHUNKS_MAX_TOKENS, str(DEFAULT_RECALL_CHUNKS_MAX_TOKENS))
            ),
            recall_budget_function=_validate_recall_budget_function(
                os.getenv(ENV_RECALL_BUDGET_FUNCTION, DEFAULT_RECALL_BUDGET_FUNCTION)
            ),
            recall_budget_fixed_low=int(os.getenv(ENV_RECALL_BUDGET_FIXED_LOW, str(DEFAULT_RECALL_BUDGET_FIXED_LOW))),
            recall_budget_fixed_mid=int(os.getenv(ENV_RECALL_BUDGET_FIXED_MID, str(DEFAULT_RECALL_BUDGET_FIXED_MID))),
            recall_budget_fixed_high=int(
                os.getenv(ENV_RECALL_BUDGET_FIXED_HIGH, str(DEFAULT_RECALL_BUDGET_FIXED_HIGH))
            ),
            recall_budget_adaptive_low=float(
                os.getenv(ENV_RECALL_BUDGET_ADAPTIVE_LOW, str(DEFAULT_RECALL_BUDGET_ADAPTIVE_LOW))
            ),
            recall_budget_adaptive_mid=float(
                os.getenv(ENV_RECALL_BUDGET_ADAPTIVE_MID, str(DEFAULT_RECALL_BUDGET_ADAPTIVE_MID))
            ),
            recall_budget_adaptive_high=float(
                os.getenv(ENV_RECALL_BUDGET_ADAPTIVE_HIGH, str(DEFAULT_RECALL_BUDGET_ADAPTIVE_HIGH))
            ),
            recall_budget_min=int(os.getenv(ENV_RECALL_BUDGET_MIN, str(DEFAULT_RECALL_BUDGET_MIN))),
            recall_budget_max=int(os.getenv(ENV_RECALL_BUDGET_MAX, str(DEFAULT_RECALL_BUDGET_MAX))),
            # Disposition settings (None = fall back to DB value)
            disposition_skepticism=_env_int_or(ENV_DISPOSITION_SKEPTICISM, DEFAULT_DISPOSITION_SKEPTICISM),
            disposition_literalism=_env_int_or(ENV_DISPOSITION_LITERALISM, DEFAULT_DISPOSITION_LITERALISM),
            disposition_empathy=_env_int_or(ENV_DISPOSITION_EMPATHY, DEFAULT_DISPOSITION_EMPATHY),
            # OpenTelemetry tracing configuration
            otel_traces_enabled=os.getenv(ENV_OTEL_TRACES_ENABLED, str(DEFAULT_OTEL_TRACES_ENABLED)).lower()
            in ("true", "1", "yes"),
            otel_exporter_otlp_endpoint=os.getenv(ENV_OTEL_EXPORTER_OTLP_ENDPOINT) or None,
            otel_exporter_otlp_headers=os.getenv(ENV_OTEL_EXPORTER_OTLP_HEADERS) or None,
            otel_service_name=os.getenv(ENV_OTEL_SERVICE_NAME) or None,
            otel_deployment_environment=os.getenv(ENV_OTEL_DEPLOYMENT_ENVIRONMENT, DEFAULT_OTEL_DEPLOYMENT_ENVIRONMENT),
            metrics_include_bank_id=os.getenv(ENV_METRICS_INCLUDE_BANK_ID, str(DEFAULT_METRICS_INCLUDE_BANK_ID)).lower()
            in ("true", "1", "yes"),
            metrics_backlog_enabled=os.getenv(ENV_METRICS_BACKLOG_ENABLED, str(DEFAULT_METRICS_BACKLOG_ENABLED)).lower()
            in ("true", "1", "yes"),
            metrics_include_tenant=os.getenv(ENV_METRICS_INCLUDE_TENANT, str(DEFAULT_METRICS_INCLUDE_TENANT)).lower()
            in ("true", "1", "yes"),
            # Runtime-stall observability (static, server-level only)
            loop_watchdog_enabled=os.getenv(ENV_LOOP_WATCHDOG_ENABLED, str(DEFAULT_LOOP_WATCHDOG_ENABLED)).lower()
            in ("true", "1", "yes"),
            loop_watchdog_stall_threshold_ms=int(
                os.getenv(ENV_LOOP_WATCHDOG_STALL_THRESHOLD_MS, str(DEFAULT_LOOP_WATCHDOG_STALL_THRESHOLD_MS))
            ),
            loop_watchdog_poll_interval_ms=int(
                os.getenv(ENV_LOOP_WATCHDOG_POLL_INTERVAL_MS, str(DEFAULT_LOOP_WATCHDOG_POLL_INTERVAL_MS))
            ),
            db_acquire_warn_threshold_ms=int(
                os.getenv(ENV_DB_ACQUIRE_WARN_THRESHOLD_MS, str(DEFAULT_DB_ACQUIRE_WARN_THRESHOLD_MS))
            ),
            # Audit log configuration (static, server-level only)
            audit_log_enabled=os.getenv(ENV_AUDIT_LOG_ENABLED, str(DEFAULT_AUDIT_LOG_ENABLED)).lower() == "true",
            audit_log_actions=[
                a.strip() for a in os.getenv(ENV_AUDIT_LOG_ACTIONS, DEFAULT_AUDIT_LOG_ACTIONS).split(",") if a.strip()
            ],
            audit_log_retention_days=int(
                os.getenv(ENV_AUDIT_LOG_RETENTION_DAYS, str(DEFAULT_AUDIT_LOG_RETENTION_DAYS))
            ),
            # Retain reliability configuration (static, server-level only)
            fail_on_extraction_errors=os.getenv(
                ENV_FAIL_ON_EXTRACTION_ERRORS, str(DEFAULT_FAIL_ON_EXTRACTION_ERRORS)
            ).lower()
            == "true",
            # LLM request tracing configuration (static, server-level only)
            llm_trace_enabled=os.getenv(ENV_LLM_TRACE_ENABLED, str(DEFAULT_LLM_TRACE_ENABLED)).lower() == "true",
            llm_trace_scopes=[
                s.strip() for s in os.getenv(ENV_LLM_TRACE_SCOPES, DEFAULT_LLM_TRACE_SCOPES).split(",") if s.strip()
            ],
            llm_trace_exclude_scopes=[
                s.strip()
                for s in os.getenv(ENV_LLM_TRACE_EXCLUDE_SCOPES, DEFAULT_LLM_TRACE_EXCLUDE_SCOPES).split(",")
                if s.strip()
            ],
            llm_trace_retention_days=int(
                os.getenv(ENV_LLM_TRACE_RETENTION_DAYS, str(DEFAULT_LLM_TRACE_RETENTION_DAYS))
            ),
            llm_trace_max_chars=int(os.getenv(ENV_LLM_TRACE_MAX_CHARS, str(DEFAULT_LLM_TRACE_MAX_CHARS))),
            llm_trace_delete_with_document=os.getenv(
                ENV_LLM_TRACE_DELETE_WITH_DOCUMENT, str(DEFAULT_LLM_TRACE_DELETE_WITH_DOCUMENT)
            ).lower()
            == "true",
            # Background maintenance configuration (static, server-level only)
            consolidation_reconcile_interval_seconds=int(
                os.getenv(
                    ENV_CONSOLIDATION_RECONCILE_INTERVAL_SECONDS,
                    str(DEFAULT_CONSOLIDATION_RECONCILE_INTERVAL_SECONDS),
                )
            ),
            mental_model_refresh_tick_seconds=int(
                os.getenv(
                    ENV_MENTAL_MODEL_REFRESH_TICK_SECONDS,
                    str(DEFAULT_MENTAL_MODEL_REFRESH_TICK_SECONDS),
                )
            ),
            retention_sweep_interval_seconds=_parse_non_negative_int(
                ENV_RETENTION_SWEEP_INTERVAL_SECONDS,
                os.getenv(ENV_RETENTION_SWEEP_INTERVAL_SECONDS),
                DEFAULT_RETENTION_SWEEP_INTERVAL_SECONDS,
            ),
            vector_index_min_rows=_parse_non_negative_int(
                ENV_VECTOR_INDEX_MIN_ROWS,
                os.getenv(ENV_VECTOR_INDEX_MIN_ROWS),
                DEFAULT_VECTOR_INDEX_MIN_ROWS,
            ),
            vector_index_maintenance_min_interval_seconds=_parse_non_negative_int(
                ENV_VECTOR_INDEX_MAINTENANCE_MIN_INTERVAL_SECONDS,
                os.getenv(ENV_VECTOR_INDEX_MAINTENANCE_MIN_INTERVAL_SECONDS),
                DEFAULT_VECTOR_INDEX_MAINTENANCE_MIN_INTERVAL_SECONDS,
            ),
            operation_cleanup_interval_seconds=_parse_non_negative_int(
                ENV_OPERATION_CLEANUP_INTERVAL_SECONDS,
                os.getenv(ENV_OPERATION_CLEANUP_INTERVAL_SECONDS),
                DEFAULT_OPERATION_CLEANUP_INTERVAL_SECONDS,
            ),
            attachment_sweep_interval_seconds=_parse_non_negative_int(
                ENV_ATTACHMENT_SWEEP_INTERVAL_SECONDS,
                os.getenv(ENV_ATTACHMENT_SWEEP_INTERVAL_SECONDS),
                DEFAULT_ATTACHMENT_SWEEP_INTERVAL_SECONDS,
            ),
            maintenance_start_jitter_seconds=_parse_non_negative_int(
                ENV_MAINTENANCE_START_JITTER_SECONDS,
                os.getenv(ENV_MAINTENANCE_START_JITTER_SECONDS),
                DEFAULT_MAINTENANCE_START_JITTER_SECONDS,
            ),
            # Webhook configuration (static, server-level only)
            webhook_url=os.getenv(ENV_WEBHOOK_URL) or DEFAULT_WEBHOOK_URL,
            webhook_secret=os.getenv(ENV_WEBHOOK_SECRET) or DEFAULT_WEBHOOK_SECRET,
            webhook_event_types=[
                t.strip()
                for t in os.getenv(ENV_WEBHOOK_EVENT_TYPES, DEFAULT_WEBHOOK_EVENT_TYPES).split(",")
                if t.strip()
            ],
            webhook_allowed_hosts=[h.strip() for h in os.getenv(ENV_WEBHOOK_ALLOWED_HOSTS, "").split(",") if h.strip()],
            webhook_expose_response_body=_parse_boolean_env(
                ENV_WEBHOOK_EXPOSE_RESPONSE_BODY, DEFAULT_WEBHOOK_EXPOSE_RESPONSE_BODY
            ),
            # Lower-cased here so the transports can match incoming header names
            # case-insensitively (HTTP header names are case-insensitive) without
            # re-normalising the allowlist on every request.
            extension_passthrough_headers=[
                h.lower() for h in _parse_str_list(os.getenv(ENV_EXTENSION_PASSTHROUGH_HEADERS, ""))
            ],
        )
        return config

    def get_llm_base_url(self) -> str:
        """Get the LLM base URL, with provider-specific defaults."""
        if self.llm_base_url:
            return self.llm_base_url

        provider = self.llm_provider.lower()
        if provider == "groq":
            return "https://api.groq.com/openai/v1"
        elif provider == "ollama":
            return "http://localhost:11434/v1"
        elif provider == "ollama-cloud":
            return "https://ollama.com/v1"
        elif provider == "lmstudio":
            return "http://localhost:1234/v1"
        else:
            return ""

    def get_python_log_level(self) -> int:
        """Get the Python logging level from the configured log level string."""
        log_level_map = {
            "critical": logging.CRITICAL,
            "error": logging.ERROR,
            "warning": logging.WARNING,
            "info": logging.INFO,
            "debug": logging.DEBUG,
            "trace": logging.DEBUG,  # Python doesn't have TRACE, use DEBUG
        }
        return log_level_map.get(self.log_level.lower(), logging.INFO)

    def configure_logging(self) -> None:
        """Configure Python logging based on the log level and format.

        When log_format is "json", outputs structured JSON logs with a severity
        field that GCP Cloud Logging can parse for proper log level categorization.
        """
        root_logger = logging.getLogger()
        root_logger.setLevel(self.get_python_log_level())

        # Remove existing handlers
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

        # Create handler writing to stdout (GCP treats stderr as ERROR)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(self.get_python_log_level())

        if self.log_format == "json":
            allowed = frozenset(self.log_json_fields) if self.log_json_fields else None
            handler.setFormatter(JsonFormatter(allowed_fields=allowed))
        else:
            handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))

        root_logger.addHandler(handler)

        # Silence noisy third-party loggers
        logging.getLogger("google_genai.models").setLevel(logging.WARNING)

    def has_mental_model_refresh_llm_override(self) -> bool:
        """True when any ``HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_*`` var is set.

        False is the backwards-compatible path: the automatic refresh keeps running
        on the reflect LLM — literally the same object, so nothing about it changes
        (issue #4463).
        """
        return any(
            getattr(self, f.name) not in (None, [], {})
            for f in fields(self)
            if f.name.startswith("mental_model_refresh_llm_")
        )

    def decision_model_config(self, operation: DecisionModelOperation) -> DecisionModelConfig | None:
        """The decision model ``operation`` uses, or None when it has none.

        The operation's provider is its override when set, else the global one. Key, model
        and URL then come from the operation's override, else from the global setting, but
        only when the operation uses the global provider: a key or model meant for another
        provider is never borrowed. Anything still unset takes the provider's default. An
        operation can set its provider to "none" to opt out, or name one when no global
        decision model is set up.
        """
        own_provider = getattr(self, f"{operation}_decision_model_provider")
        provider = (own_provider or self.decision_model_provider or DEFAULT_DECISION_MODEL_PROVIDER).lower()
        if provider not in DECISION_MODEL_PROVIDERS:
            raise ValueError(
                f"Unknown decision model provider for {operation}: {provider!r}. "
                f"Supported: {', '.join(DECISION_MODEL_PROVIDERS)}"
            )
        if provider == "none":
            return None
        # Hindsight's decision model is set up for consolidation, reflect and pages. Recall keeps
        # its reranker unless the recall override names it: on recall the reranker evaluated better.
        if provider == "hindsight" and operation == "recall" and own_provider is None:
            return None
        defaults = DECISION_MODEL_PROVIDER_DEFAULTS[provider]
        inherits_global = provider == (self.decision_model_provider or "").lower()

        def setting(name: str) -> str | None:
            own = getattr(self, f"{operation}_decision_model_{name}")
            if own is not None or not inherits_global:
                return own
            return getattr(self, f"decision_model_{name}")

        base_url = setting("base_url") or defaults.base_url
        if self.decision_model_max_request_tokens:
            max_request_tokens: int | None = self.decision_model_max_request_tokens
        elif defaults.default_url_fits_requests and (base_url or "").rstrip("/") == defaults.base_url:
            max_request_tokens = None
        else:
            max_request_tokens = defaults.max_request_tokens or DEFAULT_DECISION_MODEL_MAX_REQUEST_TOKENS
        # Checked here, not on the first request: a ceiling no request fits, or a cap no
        # request gets through, would otherwise surface as every decision failing.
        if self.decision_model_timeout <= 0:
            raise ValueError(f"{ENV_DECISION_MODEL_TIMEOUT} must be positive, not {self.decision_model_timeout}")
        if self.decision_model_max_concurrent < 1:
            raise ValueError(
                f"{ENV_DECISION_MODEL_MAX_CONCURRENT} must be at least 1, not {self.decision_model_max_concurrent}"
            )
        if max_request_tokens is not None and max_request_tokens < MIN_DECISION_MODEL_MAX_REQUEST_TOKENS:
            raise ValueError(
                f"{ENV_DECISION_MODEL_MAX_REQUEST_TOKENS} must be at least {MIN_DECISION_MODEL_MAX_REQUEST_TOKENS}, "
                f"not {max_request_tokens}"
            )

        def required(value: str | None, env_setting: str) -> str:
            if not value:
                raise ValueError(
                    f"HINDSIGHT_API_DECISION_MODEL_{env_setting} (or {_decision_model_env(operation, env_setting)}) "
                    f"is required when the {operation} decision model provider is {provider!r}"
                )
            return value

        # The endpoint's model, not the provider, decides the vocabulary: a System One
        # endpoint serving another model than Jev sets it.
        tokenizer = self.decision_model_tokenizer or defaults.tokenizer
        if tokenizer is not None:
            from .engine.token_encoding import check_encoding

            try:
                check_encoding(tokenizer)
            except ValueError as err:
                raise ValueError(f"{ENV_DECISION_MODEL_TOKENIZER}: {err}") from err
        api_key = setting("api_key")
        if not api_key and provider == "hindsight":
            # Imported here: cloud_auth pulls in aiohttp's server, which only this provider needs.
            from .engine.providers.cloud_auth import saved_api_key

            api_key = saved_api_key()
            if not api_key:
                raise ValueError(
                    "The hindsight decision model needs a key: run `hindsight-admin cloud login`, "
                    f"or set HINDSIGHT_API_DECISION_MODEL_API_KEY (or {_decision_model_env(operation, 'API_KEY')})"
                )
        return DecisionModelConfig(
            provider=provider,
            api_key=required(api_key, "API_KEY"),
            model=setting("model") or defaults.model,
            base_url=required(base_url, "BASE_URL"),
            timeout=self.decision_model_timeout,
            max_concurrent=self.decision_model_max_concurrent,
            max_request_tokens=max_request_tokens,
            tokenizer=tokenizer,
            vision=self.decision_model_vision,
        )

    def log_config(self) -> None:
        """Log the current configuration (without sensitive values)."""
        logger.info(f"Database: {mask_network_location(self.database_url)} (schema: {self.database_schema})")
        if self.read_database_url:
            logger.info(f"Read database (recall queries only): {mask_network_location(self.read_database_url)}")
        if self.migration_database_url:
            logger.info(f"Migration database: {mask_network_location(self.migration_database_url)}")
        logger.info(f"LLM: provider={self.llm_provider}, model={self.llm_model}")
        if self.retain_llm_provider or self.retain_llm_model:
            retain_provider = self.retain_llm_provider or self.llm_provider
            retain_model = self.retain_llm_model or self.llm_model
            logger.info(f"LLM (retain): provider={retain_provider}, model={retain_model}")
        if self.reflect_llm_provider or self.reflect_llm_model:
            reflect_provider = self.reflect_llm_provider or self.llm_provider
            reflect_model = self.reflect_llm_model or self.llm_model
            logger.info(f"LLM (reflect): provider={reflect_provider}, model={reflect_model}")
        if self.consolidation_llm_provider or self.consolidation_llm_model:
            consolidation_provider = self.consolidation_llm_provider or self.llm_provider
            consolidation_model = self.consolidation_llm_model or self.llm_model
            logger.info(f"LLM (consolidation): provider={consolidation_provider}, model={consolidation_model}")
        if self.has_mental_model_refresh_llm_override():
            refresh_provider = self.mental_model_refresh_llm_provider or self.reflect_llm_provider or self.llm_provider
            refresh_model = self.mental_model_refresh_llm_model or self.reflect_llm_model or self.llm_model
            logger.info(f"LLM (mental model refresh): provider={refresh_provider}, model={refresh_model}")
        logger.info(f"Embeddings: provider={self.embeddings_provider}")
        if self.query_embeddings is not None:
            logger.info(f"Embeddings (query): provider={self.query_embeddings.embeddings_provider}")
        if self.passage_embeddings is not None:
            logger.info(f"Embeddings (passage): provider={self.passage_embeddings.embeddings_provider}")
        if self.decision_model_config("recall") is not None:
            logger.info("Reranker: replaced by the decision model in recall")
        else:
            logger.info(f"Reranker: provider={self.reranker_provider}")
        from ._thread_limits import native_thread_summary

        logger.info(native_thread_summary())
        for operation in DECISION_MODEL_OPERATIONS:
            if decision_model := self.decision_model_config(operation):
                logger.info(
                    f"Decision model ({operation}): provider={decision_model.provider}, model={decision_model.model}"
                )
        logger.info(f"Graph retriever: {self.graph_retriever}")


# Cached config instance
_config_cache: HindsightConfig | None = None


def _parse_migration_isolation() -> str:
    """Validate HINDSIGHT_API_MIGRATION_ISOLATION, defaulting to "false".

    Rejects an unknown value rather than silently falling back: getting this wrong
    means migrations quietly run in the wrong process, which is invisible until
    something else breaks.
    """
    raw = os.getenv(ENV_MIGRATION_ISOLATION, DEFAULT_MIGRATION_ISOLATION).strip().lower()
    if raw not in MIGRATION_ISOLATION_CHOICES:
        raise ValueError(
            f"{ENV_MIGRATION_ISOLATION} must be one of {', '.join(MIGRATION_ISOLATION_CHOICES)}, got {raw!r}"
        )
    return raw


#: What a function that reads only STATIC config fields accepts.
#:
#: ``get_config()`` hands back a :class:`StaticConfigProxy`, not a :class:`HindsightConfig` --
#: the proxy forwards every static field to the model it wraps and raises on the bank-configurable
#: ones, which is the whole point of it. They are still distinct types, so a parameter annotated as
#: the model alone rejects what ``get_config()`` returns, and the callers that pass it through are
#: correct code a nominal check reads as wrong. Annotate such a parameter with this instead of
#: widening to ``Any``, which would give up the checking on every other field.
#:
#: A function that needs a BANK-resolved value takes ``HindsightConfig`` on its own: those come
#: from ``ConfigResolver.resolve_full_config``, never from the proxy, and accepting the proxy there
#: would be accepting an object that raises on the very field being read.
ConfigLike = Union["HindsightConfig", "StaticConfigProxy"]


def get_config() -> StaticConfigProxy:
    """
    Get global configuration with ONLY static (non-configurable) fields accessible.

    This returns a proxy that prevents access to bank-configurable fields
    (like enable_observations, retain_chunk_size, etc.).

    For bank-specific configuration, use:
        config_resolver.resolve_full_config(bank_id, context)

    This design prevents accidentally using global defaults when bank-specific
    overrides exist.

    Returns:
        StaticConfigProxy that only exposes static infrastructure fields

    Raises:
        ConfigFieldAccessError: If you try to access a bank-configurable field
    """
    return StaticConfigProxy(_get_raw_config())


def _get_raw_config() -> HindsightConfig:
    """
    Get raw config (internal use only).

    INTERNAL USE ONLY. Do not use this directly in application code.
    Use get_config() for static fields or ConfigResolver.resolve_full_config() for bank-specific config.
    """
    global _config_cache
    if _config_cache is None:
        _config_cache = HindsightConfig.from_env()
    return _config_cache


def clear_config_cache() -> None:
    """Clear the config cache. Useful for testing or reloading config."""
    global _config_cache
    _config_cache = None
