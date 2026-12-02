"""Shared MCP tool implementations for Hindsight.

This module provides the core tool logic used by both:
- mcp_local.py (stdio transport for Claude Code)
- api/mcp.py (HTTP transport for API server)
"""

import json
import logging
import time
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Annotated, Any, Callable, Literal, get_args

from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from mcp import types as mcp_types
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationInfo, field_validator, model_validator

from hindsight_api import MemoryEngine
from hindsight_api.config import (
    DEFAULT_MCP_RECALL_DESCRIPTION,
    DEFAULT_MCP_RETAIN_DESCRIPTION,
    get_config,
)
from hindsight_api.engine import page_markdown
from hindsight_api.engine.audit import AuditEntry, AuditLogger
from hindsight_api.engine.memory_engine import KEEP_PARENT
from hindsight_api.engine.response_models import (
    VALID_RECALL_FACT_TYPES,
    Budget,
    MinScores,
    RerankOptions,
    TemporalWindow,
)
from hindsight_api.engine.search.tags import TagGroup, TagsMatch
from hindsight_api.engine.stored_dates import is_placeholder_date
from hindsight_api.extensions import OperationValidationError
from hindsight_api.models import RequestContext
from hindsight_api.pagination import TRIM_TO_PAGE, trim_to

if TYPE_CHECKING:
    from hindsight_api.knowledge.service import KnowledgeService

_TAG_GROUP_LIST_ADAPTER = TypeAdapter(list[TagGroup])

# Paging bounds for the list tools. They match the HTTP endpoints' Query bounds
# so a limit rejected over HTTP is rejected over MCP too (#4859), and a limit over
# the cap is trimmed to it on both.
_Offset = Annotated[int, Field(ge=0)]
_Limit = Annotated[int, Field(ge=0), TRIM_TO_PAGE]
_PositiveLimit = Annotated[int, Field(ge=1), TRIM_TO_PAGE]
_OperationsLimit = Annotated[int, Field(ge=1), trim_to(100)]

# All tools available in the system (explicit list — no wildcards).
# Defined here (shared module) to avoid circular imports with api/mcp.py.
# Old tool names -> new, from when pages were called "knowledge pages". An allow-list
# (env, bank config or MCPToolsConfig.tools) that names an old tool still enables it, and a
# call by an old name still runs the tool (hidden: never listed). Remove in 2.x.
_RENAMED_TOOLS: dict[str, str] = {
    "get_knowledge_base_tree": "get_page_tree",
    "search_knowledge_base": "search_pages",
    "get_knowledge_page": "get_page",
    "create_knowledge_folder": "create_page_folder",
    "create_knowledge_page": "create_page",
    "update_knowledge_node": "update_page_node",
    "delete_knowledge_node": "delete_page_node",
}


def canonical_tool_names(names: Iterable[str]) -> set[str]:
    """Map any old tool names in ``names`` to their current names."""
    return {_RENAMED_TOOLS.get(name, name) for name in names}


_ALL_TOOLS: frozenset[str] = frozenset(
    {
        "retain",
        "sync_retain",
        "recall",
        "reflect",
        "list_banks",
        "create_bank",
        "list_mental_models",
        "get_mental_model",
        "create_mental_model",
        "update_mental_model",
        "delete_mental_model",
        "refresh_mental_model",
        "clear_mental_model",
        "list_directives",
        "create_directive",
        "delete_directive",
        "list_memories",
        "get_memory",
        "update_memory",
        "invalidate_memory",
        "list_documents",
        "get_document",
        "delete_document",
        "list_operations",
        "get_operation",
        "cancel_operation",
        "list_tags",
        "get_bank",
        "get_bank_stats",
        "update_bank",
        "delete_bank",
        "clear_memories",
        "get_page_tree",
        "search_pages",
        "get_page",
        "create_page_folder",
        "create_page",
        "update_page_node",
        "delete_page_node",
    }
)

# Knowledge-bank tools. The multi-bank endpoint (/mcp/) lists them beside the memory-bank tools;
# a single knowledge bank has its own endpoint, /mcp/kb/{bank_id}/, which lists only these.
_KNOWLEDGE_TOOLS: frozenset[str] = frozenset(
    {
        "list_knowledge_banks",
        "create_knowledge_bank",
        "get_knowledge_bank",
        "delete_knowledge_bank",
        "search_knowledge_bank",
        "ingest_knowledge_text",
        "list_knowledge_documents",
        "get_knowledge_document",
        "delete_knowledge_document",
        "list_knowledge_tags",
    }
)
_ALL_TOOLS = _ALL_TOOLS | _KNOWLEDGE_TOOLS

logger = logging.getLogger(__name__)


class MentalModelTriggerInput(BaseModel):
    """The refresh policy of a mental model or page, as an MCP tool input.

    Mirrors the HTTP ``MentalModelTrigger`` field for field — an agent that read
    the API docs must not have a call rejected for naming a setting that exists.
    ``tests/test_mcp_tools.py::test_trigger_input_covers_every_http_trigger_field``
    fails if the two drift apart.

    The one deliberate difference is that every field is optional with no default:
    the HTTP model fills unset fields with its own defaults, which makes a partial
    trigger silently reset the rest, while these tools send only what the caller
    actually set (``model_dump(exclude_unset=True)``) and the engine merges that
    over the stored trigger. Passing an explicit ``null`` still clears a setting.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["full", "delta"] | None = Field(
        default=None,
        description=(
            "Refresh mode. 'full' regenerates the content from scratch on each refresh; 'delta' makes "
            "surgical edits to the existing content, preserving unchanged sections byte-for-byte. Delta "
            "falls back to a full regeneration when there is no existing content or the source_query changed."
        ),
    )
    refresh_after_consolidation: bool | None = Field(
        default=None,
        description="Refresh automatically after observations are consolidated. Mutually exclusive with refresh_cron.",
    )
    refresh_cron: str | None = Field(
        default=None,
        description=(
            "UTC five-field cron schedule, e.g. '0 3 * * *' for daily at 03:00 UTC. A scheduled refresh runs "
            "only when the model is stale, so an unchanged scope costs no LLM call. Mutually exclusive with "
            "refresh_after_consolidation. null = no schedule."
        ),
    )
    full_refresh_cron: str | None = Field(
        default=None,
        description=(
            "UTC five-field cron schedule for a scheduled FULL refresh, e.g. '0 3 * * 0' for Sundays at 03:00 "
            "UTC: the content is regenerated from scratch on this schedule whatever 'mode' says, to clear the "
            "drift delta edits accumulate. Independent of refresh_cron and refresh_after_consolidation, and "
            "it does not change 'mode'. Skipped when no refresh ran since the last full one. null = no schedule."
        ),
    )
    min_refresh_interval_seconds: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Minimum seconds between two AUTOMATIC refreshes. A trigger that arrives sooner is queued and "
            "parked until the window expires, and further triggers fold into that one queued refresh, so a "
            "burst of retains costs one refresh. Explicit refreshes ignore it. 0 disables the floor; null "
            "falls back to the bank/global setting."
        ),
    )
    fact_types: list[Literal["world", "experience", "observation"]] | None = Field(
        default=None,
        description="Fact types to retrieve during refresh; null includes all of world, experience and observation.",
    )
    exclude_mental_models: bool | None = Field(
        default=None,
        description="Exclude ALL mental models from the refresh's reflect loop, so a model never reflects on its siblings.",
    )
    exclude_mental_model_ids: list[str] | None = Field(
        default=None, description="Exclude specific mental models from the refresh's reflect loop, by ID."
    )
    tags_match: TagsMatch | None = Field(
        default=None,
        description=(
            "How this model's tags select memories during refresh: any, all, any_strict, all_strict, or exact. "
            "Unset means 'all_strict' for a tagged model and 'any' for an untagged one."
        ),
    )
    # Plain JSON objects, not list[TagGroup]: TagGroup nests itself (and/or/not hold
    # more groups), so its JSON schema is recursive. Some LLM providers reject a
    # recursive tool schema and fail the whole request, not just this tool (#5013).
    # validate_tag_groups below still checks the shape, same as recall does.
    tag_groups: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Compound boolean tag expressions used during refresh INSTEAD of the model's flat tags. When set, "
            "the model's own tags are not used for filtering. Each group is a leaf "
            "{'tags': [...], 'match': 'any'|'all'|'any_strict'|'all_strict'|'exact'} or a compound "
            "{'and': [groups]}, {'or': [groups]}, {'not': group}, nested to any depth."
        ),
    )
    include_chunks: bool | None = Field(
        default=None,
        description="Override whether the refresh's internal recall returns raw chunk text. null = bank/global default.",
    )
    recall_max_tokens: int | None = Field(
        default=None,
        description="Override the token budget for facts from the refresh's internal recall. null = bank/global default.",
    )
    recall_chunks_max_tokens: int | None = Field(
        default=None,
        description="Override the token budget for raw chunks from the refresh's internal recall. null = bank/global default.",
    )
    budget: Budget | None = Field(
        default=None,
        description=(
            "How many agent steps a refresh may spend, as a multiple of the server's reflect iteration "
            "limit: 'low' halves it, 'mid' keeps it, 'high' doubles it. null = mid."
        ),
    )
    reflect_search_observations_max_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Override the token budget for the refresh's search_observations calls. Lowering it drops the "
            "lowest-ranked observations and shrinks the reflect context. null = the shipped 5000."
        ),
    )
    reflect_search_observations_include_entities: bool | None = Field(
        default=None,
        description=(
            "Override whether search_observations attaches resolved entity names, which can be over half the "
            "tool payload. null = enabled."
        ),
    )
    response_schema: dict | None = Field(
        default=None,
        description=(
            "JSON Schema for structured output. Each refresh then also stores a parsed result under "
            "reflect_response.structured_output, alongside the markdown content."
        ),
    )
    keep_trace: bool | None = Field(
        default=None,
        description=(
            "Record how each refresh reached its result under reflect_response.trace (mode and why, resolved "
            "scope and window, facts retrieved vs used, tool and LLM calls, delta operations). Only the latest "
            "refresh's trace is kept. This is the only way to diagnose a cron- or consolidation-driven refresh, "
            "since nobody watches those run."
        ),
    )

    @field_validator("refresh_cron", "full_refresh_cron")
    @classmethod
    def validate_refresh_cron(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        from croniter import croniter

        # An empty string reads as "no schedule", not as a malformed one — same
        # normalisation the HTTP model does, so the two accept the same input.
        value = value.strip()
        if not value:
            return None
        if not croniter.is_valid(value):
            raise ValueError(f"{info.field_name} is not a valid cron expression: {value!r}")
        return value

    @field_validator("tag_groups")
    @classmethod
    def validate_tag_groups(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if value is None:
            return None
        # Round-trip through TagGroup so the engine gets the same canonical dicts the
        # typed field used to dump (e.g. a 'filters' key comes out as 'and'/'or').
        groups = _TAG_GROUP_LIST_ADAPTER.validate_python(value)
        return _TAG_GROUP_LIST_ADAPTER.dump_python(groups, by_alias=True, exclude_unset=True)

    @field_validator("fact_types")
    @classmethod
    def validate_fact_types(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and not value:
            raise ValueError("fact_types must not be empty; use null to include all fact types")
        return value

    @model_validator(mode="after")
    def validate_refresh_exclusivity(self) -> "MentalModelTriggerInput":
        if self.refresh_after_consolidation and self.refresh_cron:
            raise ValueError(
                "refresh_after_consolidation and refresh_cron are mutually exclusive: "
                "a mental model refreshes either after consolidation or on a cron schedule, not both."
            )
        return self


def _mental_model_trigger_patch(
    trigger: MentalModelTriggerInput | None,
    *,
    tags_match: str | None = None,
    refresh_after_consolidation: bool | None = None,
) -> dict[str, Any] | None:
    """The trigger patch to send down, folding in the legacy flat MCP arguments.

    ``tags_match`` and ``trigger_refresh_after_consolidation`` predate the trigger
    object and stay accepted as shorthands. Passing a shorthand AND the same field
    inside ``trigger`` is a contradiction the caller has to resolve rather than one
    of the two silently winning.
    """
    patch = trigger.model_dump(exclude_unset=True) if trigger is not None else {}
    for field, param, legacy_value in (
        ("tags_match", "tags_match", tags_match),
        ("refresh_after_consolidation", "trigger_refresh_after_consolidation", refresh_after_consolidation),
    ):
        if legacy_value is None:
            continue
        if field in patch and patch[field] != legacy_value:
            raise ValueError(
                f"trigger.{field}={patch[field]!r} conflicts with {param}={legacy_value!r}; set it in one place"
            )
        patch[field] = legacy_value
    if patch.get("refresh_after_consolidation") and patch.get("refresh_cron"):
        raise ValueError(
            "refresh_after_consolidation and refresh_cron are mutually exclusive: "
            "a mental model refreshes either after consolidation or on a cron schedule, not both."
        )
    return patch or None


@dataclass
class MCPToolsConfig:
    """Configuration for MCP tools registration."""

    # How to resolve bank_id for operations
    bank_id_resolver: Callable[[], str | None]

    # Maps an aliased bank id onto the bank's canonical one, for the same reason the
    # HTTP route class does (see hindsight_api.engine.bank_aliases). Set by
    # register_mcp_tools, which has the engine; None leaves every id untouched.
    bank_alias_resolver: Callable[[str], Awaitable[str]] | None = None

    # Raises for a knowledge bank: every tool here is for memory banks, the same rule the HTTP
    # route class applies to /v1/default/banks/{bank_id}. Set by register_mcp_tools.
    knowledge_bank_refuser: Callable[[str], Awaitable[None]] | None = None

    # How to resolve API key for tenant auth (optional)
    api_key_resolver: Callable[[], str | None] | None = None

    # How to resolve tenant_id for usage metering (set by MCP middleware after auth)
    tenant_id_resolver: Callable[[], str | None] | None = None

    # How to resolve api_key_id for usage metering (set by MCP middleware after auth)
    api_key_id_resolver: Callable[[], str | None] | None = None

    # How to resolve mcp_authenticated flag (set when MCP_AUTH_TOKEN validates)
    mcp_authenticated_resolver: Callable[[], bool] | None = None

    # Whether to include bank_id as a parameter on tools (for multi-bank support)
    include_bank_id_param: bool = False

    # Which tools to register
    tools: set[str] | None = None  # None means all tools

    # Custom descriptions (if None, uses defaults)
    retain_description: str | None = None
    recall_description: str | None = None

    # How to resolve the allowlisted passthrough headers (set by MCP middleware).
    # Appended last so existing positional construction keeps its meaning.
    extra_headers_resolver: Callable[[], dict[str, str]] | None = None

    # Retain behavior


def _error_json(message: object, **extra: Any) -> str:
    """One tool error, serialized as JSON text.

    The bank-id-parameter variants of these tools declare ``-> str`` and return
    JSON text, so an error has to be JSON too. Every one of them used to build it
    by interpolation — ``f'{{"error": "{e}"}}'`` — which silently emits invalid
    JSON the moment the message contains a double quote, a backslash or a
    newline. PostgreSQL quotes identifiers with double quotes, so an ordinary
    ``relation "memory_units" does not exist`` was already enough to hand the
    caller something it could not parse. ``json.dumps`` escapes all three.

    ``extra`` carries the empty collection some tools include alongside the error
    (``results``/``items``/``banks``/``text``) so a caller can keep reading the
    response with its normal shape.
    """
    return json.dumps({"error": str(message), **extra})


class _ToolError(Exception):
    """A tool-level failure to report to the caller without logging a stack trace.

    Distinct from an unexpected exception: "no such memory" is a normal answer,
    not a bug, so it must not fill the log with tracebacks.
    """


async def _resolve_bank(config: MCPToolsConfig, bank_id: str | None, *, knowledge: bool = False) -> str | None:
    """The session's bank, or the explicit one a multi-bank tool was given.

    The **session** bank needs no work here: the transport resolved any alias when
    the connection's id entered the process (see ``api/mcp.py``), so the contextvar
    already holds a real bank id. Only an id passed as a tool *argument* has
    bypassed that edge, so only that one is resolved — which also keeps every
    session-bank tool call free of a database round trip it does not need.

    Either way a knowledge bank is refused (``knowledge_bank_refuser``): its kind is
    cached, so the session-bank path still takes no round trip on a warm bank. The knowledge-bank
    tools pass ``knowledge=True``: a knowledge bank is what they serve, and the knowledge service
    refuses a memory bank itself.
    """
    if bank_id is None:
        resolved = config.bank_id_resolver()
    elif config.bank_alias_resolver is None:
        resolved = bank_id
    else:
        resolved = await config.bank_alias_resolver(bank_id)
    if resolved and not knowledge and config.knowledge_bank_refuser is not None:
        await config.knowledge_bank_refuser(resolved)
    return resolved


async def _run_tool(
    config: MCPToolsConfig,
    *,
    bank_id: str | None,
    as_json: bool,
    action: str,
    run: Callable[[str], Awaitable[Any]],
    indent: int | None = 2,
    error_extra: dict[str, Any] | None = None,
    value_error: Literal["fault", "rejection", "expected"] = "fault",
    knowledge: bool = False,
) -> Any:
    """Resolve the target bank, run one tool's work, and shape its result and errors.

    Every MCP tool is registered twice — once taking an explicit ``bank_id`` and
    returning JSON text, once resolving the bank from the session and returning a
    dict — and both copies wrapped their one engine call in the same fifteen
    lines: resolve the bank, reject a missing one, serialize, and map
    ``OperationValidationError`` and everything else onto an error payload. That
    wrapper is what this is; only ``run`` differs per tool, so ``run`` is all a
    registrar now writes once and both copies share.

    The two shapes are deliberately preserved, not unified: the bank-id variants
    declare ``-> str`` and callers ``json.loads`` them, so returning a dict there
    would be a breaking change. Those variants are registered with
    ``output_schema=None``: for a ``-> str`` tool FastMCP otherwise derives a
    wrap-result schema and also sends ``structuredContent: {"result": "<the same
    JSON, escaped>"}``, so clients that show both got every result twice (#6279).
    ``test_no_tool_wraps_its_json_text_in_structured_content`` guards it.

    Args:
        bank_id: Explicit bank from the caller, or None to use the session bank.
        as_json: True for the ``-> str`` variants, False for the ``-> dict`` ones.
        action: Gerund phrase for the error log, e.g. "getting memory".
        run: Receives the resolved bank id and returns the tool's result. Raise
            ``_ToolError`` from it for an expected failure.
        indent: ``json.dumps`` indent for a successful payload; None for compact
            output, matching what each call site produced before.
        error_extra: Empty collection some tools include beside the error
            (``results``/``items``/``banks``/``text``) so a caller can keep
            reading the response with its normal shape.
        value_error: How this tool treated ``ValueError``, which was not uniform
            and is not arbitrary — it is whether a bad value is this tool's fault
            or the caller's:

            * ``"fault"`` — a bug: logged with a stack trace (the default).
            * ``"rejection"`` — the caller's input was refused: logged as a
              warning beside ``OperationValidationError``, which is how the tools
              that validate arguments themselves reported it.
            * ``"expected"`` — a normal negative answer: returned with no log at
              all, as the tools that use it for "not found" did.
    """
    extra = error_extra or {}

    def _ok(value: Any) -> Any:
        return json.dumps(value, indent=indent, default=str) if as_json else value

    def _err(message: object) -> Any:
        return _error_json(message, **extra) if as_json else {"error": str(message), **extra}

    try:
        target_bank = await _resolve_bank(config, bank_id, knowledge=knowledge)
        if target_bank is None:
            return _err("No bank_id configured")
        return _ok(await run(target_bank))
    except _ToolError as e:
        return _err(e)
    except OperationValidationError as e:
        logger.warning(f"Operation rejected: {e}")
        return _err(e)
    except Exception as e:
        # ValueError is handled here rather than in its own `except ValueError`
        # clause because re-raising from a clause propagates out of the whole
        # `try` — an unexpected ValueError would escape instead of reaching this.
        if isinstance(e, ValueError) and value_error != "fault":
            if value_error == "rejection":
                logger.warning(f"Operation rejected: {e}")
            return _err(e)
        logger.error(f"Error {action}: {e}", exc_info=True)
        return _err(e)


def _get_request_context(config: MCPToolsConfig) -> RequestContext:
    """Create RequestContext with auth details from resolvers.

    This enables tenant auth and usage metering to work with MCP tools by propagating
    the authentication results from the MCP middleware to the memory engine.
    """
    api_key = config.api_key_resolver() if config.api_key_resolver else None
    tenant_id = config.tenant_id_resolver() if config.tenant_id_resolver else None
    api_key_id = config.api_key_id_resolver() if config.api_key_id_resolver else None
    mcp_authenticated = config.mcp_authenticated_resolver() if config.mcp_authenticated_resolver else False
    extra_headers = config.extra_headers_resolver() if config.extra_headers_resolver else {}
    return RequestContext(
        api_key=api_key,
        tenant_id=tenant_id,
        api_key_id=api_key_id,
        mcp_authenticated=mcp_authenticated,
        extra_headers=extra_headers,
    )


def parse_timestamp(timestamp: str) -> datetime | None:
    """Parse an ISO format timestamp string.

    Args:
        timestamp: ISO format timestamp (e.g., '2024-01-15T10:30:00Z')

    Returns:
        Parsed datetime or None if invalid

    Raises:
        ValueError: If timestamp format is invalid
    """
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as e:
        raise ValueError(
            f"Invalid timestamp format '{timestamp}'. "
            "Expected ISO format like '2024-01-15T10:30:00' or '2024-01-15T10:30:00Z'"
        ) from e
    if is_placeholder_date(parsed):
        raise ValueError(f"Timestamp year {parsed.year} is a placeholder, not a date.")
    return parsed


def build_content_dict(
    content: str,
    context: str,
    timestamp: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, str] | None = None,
    document_id: str | None = None,
    strategy: str | None = None,
    update_mode: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Build a content dict for retain operations.

    Args:
        content: The memory content
        context: Category for the memory
        timestamp: Optional ISO timestamp
        tags: Optional tags for scoped visibility filtering
        metadata: Optional key-value metadata to attach to the memory
        document_id: Optional document ID to associate the memory with
        strategy: Optional named retain strategy override (e.g., 'exact', 'verbose')
        update_mode: How to handle existing documents ('replace' or 'append')

    Returns:
        Tuple of (content_dict, error_message). error_message is None if successful.
    """
    # Blank content must not reach the extraction model: its reply was treated as
    # drift and the task retried forever (issue #6567). The HTTP route refuses the
    # same input with the same message (`_require_content` in attachment_content).
    if not content.strip():
        return {}, "content cannot be empty"

    # Coerce tags from JSON string to list if needed.
    # MCP tool bridges sometimes serialize JSON arrays as strings during
    # transport, e.g. '["a", "b"]' instead of ["a", "b"].
    if isinstance(tags, str):
        try:
            parsed = json.loads(tags)
            if isinstance(parsed, list):
                tags = parsed
        except (json.JSONDecodeError, TypeError):
            pass
        if isinstance(tags, str):
            tags = [tags]

    content_dict: dict[str, Any] = {"content": content, "context": context}

    if timestamp:
        try:
            parsed_timestamp = parse_timestamp(timestamp)
            content_dict["event_date"] = parsed_timestamp
        except ValueError as e:
            return {}, str(e)

    if tags is not None:
        content_dict["tags"] = tags
    if metadata is not None:
        content_dict["metadata"] = metadata
    if document_id is not None:
        content_dict["document_id"] = document_id
    if strategy is not None:
        content_dict["strategy"] = strategy
    if update_mode is not None:
        content_dict["update_mode"] = update_mode

    return content_dict, None


# MCP tool annotations. Hindsight is a closed memory store (no open-world / internet
# access), so openWorldHint=False throughout. readOnlyHint lets clients group and
# auto-approve safe reads; destructiveHint flags tools that delete or clear memory.
_READ_ONLY_TOOLS = {
    "recall",
    "reflect",
    "list_banks",
    "get_bank",
    "get_bank_stats",
    "list_mental_models",
    "get_mental_model",
    "list_directives",
    "list_memories",
    "get_memory",
    "list_documents",
    "get_document",
    "list_operations",
    "get_operation",
    "list_tags",
    "get_page_tree",
    "search_pages",
    "get_page",
    "list_knowledge_banks",
    "get_knowledge_bank",
    "search_knowledge_bank",
    "list_knowledge_documents",
    "get_knowledge_document",
    "list_knowledge_tags",
}
_DESTRUCTIVE_TOOLS = {
    "delete_bank",
    "clear_memories",
    "clear_mental_model",
    "delete_mental_model",
    "delete_directive",
    "delete_document",
    "invalidate_memory",
    "delete_page_node",
    "delete_knowledge_bank",
    "delete_knowledge_document",
}


def _tool_annotations(name: str) -> ToolAnnotations:
    if name in _READ_ONLY_TOOLS:
        return ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    if name in _DESTRUCTIVE_TOOLS:
        return ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
    # Everything else writes but does not destructively delete/clear memory
    # (retain, create_*, update_*, refresh_mental_model, cancel_operation).
    return ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


def register_mcp_tools(
    mcp: FastMCP,
    memory: MemoryEngine,
    config: MCPToolsConfig,
) -> None:
    """Register MCP tools on a FastMCP server.

    Args:
        mcp: FastMCP server instance
        memory: MemoryEngine instance
        config: Tool configuration
    """
    if config.bank_alias_resolver is None:
        # Wired here because this is where the engine is in scope. The MCP transport
        # has already set the tenant schema contextvar the lookup is keyed on (see
        # api/mcp.py), so by the time a tool runs this resolves in the right tenant.
        async def _resolve_alias(bank_id: str) -> str:
            return await memory.resolve_bank_alias(bank_id, request_context=_get_request_context(config))

        config.bank_alias_resolver = _resolve_alias
    if config.knowledge_bank_refuser is None:

        async def _refuse_knowledge_bank(bank_id: str) -> None:
            await memory.refuse_knowledge_bank(bank_id, request_context=_get_request_context(config))

        config.knowledge_bank_refuser = _refuse_knowledge_bank

    # `is not None`: an empty set is an allowlist that names no built-in, not "all tools" (#6753).
    tools_to_register = canonical_tool_names(config.tools) if config.tools is not None else set(_ALL_TOOLS)

    if "retain" in tools_to_register:
        _register_retain(mcp, memory, config)

    if "sync_retain" in tools_to_register:
        _register_sync_retain(mcp, memory, config)

    if "recall" in tools_to_register:
        _register_recall(mcp, memory, config)

    if "reflect" in tools_to_register:
        _register_reflect(mcp, memory, config)

    if "list_banks" in tools_to_register:
        _register_list_banks(mcp, memory, config)

    if "create_bank" in tools_to_register:
        _register_create_bank(mcp, memory, config)

    # Mental model tools
    if "list_mental_models" in tools_to_register:
        _register_list_mental_models(mcp, memory, config)

    if "get_mental_model" in tools_to_register:
        _register_get_mental_model(mcp, memory, config)

    if "create_mental_model" in tools_to_register:
        _register_create_mental_model(mcp, memory, config)

    if "update_mental_model" in tools_to_register:
        _register_update_mental_model(mcp, memory, config)

    if "delete_mental_model" in tools_to_register:
        _register_delete_mental_model(mcp, memory, config)

    if "refresh_mental_model" in tools_to_register:
        _register_refresh_mental_model(mcp, memory, config)

    if "clear_mental_model" in tools_to_register:
        _register_clear_mental_model(mcp, memory, config)

    # Directive tools
    if "list_directives" in tools_to_register:
        _register_list_directives(mcp, memory, config)

    if "create_directive" in tools_to_register:
        _register_create_directive(mcp, memory, config)

    if "delete_directive" in tools_to_register:
        _register_delete_directive(mcp, memory, config)

    # Memory browsing tools
    if "list_memories" in tools_to_register:
        _register_list_memories(mcp, memory, config)

    if "get_memory" in tools_to_register:
        _register_get_memory(mcp, memory, config)

    if "update_memory" in tools_to_register:
        _register_update_memory(mcp, memory, config)

    if "invalidate_memory" in tools_to_register:
        _register_invalidate_memory(mcp, memory, config)

    # Document tools
    if "list_documents" in tools_to_register:
        _register_list_documents(mcp, memory, config)

    if "get_document" in tools_to_register:
        _register_get_document(mcp, memory, config)

    if "delete_document" in tools_to_register:
        _register_delete_document(mcp, memory, config)

    # Operation tools
    if "list_operations" in tools_to_register:
        _register_list_operations(mcp, memory, config)

    if "get_operation" in tools_to_register:
        _register_get_operation(mcp, memory, config)

    if "cancel_operation" in tools_to_register:
        _register_cancel_operation(mcp, memory, config)

    # Tags & bank tools
    if "list_tags" in tools_to_register:
        _register_list_tags(mcp, memory, config)

    if "get_bank" in tools_to_register:
        _register_get_bank(mcp, memory, config)

    if "get_bank_stats" in tools_to_register:
        _register_get_bank_stats(mcp, memory, config)

    if "update_bank" in tools_to_register:
        _register_update_bank(mcp, memory, config)

    if "delete_bank" in tools_to_register:
        _register_delete_bank(mcp, memory, config)

    if "clear_memories" in tools_to_register:
        _register_clear_memories(mcp, memory, config)

    # Pages tools
    if "get_page_tree" in tools_to_register:
        _register_get_page_tree(mcp, memory, config)

    if "search_pages" in tools_to_register:
        _register_search_pages(mcp, memory, config)

    if "get_page" in tools_to_register:
        _register_get_page(mcp, memory, config)

    if "create_page_folder" in tools_to_register:
        _register_create_page_folder(mcp, memory, config)

    if "create_page" in tools_to_register:
        _register_create_page(mcp, memory, config)

    if "update_page_node" in tools_to_register:
        _register_update_page_node(mcp, memory, config)

    if "delete_page_node" in tools_to_register:
        _register_delete_page_node(mcp, memory, config)

    _register_knowledge_tools(mcp, memory, config, tools_to_register)

    _apply_bank_tool_filtering(mcp, memory, config)
    _apply_audit_logging(mcp, memory, config)
    if not config.include_bank_id_param:
        # Only a single-bank connection has one bank whose instructions describe it; a
        # multi-bank connection reaches every bank, so no single bank's text applies.
        mcp.add_middleware(BankServerInstructionsMiddleware(memory, config))


class BankServerInstructionsMiddleware(Middleware):
    """Send the bank's ``mcp_server_instructions`` in the handshake response.

    MCP SDK 2.x (FastMCP 4.x) sends whatever the middleware returns, for both
    handshakes: ``initialize`` and the newer ``server/discover``. So the bank's text
    is written onto the returned result.

    MCP SDK 1.x (FastMCP 3.x) sends the initialize response from the session's
    options before the middleware gets the result back, so there the text is also
    written onto a copy of those options (``_init_options``, private to the SDK).
    Copied, not mutated: they may be shared, and one bank's text must never reach
    another bank's session. ``test_mcp_server_instructions.py`` drives a real
    handshake so an SDK change that breaks either path fails there.
    """

    def __init__(self, memory: MemoryEngine, config: MCPToolsConfig) -> None:
        self._memory = memory
        self._config = config

    async def on_initialize(
        self,
        context: MiddlewareContext[mcp_types.InitializeRequest],
        call_next: CallNext[mcp_types.InitializeRequest, mcp_types.InitializeResult | None],
    ) -> mcp_types.InitializeResult | None:
        instructions = await self._bank_instructions()
        session = context.fastmcp_context.session if context.fastmcp_context is not None else None
        options = getattr(session, "_init_options", None)
        if instructions and options is not None:
            session._init_options = options.model_copy(update={"instructions": instructions})
        result = await call_next(context)
        if instructions and result is not None:
            result = result.model_copy(update={"instructions": instructions})
        return result

    async def on_discover(self, context: MiddlewareContext[Any], call_next: CallNext[Any, Any]) -> Any:
        # SDK 2.x only. The result may be a model or its serialized dict.
        result = await call_next(context)
        instructions = await self._bank_instructions()
        if not instructions:
            return result
        if isinstance(result, dict):
            return {**result, "instructions": instructions}
        return result.model_copy(update={"instructions": instructions})

    async def _bank_instructions(self) -> str | None:
        bank_id = self._config.bank_id_resolver()
        if not bank_id:
            return None
        try:
            bank_cfg = await self._memory._config_resolver.get_bank_config(bank_id, _get_request_context(self._config))
        except Exception:
            # Instructions are guidance, not access: a lookup that fails must not
            # fail the connection. The tools still work without them.
            logger.warning("Could not load MCP server instructions for bank %r", bank_id, exc_info=True)
            return None
        instructions = bank_cfg.get("mcp_server_instructions")
        if not isinstance(instructions, str):
            return None
        return instructions.strip() or None


def _apply_bank_tool_filtering(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Filter bank-level mcp_enabled_tools from both tools/list and tool invocation.

    Compatible with FastMCP 2.x (_tool_manager pattern) and 3.x (provider pattern).
    """

    async def _tool_gate() -> Callable[[str], bool]:
        """Return which tools the current bank may see and call."""
        # knowledge=True: listing tools on a knowledge bank's own endpoint is no refusal; a memory
        # tool called on one is still refused when it resolves its bank.
        bank_id = await _resolve_bank(config, None, knowledge=True)
        if not bank_id:
            return lambda name: True
        request_context = _get_request_context(config)

        # Knowledge tools are hidden when knowledge banks are off (checked per request, as the
        # HTTP routes do, so the flag can flip without a restart).
        hidden = _KNOWLEDGE_TOOLS if not get_config().enable_kb else frozenset()

        # Layer 1: bank config filter (existing)
        bank_cfg = await memory._config_resolver.get_bank_config(bank_id, request_context)
        bank_tools: list[str] | None = bank_cfg.get("mcp_enabled_tools")
        if bank_tools is not None:
            bank_tools = list(canonical_tool_names(bank_tools))
        enabled: set[str] | None = set(bank_tools) if bank_tools is not None else None

        # Layer 2: operation validator filter
        validator = memory._operation_validator
        if validator is not None:
            candidate = frozenset(enabled) if enabled is not None else _ALL_TOOLS
            try:
                filtered = await validator.filter_mcp_tools(bank_id, request_context, candidate)
            except Exception:
                logger.warning("filter_mcp_tools raised, returning unfiltered tools", exc_info=True)
                filtered = candidate
            if filtered != candidate:
                # Validator can only narrow, never expand beyond the bank config ceiling.
                if bank_tools is not None:
                    enabled = set(filtered) & set(bank_tools)
                else:
                    enabled = set(filtered)

        return lambda name: name not in hidden and (enabled is None or name in enabled)

    if hasattr(mcp, "list_tools"):
        # FastMCP 3.x: wrap list_tools() and get_tool() on the instance
        original_list_tools = mcp.list_tools
        original_get_tool = mcp.get_tool

        async def _filtered_list_tools(**kwargs):
            tools = await original_list_tools(**kwargs)
            allowed = await _tool_gate()
            return [t for t in tools if allowed(t.name)]

        async def _filtered_get_tool(name, **kwargs):
            # A call by an old tool name runs the renamed tool. list_tools only shows the new
            # names, so agents never see the old ones; only callers that hardcode them use this.
            # Deprecated alias, remove in 2.x.
            name = _RENAMED_TOOLS.get(name, name)
            if not (await _tool_gate())(name):
                return None  # FastMCP treats None as "not found" → raises NotFoundError
            return await original_get_tool(name, **kwargs)

        object.__setattr__(mcp, "list_tools", _filtered_list_tools)
        object.__setattr__(mcp, "get_tool", _filtered_get_tool)

    elif hasattr(mcp, "_tool_manager"):
        # FastMCP 2.x: wrap _tool_manager.get_tools() and tool.run()
        try:
            tool_manager = mcp._tool_manager
            original_get_tools = tool_manager.get_tools

            async def _filtered_get_tools():
                all_tools = await original_get_tools()
                allowed = await _tool_gate()
                return {k: v for k, v in all_tools.items() if allowed(k)}

            setattr(tool_manager, "get_tools", _filtered_get_tools)

            for name, tool in tool_manager._tools.items():
                original_run = tool.run

                async def _filtered_run(arguments, _name=name, _orig=original_run):
                    if not (await _tool_gate())(_name):
                        raise ValueError(f"Tool '{_name}' is not enabled for bank '{config.bank_id_resolver()}'")
                    return await _orig(arguments)

                object.__setattr__(tool, "run", _filtered_run)
        except (AttributeError, KeyError) as e:
            logger.warning(f"Could not apply bank tool filtering (v2): {e}")
    else:
        logger.warning("Could not apply bank tool filtering: unknown FastMCP version")


# Read-only tools are not audited, like the HTTP GET routes; every other tool is.
# A deny-list, so a new write tool is audited without anyone remembering to add it.
_UNAUDITED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "get_bank",
        "get_bank_stats",
        "get_document",
        "get_page_tree",
        "get_page",
        "get_memory",
        "get_mental_model",
        "get_operation",
        "list_banks",
        "list_directives",
        "list_documents",
        "list_memories",
        "list_mental_models",
        "list_operations",
        "list_tags",
        "search_pages",
        "list_knowledge_banks",
        "get_knowledge_bank",
        "search_knowledge_bank",
        "list_knowledge_documents",
        "get_knowledge_document",
        "list_knowledge_tags",
    }
)


def _apply_audit_logging(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Log every MCP tool call, and write an audit row for the auditable ones."""
    audit_logger: AuditLogger = memory.audit_logger
    original_call_tool = mcp.call_tool

    async def _call_tool(name: str, arguments: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        # FastMCP 3 re-enters self.call_tool (this wrapper) with run_middleware=False after the
        # middleware chain; the outer call already logs and audits it (#6071).
        if kwargs.get("run_middleware") is False:
            return await original_call_tool(name, arguments, **kwargs)
        bank_id = None
        if isinstance(arguments, dict):
            bank_id = arguments.get("bank_id") or (config.bank_id_resolver() if config.bank_id_resolver else None)
        start = time.monotonic()
        status = "error"
        try:
            with audit_logger.destructive_op(
                name,
                "mcp",
                bank_id,
                tenant_id=config.tenant_id_resolver() if config.tenant_id_resolver else None,
                api_key_id=config.api_key_id_resolver() if config.api_key_id_resolver else None,
            ):
                result = await _audited(name, bank_id, arguments, **kwargs)
            status = "ok"
            return result
        finally:
            # The MCP SDK only logs "Processing request of type CallToolRequest" (#5960).
            logger.info(
                "mcp tool=%s bank=%s status=%s duration_ms=%d", name, bank_id, status, (time.monotonic() - start) * 1000
            )

    async def _audited(name: str, bank_id: str | None, arguments: dict[str, Any] | None, **kwargs: Any) -> Any:
        # Cheap bank-independent pre-filter, then the per-bank decision.
        if (
            name in _UNAUDITED_MCP_TOOLS
            or not audit_logger.action_allowed(name)
            or not await audit_logger.should_log(name, bank_id)
        ):
            return await original_call_tool(name, arguments, **kwargs)

        entry = AuditEntry(
            action=name,
            transport="mcp",
            bank_id=bank_id,
            started_at=datetime.now(timezone.utc),
            request=dict(arguments) if isinstance(arguments, dict) else {},
        )
        try:
            result = await original_call_tool(name, arguments, **kwargs)
            entry.response = {"result": str(result)[:4096]}
            return result
        finally:
            entry.ended_at = datetime.now(timezone.utc)
            audit_logger.log_fire_and_forget(entry)

    object.__setattr__(mcp, "call_tool", _call_tool)


def _register_retain(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the retain tool."""
    description = config.retain_description or DEFAULT_MCP_RETAIN_DESCRIPTION

    if config.include_bank_id_param:

        @mcp.tool(description=description, annotations=_tool_annotations("retain"))
        async def retain(
            content: str,
            context: str = "general",
            timestamp: str | None = None,
            tags: list[str] | None = None,
            metadata: dict[str, str] | None = None,
            document_id: str | None = None,
            bank_id: str | None = None,
            strategy: str | None = None,
            update_mode: str | None = None,
        ) -> dict:
            """
            Args:
                content: The fact/memory to store (be specific and include relevant details)
                context: Category for the memory (e.g., 'preferences', 'work', 'hobbies', 'family'). Default: 'general'
                timestamp: When this event/fact occurred (ISO format, e.g., '2024-01-15T10:30:00Z'). Useful for timeline tracking.
                tags: Optional tags for scoped visibility filtering (e.g., ['project:alpha', 'user:123'])
                metadata: Optional key-value metadata to attach (e.g., {'source': 'slack', 'channel': 'general'})
                document_id: Optional document ID to associate this memory with
                bank_id: Optional bank to store in (defaults to session bank). Use for cross-bank operations.
                strategy: Optional named retain strategy (e.g., 'exact' for verbatim storage). Strategies are defined in the bank config.
                update_mode: How to handle existing documents with the same document_id. 'replace' (default) or 'append' (concatenates new content to existing).
            """
            target_bank = await _resolve_bank(config, bank_id)
            if target_bank is None:
                return {"status": "error", "message": "No bank_id configured"}

            content_dict, error = build_content_dict(
                content, context, timestamp, tags, metadata, document_id, strategy, update_mode
            )
            if error:
                return {"status": "error", "message": error}

            request_context = _get_request_context(config)

            try:
                result = await memory.submit_async_retain(
                    bank_id=target_bank,
                    contents=[content_dict],
                    # `get`, not `pop`: the list above holds this same dict, so popping would
                    # strip `strategy` off the item before the call runs and retain_params
                    # would not capture it — a later reprocess then re-extracts under the
                    # bank's default strategy.
                    strategy=content_dict.get("strategy"),
                    request_context=request_context,
                )
                return {
                    "status": "accepted",
                    "message": "Memory storage initiated",
                    "operation_id": result.get("operation_id"),
                }
            except OperationValidationError as e:
                logger.warning(f"Retain rejected: {e}")
                return {"status": "error", "message": str(e)}
            except Exception as e:
                logger.error(f"Error storing memory: {e}", exc_info=True)
                return {"status": "error", "message": str(e)}

    else:

        @mcp.tool(description=description, annotations=_tool_annotations("retain"))
        async def retain(
            content: str,
            context: str = "general",
            timestamp: str | None = None,
            tags: list[str] | None = None,
            metadata: dict[str, str] | None = None,
            document_id: str | None = None,
            strategy: str | None = None,
            update_mode: str | None = None,
        ) -> dict:
            """
            Args:
                content: The fact/memory to store (be specific and include relevant details)
                context: Category for the memory (e.g., 'preferences', 'work', 'hobbies', 'family'). Default: 'general'
                timestamp: When this event/fact occurred (ISO format, e.g., '2024-01-15T10:30:00Z'). Useful for timeline tracking.
                tags: Optional tags for scoped visibility filtering (e.g., ['project:alpha', 'user:123'])
                metadata: Optional key-value metadata to attach (e.g., {'source': 'slack', 'channel': 'general'})
                document_id: Optional document ID to associate this memory with
                strategy: Optional named retain strategy (e.g., 'exact' for verbatim storage). Strategies are defined in the bank config.
                update_mode: How to handle existing documents with the same document_id. 'replace' (default) or 'append' (concatenates new content to existing).
            """
            target_bank = await _resolve_bank(config, None)
            if target_bank is None:
                return {"status": "error", "message": "No bank_id configured"}

            content_dict, error = build_content_dict(
                content, context, timestamp, tags, metadata, document_id, strategy, update_mode
            )
            if error:
                return {"status": "error", "message": error}

            request_context = _get_request_context(config)

            try:
                result = await memory.submit_async_retain(
                    bank_id=target_bank,
                    contents=[content_dict],
                    # `get`, not `pop`: the list above holds this same dict, so popping would
                    # strip `strategy` off the item before the call runs and retain_params
                    # would not capture it — a later reprocess then re-extracts under the
                    # bank's default strategy.
                    strategy=content_dict.get("strategy"),
                    request_context=request_context,
                )
                return {
                    "status": "accepted",
                    "message": "Memory storage initiated",
                    "operation_id": result.get("operation_id"),
                }
            except OperationValidationError as e:
                logger.warning(f"Retain rejected: {e}")
                return {"status": "error", "message": str(e)}
            except Exception as e:
                logger.error(f"Error storing memory: {e}", exc_info=True)
                return {"status": "error", "message": str(e)}


def _register_sync_retain(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the sync_retain tool (synchronous retain that waits for completion)."""

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("sync_retain"))
        async def sync_retain(
            content: str,
            context: str = "general",
            timestamp: str | None = None,
            tags: list[str] | None = None,
            metadata: dict[str, str] | None = None,
            document_id: str | None = None,
            bank_id: str | None = None,
            strategy: str | None = None,
        ) -> dict:
            """Store information to long-term memory and wait for completion.

            Unlike retain (which is asynchronous), this tool blocks until the memory
            is fully stored and immediately available for recall.

            Args:
                content: The fact/memory to store (be specific and include relevant details)
                context: Category for the memory (e.g., 'preferences', 'work', 'hobbies', 'family'). Default: 'general'
                timestamp: When this event/fact occurred (ISO format, e.g., '2024-01-15T10:30:00Z'). Useful for timeline tracking.
                tags: Optional tags for scoped visibility filtering (e.g., ['project:alpha', 'user:123'])
                metadata: Optional key-value metadata to attach (e.g., {'source': 'slack', 'channel': 'general'})
                document_id: Optional document ID to associate this memory with
                bank_id: Optional bank to store in (defaults to session bank). Use for cross-bank operations.
                strategy: Optional named retain strategy (e.g., 'exact' for verbatim storage). Strategies are defined in the bank config.
            """
            target_bank = await _resolve_bank(config, bank_id)
            if target_bank is None:
                return {"status": "error", "message": "No bank_id configured"}

            content_dict, error = build_content_dict(content, context, timestamp, tags, metadata, document_id, strategy)
            if error:
                return {"status": "error", "message": error}

            request_context = _get_request_context(config)

            try:
                result = await memory.retain_batch_async(
                    bank_id=target_bank,
                    contents=[content_dict],
                    request_context=request_context,
                    # `get`, not `pop`: the list above holds this same dict, so popping would
                    # strip `strategy` off the item before the call runs and retain_params
                    # would not capture it — a later reprocess then re-extracts under the
                    # bank's default strategy.
                    strategy=content_dict.get("strategy"),
                )
                memory_ids = [uid for batch in result for uid in batch]
                return {
                    "status": "completed",
                    "message": "Memory stored successfully",
                    "memory_ids": memory_ids,
                }
            except OperationValidationError as e:
                logger.warning(f"Sync retain rejected: {e}")
                return {"status": "error", "message": str(e)}
            except Exception as e:
                logger.error(f"Error in sync retain: {e}", exc_info=True)
                return {"status": "error", "message": str(e)}

    else:

        @mcp.tool(annotations=_tool_annotations("sync_retain"))
        async def sync_retain(
            content: str,
            context: str = "general",
            timestamp: str | None = None,
            tags: list[str] | None = None,
            metadata: dict[str, str] | None = None,
            document_id: str | None = None,
            strategy: str | None = None,
        ) -> dict:
            """Store information to long-term memory and wait for completion.

            Unlike retain (which is asynchronous), this tool blocks until the memory
            is fully stored and immediately available for recall.

            Args:
                content: The fact/memory to store (be specific and include relevant details)
                context: Category for the memory (e.g., 'preferences', 'work', 'hobbies', 'family'). Default: 'general'
                timestamp: When this event/fact occurred (ISO format, e.g., '2024-01-15T10:30:00Z'). Useful for timeline tracking.
                tags: Optional tags for scoped visibility filtering (e.g., ['project:alpha', 'user:123'])
                metadata: Optional key-value metadata to attach (e.g., {'source': 'slack', 'channel': 'general'})
                document_id: Optional document ID to associate this memory with
                strategy: Optional named retain strategy (e.g., 'exact' for verbatim storage). Strategies are defined in the bank config.
            """
            target_bank = await _resolve_bank(config, None)
            if target_bank is None:
                return {"status": "error", "message": "No bank_id configured"}

            content_dict, error = build_content_dict(content, context, timestamp, tags, metadata, document_id, strategy)
            if error:
                return {"status": "error", "message": error}

            request_context = _get_request_context(config)

            try:
                result = await memory.retain_batch_async(
                    bank_id=target_bank,
                    contents=[content_dict],
                    request_context=request_context,
                    # `get`, not `pop`: the list above holds this same dict, so popping would
                    # strip `strategy` off the item before the call runs and retain_params
                    # would not capture it — a later reprocess then re-extracts under the
                    # bank's default strategy.
                    strategy=content_dict.get("strategy"),
                )
                memory_ids = [uid for batch in result for uid in batch]
                return {
                    "status": "completed",
                    "message": "Memory stored successfully",
                    "memory_ids": memory_ids,
                }
            except OperationValidationError as e:
                logger.warning(f"Sync retain rejected: {e}")
                return {"status": "error", "message": str(e)}
            except Exception as e:
                logger.error(f"Error in sync retain: {e}", exc_info=True)
                return {"status": "error", "message": str(e)}


def _register_recall(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the recall tool."""
    description = config.recall_description or DEFAULT_MCP_RECALL_DESCRIPTION

    if config.include_bank_id_param:

        @mcp.tool(description=description, annotations=_tool_annotations("recall"), output_schema=None)
        async def recall(
            query: str,
            max_tokens: int = 4096,
            budget: str = "high",
            types: list[str] | None = None,
            prefer_observations: bool | None = None,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
            tag_groups: list[dict] | None = None,
            query_timestamp: str | None = None,
            min_scores: dict | None = None,
            temporal_window: dict | None = None,
            rerank: dict | None = None,
            include_chunks: bool = False,
            max_chunk_tokens: int = 8192,
            include_entities: bool = False,
            max_entity_tokens: int = 500,
            include_source_facts: bool = False,
            max_source_facts_tokens: int = 4096,
            bank_id: str | None = None,
        ) -> str | dict:
            """
            Args:
                query: Natural language search query (e.g., "user's food preferences", "what projects is user working on")
                max_tokens: Token budget for the facts' text (default: 4096). Only each result's
                    'text' counts; the id, tags, scores and dates sent with every result do not,
                    so the response is several times larger than this.
                budget: Search budget - 'low', 'mid', or 'high' (default: 'high'). Higher budgets search more thoroughly.
                types: Fact types to include (e.g., ['world', 'experience']). Default: all types.
                prefer_observations: When recalling raw facts together with 'observation', drop any raw fact
                    that a returned observation was consolidated from, so the observation supersedes it (no
                    duplicate content). No effect unless 'observation' and a raw type are both in types.
                    Default: the bank's recall_prefer_observations config (false unless configured).
                tags: Optional tags to filter results by (e.g., ['project:alpha']). Mutually exclusive with tag_groups.
                tags_match: How to match tags - 'any' (any tag, untagged included), 'all' (all tags, untagged included),
                    'any_strict' / 'all_strict' (same, untagged excluded) or 'exact' (exactly these tags). Default: 'any'
                tag_groups: Compound tag filter using boolean groups (AND-ed together). Each group is a leaf
                    {"tags": [...], "match": "any_strict"} or compound {"and": [...]}, {"or": [...]}, {"not": {...}}.
                    Example: [{"not": {"tags": ["closeout"], "match": "any_strict"}}] excludes memories tagged closeout.
                    Mutually exclusive with tags. A leaf may add "resolve": "fuzzy" to match its tags against
                    the bank's tags by trigram similarity instead of literally, so filtering on "typsecript"
                    still reaches memories tagged "typescript".
                query_timestamp: Temporal context for the query (ISO format, e.g., '2024-01-15T10:30:00Z').
                    Anchors relative temporal expressions and recency scoring.
                min_scores: Optional per-stage score floors as an object with any of: "semantic", "keyword"
                    (retrieval-level cutoffs), "reranker", "final" (post-ranking). E.g. {"reranker": 0.5}.
                    Each floor is inclusive; omit for no score filtering. "semantic" and "keyword" prune only
                    the retrieval arm they name — recall fuses four arms (semantic, keyword, graph, temporal)
                    and returns what any of them surfaced, so a result may report null or a lower score for an
                    arm that did not surface it, and setting both does not restrict results to those clearing
                    both. Use "reranker"/"final" — applied to every scored result — to make recall abstain.
                    The reranker's absolute scores are not calibrated across queries, so only threshold
                    against scores you've calibrated for your own data.
                temporal_window: Window for the temporal arm as {"start": ISO, "end": ISO}, used instead of
                    extracting dates from the query text — pass it when you already know the range you mean.
                    It ranks memories dated inside the window higher; it does NOT drop memories dated outside
                    it, so do not use it to restrict results to a period.
                rerank: What the decision-model reranker does beyond ordering, as an object with any of
                    "prune" (drop results judged no help to the query) and "dedup" (drop a result that
                    repeats a better-ranked one; costs one more decision-model request). E.g.
                    {"prune": true, "dedup": true}. A key left out uses the bank's recall_decision_model_prune /
                    recall_decision_model_dedup config. No effect unless a decision model is set up for recall.
                include_chunks: Also return the source text chunks the matched facts were extracted from.
                    Use it when you need exact strings (paths, IDs, commands) that extraction may have
                    paraphrased. Default: False.
                max_chunk_tokens: Max tokens of source chunks returned when include_chunks is set (default: 8192).
                include_entities: Also return observations about the entities mentioned in the results.
                    Default: False.
                max_entity_tokens: Max tokens of entity observations when include_entities is set (default: 500).
                include_source_facts: For observation results, also return the facts they were built from.
                    Default: False.
                max_source_facts_tokens: Max tokens of source facts when include_source_facts is set
                    (default: 4096).
                bank_id: Optional bank to search in (defaults to session bank). Use for cross-bank operations.
            """
            try:
                target_bank = await _resolve_bank(config, bank_id)
                if target_bank is None:
                    return "Error: No bank_id configured"

                if tags is not None and tag_groups is not None:
                    raise ValueError(
                        "'tags' and 'tag_groups' are mutually exclusive. Use 'tag_groups' for compound filtering."
                    )

                budget_map = {"low": Budget.LOW, "mid": Budget.MID, "high": Budget.HIGH}
                budget_enum = budget_map.get(budget.lower(), Budget.HIGH)
                fact_types = types if types is not None else list(VALID_RECALL_FACT_TYPES)

                recall_kwargs: dict[str, Any] = {
                    "bank_id": target_bank,
                    "query": query,
                    "fact_type": fact_types,
                    "prefer_observations": prefer_observations,
                    "budget": budget_enum,
                    "max_tokens": max_tokens,
                    "include_chunks": include_chunks,
                    "max_chunk_tokens": max_chunk_tokens,
                    "include_entities": include_entities,
                    "max_entity_tokens": max_entity_tokens,
                    "include_source_facts": include_source_facts,
                    "max_source_facts_tokens": max_source_facts_tokens,
                    "request_context": _get_request_context(config),
                }
                if tags is not None:
                    recall_kwargs["tags"] = tags
                    recall_kwargs["tags_match"] = tags_match
                if tag_groups is not None:
                    recall_kwargs["tag_groups"] = _TAG_GROUP_LIST_ADAPTER.validate_python(tag_groups)
                if query_timestamp is not None:
                    recall_kwargs["question_date"] = parse_timestamp(query_timestamp)
                if min_scores is not None:
                    recall_kwargs["min_scores"] = MinScores.model_validate(min_scores)
                if temporal_window is not None:
                    recall_kwargs["temporal_window"] = TemporalWindow.model_validate(temporal_window)
                if rerank is not None:
                    rerank_options = RerankOptions.model_validate(rerank)
                    recall_kwargs["prune"] = rerank_options.prune
                    recall_kwargs["dedup"] = rerank_options.dedup

                recall_result = await memory.recall_async(**recall_kwargs)

                # Compact, as FastMCP already sends the session-bank copy's dict. This
                # used indent=2, which was about a fifth of a recall response that
                # lands whole in the calling agent's context.
                return recall_result.model_dump_json()
            except OperationValidationError as e:
                logger.warning(f"Recall rejected: {e}")
                return json.dumps({"error": str(e), "results": []})
            except ValueError as e:
                return _error_json(e, results=[])
            except Exception as e:
                logger.error(f"Error searching: {e}", exc_info=True)
                return _error_json(e, results=[])

    else:

        @mcp.tool(description=description, annotations=_tool_annotations("recall"))
        async def recall(
            query: str,
            max_tokens: int = 4096,
            budget: str = "high",
            types: list[str] | None = None,
            prefer_observations: bool | None = None,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
            tag_groups: list[dict] | None = None,
            query_timestamp: str | None = None,
            min_scores: dict | None = None,
            temporal_window: dict | None = None,
            rerank: dict | None = None,
            include_chunks: bool = False,
            max_chunk_tokens: int = 8192,
            include_entities: bool = False,
            max_entity_tokens: int = 500,
            include_source_facts: bool = False,
            max_source_facts_tokens: int = 4096,
        ) -> dict:
            """
            Args:
                query: Natural language search query (e.g., "user's food preferences", "what projects is user working on")
                max_tokens: Token budget for the facts' text (default: 4096). Only each result's
                    'text' counts; the id, tags, scores and dates sent with every result do not,
                    so the response is several times larger than this.
                budget: Search budget - 'low', 'mid', or 'high' (default: 'high'). Higher budgets search more thoroughly.
                types: Fact types to include (e.g., ['world', 'experience']). Default: all types.
                prefer_observations: When recalling raw facts together with 'observation', drop any raw fact
                    that a returned observation was consolidated from, so the observation supersedes it (no
                    duplicate content). No effect unless 'observation' and a raw type are both in types.
                    Default: the bank's recall_prefer_observations config (false unless configured).
                tags: Optional tags to filter results by (e.g., ['project:alpha']). Mutually exclusive with tag_groups.
                tags_match: How to match tags - 'any' (any tag, untagged included), 'all' (all tags, untagged included),
                    'any_strict' / 'all_strict' (same, untagged excluded) or 'exact' (exactly these tags). Default: 'any'
                tag_groups: Compound tag filter using boolean groups (AND-ed together). Each group is a leaf
                    {"tags": [...], "match": "any_strict"} or compound {"and": [...]}, {"or": [...]}, {"not": {...}}.
                    Example: [{"not": {"tags": ["closeout"], "match": "any_strict"}}] excludes memories tagged closeout.
                    Mutually exclusive with tags. A leaf may add "resolve": "fuzzy" to match its tags against
                    the bank's tags by trigram similarity instead of literally, so filtering on "typsecript"
                    still reaches memories tagged "typescript".
                query_timestamp: Temporal context for the query (ISO format, e.g., '2024-01-15T10:30:00Z').
                    Anchors relative temporal expressions and recency scoring.
                min_scores: Optional per-stage score floors as an object with any of: "semantic", "keyword"
                    (retrieval-level cutoffs), "reranker", "final" (post-ranking). E.g. {"reranker": 0.5}.
                    Each floor is inclusive; omit for no score filtering. "semantic" and "keyword" prune only
                    the retrieval arm they name — recall fuses four arms (semantic, keyword, graph, temporal)
                    and returns what any of them surfaced, so a result may report null or a lower score for an
                    arm that did not surface it, and setting both does not restrict results to those clearing
                    both. Use "reranker"/"final" — applied to every scored result — to make recall abstain.
                    The reranker's absolute scores are not calibrated across queries, so only threshold
                    against scores you've calibrated for your own data.
                temporal_window: Window for the temporal arm as {"start": ISO, "end": ISO}, used instead of
                    extracting dates from the query text — pass it when you already know the range you mean.
                    It ranks memories dated inside the window higher; it does NOT drop memories dated outside
                    it, so do not use it to restrict results to a period.
                rerank: What the decision-model reranker does beyond ordering, as an object with any of
                    "prune" (drop results judged no help to the query) and "dedup" (drop a result that
                    repeats a better-ranked one; costs one more decision-model request). E.g.
                    {"prune": true, "dedup": true}. A key left out uses the bank's recall_decision_model_prune /
                    recall_decision_model_dedup config. No effect unless a decision model is set up for recall.
                include_chunks: Also return the source text chunks the matched facts were extracted from.
                    Use it when you need exact strings (paths, IDs, commands) that extraction may have
                    paraphrased. Default: False.
                max_chunk_tokens: Max tokens of source chunks returned when include_chunks is set (default: 8192).
                include_entities: Also return observations about the entities mentioned in the results.
                    Default: False.
                max_entity_tokens: Max tokens of entity observations when include_entities is set (default: 500).
                include_source_facts: For observation results, also return the facts they were built from.
                    Default: False.
                max_source_facts_tokens: Max tokens of source facts when include_source_facts is set
                    (default: 4096).
            """
            try:
                target_bank = await _resolve_bank(config, None)
                if target_bank is None:
                    return {"error": "No bank_id configured", "results": []}

                if tags is not None and tag_groups is not None:
                    raise ValueError(
                        "'tags' and 'tag_groups' are mutually exclusive. Use 'tag_groups' for compound filtering."
                    )

                budget_map = {"low": Budget.LOW, "mid": Budget.MID, "high": Budget.HIGH}
                budget_enum = budget_map.get(budget.lower(), Budget.HIGH)
                fact_types = types if types is not None else list(VALID_RECALL_FACT_TYPES)

                recall_kwargs: dict[str, Any] = {
                    "bank_id": target_bank,
                    "query": query,
                    "fact_type": fact_types,
                    "prefer_observations": prefer_observations,
                    "budget": budget_enum,
                    "max_tokens": max_tokens,
                    "include_chunks": include_chunks,
                    "max_chunk_tokens": max_chunk_tokens,
                    "include_entities": include_entities,
                    "max_entity_tokens": max_entity_tokens,
                    "include_source_facts": include_source_facts,
                    "max_source_facts_tokens": max_source_facts_tokens,
                    "request_context": _get_request_context(config),
                }
                if tags is not None:
                    recall_kwargs["tags"] = tags
                    recall_kwargs["tags_match"] = tags_match
                if tag_groups is not None:
                    recall_kwargs["tag_groups"] = _TAG_GROUP_LIST_ADAPTER.validate_python(tag_groups)
                if query_timestamp is not None:
                    recall_kwargs["question_date"] = parse_timestamp(query_timestamp)
                if min_scores is not None:
                    recall_kwargs["min_scores"] = MinScores.model_validate(min_scores)
                if temporal_window is not None:
                    recall_kwargs["temporal_window"] = TemporalWindow.model_validate(temporal_window)
                if rerank is not None:
                    rerank_options = RerankOptions.model_validate(rerank)
                    recall_kwargs["prune"] = rerank_options.prune
                    recall_kwargs["dedup"] = rerank_options.dedup

                recall_result = await memory.recall_async(**recall_kwargs)

                return recall_result.model_dump()
            except OperationValidationError as e:
                logger.warning(f"Recall rejected: {e}")
                return {"error": str(e), "results": []}
            except ValueError as e:
                return {"error": str(e), "results": []}
            except Exception as e:
                logger.error(f"Error searching: {e}", exc_info=True)
                return {"error": str(e), "results": []}


def _register_reflect(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the reflect tool."""

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("reflect"), output_schema=None)
        async def reflect(
            query: str,
            context: str | None = None,
            budget: str = "low",
            max_tokens: int = 4096,
            response_schema: dict | None = None,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
            apply_all_directives: bool = False,
            include_based_on: bool = False,
            include_trace: bool = False,
            bank_id: str | None = None,
        ) -> str:
            """
            Generate thoughtful analysis by synthesizing stored memories with the bank's personality.

            WHEN TO USE THIS TOOL:
            Use reflect when you need reasoned analysis, not just fact retrieval. This tool
            thinks through the question using everything the bank knows and its personality traits.

            EXAMPLES OF GOOD QUERIES:
            - "What patterns have emerged in how I approach debugging?"
            - "Based on my past decisions, what architectural style do I prefer?"
            - "What might be the best approach for this problem given what you know about me?"
            - "How should I prioritize these tasks based on my goals?"

            HOW IT DIFFERS FROM RECALL:
            - recall: Returns raw facts matching your search (fast lookup)
            - reflect: Reasons across memories to form a synthesized answer (deeper analysis)

            Use recall for "what did I say about X?" and reflect for "what should I do about X?"

            Args:
                query: The question or topic to reflect on
                context: Optional context about why this reflection is needed
                budget: Search budget - 'low', 'mid', or 'high' (default: 'low')
                max_tokens: Maximum tokens for the response (default: 4096)
                response_schema: Optional JSON schema for structured output. When provided, the response includes a 'structured_output' field.
                tags: Optional tags to filter memories by (e.g., ['project:alpha'])
                tags_match: How to match tags - 'any' (any tag, untagged included), 'all' (all tags, untagged included),
                    'any_strict' / 'all_strict' (same, untagged excluded) or 'exact' (exactly these tags). Default: 'any'
                apply_all_directives: Apply every active directive regardless of tags. By default directives are scoped like memories (untagged always apply; tagged apply only when tags match). Set true to apply all directives, ignoring tag scope.
                include_based_on: Include source facts used for synthesis. Defaults to false because broad reflections can exceed MCP client result limits.
                include_trace: Include the reflection's internal trace fields (tool_trace/llm_trace and directives_applied). Defaults to false because the trace can be tens of KB and overflow MCP client context; enable only for debugging.
                bank_id: Optional bank to reflect in (defaults to session bank). Use for cross-bank operations.
            """
            try:
                target_bank = await _resolve_bank(config, bank_id)
                if target_bank is None:
                    return "Error: No bank_id configured"

                budget_map = {"low": Budget.LOW, "mid": Budget.MID, "high": Budget.HIGH}
                budget_enum = budget_map.get(budget.lower(), Budget.LOW)

                reflect_kwargs: dict[str, Any] = {
                    "bank_id": target_bank,
                    "query": query,
                    "budget": budget_enum,
                    "context": context,
                    "max_tokens": max_tokens,
                    "apply_all_directives": apply_all_directives,
                    "request_context": _get_request_context(config),
                }
                if response_schema is not None:
                    reflect_kwargs["response_schema"] = response_schema
                if tags is not None:
                    reflect_kwargs["tags"] = tags
                    reflect_kwargs["tags_match"] = tags_match

                reflect_result = await memory.reflect_async(**reflect_kwargs)

                result_data = json.loads(reflect_result.model_dump_json(indent=2))
                if not include_based_on:
                    result_data.pop("based_on", None)
                if not include_trace:
                    # The agentic reflect loop's trace fields can be tens of KB (full
                    # mental-model text) and silently overflow MCP client context; the
                    # REST API omits them by default too. directives_applied is built by
                    # the engine "for the trace" and carries full directive content, so it
                    # belongs with tool_trace/llm_trace here. Opt in via include_trace.
                    result_data.pop("tool_trace", None)
                    result_data.pop("llm_trace", None)
                    result_data.pop("directives_applied", None)
                if response_schema is not None and hasattr(reflect_result, "structured_output"):
                    result_data["structured_output"] = reflect_result.structured_output
                return json.dumps(result_data, indent=2)
            except OperationValidationError as e:
                logger.warning(f"Reflect rejected: {e}")
                return json.dumps({"error": str(e)})
            except Exception as e:
                logger.error(f"Error reflecting: {e}", exc_info=True)
                return _error_json(e, text="")

    else:

        @mcp.tool(annotations=_tool_annotations("reflect"))
        async def reflect(
            query: str,
            context: str | None = None,
            budget: str = "low",
            max_tokens: int = 4096,
            response_schema: dict | None = None,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
            apply_all_directives: bool = False,
            include_based_on: bool = False,
            include_trace: bool = False,
        ) -> dict:
            """
            Generate thoughtful analysis by synthesizing stored memories with the bank's personality.

            WHEN TO USE THIS TOOL:
            Use reflect when you need reasoned analysis, not just fact retrieval. This tool
            thinks through the question using everything the bank knows and its personality traits.

            EXAMPLES OF GOOD QUERIES:
            - "What patterns have emerged in how I approach debugging?"
            - "Based on my past decisions, what architectural style do I prefer?"
            - "What might be the best approach for this problem given what you know about me?"
            - "How should I prioritize these tasks based on my goals?"

            HOW IT DIFFERS FROM RECALL:
            - recall: Returns raw facts matching your search (fast lookup)
            - reflect: Reasons across memories to form a synthesized answer (deeper analysis)

            Use recall for "what did I say about X?" and reflect for "what should I do about X?"

            Args:
                query: The question or topic to reflect on
                context: Optional context about why this reflection is needed
                budget: Search budget - 'low', 'mid', or 'high' (default: 'low')
                max_tokens: Maximum tokens for the response (default: 4096)
                response_schema: Optional JSON schema for structured output. When provided, the response includes a 'structured_output' field.
                tags: Optional tags to filter memories by (e.g., ['project:alpha'])
                tags_match: How to match tags - 'any' (any tag, untagged included), 'all' (all tags, untagged included),
                    'any_strict' / 'all_strict' (same, untagged excluded) or 'exact' (exactly these tags). Default: 'any'
                apply_all_directives: Apply every active directive regardless of tags. By default directives are scoped like memories (untagged always apply; tagged apply only when tags match). Set true to apply all directives, ignoring tag scope.
                include_based_on: Include source facts used for synthesis. Defaults to false because broad reflections can exceed MCP client result limits.
                include_trace: Include the reflection's internal trace fields (tool_trace/llm_trace and directives_applied). Defaults to false because the trace can be tens of KB and overflow MCP client context; enable only for debugging.
            """
            try:
                target_bank = await _resolve_bank(config, None)
                if target_bank is None:
                    return {"error": "No bank_id configured", "text": ""}

                budget_map = {"low": Budget.LOW, "mid": Budget.MID, "high": Budget.HIGH}
                budget_enum = budget_map.get(budget.lower(), Budget.LOW)

                reflect_kwargs: dict[str, Any] = {
                    "bank_id": target_bank,
                    "query": query,
                    "budget": budget_enum,
                    "context": context,
                    "max_tokens": max_tokens,
                    "apply_all_directives": apply_all_directives,
                    "request_context": _get_request_context(config),
                }
                if response_schema is not None:
                    reflect_kwargs["response_schema"] = response_schema
                if tags is not None:
                    reflect_kwargs["tags"] = tags
                    reflect_kwargs["tags_match"] = tags_match

                reflect_result = await memory.reflect_async(**reflect_kwargs)

                result_data = reflect_result.model_dump()
                if not include_based_on:
                    result_data.pop("based_on", None)
                if not include_trace:
                    # The agentic reflect loop's trace fields can be tens of KB (full
                    # mental-model text) and silently overflow MCP client context; the
                    # REST API omits them by default too. directives_applied is built by
                    # the engine "for the trace" and carries full directive content, so it
                    # belongs with tool_trace/llm_trace here. Opt in via include_trace.
                    result_data.pop("tool_trace", None)
                    result_data.pop("llm_trace", None)
                    result_data.pop("directives_applied", None)
                if response_schema is not None and hasattr(reflect_result, "structured_output"):
                    result_data["structured_output"] = reflect_result.structured_output
                return result_data
            except OperationValidationError as e:
                logger.warning(f"Reflect rejected: {e}")
                return {"error": str(e)}
            except Exception as e:
                logger.error(f"Error reflecting: {e}", exc_info=True)
                return {"error": str(e), "text": ""}


def _register_list_banks(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_banks tool."""

    @mcp.tool(annotations=_tool_annotations("list_banks"), output_schema=None)
    async def list_banks(query: str | None = None, limit: _Limit = 100, offset: _Offset = 0) -> str:
        """
        List available memory banks, most recently written first.

        Use this tool to discover what memory banks exist in the system.
        Each bank is an isolated memory store (like a separate "brain").

        Args:
            query: Optional case-insensitive substring to match against bank ID and name.
            limit: Maximum number of banks to return (default 100).
            offset: Number of banks to skip, for paging through `total`.

        Returns:
            JSON with the page of banks (IDs, names, dispositions, missions) plus
            the total number of matching banks and the limit/offset used.
        """
        try:
            data = await memory.list_banks(
                search_query=query,
                limit=limit,
                offset=offset,
                request_context=_get_request_context(config),
            )
            return json.dumps(data, indent=2)
        except OperationValidationError as e:
            logger.warning(f"Operation rejected: {e}")
            return json.dumps({"error": str(e), "banks": []})
        except Exception as e:
            logger.error(f"Error listing banks: {e}", exc_info=True)
            return _error_json(e, banks=[])


def _register_create_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the create_bank tool."""

    @mcp.tool(annotations=_tool_annotations("create_bank"), output_schema=None)
    async def create_bank(bank_id: str, name: str | None = None, mission: str | None = None) -> str:
        """
        Create a new memory bank or get an existing one.

        Memory banks are isolated stores - each one is like a separate "brain" for a user/agent.
        Banks are auto-created with default settings if they don't exist.

        Args:
            bank_id: Unique identifier for the bank (e.g., 'user-123', 'agent-alpha')
            name: Optional human-friendly name for the bank
            mission: Optional mission describing who the agent is and what they're trying to accomplish
        """
        try:
            request_context = _get_request_context(config)
            if name is not None or mission is not None:
                profile = await memory.update_bank(
                    bank_id,
                    name=name,
                    mission=mission,
                    request_context=request_context,
                )
            else:
                # The public profile API owns bank creation and its lifecycle
                # validation when no profile fields need updating.
                profile = await memory.ensure_bank_profile(bank_id, request_context=request_context)

            # Serialize disposition if it's a Pydantic model
            if "disposition" in profile and hasattr(profile["disposition"], "model_dump"):
                profile["disposition"] = profile["disposition"].model_dump()
            return json.dumps(profile, indent=2)
        except OperationValidationError as e:
            logger.warning(f"Operation rejected: {e}")
            return json.dumps({"error": str(e)})
        except Exception as e:
            logger.error(f"Error creating bank: {e}", exc_info=True)
            return _error_json(e)


def _validate_mental_model_inputs(
    name: str | None = None,
    source_query: str | None = None,
    max_tokens: int | None = None,
    tags_match: str | None = None,
) -> str | None:
    """Validate mental model inputs, returning an error message or None if valid."""
    if name is not None and not name.strip():
        return "name cannot be empty"
    if source_query is not None and not source_query.strip():
        return "source_query cannot be empty"
    if max_tokens is not None and (max_tokens < 256 or max_tokens > 8192):
        return f"max_tokens must be between 256 and 8192, got {max_tokens}"
    if tags_match is not None and tags_match not in get_args(TagsMatch):
        valid = ", ".join(get_args(TagsMatch))
        return f"tags_match must be one of {valid}, got {tags_match!r}"
    return None


# =========================================================================
# MENTAL MODEL TOOLS
# =========================================================================


def _register_list_mental_models(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_mental_models tool."""

    async def _run(target_bank: str, tags: list[str] | None, limit: int, offset: int) -> Any:
        # Listing returns metadata only (id, name, tags, staleness) — never the
        # synthesized content. Returning every model's content in a list wastes
        # an agent's context and let one call pull a whole bank's synthesized
        # knowledge; agents read a specific model's content with get_mental_model
        # instead. Staleness is included so an agent can tell which models are
        # out of date without reading them.
        page = await memory.list_mental_models(
            bank_id=target_bank,
            tags=tags,
            detail="metadata",
            limit=limit,
            offset=offset,
            with_staleness=True,
            request_context=_get_request_context(config),
        )
        return {"items": page.items, "total": page.total}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_mental_models"), output_schema=None)
        async def list_mental_models(
            tags: list[str] | None = None,
            limit: _PositiveLimit = 100,
            offset: _Offset = 0,
            bank_id: str | None = None,
        ) -> str:
            """
            List mental models (pinned reflections) for a memory bank.

            Returns metadata only (id, name, tags, staleness). To read a model's
            synthesized content, call get_mental_model with the id from this list.

            Mental models are living documents that stay current by periodically re-running
            a source query through reflect. Use them to maintain up-to-date summaries,
            preferences, or synthesized knowledge.

            Args:
                tags: Optional tags to filter by (returns models matching any tag)
                limit: Maximum number of results, 1-1000 (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
                bank_id: Optional bank to list from (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing mental models",
                run=lambda target_bank: _run(target_bank, tags, limit, offset),
                error_extra={"items": []},
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_mental_models"))
        async def list_mental_models(
            tags: list[str] | None = None,
            limit: _PositiveLimit = 100,
            offset: _Offset = 0,
        ) -> dict:
            """
            List mental models (pinned reflections) for this memory bank.

            Returns metadata only (id, name, tags, staleness). To read a model's
            synthesized content, call get_mental_model with the id from this list.

            Mental models are living documents that stay current by periodically re-running
            a source query through reflect. Use them to maintain up-to-date summaries,
            preferences, or synthesized knowledge.

            Args:
                tags: Optional tags to filter by (returns models matching any tag)
                limit: Maximum number of results, 1-1000 (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing mental models",
                run=lambda target_bank: _run(target_bank, tags, limit, offset),
                error_extra={"items": []},
            )


def _register_get_mental_model(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_mental_model tool."""

    async def _run(target_bank: str, mental_model_id: str, detail: str) -> Any:
        model = await memory.get_mental_model(
            bank_id=target_bank,
            mental_model_id=mental_model_id,
            detail=detail,
            request_context=_get_request_context(config),
        )
        if model is None:
            raise _ToolError(f"Mental model '{mental_model_id}' not found in bank '{target_bank}'")
        return model

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_mental_model"), output_schema=None)
        async def get_mental_model(
            mental_model_id: str,
            detail: str = "full",
            bank_id: str | None = None,
        ) -> str:
            """
            Get a specific mental model by ID.

            Returns the mental model with the requested detail level. Use list_mental_models
            first to discover available model IDs.

            Args:
                mental_model_id: The ID of the mental model to retrieve
                detail: Detail level - 'metadata' (names/tags only), 'content' (adds content/config), 'full' (includes reflect_response). Default: 'full'
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id, detail),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_mental_model"))
        async def get_mental_model(
            mental_model_id: str,
            detail: str = "full",
        ) -> dict:
            """
            Get a specific mental model by ID.

            Returns the mental model with the requested detail level. Use list_mental_models
            first to discover available model IDs.

            Args:
                mental_model_id: The ID of the mental model to retrieve
                detail: Detail level - 'metadata' (names/tags only), 'content' (adds content/config), 'full' (includes reflect_response). Default: 'full'
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id, detail),
            )


def _register_create_mental_model(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the create_mental_model tool."""

    async def _run(
        target_bank: str,
        name: str,
        source_query: str,
        mental_model_id: str | None,
        tags: list[str] | None,
        trigger: MentalModelTriggerInput | None,
        tags_match: str | None,
        max_tokens: int,
        trigger_refresh_after_consolidation: bool | None,
    ) -> Any:
        validation_error = _validate_mental_model_inputs(
            name=name, source_query=source_query, max_tokens=max_tokens, tags_match=tags_match
        )
        if validation_error:
            raise _ToolError(validation_error)

        request_context = _get_request_context(config)
        trigger_patch = _mental_model_trigger_patch(
            trigger,
            tags_match=tags_match,
            refresh_after_consolidation=trigger_refresh_after_consolidation,
        )
        if trigger_patch is None and trigger is None:
            trigger_patch = {"refresh_after_consolidation": False}

        model = await memory.create_mental_model(
            bank_id=target_bank,
            name=name,
            source_query=source_query,
            content="",
            mental_model_id=mental_model_id,
            tags=tags,
            max_tokens=max_tokens,
            trigger=trigger_patch,
            request_context=request_context,
        )

        result = await memory.submit_async_refresh_mental_model(
            bank_id=target_bank,
            mental_model_id=model["id"],
            request_context=request_context,
        )

        return {
            "mental_model_id": model["id"],
            "operation_id": result["operation_id"],
            "status": "created",
            "message": f"Mental model '{name}' created. Content is being generated asynchronously.",
        }

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("create_mental_model"), output_schema=None)
        async def create_mental_model(
            name: str,
            source_query: str,
            mental_model_id: str | None = None,
            tags: list[str] | None = None,
            trigger: MentalModelTriggerInput | None = None,
            tags_match: str | None = None,
            max_tokens: int = 2048,
            trigger_refresh_after_consolidation: bool | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Create a new mental model (pinned reflection).

            A mental model is a living document generated by running the source_query through
            reflect. The content is auto-generated asynchronously - use the returned operation_id
            to track progress.

            EXAMPLES:
            - name="Coding Preferences", source_query="What coding patterns and tools does the user prefer?"
            - name="Project Goals", source_query="What are the user's current project goals and priorities?"
            - name="Communication Style", source_query="How does the user prefer to communicate?"

            Args:
                name: Human-readable name for the mental model
                source_query: The query to run through reflect to generate content
                mental_model_id: Optional custom ID (same rules as a bank id: at most 192 bytes of UTF-8, no '/' and no control characters). Auto-generated if not provided.
                tags: Optional tags for scoped visibility filtering
                tags_match: How this model's tags are matched against memories when the content
                    is (re)generated. One of 'any' (match any tag, like recall/reflect), 'all'
                    (match all tags), 'any_strict', 'all_strict', or 'exact'. If omitted, a tagged
                    model defaults to 'all_strict' — a memory must carry EVERY one of the model's
                    tags to be included, which silently filters out memories that only carry a
                    subset. Pass 'any' when your memories use narrow single-topic tags.
                trigger: Refresh policy for this model — when it rebuilds itself (mode,
                    refresh_after_consolidation, refresh_cron) and what it rebuilds from
                    (fact_types, tags_match, tag_groups, exclude_mental_models,
                    recall_max_tokens, ...). Omitted fields use engine defaults. Prefer
                    this over the flat tags_match/trigger_refresh_after_consolidation
                    shorthands, which are kept only for existing integrations.
                max_tokens: Maximum tokens for generated content (256-8192, default: 2048)
                trigger_refresh_after_consolidation: If True, automatically refresh this model after memory consolidation. Default: False
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="creating mental model",
                run=lambda target_bank: _run(
                    target_bank,
                    name,
                    source_query,
                    mental_model_id,
                    tags,
                    trigger,
                    tags_match,
                    max_tokens,
                    trigger_refresh_after_consolidation,
                ),
                indent=None,
                value_error="expected",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("create_mental_model"))
        async def create_mental_model(
            name: str,
            source_query: str,
            mental_model_id: str | None = None,
            tags: list[str] | None = None,
            trigger: MentalModelTriggerInput | None = None,
            tags_match: str | None = None,
            max_tokens: int = 2048,
            trigger_refresh_after_consolidation: bool | None = None,
        ) -> dict:
            """
            Create a new mental model (pinned reflection).

            A mental model is a living document generated by running the source_query through
            reflect. The content is auto-generated asynchronously - use the returned operation_id
            to track progress.

            EXAMPLES:
            - name="Coding Preferences", source_query="What coding patterns and tools does the user prefer?"
            - name="Project Goals", source_query="What are the user's current project goals and priorities?"
            - name="Communication Style", source_query="How does the user prefer to communicate?"

            Args:
                name: Human-readable name for the mental model
                source_query: The query to run through reflect to generate content
                mental_model_id: Optional custom ID (same rules as a bank id: at most 192 bytes of UTF-8, no '/' and no control characters). Auto-generated if not provided.
                tags: Optional tags for scoped visibility filtering
                tags_match: How this model's tags are matched against memories when the content
                    is (re)generated. One of 'any' (match any tag, like recall/reflect), 'all'
                    (match all tags), 'any_strict', 'all_strict', or 'exact'. If omitted, a tagged
                    model defaults to 'all_strict' — a memory must carry EVERY one of the model's
                    tags to be included, which silently filters out memories that only carry a
                    subset. Pass 'any' when your memories use narrow single-topic tags.
                trigger: Refresh policy for this model — when it rebuilds itself (mode,
                    refresh_after_consolidation, refresh_cron) and what it rebuilds from
                    (fact_types, tags_match, tag_groups, exclude_mental_models,
                    recall_max_tokens, ...). Omitted fields use engine defaults. Prefer
                    this over the flat tags_match/trigger_refresh_after_consolidation
                    shorthands, which are kept only for existing integrations.
                max_tokens: Maximum tokens for generated content (256-8192, default: 2048)
                trigger_refresh_after_consolidation: If True, automatically refresh this model after memory consolidation. Default: False
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="creating mental model",
                run=lambda target_bank: _run(
                    target_bank,
                    name,
                    source_query,
                    mental_model_id,
                    tags,
                    trigger,
                    tags_match,
                    max_tokens,
                    trigger_refresh_after_consolidation,
                ),
                indent=None,
                value_error="expected",
            )


def _register_update_mental_model(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the update_mental_model tool."""

    async def _run(
        target_bank: str,
        mental_model_id: str,
        name: str | None,
        source_query: str | None,
        max_tokens: int | None,
        tags: list[str] | None,
        trigger: MentalModelTriggerInput | None,
        tags_match: str | None,
        trigger_refresh_after_consolidation: bool | None,
    ) -> Any:
        validation_error = _validate_mental_model_inputs(
            name=name, source_query=source_query, max_tokens=max_tokens, tags_match=tags_match
        )
        if validation_error:
            raise _ToolError(validation_error)

        trigger_patch = _mental_model_trigger_patch(
            trigger,
            tags_match=tags_match,
            refresh_after_consolidation=trigger_refresh_after_consolidation,
        )

        update_kwargs: dict[str, Any] = {
            "bank_id": target_bank,
            "mental_model_id": mental_model_id,
            "name": name,
            "source_query": source_query,
            "max_tokens": max_tokens,
            "tags": tags,
            "request_context": _get_request_context(config),
        }
        if trigger_patch is not None:
            update_kwargs["trigger"] = trigger_patch

        model = await memory.update_mental_model(**update_kwargs)
        if model is None:
            raise _ToolError(f"Mental model '{mental_model_id}' not found in bank '{target_bank}'")
        return model

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("update_mental_model"), output_schema=None)
        async def update_mental_model(
            mental_model_id: str,
            name: str | None = None,
            source_query: str | None = None,
            max_tokens: int | None = None,
            tags: list[str] | None = None,
            trigger: MentalModelTriggerInput | None = None,
            tags_match: str | None = None,
            trigger_refresh_after_consolidation: bool | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Update a mental model's metadata.

            Changes the name, source query, or tags of an existing mental model.
            To regenerate the content, use refresh_mental_model after updating the source query.

            Args:
                mental_model_id: The ID of the mental model to update
                name: New name (leave None to keep current)
                source_query: New source query (leave None to keep current)
                max_tokens: New max tokens for content generation (256-8192, leave None to keep current)
                tags: New tags (leave None to keep current)
                trigger: Refresh policy fields to change — mode, refresh_after_consolidation,
                    refresh_cron, fact_types, tags_match, tag_groups, exclude_mental_models,
                    recall_max_tokens, and so on. This is a PATCH: fields you omit keep their
                    current values, so setting a cron schedule does not reset the model's
                    fact_types. Pass an explicit null to clear a setting.
                tags_match: Legacy shorthand for trigger.tags_match
                trigger_refresh_after_consolidation: If set, update whether this model auto-refreshes after consolidation
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="updating mental model",
                run=lambda target_bank: _run(
                    target_bank,
                    mental_model_id,
                    name,
                    source_query,
                    max_tokens,
                    tags,
                    trigger,
                    tags_match,
                    trigger_refresh_after_consolidation,
                ),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("update_mental_model"))
        async def update_mental_model(
            mental_model_id: str,
            name: str | None = None,
            source_query: str | None = None,
            max_tokens: int | None = None,
            tags: list[str] | None = None,
            trigger: MentalModelTriggerInput | None = None,
            tags_match: str | None = None,
            trigger_refresh_after_consolidation: bool | None = None,
        ) -> dict:
            """
            Update a mental model's metadata.

            Changes the name, source query, or tags of an existing mental model.
            To regenerate the content, use refresh_mental_model after updating the source query.

            Args:
                mental_model_id: The ID of the mental model to update
                name: New name (leave None to keep current)
                source_query: New source query (leave None to keep current)
                max_tokens: New max tokens for content generation (256-8192, leave None to keep current)
                tags: New tags (leave None to keep current)
                trigger: Refresh policy fields to change — mode, refresh_after_consolidation,
                    refresh_cron, fact_types, tags_match, tag_groups, exclude_mental_models,
                    recall_max_tokens, and so on. This is a PATCH: fields you omit keep their
                    current values, so setting a cron schedule does not reset the model's
                    fact_types. Pass an explicit null to clear a setting.
                tags_match: Legacy shorthand for trigger.tags_match
                trigger_refresh_after_consolidation: If set, update whether this model auto-refreshes after consolidation
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="updating mental model",
                run=lambda target_bank: _run(
                    target_bank,
                    mental_model_id,
                    name,
                    source_query,
                    max_tokens,
                    tags,
                    trigger,
                    tags_match,
                    trigger_refresh_after_consolidation,
                ),
            )


def _register_delete_mental_model(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the delete_mental_model tool."""

    async def _run(target_bank: str, mental_model_id: str) -> Any:
        deleted = await memory.delete_mental_model(
            bank_id=target_bank,
            mental_model_id=mental_model_id,
            request_context=_get_request_context(config),
        )
        if not deleted:
            raise _ToolError(f"Mental model '{mental_model_id}' not found in bank '{target_bank}'")
        return {"status": "deleted", "mental_model_id": mental_model_id}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_mental_model"), output_schema=None)
        async def delete_mental_model(
            mental_model_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Delete a mental model.

            Permanently removes a mental model and its generated content.

            Args:
                mental_model_id: The ID of the mental model to delete
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="deleting mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id),
                indent=None,
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_mental_model"))
        async def delete_mental_model(
            mental_model_id: str,
        ) -> dict:
            """
            Delete a mental model.

            Permanently removes a mental model and its generated content.

            Args:
                mental_model_id: The ID of the mental model to delete
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="deleting mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id),
                indent=None,
            )


def _register_refresh_mental_model(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the refresh_mental_model tool."""

    async def _run(target_bank: str, mental_model_id: str) -> Any:
        result = await memory.submit_async_refresh_mental_model(
            bank_id=target_bank,
            mental_model_id=mental_model_id,
            request_context=_get_request_context(config),
        )
        return {
            "operation_id": result["operation_id"],
            "status": "queued",
            "message": f"Refresh queued for mental model '{mental_model_id}'.",
        }

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("refresh_mental_model"), output_schema=None)
        async def refresh_mental_model(
            mental_model_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Refresh a mental model by re-running its source query.

            Schedules an async task to re-run the source query through reflect and update the
            mental model's content with fresh results. Use this after adding new memories or
            when the mental model's content may be stale.

            Args:
                mental_model_id: The ID of the mental model to refresh
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="refreshing mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id),
                indent=None,
                value_error="expected",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("refresh_mental_model"))
        async def refresh_mental_model(
            mental_model_id: str,
        ) -> dict:
            """
            Refresh a mental model by re-running its source query.

            Schedules an async task to re-run the source query through reflect and update the
            mental model's content with fresh results. Use this after adding new memories or
            when the mental model's content may be stale.

            Args:
                mental_model_id: The ID of the mental model to refresh
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="refreshing mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id),
                indent=None,
                value_error="expected",
            )


def _register_clear_mental_model(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the clear_mental_model tool."""

    async def _run(target_bank: str, mental_model_id: str) -> Any:
        result = await memory.clear_mental_model(
            bank_id=target_bank,
            mental_model_id=mental_model_id,
            request_context=_get_request_context(config),
        )
        if result is None:
            raise _ToolError(f"Mental model '{mental_model_id}' not found")
        return {
            "mental_model_id": result["id"],
            "status": "cleared",
            "message": f"Mental model '{mental_model_id}' content cleared. Call refresh_mental_model to rebuild.",
        }

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("clear_mental_model"), output_schema=None)
        async def clear_mental_model(
            mental_model_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Clear a mental model's content so the next refresh performs a full re-synthesis.

            This is useful for delta-mode models that have accumulated drift over many
            incremental refreshes. After clearing, call refresh_mental_model to trigger
            a clean full rebuild.

            Args:
                mental_model_id: The ID of the mental model to clear
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="clearing mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id),
                indent=None,
                value_error="expected",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("clear_mental_model"))
        async def clear_mental_model(
            mental_model_id: str,
        ) -> dict:
            """
            Clear a mental model's content so the next refresh performs a full re-synthesis.

            This is useful for delta-mode models that have accumulated drift over many
            incremental refreshes. After clearing, call refresh_mental_model to trigger
            a clean full rebuild.

            Args:
                mental_model_id: The ID of the mental model to clear
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="clearing mental model",
                run=lambda target_bank: _run(target_bank, mental_model_id),
                indent=None,
                value_error="expected",
            )


# =========================================================================
# PAGES TOOLS
# =========================================================================
# A tree of folders and pages over mental models (see the HTTP
# /pages endpoints). Pages read as markdown documents; folders are
# containers. ``export_pages`` is deliberately NOT exposed here — it
# returns the whole bank as one markdown bundle, which belongs on the HTTP/CLI
# path rather than in an agent's context window.

# MCP tool arguments cannot express an explicit null: an omitted argument and a
# null one both arrive as ``None``, so update_page_node reads this literal
# as "move to the top level". Node ids are prefixed (``kf-``/``kp-``), so it
# cannot collide with a real folder id.
PAGE_ROOT_PARENT = "root"


def _page_node_json(node: dict[str, Any]) -> dict[str, Any]:
    """Project an engine node dict into the compact JSON an MCP client sees.

    Mirrors the HTTP ``PageNode`` projection, minus the fields an agent has
    no use for (bank_id, sort_order): page metadata comes from the backing
    mental model, folders carry structure only.
    """
    is_page = node.get("kind") == "page"
    projected: dict[str, Any] = {
        "id": node["id"],
        "kind": node["kind"],
        "name": node["name"],
        "parent_id": node.get("parent_id"),
        "managed": bool(node.get("managed")),
    }
    if is_page:
        projected["mental_model_id"] = node.get("mental_model_id")
        projected["description"] = node.get("source_query")
        projected["tags"] = list(node.get("tags") or [])
        projected["timestamp"] = node.get("last_refreshed_at")
        if node.get("trigger") is not None:
            projected["trigger"] = node["trigger"]
        if node.get("is_stale") is not None:
            projected["is_stale"] = node["is_stale"]
    else:
        projected["timestamp"] = node.get("updated_at")
        projected["children"] = []
    return projected


def _page_tree_json(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assemble the flat node list into nested roots (mirrors the HTTP tree)."""
    projected = {n["id"]: _page_node_json(n) for n in nodes}
    roots: list[dict[str, Any]] = []
    for node in nodes:
        parent_id = node.get("parent_id")
        # Only folders can be parents (enforced on write), so the parent normally
        # carries a children list; setdefault keeps a malformed row from raising.
        if parent_id and parent_id in projected:
            projected[parent_id].setdefault("children", []).append(projected[node["id"]])
        else:
            roots.append(projected[node["id"]])
    return roots


async def _do_get_page_tree(memory: MemoryEngine, target_bank: str, request_context: RequestContext) -> dict[str, Any]:
    """Shared implementation for the get_page_tree MCP tool variants."""
    nodes = await memory.list_page_nodes(bank_id=target_bank, with_staleness=True, request_context=request_context)
    return {"roots": _page_tree_json(nodes)}


async def _do_search_pages(
    memory: MemoryEngine, target_bank: str, request_context: RequestContext, *, query: str, limit: int
) -> dict[str, Any]:
    """Shared implementation for the search_pages MCP tool variants.

    ``limit`` is clamped rather than rejected: the HTTP route answers an
    out-of-range limit with a 422, but an agent that asked for 500 pages wants
    results, not a validation round trip.
    """
    results = await memory.search_pages(
        bank_id=target_bank, query=query, limit=max(1, min(limit, 50)), request_context=request_context
    )
    return {"results": results, "total": len(results)}


async def _do_get_page(
    memory: MemoryEngine, target_bank: str, request_context: RequestContext, *, page_id: str
) -> dict[str, Any]:
    """Shared implementation for the get_page MCP tool variants."""
    node = await memory.get_page(bank_id=target_bank, page_id=page_id, request_context=request_context)
    if node is None:
        return {"error": f"Page '{page_id}' not found in bank '{target_bank}'"}
    page = page_markdown.page_type(node.get("tags"))
    # The rendered document already carries the body under a frontmatter block,
    # so it is returned once rather than alongside a duplicate `body` field.
    return {
        "id": node["id"],
        "name": node["name"],
        "type": page.type,
        "description": node.get("source_query"),
        "tags": page.display_tags,
        "timestamp": node.get("last_refreshed_at") or node.get("created_at"),
        "markdown": page_markdown.render_document(node, notice_when_empty=True),
    }


async def _do_create_page_folder(
    memory: MemoryEngine, target_bank: str, request_context: RequestContext, *, name: str, parent_id: str | None
) -> dict[str, Any]:
    """Shared implementation for the create_page_folder MCP tool variants."""
    node = await memory.create_page_folder(
        bank_id=target_bank, name=name, parent_id=parent_id, request_context=request_context
    )
    return _page_node_json(node)


async def _do_create_page(
    memory: MemoryEngine,
    target_bank: str,
    request_context: RequestContext,
    *,
    name: str,
    source_query: str,
    parent_id: str | None,
    tags: list[str] | None,
    max_tokens: int | None,
    trigger: MentalModelTriggerInput | None,
    refresh_after_consolidation: bool | None,
) -> dict[str, Any]:
    """Shared implementation for the create_page MCP tool variants."""
    node = await memory.create_page(
        bank_id=target_bank,
        name=name,
        source_query=source_query,
        content="",
        parent_id=parent_id,
        tags=tags or None,
        max_tokens=max_tokens,
        # Only the fields the caller stated: the engine merges them over
        # PAGE_DEFAULT_TRIGGER, so an unmentioned setting keeps the page
        # contract (delta mode, observation-only facts, sibling pages excluded).
        trigger=_mental_model_trigger_patch(trigger, refresh_after_consolidation=refresh_after_consolidation),
        request_context=request_context,
    )
    if node is None:
        return {"error": f"A page named '{name}' already exists in this folder"}
    result = await memory.submit_async_refresh_mental_model(
        bank_id=target_bank, mental_model_id=node["mental_model_id"], request_context=request_context
    )
    return {
        "page_id": node["id"],
        "mental_model_id": node["mental_model_id"],
        "operation_id": result["operation_id"],
        "status": "created",
        "message": f"Page '{name}' created. Content is being generated asynchronously.",
    }


async def _do_update_page_node(
    memory: MemoryEngine,
    target_bank: str,
    request_context: RequestContext,
    *,
    node_id: str,
    name: str | None,
    parent_id: str | None,
    source_query: str | None,
    tags: list[str] | None,
    max_tokens: int | None,
    trigger: MentalModelTriggerInput | None,
    refresh_after_consolidation: bool | None,
) -> dict[str, Any]:
    """Shared implementation for the update_page_node MCP tool variants.

    Each field is applied only when provided, so a rename never resets a page's
    query and moving a page never drops its tags.
    """
    # A patch, merged over the page's CURRENT trigger by the engine, so putting a
    # page on a cron schedule does not reset how or from what it rebuilds.
    trigger_patch = _mental_model_trigger_patch(trigger, refresh_after_consolidation=refresh_after_consolidation)
    page_update = source_query is not None or tags is not None or max_tokens is not None or trigger_patch is not None
    # The engine raises on a no-op patch too (it must: a no-op authorizes nothing,
    # so falling through would read the node for an unvalidated caller). Kept here
    # so an agent gets a tool error it can act on rather than an exception.
    if name is None and parent_id is None and not page_update:
        return {
            "error": "Provide name, parent_id, source_query, tags, max_tokens, "
            "trigger, and/or refresh_after_consolidation to update"
        }

    # One call, one transaction: a rename must not survive the move that fails
    # after it. This tool is driven by agents that retry on error, and a partly
    # applied patch made the retry read a tree nobody asked for.
    updated = await memory.update_page_node(
        bank_id=target_bank,
        node_id=node_id,
        name=name,
        parent_id=(None if parent_id == PAGE_ROOT_PARENT else parent_id) if parent_id is not None else KEEP_PARENT,
        source_query=source_query,
        tags=tags,
        max_tokens=max_tokens,
        trigger=trigger_patch,
        request_context=request_context,
    )
    if updated is None:
        return {"error": f"Page node '{node_id}' not found in bank '{target_bank}'"}
    # A new source query means the page's content no longer answers it — rebuild.
    # Scheduled only once the patch has committed.
    if source_query is not None and updated.get("mental_model_id"):
        await memory.submit_async_refresh_mental_model(
            bank_id=target_bank, mental_model_id=updated["mental_model_id"], request_context=request_context
        )
    return _page_node_json(updated)


async def _do_delete_page_node(
    memory: MemoryEngine, target_bank: str, request_context: RequestContext, *, node_id: str
) -> dict[str, Any]:
    """Shared implementation for the delete_page_node MCP tool variants."""
    deleted = await memory.delete_page_node(bank_id=target_bank, node_id=node_id, request_context=request_context)
    if not deleted:
        return {"error": f"Page node '{node_id}' not found in bank '{target_bank}'"}
    return {"status": "deleted", "node_id": node_id}


def _register_get_page_tree(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_page_tree tool."""

    async def _run(target_bank: str) -> Any:
        return await _do_get_page_tree(memory, target_bank, _get_request_context(config))

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_page_tree"), output_schema=None)
        async def get_page_tree(
            bank_id: str | None = None,
        ) -> str:
            """
            Browse the pages as a nested tree of folders and pages.

            Start here to discover what the bank documents: each page is a living
            markdown document synthesized from the bank's memories, and folders
            group them. Use get_page to read a page's content, or
            search_pages when you know what you are looking for.

            Pages report `is_stale`: false means the page is provably up to date;
            true means something was written since its last refresh, so it MAY be
            out of date.

            Args:
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting pages tree",
                run=lambda target_bank: _run(target_bank),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_page_tree"))
        async def get_page_tree() -> dict:
            """
            Browse the pages as a nested tree of folders and pages.

            Start here to discover what the bank documents: each page is a living
            markdown document synthesized from the bank's memories, and folders
            group them. Use get_page to read a page's content, or
            search_pages when you know what you are looking for.

            Pages report `is_stale`: false means the page is provably up to date;
            true means something was written since its last refresh, so it MAY be
            out of date.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting pages tree",
                run=lambda target_bank: _run(target_bank),
            )


def _register_search_pages(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the search_pages tool."""

    async def _run(target_bank: str, query: str, limit: int) -> Any:
        return await _do_search_pages(memory, target_bank, _get_request_context(config), query=query, limit=limit)

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("search_pages"), output_schema=None)
        async def search_pages(
            query: str,
            limit: int = 10,
            bank_id: str | None = None,
        ) -> str:
            """
            Find pages by relevance (hybrid keyword + semantic search).

            Searches page names and content, returning ranked pages with a short
            snippet each. Read a hit in full with get_page. This searches
            the curated pages only — use recall to search raw memories.

            Args:
                query: What to search for
                limit: Maximum pages to return (1-50, default: 10)
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="searching pages",
                run=lambda target_bank: _run(target_bank, query, limit),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("search_pages"))
        async def search_pages(
            query: str,
            limit: int = 10,
        ) -> dict:
            """
            Find pages by relevance (hybrid keyword + semantic search).

            Searches page names and content, returning ranked pages with a short
            snippet each. Read a hit in full with get_page. This searches
            the curated pages only — use recall to search raw memories.

            Args:
                query: What to search for
                limit: Maximum pages to return (1-50, default: 10)
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="searching pages",
                run=lambda target_bank: _run(target_bank, query, limit),
            )


def _register_get_page(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_page tool."""

    async def _run(target_bank: str, page_id: str) -> Any:
        return await _do_get_page(memory, target_bank, _get_request_context(config), page_id=page_id)

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_page"), output_schema=None)
        async def get_page(
            page_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Read a page as a markdown document.

            Returns the page's YAML frontmatter (id, type, title, description,
            tags, timestamp) followed by its synthesized markdown body. Discover
            page ids with get_page_tree or search_pages.

            Args:
                page_id: The ID of the page to read (a `kp-...` node id)
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting page",
                run=lambda target_bank: _run(target_bank, page_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_page"))
        async def get_page(
            page_id: str,
        ) -> dict:
            """
            Read a page as a markdown document.

            Returns the page's YAML frontmatter (id, type, title, description,
            tags, timestamp) followed by its synthesized markdown body. Discover
            page ids with get_page_tree or search_pages.

            Args:
                page_id: The ID of the page to read (a `kp-...` node id)
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting page",
                run=lambda target_bank: _run(target_bank, page_id),
            )


def _register_create_page_folder(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the create_page_folder tool."""

    async def _run(target_bank: str, name: str, parent_id: str | None) -> Any:
        return await _do_create_page_folder(
            memory, target_bank, _get_request_context(config), name=name, parent_id=parent_id
        )

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("create_page_folder"), output_schema=None)
        async def create_page_folder(
            name: str,
            parent_id: str | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Create a folder in the pages.

            Folders group pages; they hold no content of their own.

            Args:
                name: Folder name
                parent_id: Optional parent folder id (a `kf-...` node id). Omit to create at the top level.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="creating knowledge folder",
                run=lambda target_bank: _run(target_bank, name, parent_id),
                value_error="expected",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("create_page_folder"))
        async def create_page_folder(
            name: str,
            parent_id: str | None = None,
        ) -> dict:
            """
            Create a folder in the pages.

            Folders group pages; they hold no content of their own.

            Args:
                name: Folder name
                parent_id: Optional parent folder id (a `kf-...` node id). Omit to create at the top level.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="creating knowledge folder",
                run=lambda target_bank: _run(target_bank, name, parent_id),
                value_error="expected",
            )


def _register_create_page(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the create_page tool."""

    async def _run(
        target_bank: str,
        name: str,
        source_query: str,
        parent_id: str | None,
        tags: list[str] | None,
        max_tokens: int | None,
        trigger: MentalModelTriggerInput | None,
        refresh_after_consolidation: bool | None,
    ) -> Any:
        return await _do_create_page(
            memory,
            target_bank,
            _get_request_context(config),
            name=name,
            source_query=source_query,
            parent_id=parent_id,
            tags=tags,
            max_tokens=max_tokens,
            trigger=trigger,
            refresh_after_consolidation=refresh_after_consolidation,
        )

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("create_page"), output_schema=None)
        async def create_page(
            name: str,
            source_query: str,
            parent_id: str | None = None,
            tags: list[str] | None = None,
            max_tokens: int | None = None,
            trigger: MentalModelTriggerInput | None = None,
            refresh_after_consolidation: bool | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Create a page — a living document answering a question.

            The page's content is synthesized from the bank's memories by running
            source_query, asynchronously: use the returned operation_id to track
            completion, then read it with get_page. By default the page
            keeps itself current, rebuilding after each consolidation.

            EXAMPLES:
            - name="Deployment Runbook", source_query="How is this service deployed and rolled back?"
            - name="Team Preferences", source_query="What tools and conventions does the team prefer?"

            Args:
                name: Page name (must be unique within its folder)
                source_query: The question this page answers and rebuilds itself from
                parent_id: Optional parent folder id (a `kf-...` node id). Omit to create at the top level.
                tags: Optional tags scoping which memories the page is built from
                max_tokens: Maximum tokens for the generated content (default: 4096)
                trigger: Refresh policy for this page — when it rebuilds itself (mode,
                    refresh_after_consolidation, refresh_cron) and what it rebuilds from
                    (fact_types, tags_match, tag_groups, exclude_mental_models,
                    recall_max_tokens, ...). Omitted fields keep the page
                    defaults: incremental (delta) rebuilds from consolidated observations
                    after each consolidation, ignoring sibling pages. Set refresh_cron
                    instead to move the page onto a fixed UTC schedule.
                refresh_after_consolidation: Legacy shorthand for trigger.refresh_after_consolidation.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="creating page",
                run=lambda target_bank: _run(
                    target_bank, name, source_query, parent_id, tags, max_tokens, trigger, refresh_after_consolidation
                ),
                value_error="expected",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("create_page"))
        async def create_page(
            name: str,
            source_query: str,
            parent_id: str | None = None,
            tags: list[str] | None = None,
            max_tokens: int | None = None,
            trigger: MentalModelTriggerInput | None = None,
            refresh_after_consolidation: bool | None = None,
        ) -> dict:
            """
            Create a page — a living document answering a question.

            The page's content is synthesized from the bank's memories by running
            source_query, asynchronously: use the returned operation_id to track
            completion, then read it with get_page. By default the page
            keeps itself current, rebuilding after each consolidation.

            EXAMPLES:
            - name="Deployment Runbook", source_query="How is this service deployed and rolled back?"
            - name="Team Preferences", source_query="What tools and conventions does the team prefer?"

            Args:
                name: Page name (must be unique within its folder)
                source_query: The question this page answers and rebuilds itself from
                parent_id: Optional parent folder id (a `kf-...` node id). Omit to create at the top level.
                tags: Optional tags scoping which memories the page is built from
                max_tokens: Maximum tokens for the generated content (default: 4096)
                trigger: Refresh policy for this page — when it rebuilds itself (mode,
                    refresh_after_consolidation, refresh_cron) and what it rebuilds from
                    (fact_types, tags_match, tag_groups, exclude_mental_models,
                    recall_max_tokens, ...). Omitted fields keep the page
                    defaults: incremental (delta) rebuilds from consolidated observations
                    after each consolidation, ignoring sibling pages. Set refresh_cron
                    instead to move the page onto a fixed UTC schedule.
                refresh_after_consolidation: Legacy shorthand for trigger.refresh_after_consolidation.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="creating page",
                run=lambda target_bank: _run(
                    target_bank, name, source_query, parent_id, tags, max_tokens, trigger, refresh_after_consolidation
                ),
                value_error="expected",
            )


def _register_update_page_node(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the update_page_node tool."""

    async def _run(
        target_bank: str,
        node_id: str,
        name: str | None,
        parent_id: str | None,
        source_query: str | None,
        tags: list[str] | None,
        max_tokens: int | None,
        trigger: MentalModelTriggerInput | None,
        refresh_after_consolidation: bool | None,
    ) -> Any:
        return await _do_update_page_node(
            memory,
            target_bank,
            _get_request_context(config),
            node_id=node_id,
            name=name,
            parent_id=parent_id,
            source_query=source_query,
            tags=tags,
            max_tokens=max_tokens,
            trigger=trigger,
            refresh_after_consolidation=refresh_after_consolidation,
        )

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("update_page_node"), output_schema=None)
        async def update_page_node(
            node_id: str,
            name: str | None = None,
            parent_id: str | None = None,
            source_query: str | None = None,
            tags: list[str] | None = None,
            max_tokens: int | None = None,
            trigger: MentalModelTriggerInput | None = None,
            refresh_after_consolidation: bool | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Rename or move a folder/page, and/or update a page's options.

            Only the arguments you pass are changed; everything else keeps its
            current value. Changing source_query schedules an async refresh so the
            page rebuilds against the new question.

            Args:
                node_id: The ID of the folder (`kf-...`) or page (`kp-...`) to update
                name: New name for the node
                parent_id: Folder id to move the node into, or "root" to move it to the top level
                source_query: Pages only — the new question the page answers
                tags: Pages only — replacement tag list (pass [] to clear)
                max_tokens: Pages only — new maximum tokens for the generated content
                trigger: Pages only — refresh policy fields to change: mode,
                    refresh_after_consolidation, refresh_cron, fact_types, tags_match,
                    tag_groups, exclude_mental_models, recall_max_tokens, and so on. This
                    is a PATCH: fields you omit keep their current values, so putting a
                    page on a cron schedule does not reset its delta mode or its
                    observation-only scope.
                refresh_after_consolidation: Pages only — legacy shorthand for
                    trigger.refresh_after_consolidation
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="updating page node",
                run=lambda target_bank: _run(
                    target_bank,
                    node_id,
                    name,
                    parent_id,
                    source_query,
                    tags,
                    max_tokens,
                    trigger,
                    refresh_after_consolidation,
                ),
                value_error="expected",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("update_page_node"))
        async def update_page_node(
            node_id: str,
            name: str | None = None,
            parent_id: str | None = None,
            source_query: str | None = None,
            tags: list[str] | None = None,
            max_tokens: int | None = None,
            trigger: MentalModelTriggerInput | None = None,
            refresh_after_consolidation: bool | None = None,
        ) -> dict:
            """
            Rename or move a folder/page, and/or update a page's options.

            Only the arguments you pass are changed; everything else keeps its
            current value. Changing source_query schedules an async refresh so the
            page rebuilds against the new question.

            Args:
                node_id: The ID of the folder (`kf-...`) or page (`kp-...`) to update
                name: New name for the node
                parent_id: Folder id to move the node into, or "root" to move it to the top level
                source_query: Pages only — the new question the page answers
                tags: Pages only — replacement tag list (pass [] to clear)
                max_tokens: Pages only — new maximum tokens for the generated content
                trigger: Pages only — refresh policy fields to change: mode,
                    refresh_after_consolidation, refresh_cron, fact_types, tags_match,
                    tag_groups, exclude_mental_models, recall_max_tokens, and so on. This
                    is a PATCH: fields you omit keep their current values, so putting a
                    page on a cron schedule does not reset its delta mode or its
                    observation-only scope.
                refresh_after_consolidation: Pages only — legacy shorthand for
                    trigger.refresh_after_consolidation
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="updating page node",
                run=lambda target_bank: _run(
                    target_bank,
                    node_id,
                    name,
                    parent_id,
                    source_query,
                    tags,
                    max_tokens,
                    trigger,
                    refresh_after_consolidation,
                ),
                value_error="expected",
            )


def _register_delete_page_node(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the delete_page_node tool."""

    async def _run(target_bank: str, node_id: str) -> Any:
        return await _do_delete_page_node(memory, target_bank, _get_request_context(config), node_id=node_id)

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_page_node"), output_schema=None)
        async def delete_page_node(
            node_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Delete a folder or page and everything under it.

            Deleting a folder also deletes its whole subtree, and each deleted page
            takes its backing mental model with it. This cannot be undone.

            Args:
                node_id: The ID of the folder (`kf-...`) or page (`kp-...`) to delete
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="deleting page node",
                run=lambda target_bank: _run(target_bank, node_id),
                indent=None,
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_page_node"))
        async def delete_page_node(
            node_id: str,
        ) -> dict:
            """
            Delete a folder or page and everything under it.

            Deleting a folder also deletes its whole subtree, and each deleted page
            takes its backing mental model with it. This cannot be undone.

            Args:
                node_id: The ID of the folder (`kf-...`) or page (`kp-...`) to delete
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="deleting page node",
                run=lambda target_bank: _run(target_bank, node_id),
                indent=None,
            )


# =========================================================================
# DIRECTIVE TOOLS
# =========================================================================


def _register_list_directives(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_directives tool."""

    async def _run(target_bank: str, tags: list[str] | None, active_only: bool, limit: int, offset: int) -> Any:
        page = await memory.list_directives(
            target_bank,
            tags=tags,
            active_only=active_only,
            limit=limit,
            offset=offset,
            request_context=_get_request_context(config),
        )
        return {"items": page.items, "total": page.total}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_directives"), output_schema=None)
        async def list_directives(
            tags: list[str] | None = None,
            active_only: bool = True,
            limit: _PositiveLimit = 100,
            offset: _Offset = 0,
            bank_id: str | None = None,
        ) -> str:
            """
            List directives for a memory bank.

            Directives are instructions that guide how the memory engine processes and
            responds to queries. They influence reflect behavior and memory organization.

            Args:
                tags: Optional tags to filter by
                active_only: If True, only return active directives (default: True)
                limit: Maximum number of results, 1-1000 (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing directives",
                run=lambda target_bank: _run(target_bank, tags, active_only, limit, offset),
                error_extra={"items": []},
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_directives"))
        async def list_directives(
            tags: list[str] | None = None,
            active_only: bool = True,
            limit: _PositiveLimit = 100,
            offset: _Offset = 0,
        ) -> dict:
            """
            List directives for this memory bank.

            Directives are instructions that guide how the memory engine processes and
            responds to queries. They influence reflect behavior and memory organization.

            Args:
                tags: Optional tags to filter by
                active_only: If True, only return active directives (default: True)
                limit: Maximum number of results, 1-1000 (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing directives",
                run=lambda target_bank: _run(target_bank, tags, active_only, limit, offset),
                error_extra={"items": []},
            )


def _register_create_directive(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the create_directive tool."""

    async def _run(
        target_bank: str, name: str, content: str, priority: int, is_active: bool, tags: list[str] | None
    ) -> Any:
        directive = await memory.create_directive(
            target_bank,
            name=name,
            content=content,
            priority=priority,
            is_active=is_active,
            tags=tags,
            request_context=_get_request_context(config),
        )
        return directive

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("create_directive"), output_schema=None)
        async def create_directive(
            name: str,
            content: str,
            priority: int = 0,
            is_active: bool = True,
            tags: list[str] | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Create a new directive for a memory bank.

            Directives guide how the memory engine processes queries and generates reflections.

            Args:
                name: Human-readable name for the directive
                content: The directive content/instructions
                priority: Priority level (higher = more important, default: 0)
                is_active: Whether the directive is active (default: True)
                tags: Optional tags for filtering
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="creating directive",
                run=lambda target_bank: _run(target_bank, name, content, priority, is_active, tags),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("create_directive"))
        async def create_directive(
            name: str,
            content: str,
            priority: int = 0,
            is_active: bool = True,
            tags: list[str] | None = None,
        ) -> dict:
            """
            Create a new directive for this memory bank.

            Directives guide how the memory engine processes queries and generates reflections.

            Args:
                name: Human-readable name for the directive
                content: The directive content/instructions
                priority: Priority level (higher = more important, default: 0)
                is_active: Whether the directive is active (default: True)
                tags: Optional tags for filtering
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="creating directive",
                run=lambda target_bank: _run(target_bank, name, content, priority, is_active, tags),
            )


def _register_delete_directive(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the delete_directive tool."""

    async def _run(target_bank: str, directive_id: str) -> Any:
        deleted = await memory.delete_directive(
            target_bank,
            directive_id,
            request_context=_get_request_context(config),
        )
        if not deleted:
            raise _ToolError(f"Directive '{directive_id}' not found")
        return {"status": "deleted", "directive_id": directive_id}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_directive"), output_schema=None)
        async def delete_directive(
            directive_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Delete a directive.

            Permanently removes a directive from the memory bank.

            Args:
                directive_id: The ID of the directive to delete
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="deleting directive",
                run=lambda target_bank: _run(target_bank, directive_id),
                indent=None,
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_directive"))
        async def delete_directive(
            directive_id: str,
        ) -> dict:
            """
            Delete a directive.

            Permanently removes a directive from this memory bank.

            Args:
                directive_id: The ID of the directive to delete
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="deleting directive",
                run=lambda target_bank: _run(target_bank, directive_id),
                indent=None,
            )


# =========================================================================
# MEMORY BROWSING TOOLS
# =========================================================================


def _register_list_memories(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_memories tool."""

    async def _run(
        target_bank: str,
        type: str | None,
        q: str | None,
        limit: int,
        offset: int,
        tags: list[str] | None,
        tags_match: TagsMatch,
    ) -> Any:
        result = await memory.list_memory_units(
            target_bank,
            fact_type=type,
            search_query=q,
            limit=limit,
            offset=offset,
            tags=tags,
            tags_match=tags_match,
            request_context=_get_request_context(config),
        )
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_memories"), output_schema=None)
        async def list_memories(
            type: str | None = None,
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
            bank_id: str | None = None,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
        ) -> str:
            """
            Browse stored memories with optional filtering.

            Lists memory units (facts) stored in the bank. Unlike recall, this is a direct
            browse/search without relevance ranking.

            Args:
                type: Filter by fact type: 'world', 'experience', or 'observation'
                q: Optional text search query to filter memories
                limit: Maximum number of results (default: 100)
                offset: Pagination offset (default: 0)
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
                tags: Optional list of tag names to filter by.
                tags_match: How to combine tags: 'any' (OR, default) or 'all' (AND)
                    both also include untagged memories; 'any_strict'/'all_strict'
                    exclude untagged; 'exact' matches the tag set exactly.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing memories",
                run=lambda target_bank: _run(target_bank, type, q, limit, offset, tags, tags_match),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_memories"))
        async def list_memories(
            type: str | None = None,
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
        ) -> dict:
            """
            Browse stored memories with optional filtering.

            Lists memory units (facts) stored in the bank. Unlike recall, this is a direct
            browse/search without relevance ranking.

            Args:
                type: Filter by fact type: 'world', 'experience', or 'observation'
                q: Optional text search query to filter memories
                limit: Maximum number of results (default: 100)
                offset: Pagination offset (default: 0)
                tags: Optional list of tag names to filter by.
                tags_match: How to combine tags: 'any' (OR, default) or 'all' (AND)
                    both also include untagged memories; 'any_strict'/'all_strict'
                    exclude untagged; 'exact' matches the tag set exactly.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing memories",
                run=lambda target_bank: _run(target_bank, type, q, limit, offset, tags, tags_match),
            )


def _register_get_memory(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_memory tool."""

    async def _run(target_bank: str, memory_id: str) -> Any:
        result = await memory.get_memory_unit(
            target_bank,
            memory_id,
            request_context=_get_request_context(config),
        )
        if result is None:
            raise _ToolError(f"Memory '{memory_id}' not found")
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_memory"), output_schema=None)
        async def get_memory(
            memory_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Get a specific memory by ID.

            Returns the full memory unit including content, metadata, and timestamps.

            Args:
                memory_id: The ID of the memory to retrieve
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting memory",
                run=lambda target_bank: _run(target_bank, memory_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_memory"))
        async def get_memory(
            memory_id: str,
        ) -> dict:
            """
            Get a specific memory by ID.

            Returns the full memory unit including content, metadata, and timestamps.

            Args:
                memory_id: The ID of the memory to retrieve
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting memory",
                run=lambda target_bank: _run(target_bank, memory_id),
            )


def _register_update_memory(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the update_memory (edit) tool."""

    _EDIT_DOC = """
            Edit a memory unit to correct what was extracted.

            Pass any of text / context / occurred_start / occurred_end / mentioned_at /
            fact_type / entities. For context and the dates, "" clears the field and omitting it
            leaves it unchanged; entities replaces the fact's entity set ([] detaches
            all). The memory is re-embedded and its derived observations, links, and
            graph are recomputed automatically.

            resolve_entities controls how the names in entities are matched. The
            default True behaves like retain and may resolve a name onto a similar
            entity that already exists, which silently discards a correction when the
            bank holds a near-duplicate name. Pass False whenever you are correcting a
            fact deliberately: an existing entity is then reused only on a
            case-insensitive name match, and any other name becomes its own entity.

            Only raw world/experience facts can be edited; observations are derived.
            To retire or restore a fact, use invalidate_memory instead.
    """

    async def _run(
        target_bank: str,
        memory_id: str,
        text: str | None,
        context: str | None,
        occurred_start: str | None,
        occurred_end: str | None,
        mentioned_at: str | None,
        fact_type: str | None,
        entities: list[str] | None,
        resolve_entities: bool,
    ) -> Any:
        result = await memory.update_memory_unit(
            target_bank,
            memory_id,
            text=text,
            context=context,
            occurred_start=occurred_start,
            occurred_end=occurred_end,
            mentioned_at=mentioned_at,
            new_fact_type=fact_type,
            entities=entities,
            resolve_entities=resolve_entities,
            request_context=_get_request_context(config),
        )
        if result is None:
            raise _ToolError(f"Memory '{memory_id}' not found")
        return result

    if config.include_bank_id_param:

        @mcp.tool(description=_EDIT_DOC, annotations=_tool_annotations("update_memory"), output_schema=None)
        async def update_memory(
            memory_id: str,
            text: str | None = None,
            context: str | None = None,
            occurred_start: str | None = None,
            occurred_end: str | None = None,
            mentioned_at: str | None = None,
            fact_type: str | None = None,
            entities: list[str] | None = None,
            resolve_entities: bool = True,
            bank_id: str | None = None,
        ) -> str:
            """
            Args:
                memory_id: The ID of the memory unit to edit.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="updating memory",
                run=lambda target_bank: _run(
                    target_bank,
                    memory_id,
                    text,
                    context,
                    occurred_start,
                    occurred_end,
                    mentioned_at,
                    fact_type,
                    entities,
                    resolve_entities,
                ),
                value_error="expected",
            )

    else:

        @mcp.tool(description=_EDIT_DOC, annotations=_tool_annotations("update_memory"))
        async def update_memory(
            memory_id: str,
            text: str | None = None,
            context: str | None = None,
            occurred_start: str | None = None,
            occurred_end: str | None = None,
            mentioned_at: str | None = None,
            fact_type: str | None = None,
            entities: list[str] | None = None,
            resolve_entities: bool = True,
        ) -> dict:
            """
            Args:
                memory_id: The ID of the memory unit to edit.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="updating memory",
                run=lambda target_bank: _run(
                    target_bank,
                    memory_id,
                    text,
                    context,
                    occurred_start,
                    occurred_end,
                    mentioned_at,
                    fact_type,
                    entities,
                    resolve_entities,
                ),
                value_error="expected",
            )


def _register_invalidate_memory(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the invalidate_memory (retire / restore) tool."""

    _INVALIDATE_DOC = """
            Soft-retire a memory unit (or restore a previously retired one).

            Invalidating moves the fact out of the active set: it's excluded from
            recall, consolidation, and the knowledge graph, its links are pruned, and
            its derived observations are recomputed without it — but it's kept for
            audit and is fully reversible. Pass restore=True to bring it back.

            Only raw world/experience facts can be invalidated; observations are derived.
    """

    async def _run(target_bank: str, memory_id: str, reason: str | None, restore: bool) -> Any:
        result = await memory.update_memory_unit(
            target_bank,
            memory_id,
            state="valid" if restore else "invalidated",
            reason=reason,
            request_context=_get_request_context(config),
        )
        if result is None:
            raise _ToolError(f"Memory '{memory_id}' not found")
        return result

    if config.include_bank_id_param:

        @mcp.tool(description=_INVALIDATE_DOC, annotations=_tool_annotations("invalidate_memory"), output_schema=None)
        async def invalidate_memory(
            memory_id: str,
            reason: str | None = None,
            restore: bool = False,
            bank_id: str | None = None,
        ) -> str:
            """
            Args:
                memory_id: The ID of the memory unit to retire (or restore).
                reason: Optional free-text reason recorded when invalidating.
                restore: Set True to restore a previously invalidated fact.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="invalidating memory",
                run=lambda target_bank: _run(target_bank, memory_id, reason, restore),
                value_error="expected",
            )

    else:

        @mcp.tool(description=_INVALIDATE_DOC, annotations=_tool_annotations("invalidate_memory"))
        async def invalidate_memory(
            memory_id: str,
            reason: str | None = None,
            restore: bool = False,
        ) -> dict:
            """
            Args:
                memory_id: The ID of the memory unit to retire (or restore).
                reason: Optional free-text reason recorded when invalidating.
                restore: Set True to restore a previously invalidated fact.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="invalidating memory",
                run=lambda target_bank: _run(target_bank, memory_id, reason, restore),
                value_error="expected",
            )


# =========================================================================
# DOCUMENT TOOLS
# =========================================================================


def _register_list_documents(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_documents tool."""

    async def _run(target_bank: str, q: str | None, limit: int, offset: int) -> Any:
        result = await memory.list_documents(
            target_bank,
            search_query=q,
            limit=limit,
            offset=offset,
            request_context=_get_request_context(config),
        )
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_documents"), output_schema=None)
        async def list_documents(
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
            bank_id: str | None = None,
        ) -> str:
            """
            List documents in a memory bank.

            Documents are containers for related memories (e.g., a conversation transcript,
            a meeting notes file). Memories created with a document_id are grouped under that document.

            Args:
                q: Optional search query to filter documents
                limit: Maximum number of results (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
                    A 'q' search is capped: when 'total_is_estimate' is true there are more
                    matches than 'total' — narrow 'q' to reach them.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing documents",
                run=lambda target_bank: _run(target_bank, q, limit, offset),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_documents"))
        async def list_documents(
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
        ) -> dict:
            """
            List documents in this memory bank.

            Documents are containers for related memories (e.g., a conversation transcript,
            a meeting notes file). Memories created with a document_id are grouped under that document.

            Args:
                q: Optional search query to filter documents
                limit: Maximum number of results (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
                    A 'q' search is capped: when 'total_is_estimate' is true there are more
                    matches than 'total' — narrow 'q' to reach them.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing documents",
                run=lambda target_bank: _run(target_bank, q, limit, offset),
            )


def _register_get_document(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_document tool."""

    async def _run(target_bank: str, document_id: str) -> Any:
        result = await memory.get_document(
            document_id,
            target_bank,
            request_context=_get_request_context(config),
        )
        if result is None:
            raise _ToolError(f"Document '{document_id}' not found")
        # An engine-internal carrier a store-owned bank's document has and a SQL one does not.
        result.pop("attachment_filenames", None)
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_document"), output_schema=None)
        async def get_document(
            document_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Get a specific document by ID.

            Returns document metadata and associated memory information.

            Args:
                document_id: The ID of the document to retrieve
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting document",
                run=lambda target_bank: _run(target_bank, document_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_document"))
        async def get_document(
            document_id: str,
        ) -> dict:
            """
            Get a specific document by ID.

            Returns document metadata and associated memory information.

            Args:
                document_id: The ID of the document to retrieve
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting document",
                run=lambda target_bank: _run(target_bank, document_id),
            )


def _register_delete_document(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the delete_document tool."""

    async def _run(target_bank: str, document_id: str) -> Any:
        result = await memory.delete_document(
            document_id,
            target_bank,
            request_context=_get_request_context(config),
        )
        return {"status": "deleted", "document_id": document_id, **result}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_document"), output_schema=None)
        async def delete_document(
            document_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Delete a document and its associated memories.

            Permanently removes a document and all memories linked to it.

            Args:
                document_id: The ID of the document to delete
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="deleting document",
                run=lambda target_bank: _run(target_bank, document_id),
                indent=None,
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_document"))
        async def delete_document(
            document_id: str,
        ) -> dict:
            """
            Delete a document and its associated memories.

            Permanently removes a document and all memories linked to it.

            Args:
                document_id: The ID of the document to delete
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="deleting document",
                run=lambda target_bank: _run(target_bank, document_id),
                indent=None,
            )


# =========================================================================
# OPERATION TOOLS
# =========================================================================


def _register_list_operations(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_operations tool."""

    async def _run(
        target_bank: str, status: str | None, type: str | None, limit: int, offset: int, exclude_parents: bool
    ) -> Any:
        result = await memory.list_operations(
            target_bank,
            status=status,
            task_type=type,
            limit=limit,
            offset=offset,
            exclude_parents=exclude_parents,
            request_context=_get_request_context(config),
        )
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_operations"), output_schema=None)
        async def list_operations(
            status: str | None = None,
            type: str | None = None,
            limit: _OperationsLimit = 20,
            offset: _Offset = 0,
            exclude_parents: bool = False,
            bank_id: str | None = None,
        ) -> str:
            """
            List async operations for a memory bank.

            Operations track background tasks like retain processing, mental model refresh, etc.

            Args:
                status: Filter by status: 'pending', 'running', 'completed', 'failed', 'cancelled'
                type: Filter by operation type: 'retain', 'consolidation', 'refresh_mental_model',
                    'file_convert_retain', 'webhook_delivery'
                limit: Maximum number of results, 1-100 (default: 20)
                offset: Number of operations to skip (default: 0). Page until you reach 'total'.
                exclude_parents: Exclude parent batch operations (default: False)
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing operations",
                run=lambda target_bank: _run(target_bank, status, type, limit, offset, exclude_parents),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_operations"))
        async def list_operations(
            status: str | None = None,
            type: str | None = None,
            limit: _OperationsLimit = 20,
            offset: _Offset = 0,
            exclude_parents: bool = False,
        ) -> dict:
            """
            List async operations for this memory bank.

            Operations track background tasks like retain processing, mental model refresh, etc.

            Args:
                status: Filter by status: 'pending', 'running', 'completed', 'failed', 'cancelled'
                type: Filter by operation type: 'retain', 'consolidation', 'refresh_mental_model',
                    'file_convert_retain', 'webhook_delivery'
                limit: Maximum number of results, 1-100 (default: 20)
                offset: Number of operations to skip (default: 0). Page until you reach 'total'.
                exclude_parents: Exclude parent batch operations (default: False)
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing operations",
                run=lambda target_bank: _run(target_bank, status, type, limit, offset, exclude_parents),
            )


def _register_get_operation(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_operation tool."""

    async def _run(target_bank: str, operation_id: str) -> Any:
        result = await memory.get_operation_status(
            target_bank,
            operation_id,
            request_context=_get_request_context(config),
        )
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_operation"), output_schema=None)
        async def get_operation(
            operation_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Get the status of an async operation.

            Check progress of background tasks like retain processing or mental model refresh.

            Args:
                operation_id: The ID of the operation to check
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting operation",
                run=lambda target_bank: _run(target_bank, operation_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_operation"))
        async def get_operation(
            operation_id: str,
        ) -> dict:
            """
            Get the status of an async operation.

            Check progress of background tasks like retain processing or mental model refresh.

            Args:
                operation_id: The ID of the operation to check
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting operation",
                run=lambda target_bank: _run(target_bank, operation_id),
            )


def _register_cancel_operation(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the cancel_operation tool."""

    async def _run(target_bank: str, operation_id: str) -> Any:
        result = await memory.cancel_operation(
            target_bank,
            operation_id,
            request_context=_get_request_context(config),
        )
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("cancel_operation"), output_schema=None)
        async def cancel_operation(
            operation_id: str,
            bank_id: str | None = None,
        ) -> str:
            """
            Cancel a pending or running async operation.

            Args:
                operation_id: The ID of the operation to cancel
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="cancelling operation",
                run=lambda target_bank: _run(target_bank, operation_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("cancel_operation"))
        async def cancel_operation(
            operation_id: str,
        ) -> dict:
            """
            Cancel a pending or running async operation.

            Args:
                operation_id: The ID of the operation to cancel
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="cancelling operation",
                run=lambda target_bank: _run(target_bank, operation_id),
            )


# =========================================================================
# TAGS & BANK TOOLS
# =========================================================================


def _register_list_tags(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the list_tags tool."""

    async def _run(target_bank: str, q: str | None, limit: int, offset: int) -> Any:
        result = await memory.list_tags(
            target_bank,
            pattern=q,
            limit=limit,
            offset=offset,
            request_context=_get_request_context(config),
        )
        return result

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_tags"), output_schema=None)
        async def list_tags(
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
            bank_id: str | None = None,
        ) -> str:
            """
            List tags used in a memory bank.

            Tags are used to organize and filter memories, directives, and mental models.

            Args:
                q: Optional pattern to filter tags (e.g., 'project:*')
                limit: Maximum number of results (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing tags",
                run=lambda target_bank: _run(target_bank, q, limit, offset),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_tags"))
        async def list_tags(
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
        ) -> dict:
            """
            List tags used in this memory bank.

            Tags are used to organize and filter memories, directives, and mental models.

            Args:
                q: Optional pattern to filter tags (e.g., 'project:*')
                limit: Maximum number of results (default: 100)
                offset: Pagination offset (default: 0). Page until the returned items add up to 'total'.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing tags",
                run=lambda target_bank: _run(target_bank, q, limit, offset),
            )


def _register_get_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_bank tool."""

    async def _run(target_bank: str) -> Any:
        profile = await memory.get_bank_profile(
            target_bank,
            request_context=_get_request_context(config),
        )
        if profile is None:
            raise _ToolError(f"Bank '{target_bank}' not found")
        if "disposition" in profile and hasattr(profile["disposition"], "model_dump"):
            profile["disposition"] = profile["disposition"].model_dump()
        return profile

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_bank"), output_schema=None)
        async def get_bank(
            bank_id: str | None = None,
        ) -> str:
            """
            Get the profile of a memory bank.

            Returns bank metadata including name, disposition, and mission.

            Args:
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting bank",
                run=lambda target_bank: _run(target_bank),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_bank"))
        async def get_bank() -> dict:
            """
            Get the profile of this memory bank.

            Returns bank metadata including name, disposition, and mission.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting bank",
                run=lambda target_bank: _run(target_bank),
            )


def _register_get_bank_stats(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the get_bank_stats tool (multi-bank only)."""

    @mcp.tool(annotations=_tool_annotations("get_bank_stats"), output_schema=None)
    async def get_bank_stats(
        bank_id: str | None = None,
    ) -> str:
        """
        Get statistics for a memory bank.

        Returns counts of nodes, links, and other metrics.

        Args:
            bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
        """
        try:
            target_bank = await _resolve_bank(config, bank_id)
            if target_bank is None:
                return _error_json("No bank_id configured")

            result = await memory.get_bank_stats(
                target_bank,
                request_context=_get_request_context(config),
            )
            return json.dumps(result, indent=2, default=str)
        except OperationValidationError as e:
            logger.warning(f"Operation rejected: {e}")
            return json.dumps({"error": str(e)})
        except Exception as e:
            logger.error(f"Error getting bank stats: {e}", exc_info=True)
            return _error_json(e)


async def _do_update_bank(
    memory: MemoryEngine,
    target_bank: str,
    request_context: RequestContext,
    *,
    name: str | None = None,
    mission: str | None = None,
    config_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared implementation for update_bank MCP tool variants.

    Args:
        name: Display name (stored in banks table).
        mission: Deprecated alias for reflect_mission — mapped into config_updates.
        config_updates: Arbitrary config overrides passed to MemoryEngine.update_bank_config().
            Supports all configurable fields (retain_mission, disposition_*, etc.).
            The config resolver validates keys and rejects non-configurable/credential fields.
    """
    # Merge deprecated mission alias into config_updates as reflect_mission
    effective_config: dict[str, Any] = dict(config_updates) if config_updates else {}
    if mission is not None and "reflect_mission" not in effective_config:
        effective_config["reflect_mission"] = mission

    return await memory.update_bank(
        target_bank,
        name=name,
        config_updates=effective_config or None,
        request_context=request_context,
    )


def _register_update_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the update_bank tool."""

    async def _run(
        target_bank: str,
        name: str | None,
        mission: str | None,
        config_updates: dict[str, Any] | None,
    ) -> Any:
        return await _do_update_bank(
            memory,
            target_bank,
            _get_request_context(config),
            name=name,
            mission=mission,
            config_updates=config_updates,
        )

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("update_bank"), output_schema=None)
        async def update_bank(
            name: str | None = None,
            mission: str | None = None,
            config_updates: dict[str, Any] | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Update a memory bank's configuration.

            Updates the bank's name and/or any bank-level configuration fields.
            Only provided fields will be updated; omitted fields remain unchanged.

            Args:
                name: Human-friendly display name for the bank.
                mission: Deprecated alias for config_updates.reflect_mission.
                config_updates: Dictionary of configuration fields to update. Supports all
                    bank-configurable fields including:
                    - reflect_mission: Mission/context for Reflect operations.
                    - retain_mission: Steers what gets extracted during retain().
                    - retain_extraction_mode: 'concise' (default), 'verbose', or 'custom'.
                    - retain_custom_instructions: Custom extraction prompt (active when mode is 'custom').
                    - retain_chunk_size: Target maximum characters for each content chunk.
                    - retain_structured_chunk_size: Maximum characters for a single JSONL line or conversation turn to keep whole.
                    - retain_chunk_batch_size: Number of chunks to process in parallel.
                    - enable_observations: Toggle observation consolidation after retain().
                    - observations_mission: Controls observation synthesis rules.
                    - disposition_skepticism: Critical evaluation level (1-5).
                    - disposition_literalism: Literal vs. abstract interpretation (1-5).
                    - disposition_empathy: Emotional context consideration (1-5).
                    - entity_labels: Controlled vocabulary for entity classification.
                    - entities_allow_free_form: Allow labels outside entity_labels.
                    - recall_include_chunks: Include raw chunks in recall results.
                    - recall_prefer_observations: Default prefer_observations for recall requests that omit it.
                    - recall_max_tokens: Max tokens for recall results.
                    - mcp_enabled_tools: Tool allowlist for this bank.
                    Any configurable field name is accepted (use Python field names).
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="updating bank",
                run=lambda target_bank: _run(target_bank, name, mission, config_updates),
                value_error="rejection",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("update_bank"))
        async def update_bank(
            name: str | None = None,
            mission: str | None = None,
            config_updates: dict[str, Any] | None = None,
        ) -> dict:
            """
            Update this memory bank's configuration.

            Updates the bank's name and/or any bank-level configuration fields.
            Only provided fields will be updated; omitted fields remain unchanged.

            Args:
                name: Human-friendly display name for the bank.
                mission: Deprecated alias for config_updates.reflect_mission.
                config_updates: Dictionary of configuration fields to update. Supports all
                    bank-configurable fields including:
                    - reflect_mission: Mission/context for Reflect operations.
                    - retain_mission: Steers what gets extracted during retain().
                    - retain_extraction_mode: 'concise' (default), 'verbose', or 'custom'.
                    - retain_custom_instructions: Custom extraction prompt (active when mode is 'custom').
                    - retain_chunk_size: Target maximum characters for each content chunk.
                    - retain_structured_chunk_size: Maximum characters for a single JSONL line or conversation turn to keep whole.
                    - retain_chunk_batch_size: Number of chunks to process in parallel.
                    - enable_observations: Toggle observation consolidation after retain().
                    - observations_mission: Controls observation synthesis rules.
                    - disposition_skepticism: Critical evaluation level (1-5).
                    - disposition_literalism: Literal vs. abstract interpretation (1-5).
                    - disposition_empathy: Emotional context consideration (1-5).
                    - entity_labels: Controlled vocabulary for entity classification.
                    - entities_allow_free_form: Allow labels outside entity_labels.
                    - recall_include_chunks: Include raw chunks in recall results.
                    - recall_prefer_observations: Default prefer_observations for recall requests that omit it.
                    - recall_max_tokens: Max tokens for recall results.
                    - mcp_enabled_tools: Tool allowlist for this bank.
                    Any configurable field name is accepted (use Python field names).
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="updating bank",
                run=lambda target_bank: _run(target_bank, name, mission, config_updates),
                value_error="rejection",
            )


def _register_delete_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the delete_bank tool."""

    async def _run(target_bank: str) -> Any:
        result = await memory.delete_bank(
            target_bank,
            request_context=_get_request_context(config),
        )
        return {"status": "deleted", "bank_id": target_bank, **result}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_bank"), output_schema=None)
        async def delete_bank(
            bank_id: str | None = None,
        ) -> str:
            """
            Delete a memory bank and all its data.

            WARNING: This permanently deletes the bank and all its memories, documents,
            mental models, directives, and other data. This action cannot be undone.

            Args:
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="deleting bank",
                run=lambda target_bank: _run(target_bank),
                indent=None,
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_bank"))
        async def delete_bank() -> dict:
            """
            Delete this memory bank and all its data.

            WARNING: This permanently deletes the bank and all its memories, documents,
            mental models, directives, and other data. This action cannot be undone.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="deleting bank",
                run=lambda target_bank: _run(target_bank),
                indent=None,
            )


def _register_clear_memories(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    """Register the clear_memories tool."""

    async def _run(target_bank: str, type: str | None) -> Any:
        result = await memory.delete_bank(
            target_bank,
            fact_type=type,
            delete_bank_profile=False,
            request_context=_get_request_context(config),
        )
        return {"status": "cleared", "bank_id": target_bank, **result}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("clear_memories"), output_schema=None)
        async def clear_memories(
            type: str | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Clear all memories from a bank without deleting the bank itself.

            Optionally filter by fact type to only clear specific kinds of memories.

            Args:
                type: Optional fact type filter: 'world', 'experience', or 'observation'. If not specified, clears all.
                bank_id: Optional bank (defaults to session bank). Use for cross-bank operations.
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="clearing memories",
                run=lambda target_bank: _run(target_bank, type),
                indent=None,
            )

    else:

        @mcp.tool(annotations=_tool_annotations("clear_memories"))
        async def clear_memories(
            type: str | None = None,
        ) -> dict:
            """
            Clear all memories from this bank without deleting the bank itself.

            Optionally filter by fact type to only clear specific kinds of memories.

            Args:
                type: Optional fact type filter: 'world', 'experience', or 'observation'. If not specified, clears all.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="clearing memories",
                run=lambda target_bank: _run(target_bank, type),
                indent=None,
            )


# --- knowledge banks ------------------------------------------------------------------------
#
# The same operations as the /v1/default/knowledge-banks routes, answered with the same JSON.
# Not offered: file ingest and file/media download (MCP carries no file stream), image/video
# search, search traces, the timeseries and per-bank ingest settings.


async def _knowledge_call(work: Awaitable[Any]) -> Any:
    """A knowledge-bank refusal ("not found", "already a memory bank") is an answer, not a bug."""
    from hindsight_api.knowledge.service import KnowledgeBankError

    if not get_config().enable_kb:
        raise _ToolError("Knowledge banks are disabled on this server")
    try:
        return await work
    except KnowledgeBankError as e:
        raise _ToolError(str(e)) from e


def _knowledge_service(memory: MemoryEngine) -> "KnowledgeService":
    # Imported here: the knowledge package imports the API layer, which imports this module.
    from hindsight_api.knowledge.service import get_knowledge_service

    return get_knowledge_service(memory)


def _register_knowledge_tools(
    mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig, tools_to_register: set[str]
) -> None:
    registrars = {
        "list_knowledge_banks": _register_list_knowledge_banks,
        "create_knowledge_bank": _register_create_knowledge_bank,
        "get_knowledge_bank": _register_get_knowledge_bank,
        "delete_knowledge_bank": _register_delete_knowledge_bank,
        "search_knowledge_bank": _register_search_knowledge_bank,
        "ingest_knowledge_text": _register_ingest_knowledge_text,
        "list_knowledge_documents": _register_list_knowledge_documents,
        "get_knowledge_document": _register_get_knowledge_document,
        "delete_knowledge_document": _register_delete_knowledge_document,
        "list_knowledge_tags": _register_list_knowledge_tags,
    }
    for name, register in registrars.items():
        if name in tools_to_register:
            register(mcp, memory, config)


def _register_list_knowledge_banks(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.routes import bank_response

    async def _run(query: str | None, limit: int, offset: int) -> Any:
        page = await _knowledge_call(
            _knowledge_service(memory).list_banks(_get_request_context(config), limit=limit, offset=offset, q=query)
        )
        return {
            "banks": [bank_response(b).model_dump(mode="json") for b in page.banks],
            "total": page.total,
            "limit": limit,
            "offset": offset,
        }

    @mcp.tool(annotations=_tool_annotations("list_knowledge_banks"), output_schema=None)
    async def list_knowledge_banks(query: str | None = None, limit: _Limit = 100, offset: _Offset = 0) -> str:
        """
        List knowledge banks, newest first.

        A knowledge bank stores documents as they are (text, PDFs, images, audio, video) and
        finds passages in them by meaning. Unlike a memory bank it does not extract facts.

        Args:
            query: Optional case-insensitive part of the bank id.
            limit: Maximum number of banks to return (default 100).
            offset: Number of banks to skip, for paging through `total`.
        """
        try:
            return json.dumps(await _run(query, limit, offset), indent=2)
        except _ToolError as e:
            return _error_json(e, banks=[])
        except OperationValidationError as e:
            logger.warning(f"Operation rejected: {e}")
            return _error_json(e, banks=[])
        except Exception as e:
            logger.error(f"Error listing knowledge banks: {e}", exc_info=True)
            return _error_json(e, banks=[])


def _register_create_knowledge_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.routes import bank_response

    @mcp.tool(annotations=_tool_annotations("create_knowledge_bank"), output_schema=None)
    async def create_knowledge_bank(bank_id: str) -> str:
        """
        Create a knowledge bank, or get it if it already exists.

        Knowledge banks share their ids with memory banks: an id that is already a memory bank
        is refused.

        Args:
            bank_id: Id of the knowledge bank (e.g. 'product-docs').
        """
        try:
            info = await _knowledge_call(_knowledge_service(memory).create_bank(bank_id, _get_request_context(config)))
            return json.dumps(bank_response(info).model_dump(mode="json"), indent=2)
        except _ToolError as e:
            return _error_json(e)
        except OperationValidationError as e:
            logger.warning(f"Operation rejected: {e}")
            return _error_json(e)
        except Exception as e:
            logger.error(f"Error creating knowledge bank: {e}", exc_info=True)
            return _error_json(e)


def _register_get_knowledge_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.routes import bank_response

    async def _run(target_bank: str) -> Any:
        info = await _knowledge_call(_knowledge_service(memory).get_bank(target_bank, _get_request_context(config)))
        return bank_response(info).model_dump(mode="json")

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_knowledge_bank"), output_schema=None)
        async def get_knowledge_bank(bank_id: str | None = None) -> str:
            """
            Get a knowledge bank: how many documents and passages it holds, by status and media type.

            Args:
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config, bank_id=bank_id, as_json=True, action="getting knowledge bank", knowledge=True, run=_run
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_knowledge_bank"))
        async def get_knowledge_bank() -> dict:
            """
            Get this knowledge bank: how many documents and passages it holds, by status and media type.
            """
            return await _run_tool(
                config, bank_id=None, as_json=False, action="getting knowledge bank", knowledge=True, run=_run
            )


def _register_delete_knowledge_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    async def _run(target_bank: str) -> Any:
        await _knowledge_call(_knowledge_service(memory).delete_bank(target_bank, _get_request_context(config)))
        return {"deleted": True}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_knowledge_bank"), output_schema=None)
        async def delete_knowledge_bank(bank_id: str | None = None) -> str:
            """
            Delete a knowledge bank and every document in it. This cannot be undone.

            Args:
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config, bank_id=bank_id, as_json=True, action="deleting knowledge bank", knowledge=True, run=_run
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_knowledge_bank"))
        async def delete_knowledge_bank() -> dict:
            """
            Delete this knowledge bank and every document in it. This cannot be undone.
            """
            return await _run_tool(
                config, bank_id=None, as_json=False, action="deleting knowledge bank", knowledge=True, run=_run
            )


_KnowledgeMediaType = Literal["document", "image", "audio", "video", "text"]


def _register_search_knowledge_bank(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.routes import item_result
    from hindsight_api.knowledge.service import SearchRequest
    from hindsight_api.knowledge.store import SearchFilters

    async def _run(
        target_bank: str,
        query: str,
        max_tokens: int,
        budget: Budget,
        tags: list[str] | None,
        tags_match: TagsMatch,
        tag_groups: list[dict] | None,
        document_ids: list[str] | None,
        media_types: list[_KnowledgeMediaType] | None,
        enable_reranking: bool | None,
    ) -> Any:
        filters = SearchFilters(
            tags=tags,
            tags_match=tags_match,
            tag_groups=_TAG_GROUP_LIST_ADAPTER.validate_python(tag_groups) if tag_groups is not None else None,
            document_ids=document_ids,
            media_types=list(media_types) if media_types else None,
        )
        hits = await _knowledge_call(
            _knowledge_service(memory).search(
                target_bank,
                SearchRequest(
                    query=query,
                    query_image=None,
                    filters=filters,
                    max_tokens=max_tokens,
                    budget=budget.value,
                    enable_reranking=enable_reranking,
                ),
                _get_request_context(config),
                None,
            )
        )
        return {"results": [item_result(target_bank, h).model_dump(mode="json") for h in hits]}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("search_knowledge_bank"), output_schema=None)
        async def search_knowledge_bank(
            query: str,
            max_tokens: Annotated[int, Field(ge=1, le=1_000_000)] = 4096,
            budget: Budget = Budget.MID,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
            tag_groups: list[dict] | None = None,
            document_ids: list[str] | None = None,
            media_types: list[_KnowledgeMediaType] | None = None,
            enable_reranking: bool | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Search a knowledge bank's documents by meaning. Returns the best passages first, each
            with the text around it, as many as fit in max_tokens.

            Args:
                query: What to look for, in natural language.
                max_tokens: What all the results may weigh together, in tokens (default 4096).
                budget: How deep to search: 'low' is fastest, 'high' reaches the most passages (default 'mid').
                tags: Only documents with these tags.
                tags_match: How tags match: 'any', 'all', 'any_strict', 'all_strict' or 'exact' (default 'any').
                tag_groups: Compound tag filter, AND-ed together. Each group is a leaf {"tags": [...], "match": ...}
                    or {"and": [...]}, {"or": [...]}, {"not": {...}}.
                document_ids: Only these documents.
                media_types: Only passages of these media types: document, image, audio, video, text.
                enable_reranking: true reranks the best hits when the server has a knowledge reranker; false
                    keeps the search's own order. Unset follows the server's default.
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="searching knowledge bank",
                knowledge=True,
                run=lambda target_bank: _run(
                    target_bank,
                    query,
                    max_tokens,
                    budget,
                    tags,
                    tags_match,
                    tag_groups,
                    document_ids,
                    media_types,
                    enable_reranking,
                ),
                error_extra={"results": []},
                value_error="rejection",
            )

    else:

        @mcp.tool(annotations=_tool_annotations("search_knowledge_bank"))
        async def search_knowledge_bank(
            query: str,
            max_tokens: Annotated[int, Field(ge=1, le=1_000_000)] = 4096,
            budget: Budget = Budget.MID,
            tags: list[str] | None = None,
            tags_match: TagsMatch = "any",
            tag_groups: list[dict] | None = None,
            document_ids: list[str] | None = None,
            media_types: list[_KnowledgeMediaType] | None = None,
            enable_reranking: bool | None = None,
        ) -> dict:
            """
            Search this knowledge bank's documents by meaning. Returns the best passages first, each
            with the text around it, as many as fit in max_tokens.

            Args:
                query: What to look for, in natural language.
                max_tokens: What all the results may weigh together, in tokens (default 4096).
                budget: How deep to search: 'low' is fastest, 'high' reaches the most passages (default 'mid').
                tags: Only documents with these tags.
                tags_match: How tags match: 'any', 'all', 'any_strict', 'all_strict' or 'exact' (default 'any').
                tag_groups: Compound tag filter, AND-ed together. Each group is a leaf {"tags": [...], "match": ...}
                    or {"and": [...]}, {"or": [...]}, {"not": {...}}.
                document_ids: Only these documents.
                media_types: Only passages of these media types: document, image, audio, video, text.
                enable_reranking: true reranks the best hits when the server has a knowledge reranker; false
                    keeps the search's own order. Unset follows the server's default.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="searching knowledge bank",
                knowledge=True,
                run=lambda target_bank: _run(
                    target_bank,
                    query,
                    max_tokens,
                    budget,
                    tags,
                    tags_match,
                    tag_groups,
                    document_ids,
                    media_types,
                    enable_reranking,
                ),
                error_extra={"results": []},
                value_error="rejection",
            )


def _register_ingest_knowledge_text(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.service import IngestItem

    async def _run(
        target_bank: str,
        text: str,
        document_id: str | None,
        filename: str | None,
        tags: list[str] | None,
        strategy: str | None,
    ) -> Any:
        if not text:
            raise _ToolError("text must not be empty")
        item = IngestItem(
            data=text.encode(),
            filename=filename,
            content_type="text/markdown",
            document_id=document_id,
            tags=tags or [],
            strategy=strategy,
        )
        result = await _knowledge_call(
            _knowledge_service(memory).ingest(target_bank, [item], _get_request_context(config), wait=True)
        )
        return {"document_ids": result.document_ids, "unchanged_document_ids": result.unchanged_document_ids}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("ingest_knowledge_text"), output_schema=None)
        async def ingest_knowledge_text(
            text: str,
            document_id: str | None = None,
            filename: str | None = None,
            tags: list[str] | None = None,
            strategy: str | None = None,
            bank_id: str | None = None,
        ) -> str:
            """
            Add a text or markdown document to a knowledge bank. Returns once it is searchable.

            The text is stored as it is and split into passages; nothing is summarized or extracted.

            Args:
                text: The document's content (markdown is fine).
                document_id: Stable id; ingesting the same id again replaces the document.
                filename: Name shown for the document (defaults to <document_id>.md).
                tags: Tags to filter searches by later.
                strategy: Ingestion strategy, one the server offers. Omit for the server's default.
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="ingesting knowledge text",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, text, document_id, filename, tags, strategy),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("ingest_knowledge_text"))
        async def ingest_knowledge_text(
            text: str,
            document_id: str | None = None,
            filename: str | None = None,
            tags: list[str] | None = None,
            strategy: str | None = None,
        ) -> dict:
            """
            Add a text or markdown document to this knowledge bank. Returns once it is searchable.

            The text is stored as it is and split into passages; nothing is summarized or extracted.

            Args:
                text: The document's content (markdown is fine).
                document_id: Stable id; ingesting the same id again replaces the document.
                filename: Name shown for the document (defaults to <document_id>.md).
                tags: Tags to filter searches by later.
                strategy: Ingestion strategy, one the server offers. Omit for the server's default.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="ingesting knowledge text",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, text, document_id, filename, tags, strategy),
            )


def _register_list_knowledge_documents(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.routes import document_response

    async def _run(
        target_bank: str,
        q: str | None,
        status: str | None,
        media_type: str | None,
        tags: list[str] | None,
        limit: int,
        offset: int,
    ) -> Any:
        page = await _knowledge_call(
            _knowledge_service(memory).list_documents(
                target_bank,
                _get_request_context(config),
                limit=limit,
                offset=offset,
                query=q,
                status=status,
                media_type=media_type,
                tags=tags,
            )
        )
        return {
            "documents": [document_response(target_bank, d).model_dump(mode="json") for d in page.documents],
            "total": page.total,
        }

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_knowledge_documents"), output_schema=None)
        async def list_knowledge_documents(
            q: str | None = None,
            status: Literal["pending", "processing", "ready", "failed"] | None = None,
            media_type: _KnowledgeMediaType | None = None,
            tags: list[str] | None = None,
            limit: Annotated[int, Field(ge=1), trim_to(500)] = 50,
            offset: _Offset = 0,
            bank_id: str | None = None,
        ) -> str:
            """
            List the documents in a knowledge bank, newest first.

            Args:
                q: Optional part of the document id or filename.
                status: Only documents in this state: pending, processing, ready or failed.
                media_type: Only documents of this media type: document, image, audio, video or text.
                tags: Only documents with these tags.
                limit: Maximum number of documents (default 50, at most 500).
                offset: Pagination offset (default 0). Page until you have 'total'.
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing knowledge documents",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, q, status, media_type, tags, limit, offset),
                error_extra={"documents": []},
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_knowledge_documents"))
        async def list_knowledge_documents(
            q: str | None = None,
            status: Literal["pending", "processing", "ready", "failed"] | None = None,
            media_type: _KnowledgeMediaType | None = None,
            tags: list[str] | None = None,
            limit: Annotated[int, Field(ge=1), trim_to(500)] = 50,
            offset: _Offset = 0,
        ) -> dict:
            """
            List the documents in this knowledge bank, newest first.

            Args:
                q: Optional part of the document id or filename.
                status: Only documents in this state: pending, processing, ready or failed.
                media_type: Only documents of this media type: document, image, audio, video or text.
                tags: Only documents with these tags.
                limit: Maximum number of documents (default 50, at most 500).
                offset: Pagination offset (default 0). Page until you have 'total'.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing knowledge documents",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, q, status, media_type, tags, limit, offset),
                error_extra={"documents": []},
            )


def _register_get_knowledge_document(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    from hindsight_api.knowledge.routes import document_response, passage_response

    async def _run(target_bank: str, document_id: str) -> Any:
        detail = await _knowledge_call(
            _knowledge_service(memory).get_document(target_bank, document_id, _get_request_context(config))
        )
        return {
            **document_response(target_bank, detail.document).model_dump(mode="json"),
            "passages": [
                passage_response(target_bank, detail.document, p).model_dump(mode="json") for p in detail.passages
            ],
        }

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("get_knowledge_document"), output_schema=None)
        async def get_knowledge_document(document_id: str, bank_id: str | None = None) -> str:
            """
            Get a knowledge-bank document with all its passages, in order.

            Args:
                document_id: The document's id.
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="getting knowledge document",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, document_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("get_knowledge_document"))
        async def get_knowledge_document(document_id: str) -> dict:
            """
            Get a document in this knowledge bank with all its passages, in order.

            Args:
                document_id: The document's id.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="getting knowledge document",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, document_id),
            )


def _register_delete_knowledge_document(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    async def _run(target_bank: str, document_id: str) -> Any:
        await _knowledge_call(
            _knowledge_service(memory).delete_document(target_bank, document_id, _get_request_context(config))
        )
        return {"deleted": True}

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("delete_knowledge_document"), output_schema=None)
        async def delete_knowledge_document(document_id: str, bank_id: str | None = None) -> str:
            """
            Delete a document from a knowledge bank, with its passages and stored file.

            Args:
                document_id: The document's id.
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="deleting knowledge document",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, document_id),
            )

    else:

        @mcp.tool(annotations=_tool_annotations("delete_knowledge_document"))
        async def delete_knowledge_document(document_id: str) -> dict:
            """
            Delete a document from this knowledge bank, with its passages and stored file.

            Args:
                document_id: The document's id.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="deleting knowledge document",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, document_id),
            )


def _register_list_knowledge_tags(mcp: FastMCP, memory: MemoryEngine, config: MCPToolsConfig) -> None:
    async def _run(target_bank: str, q: str | None, limit: int, offset: int) -> Any:
        page = await _knowledge_call(
            _knowledge_service(memory).list_tags(
                target_bank, _get_request_context(config), pattern=q, limit=limit, offset=offset
            )
        )
        return {
            "items": [{"tag": t.tag, "count": t.documents} for t in page.tags],
            "total": page.total,
            "limit": limit,
            "offset": offset,
        }

    if config.include_bank_id_param:

        @mcp.tool(annotations=_tool_annotations("list_knowledge_tags"), output_schema=None)
        async def list_knowledge_tags(
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
            bank_id: str | None = None,
        ) -> str:
            """
            List the tags on a knowledge bank's documents, most used first, with how many documents carry each.

            Args:
                q: Optional pattern to filter tags (e.g. 'team:*').
                limit: Maximum number of tags (default 100).
                offset: Pagination offset (default 0). Page until you have 'total'.
                bank_id: Optional knowledge bank (defaults to the session bank).
            """
            return await _run_tool(
                config,
                bank_id=bank_id,
                as_json=True,
                action="listing knowledge tags",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, q, limit, offset),
                error_extra={"items": []},
            )

    else:

        @mcp.tool(annotations=_tool_annotations("list_knowledge_tags"))
        async def list_knowledge_tags(
            q: str | None = None,
            limit: _Limit = 100,
            offset: _Offset = 0,
        ) -> dict:
            """
            List the tags on this knowledge bank's documents, most used first, with how many documents carry each.

            Args:
                q: Optional pattern to filter tags (e.g. 'team:*').
                limit: Maximum number of tags (default 100).
                offset: Pagination offset (default 0). Page until you have 'total'.
            """
            return await _run_tool(
                config,
                bank_id=None,
                as_json=False,
                action="listing knowledge tags",
                knowledge=True,
                run=lambda target_bank: _run(target_bank, q, limit, offset),
                error_extra={"items": []},
            )
