"""Operation Validator Extension for validating retain/recall/reflect/consolidate operations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from hindsight_api.extensions.base import Extension

if TYPE_CHECKING:
    from hindsight_api.engine.response_models import Budget, ReflectResult
    from hindsight_api.engine.response_models import RecallResult as RecallResultModel
    from hindsight_api.engine.search.tags import TagGroup, TagsMatch
    from hindsight_api.models import RequestContext


class OperationValidationError(Exception):
    """The operation was refused before it did any work.

    Raised for a ``ValidationResult.reject`` from an OperationValidatorExtension, and by
    the engine's own tag-scope checks.

    The HTTP layer answers ``status_code`` with ``reason``, and the operation is counted
    with ``success="rejected"`` rather than as a failure (see metrics.OperationOutcome).
    """

    def __init__(self, reason: str, status_code: int = 403):
        self.reason = reason
        self.status_code = status_code
        super().__init__(f"Operation validation failed: {reason}")


@dataclass
class ValidationResult:
    """Result of an operation validation.

    Validators return this to accept or reject an operation. When accepting,
    validators can optionally return modified data that the engine will use
    instead of the original request parameters. This enables context enrichment
    (e.g., injecting tags or tag_groups).
    """

    allowed: bool
    reason: str | None = None
    status_code: int = 403  # Default to Forbidden
    # Only read by validate_mental_model_candidate: True asks the refresh for a new
    # draft, with ``reason`` in its prompt, instead of failing for good.
    retry: bool = False
    # Optional enrichment fields — returned by validator, used by engine if present.
    # None means "no modification" (engine uses original values).
    contents: list[dict] | None = None  # Enriched retain contents (e.g., injected tags/strategy)
    tags: list[str] | None = None  # Enriched recall tags
    tags_match: "TagsMatch | None" = None  # Enriched recall tags match mode
    tag_groups: "list[TagGroup] | None" = None  # Enriched recall tag_groups

    @classmethod
    def accept(cls) -> "ValidationResult":
        """Create an accepted validation result (no enrichment)."""
        return cls(allowed=True)

    @classmethod
    def accept_with(
        cls,
        *,
        contents: list[dict] | None = None,
        tags: list[str] | None = None,
        tags_match: "TagsMatch | None" = None,
        tag_groups: "list[TagGroup] | None" = None,
    ) -> "ValidationResult":
        """Create an accepted validation result with enriched data.

        The engine will use the returned values instead of the original request
        parameters. Only non-None fields are applied; None means "keep original".
        """
        return cls(
            allowed=True,
            contents=contents,
            tags=tags,
            tags_match=tags_match,
            tag_groups=tag_groups,
        )

    @classmethod
    def reject(cls, reason: str, status_code: int = 403, *, retry: bool = False) -> "ValidationResult":
        """Create a rejected validation result with a reason and HTTP status code.

        ``retry`` only matters for ``validate_mental_model_candidate``: see there.
        """
        return cls(allowed=False, reason=reason, status_code=status_code, retry=retry)


# =============================================================================
# Pre-operation Contexts (all user-provided parameters)
# =============================================================================


class PrecheckOperation(StrEnum):
    """Route operation names passed to the pre-body-parse precheck hook."""

    DRY_RUN_EXTRACT = "dry_run_extract"
    FILES_RETAIN = "files_retain"
    MENTAL_MODEL_CREATE = "mental_model_create"
    MENTAL_MODEL_REFRESH = "mental_model_refresh"
    RECALL = "recall"
    REFLECT = "reflect"
    RETAIN = "retain"


@dataclass
class PrecheckContext:
    """Context for a pre-body-parse precheck on an operation.

    Unlike :class:`RetainContext` / :class:`RecallContext` / etc., this
    context is constructed *before* the request body is deserialised. It
    therefore intentionally carries only the cheap, already-resolved
    pieces of request state:

    - ``operation``: a short string-compatible enum identifying the route.
    - ``bank_id``: parsed from the URL path.
    - ``request_context``: the authenticated :class:`RequestContext` (tenant
      already resolved by the tenant extension).
    - ``content_length``: value of the ``Content-Length`` request header as an
      int, or ``None`` when the header is absent or unparseable (e.g. chunked
      transfer encoding). Lets a precheck make size-aware decisions — such as
      an upper-bound cost estimate — without reading or deserialising the body.

    Implementations should keep precheck cheap and side-effect-free. The
    full per-request validators (``validate_retain`` / ``validate_recall``
    / ``validate_reflect``) still run after the body is parsed and remain
    the source of truth for the precise per-call cost / quota arithmetic.
    """

    operation: PrecheckOperation
    bank_id: str
    request_context: "RequestContext"
    content_length: int | None = None


@dataclass
class RetainAttachmentInfo:
    """One inline attachment carried by a retain, described but not decoded.

    A validator sees the *facts about* each attachment — how big it is, what the
    caller says it is, what it was called — without the bytes, which can be tens
    of megabytes and are almost never what a policy decision turns on. The
    ``short_id`` matches the ``⟦hs-att:…⟧`` placeholder in the item's text, so a
    validator can tell which item an attachment belongs to.

    ``media_type`` is the caller's declaration and nothing more: the accepted
    type list is deliberately open, so treat it as a claim to be checked, not a
    fact about the bytes.
    """

    short_id: str
    media_type: str
    byte_size: int
    kind: str
    filename: str | None = None


@dataclass
class RetainContext:
    """Context for a retain operation validation (pre-operation).

    Contains ALL user-provided parameters for the retain operation.
    To enrich contents (e.g., inject tags or strategy), return them
    via ValidationResult.accept_with(contents=...).
    """

    bank_id: str
    contents: list[dict]  # List of {content, context, event_date, document_id, tags, strategy}
    request_context: "RequestContext"
    #: The document every item belongs to; None when items name different
    #: documents (or none) — read ``contents[i]["document_id"]`` then.
    document_id: str | None = None
    fact_type_override: str | None = None
    #: Inline attachments this retain carries, in first-appearance order. Empty
    #: for a text-only retain. Each item's own text holds the matching
    #: ``⟦hs-att:<short_id>⟧`` placeholders, so a validator that only needs a
    #: total (a size quota, say) can read it here rather than parsing them.
    #:
    #: Refusing the retain also discards the bytes: they are written to storage
    #: before this hook runs — the async path cannot carry megabytes of base64
    #: through its operation row — and are reclaimed when validation rejects.
    attachments: list[RetainAttachmentInfo] = field(default_factory=list)


@dataclass
class RecallContext:
    """Context for a recall operation validation (pre-operation).

    Contains ALL user-provided parameters for the recall operation.
    To enrich tag filters (e.g., inject tag_groups), return them
    via ValidationResult.accept_with(tag_groups=...).
    """

    bank_id: str
    query: str
    request_context: "RequestContext"
    budget: "Budget | None" = None
    max_tokens: int = 4096
    enable_trace: bool = False
    fact_types: list[str] = field(default_factory=list)
    question_date: datetime | None = None
    include_entities: bool = False
    max_entity_tokens: int = 500
    include_chunks: bool = False
    max_chunk_tokens: int = 8192
    tags: list[str] | None = None
    tags_match: "TagsMatch" = "any"
    tag_groups: "list[TagGroup] | None" = None


@dataclass
class ReflectContext:
    """Context for a reflect operation validation (pre-operation).

    Contains ALL user-provided parameters for the reflect operation.
    """

    bank_id: str
    query: str
    request_context: "RequestContext"
    budget: "Budget | None" = None
    context: str | None = None


# =============================================================================
# Consolidation Pre-operation Context
# =============================================================================


@dataclass
class ConsolidateContext:
    """Context for a consolidation operation validation (pre-operation)."""

    bank_id: str
    request_context: "RequestContext"


# =============================================================================
# Post-operation Contexts (includes results)
# =============================================================================


class RetainSource(StrEnum):
    """How the content reported to ``on_retain_complete`` entered the bank."""

    #: Extracted from submitted content by the retain pipeline.
    RETAIN = "retain"
    #: Restored from a transfer archive (document import or whole-bank restore). The
    #: facts arrive pre-extracted, so no extraction LLM runs and the token counts are
    #: zero -- but the documents are new to the bank, unlike a deduplicated re-retain,
    #: which also reports ``processed_content_tokens=0``.
    IMPORT = "import"


@dataclass
class RetainResult:
    """Result context for post-retain hook.

    Contains the operation parameters and the result.
    """

    bank_id: str
    contents: list[dict]
    request_context: "RequestContext"
    document_id: str | None
    fact_type_override: str | None
    # Result
    unit_ids: list[list[str]]  # List of unit IDs per content item
    success: bool = True
    error: str | None = None
    # Actual LLM token usage (populated by engine when available)
    llm_input_tokens: int | None = None
    llm_output_tokens: int | None = None
    llm_total_tokens: int | None = None
    # Diagnostic token splits surfaced for cost attribution and prompt-cache
    # tuning. ``llm_cached_input_tokens`` is the subset of llm_input_tokens
    # served from the provider's prompt cache (e.g. Gemini's
    # cached_content_token_count). ``llm_thoughts_tokens`` is reasoning tokens
    # that are billed at the output rate by some providers (Gemini 2.5+) but
    # are not part of the visible response. Both default to None when the
    # engine/provider didn't report them; downstream metering extensions
    # should treat None as 0.
    llm_cached_input_tokens: int | None = None
    llm_thoughts_tokens: int | None = None
    # Content tokens the retain pipeline actually processed, after
    # chunk-level content-hash deduplication. Semantics:
    #   None — no dedup signal available (e.g. a first-time retain or a
    #          path that doesn't compute it). Callers that care about
    #          "what was actually new on this retain" should treat None
    #          as "the full submitted content was processed."
    #   0    — the entire submission was a duplicate of prior content
    #          (all chunks matched by content_hash); nothing went
    #          through LLM extraction.
    #   N>0  — only N tokens of content + context went through the
    #          extraction pipeline. The remainder was dedup'd against
    #          existing chunks.
    # This is the basis most billing/metering extensions want to use
    # when the customer's client resubmits growing payloads to the same
    # document_id (e.g. a session transcript appended to on each turn).
    processed_content_tokens: int | None = None
    # Operation ids of every submission that ran as one execution with this
    # one, when several queued retains for a document were coalesced (see
    # ``engine.retain.fold``). None for an ordinary, unfolded retain.
    #
    # A fold fires this hook once per member, in submission order, so an
    # extension still sees every operation it was given. The execution's LLM
    # usage cannot be attributed per member — the members were extracted as one
    # document — so it is reported in full on the FIRST member and as zero on
    # the rest. Summing across a fold therefore yields exactly the tokens the
    # execution spent, the same total an unfolded run would have reported.
    folded_with: list[str] | None = None
    # How the content entered the bank. ``IMPORT`` results carry zero token counts
    # (nothing was extracted) and the imported document's text in ``contents``, so an
    # extension that meters imports can tell them apart from a re-retain that the
    # chunk dedup made free.
    source: RetainSource = RetainSource.RETAIN


@dataclass
class RecallResult:
    """Result context for post-recall hook.

    Contains the operation parameters and the result.
    """

    bank_id: str
    query: str
    request_context: "RequestContext"
    budget: "Budget | None"
    max_tokens: int
    enable_trace: bool
    fact_types: list[str]
    question_date: datetime | None
    include_entities: bool
    max_entity_tokens: int
    include_chunks: bool
    max_chunk_tokens: int
    # Result
    result: "RecallResultModel | None" = None
    success: bool = True
    error: str | None = None


@dataclass
class ReflectResultContext:
    """Result context for post-reflect hook.

    Contains the operation parameters and the result.
    """

    bank_id: str
    query: str
    request_context: "RequestContext"
    budget: "Budget | None"
    context: str | None
    # Result
    result: "ReflectResult | None" = None
    success: bool = True
    error: str | None = None


# =============================================================================
# Consolidation Post-operation Context
# =============================================================================


@dataclass
class ConsolidateResult:
    """Result context for post-consolidation hook."""

    bank_id: str
    request_context: "RequestContext"
    # Result
    processed: int = 0
    created: int = 0
    updated: int = 0
    success: bool = True
    error: str | None = None


# =============================================================================
# Memory Review Contexts (filter_retain_facts / filter_consolidation_actions)
# =============================================================================


@dataclass
class MemoryReview:
    """An extension's verdict on one extracted memory or one consolidation action.

    Deliberately small: an extension may drop the item or replace its tags, nothing else.
    Rewriting text is not offered — the text is what the embedding, entities and links
    are built from, and a rewrite would have to redo all of them. Add fields here when a
    concrete need comes up, not before.
    """

    #: False drops the item: the memory is not stored, the observation is not written.
    keep: bool = True
    #: The item's new tag set, replacing the one shown. ``None`` leaves the tags as they are;
    #: ``[]`` stores the item with no tags at all.
    #:
    #: For a retained memory these tags are its own from then on. A later retain of the same
    #: document that does not extract the memory again (its chunk did not change) keeps them,
    #: and a change to the document's tags only removes the tags the document dropped and
    #: adds the ones it gained. Clearing can widen who sees a memory: an untagged memory matches
    #: the non-strict tag filters (``any``, ``all``) whatever tags they ask for.
    tags: list[str] | None = None


@dataclass
class ReviewedFact:
    """One memory extracted by a retain, before it is stored."""

    text: str
    fact_type: str
    #: The tags the memory will be stored with (the item's and document's tags).
    tags: list[str]
    entities: list[str]


@dataclass
class RetainFactsContext:
    """The memories extracted from one batch of a retain's chunks.

    A large document is extracted and stored in batches, so one retain can call the hook
    several times, each with a slice of the document's memories. Memories of chunks that
    did not change on a re-retain are kept as they are and never shown.
    """

    bank_id: str
    document_id: str | None
    request_context: "RequestContext"
    facts: list[ReviewedFact]


@dataclass
class ReviewedConsolidationAction:
    """One observation write a consolidation batch decided, before it is applied."""

    #: "create" writes a new observation; "update" rewrites ``observation_id``.
    kind: Literal["create", "update"]
    text: str
    #: Tags the action writes. A create gets exactly these; an update adds them to the
    #: observation's current tags (it never removes any).
    tags: list[str]
    #: The memories this observation is built from.
    source_memory_ids: list[str]
    observation_id: str | None = None
    #: Set when the action will instead be folded into this existing near-duplicate
    #: observation. A fold keeps the twin's tags, so ``MemoryReview.tags`` has no effect on
    #: the twin; dropping the action still prevents the fold.
    merge_into: str | None = None


@dataclass
class ConsolidationActionsContext:
    """The creates and updates decided for one consolidation batch.

    Dropping an action does not send its source memories back to the queue: they are
    marked consolidated with the rest of the batch.
    """

    bank_id: str
    request_context: "RequestContext"
    actions: list[ReviewedConsolidationAction]


def resolve_reviews(reviews: "list[MemoryReview] | None", count: int, hook: str) -> list[MemoryReview]:
    """One review per item: None means keep everything; a wrong-length answer is a bug."""
    if reviews is None:
        return [MemoryReview() for _ in range(count)]
    if len(reviews) != count:
        raise ValueError(f"{hook} returned {len(reviews)} reviews for {count} items")
    return reviews


# =============================================================================
# Bank Management Contexts
# =============================================================================


class BankReadOperation(StrEnum):
    """Bank-scoped read operation names passed to validate_bank_read."""

    EXPORT_KNOWLEDGE_BASE = "export_knowledge_base"
    GET_BANK_CONFIG = "get_bank_config"
    GET_BANK_PROFILE = "get_bank_profile"
    GET_BANK_STATS = "get_bank_stats"
    GET_CHUNK = "get_chunk"
    GET_DIRECTIVE = "get_directive"
    GET_DOCUMENT = "get_document"
    GET_DOCUMENT_HISTORY = "get_document_history"
    GET_ENTITY = "get_entity"
    GET_ENTITY_GRAPH = "get_entity_graph"
    GET_ENTITY_STATE = "get_entity_state"
    GET_GRAPH_DATA = "get_graph_data"
    GET_KNOWLEDGE_BASE_TREE = "get_knowledge_base_tree"
    GET_KNOWLEDGE_PAGE = "get_knowledge_page"
    GET_STATS_SUMMARY = "get_stats_summary"
    GET_MEMORIES_TIMESERIES = "get_memories_timeseries"
    GET_MEMORY_UNIT = "get_memory_unit"
    GET_MENTAL_MODEL_HISTORY = "get_mental_model_history"
    GET_OBSERVATION_HISTORY = "get_observation_history"
    GET_OPERATION_STATUS = "get_operation_status"
    LIST_BANK_ALIASES = "list_bank_aliases"
    LIST_DIRECTIVES = "list_directives"
    LIST_DOCUMENT_CHUNKS = "list_document_chunks"
    LIST_DOCUMENTS = "list_documents"
    LIST_ENTITIES = "list_entities"
    LIST_MEMORY_UNITS = "list_memory_units"
    LIST_MENTAL_MODEL_TAGS = "list_mental_model_tags"
    LIST_MENTAL_MODELS = "list_mental_models"
    LIST_OBSERVATION_SCOPES = "list_observation_scopes"
    LIST_OPERATIONS = "list_operations"
    LIST_TAGS = "list_tags"
    LIST_WEBHOOK_DELIVERIES = "list_webhook_deliveries"
    LIST_WEBHOOKS = "list_webhooks"
    SEARCH_KNOWLEDGE_BASE = "search_knowledge_base"


class BankWriteOperation(StrEnum):
    """Bank-scoped write operation names passed to validate_bank_write."""

    CANCEL_OPERATION = "cancel_operation"
    CLEAR_MENTAL_MODEL = "clear_mental_model"
    CLEAR_OBSERVATIONS = "clear_observations"
    CLEAR_OBSERVATIONS_FOR_MEMORY = "clear_observations_for_memory"
    CREATE_BANK_ALIAS = "create_bank_alias"
    CREATE_DIRECTIVE = "create_directive"
    CREATE_KNOWLEDGE_FOLDER = "create_knowledge_folder"
    CREATE_KNOWLEDGE_PAGE = "create_knowledge_page"
    CREATE_MENTAL_MODEL = "create_mental_model"
    CREATE_WEBHOOK = "create_webhook"
    DELETE_BANK = "delete_bank"
    DELETE_BANK_ALIAS = "delete_bank_alias"
    DELETE_DIRECTIVE = "delete_directive"
    DELETE_DOCUMENT = "delete_document"
    DELETE_KNOWLEDGE_NODE = "delete_knowledge_node"
    DELETE_MENTAL_MODEL = "delete_mental_model"
    DELETE_OPERATION = "delete_operation"
    DELETE_WEBHOOK = "delete_webhook"
    IMPORT_DOCUMENTS = "import_documents"
    MOVE_KNOWLEDGE_NODE = "move_knowledge_node"
    RENAME_KNOWLEDGE_NODE = "rename_knowledge_node"
    REPROCESS_DOCUMENT = "reprocess_document"
    RESET_BANK_CONFIG = "reset_bank_config"
    RETRY_FAILED_CONSOLIDATION = "retry_failed_consolidation"
    RETRY_OPERATION = "retry_operation"
    RUN_CONSOLIDATION = "run_consolidation"
    SET_BANK_MISSION = "set_bank_mission"
    SUBMIT_ASYNC_CONSOLIDATION = "submit_async_consolidation"
    SUBMIT_ASYNC_GRAPH_MAINTENANCE = "submit_async_graph_maintenance"
    SUBMIT_ASYNC_VECTOR_INDEX_MAINTENANCE = "submit_async_vector_index_maintenance"
    UPDATE_BANK = "update_bank"
    UPDATE_BANK_CONFIG = "update_bank_config"
    UPDATE_BANK_DISPOSITION = "update_bank_disposition"
    UPDATE_DIRECTIVE = "update_directive"
    UPDATE_DOCUMENT = "update_document"
    UPDATE_KNOWLEDGE_PAGE = "update_knowledge_page"
    UPDATE_MEMORY_UNIT = "update_memory_unit"
    UPDATE_MENTAL_MODEL = "update_mental_model"
    UPDATE_WEBHOOK = "update_webhook"


@dataclass
class BankReadContext:
    """Context for a bank read operation validation (pre-operation)."""

    bank_id: str
    operation: BankReadOperation
    request_context: "RequestContext"
    # The caller's tag filter, set only on the reads that take one (knowledge-base tree
    # and search). A validator narrows what they return by answering with
    # ``ValidationResult.accept_with(tags=..., tags_match=..., tag_groups=...)``.
    tags: list[str] | None = None
    tags_match: "TagsMatch" = "any"
    tag_groups: "list[TagGroup] | None" = None


@dataclass
class TagScopeContext:
    """Context for resolving the tag scope a caller is confined to in one bank."""

    bank_id: str
    request_context: "RequestContext"


@dataclass
class BankWriteContext:
    """Context for a bank write operation validation (pre-operation)."""

    bank_id: str
    operation: BankWriteOperation
    request_context: "RequestContext"


@dataclass
class CreateBankContext:
    """Context for validating creation of a new bank."""

    bank_id: str
    request_context: "RequestContext"


@dataclass
class ImportArchiveDocument:
    """One document of a transfer archive, as the import gate sees it."""

    document_id: str
    #: The document's original text ("" when the archive carries none).
    content: str


@dataclass
class ImportContext:
    """Context for validating a transfer-archive import before it is accepted.

    Covers both document imports into ``bank_id`` and whole-bank restores (where
    ``bank_id`` is the bank being restored). Runs at submission, before the archive
    is stored or queued, so a rejection reaches the caller directly.
    """

    bank_id: str
    request_context: "RequestContext"
    #: Every document in the archive. Documents a ``skip`` import later passes over
    #: are still listed: which ones exist is only known when the import runs.
    documents: list[ImportArchiveDocument]


@dataclass
class BankListContext:
    """Context for filtering the bank list (post-query)."""

    banks: list[dict]
    request_context: "RequestContext"


@dataclass
class BankListResult:
    """Result of filtering the bank list."""

    banks: list[dict]


@dataclass
class BankListScope:
    """Which banks a request's bank list may show, declared before the list is read.

    ``bank_ids=None`` means every bank. A list means only those banks; an entry may be a bank's
    own id or one of its aliases, and an entry that names no bank is ignored.
    """

    bank_ids: list[str] | None = None


# =============================================================================
# Mental Model Contexts
# =============================================================================


@dataclass
class MentalModelGetContext:
    """Context for a mental model GET operation validation (pre-operation)."""

    bank_id: str
    mental_model_id: str
    request_context: "RequestContext"


@dataclass
class MentalModelRefreshContext:
    """Context for a mental model refresh/create operation validation (pre-operation)."""

    bank_id: str
    mental_model_id: str | None  # None for create (not yet assigned)
    request_context: "RequestContext"


@dataclass
class MentalModelCandidateContext:
    """The document a refresh is about to publish, before it replaces the stored one.

    ``candidate_content`` is the final markdown exactly as it would be stored —
    after delta operations were applied and the document was rendered.
    """

    bank_id: str
    mental_model_id: str
    request_context: "RequestContext"
    name: str
    source_query: str
    max_tokens: int
    refresh_mode: "RefreshMode"
    current_content: str
    candidate_content: str
    candidate_structured: "StructuredDocument | None"
    # 0 for the refresh's first draft; n for the n-th redraft asked for with
    # ``reject(reason, retry=True)``.
    attempt: int = 0
    # The reasons earlier drafts of this same refresh were rejected, oldest first.
    previous_rejections: list[str] = field(default_factory=list)


@dataclass
class MentalModelGetResult:
    """Result context for post-mental-model-GET hook."""

    bank_id: str
    mental_model_id: str
    request_context: "RequestContext"
    output_tokens: int  # tokens in the returned content
    success: bool = True
    error: str | None = None


@dataclass
class MentalModelRefreshResult:
    """Result context for post-mental-model-refresh hook."""

    bank_id: str
    mental_model_id: str
    request_context: "RequestContext"
    query_tokens: int  # tokens in source_query
    output_tokens: int  # tokens in generated content
    context_tokens: int  # tokens in context (if any)
    facts_used: int  # facts referenced in based_on
    mental_models_used: int  # mental models referenced in based_on
    success: bool = True
    error: str | None = None


# =============================================================================
# Memory Curation Contexts
# =============================================================================


MemoryCurationAction = Literal["edit", "invalidate", "revert", "reason"]


@dataclass
class MemoryUpdateContext:
    """Context for curating a single memory unit (pre-operation).

    Curation edits a raw world/experience fact and/or moves it between the live
    and invalidated states. Carries the requested change so a validator can gate
    or quota it before any work runs; ``validate_bank_write`` still fires first
    with ``BankWriteOperation.UPDATE_MEMORY_UNIT`` for plain access checks.
    """

    bank_id: str
    memory_id: str
    request_context: "RequestContext"
    #: New text when the request edits it, else None.
    text: str | None = None
    #: Requested state ("valid" / "invalidated"), or None when unchanged.
    state: str | None = None
    #: True when the request edits any field (text, context, dates, fact type,
    #: entities). An edit re-embeds the memory and re-consolidates.
    edits_fields: bool = False


@dataclass
class MemoryUpdateResult:
    """Result context for the post-curation hook.

    Fired once the curation has committed. ``reembedded_tokens`` is the size of
    the text the engine embedded again (an edit's new text, or a reverted
    memory's restored text) and is 0 when nothing was re-embedded, e.g. a plain
    invalidation or a reason-only update.
    """

    bank_id: str
    memory_id: str
    request_context: "RequestContext"
    #: "edit", "invalidate", "revert", or "reason" (reason-only update of an
    #: already invalidated memory). An edit that also changes state reports the
    #: state change.
    action: MemoryCurationAction
    #: Text that was re-embedded, or None when nothing was.
    reembedded_text: str | None = None
    reembedded_tokens: int = 0
    #: Whether the curation queued a consolidation pass for the bank.
    consolidation_submitted: bool = False


# =============================================================================
# File Conversion Post-operation Context
# =============================================================================


# =============================================================================
# Knowledge Bank Contexts
# =============================================================================
# Knowledge banks (banks of files, searched by meaning and exact text) have hooks of their own:
# none of the memory-bank hooks above runs for them, so a validator written for memory banks
# never applies to a knowledge bank by accident. Each hook below allows everything by default.


class KnowledgeBankReadOperation(StrEnum):
    """Knowledge-bank read operation names passed to validate_knowledge_bank_read."""

    GET_KNOWLEDGE_BANK = "get_knowledge_bank"
    LIST_KNOWLEDGE_BANK_DOCUMENTS = "list_knowledge_bank_documents"
    #: A document, its original file, or a passage's page image or clip.
    GET_KNOWLEDGE_BANK_DOCUMENT = "get_knowledge_bank_document"
    #: Also checked, as the caller, for each knowledge bank a memory bank links when reflect reads it.
    SEARCH_KNOWLEDGE_BANK = "search_knowledge_bank"
    #: The bank's ingest settings (``GET /knowledge-banks/{bank_id}/config``).
    GET_KNOWLEDGE_BANK_CONFIG = "get_knowledge_bank_config"
    #: The bank's document tags with their counts (``GET /knowledge-banks/{bank_id}/tags``).
    LIST_KNOWLEDGE_BANK_TAGS = "list_knowledge_bank_tags"
    #: The bank's background jobs (``GET /knowledge-banks/{bank_id}/operations``).
    LIST_KNOWLEDGE_BANK_OPERATIONS = "list_knowledge_bank_operations"
    #: One background job (``GET /knowledge-banks/{bank_id}/operations/{operation_id}``).
    GET_KNOWLEDGE_BANK_OPERATION = "get_knowledge_bank_operation"


class KnowledgeBankWriteOperation(StrEnum):
    """Knowledge-bank write operation names passed to validate_knowledge_bank_write."""

    INGEST_KNOWLEDGE_BANK = "ingest_knowledge_bank"
    DELETE_KNOWLEDGE_BANK_DOCUMENT = "delete_knowledge_bank_document"
    DELETE_KNOWLEDGE_BANK = "delete_knowledge_bank"
    UPDATE_KNOWLEDGE_BANK_CONFIG = "update_knowledge_bank_config"
    RESET_KNOWLEDGE_BANK_CONFIG = "reset_knowledge_bank_config"
    CANCEL_KNOWLEDGE_BANK_OPERATION = "cancel_knowledge_bank_operation"
    RETRY_KNOWLEDGE_BANK_OPERATION = "retry_knowledge_bank_operation"
    DELETE_KNOWLEDGE_BANK_OPERATION = "delete_knowledge_bank_operation"


@dataclass
class KnowledgeBankReadContext:
    bank_id: str
    operation: KnowledgeBankReadOperation
    request_context: "RequestContext"
    #: SEARCH_KNOWLEDGE_BANK only: whether the search is to be reranked (the server has a knowledge reranker
    #: and the request did not set ``enable_reranking: false``). None for every other operation. A search
    #: that would rerank can still send no rerank request (see ``KnowledgeBankSearchResult.reranked``).
    rerank: bool | None = None


@dataclass
class KnowledgeBankWriteContext:
    bank_id: str
    operation: KnowledgeBankWriteOperation
    request_context: "RequestContext"


@dataclass
class CreateKnowledgeBankContext:
    bank_id: str
    request_context: "RequestContext"


@dataclass
class KnowledgeBankListContext:
    """The knowledge banks matching a list request (post-query), newest first."""

    #: Each with ``bank_id`` and ``created_at``.
    banks: list[dict]
    request_context: "RequestContext"


@dataclass
class KnowledgeBankSearchResult:
    """Result context for the post-search hook.

    Fired after a knowledge-bank search returns, so an extension can meter it by
    what the results weigh. ``results_tokens`` is the same figure a trace reports as
    ``tokens_used`` (the tokens of the returned passages' text), whether or not the
    caller asked for a trace. Fired only for a search that returned.
    """

    bank_id: str
    query: str
    request_context: "RequestContext"
    results_tokens: int
    result_count: int
    #: Whether a rerank request went to the knowledge reranker. False when the server has none, the
    #: request set ``enable_reranking: false``, or there was nothing to rerank (no text or picture to
    #: rerank by, or fewer than two hits the reranker could compare).
    reranked: bool = False


@dataclass
class KnowledgeBankIngestResult:
    """Result context for the post-ingest hook.

    Fired after a batch of knowledge-bank documents commits, with how many passages became
    searchable (``passages``), so an extension can meter ingestion by passage. Ingestion runs
    in the worker, which has no RequestContext, so the tenant is carried directly (from the
    caller recorded when the ingest was queued).
    """

    bank_id: str
    tenant_id: str | None
    api_key_id: str | None
    passages: int
    #: The document(s)' billable content size (text tokens, or media bytes at a fixed rate).
    content_tokens: int = 0


@dataclass
class KnowledgeBankDeleteResult:
    """Result context for the post-delete hook.

    Fired after a knowledge-bank document (or a whole bank) is deleted, with how many passages
    went with it (``passages``), so an extension that tracks stored passages can decrement.
    """

    bank_id: str
    request_context: "RequestContext"
    passages: int
    #: The content tokens that went with the deleted passages, for storage metering to decrement.
    content_tokens: int = 0


@dataclass
class FileConvertResult:
    """Result context for post-file-conversion hook.

    Fired after a file is converted to markdown, before the retain step.
    """

    bank_id: str
    parser_name: str
    filename: str
    output_chars: int
    output_text: str
    request_context: "RequestContext"
    success: bool = True
    error: str | None = None


class OperationValidatorExtension(Extension, ABC):
    """
    Validates and hooks into retain/recall/reflect/consolidate operations.

    This extension allows implementing custom logic such as:
    - Rate limiting (pre-operation)
    - Quota enforcement (pre-operation)
    - Permission checks (pre-operation)
    - Content filtering (pre-operation)
    - Usage tracking (post-operation)
    - Audit logging (post-operation)
    - Metrics collection (post-operation)

    Enable via environment variable:
        HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION=mypackage.validators:MyValidator

    Configuration is passed from prefixed environment variables:
        HINDSIGHT_API_OPERATION_VALIDATOR_MAX_REQUESTS=100
        -> config = {"max_requests": "100"}

    Hook execution order:
        1. validate_* (pre-operation)
        2. [operation executes]
        3. on_*_complete (post-operation)

    Outcomes for `validate_*` hooks:
        - accept: return `ValidationResult.accept()` (or `accept_with(...)`)
        - reject: return `ValidationResult.reject(reason, status_code)`
          (raises `OperationValidationError` upstream)
        - defer: raise `DeferOperation(exec_date, reason)` from
          `hindsight_api.worker.exceptions` to requeue the task for a
          future time without bumping `retry_count`. Worker-only — do
          not raise from `validate_recall` / `validate_reflect` in
          synchronous HTTP request paths, where it surfaces as a 500.

    Supported operations:
        - retain, recall, reflect (core memory operations)
        - consolidate (mental models consolidation)

    ``self.context`` is the process-wide ExtensionContext, set by the engine at
    construction: use it for process-global handles, e.g. ``get_memory_engine()`` for the
    data-plane pool. It carries NO per-request state -- take the tenant and bank from the
    hook's own argument (``ctx.bank_id``, ``ctx.request_context``), never from the context
    or other shared engine state.
    """

    # =========================================================================
    # Pre-body-parse hook (optional - default no-op)
    # =========================================================================

    async def precheck(self, ctx: PrecheckContext) -> ValidationResult:
        """
        Cheap pre-body-parse check, called before the request body is read.

        FastAPI resolves ``Depends`` callables before deserialising the route
        body; routes that wire ``precheck`` as a dependency therefore short
        -circuit here without ever materialising the JSON payload in memory.
        That makes this the right hook for "should this caller be allowed to
        spend resources on this request at all" decisions — e.g. a balance
        is exhausted, a key is revoked, or a tenant is rate-limited.

        Implementations should:
        - Be cheap: prefer cached lookups, avoid heavy DB queries.
        - Use only data on ``ctx`` (operation name + bank_id + request_context);
          the body is not yet available.
        - Be conservative on errors: prefer ``ValidationResult.accept()`` so
          a transient lookup failure doesn't turn into a request rejection.
          The post-body ``validate_*`` hooks still run and remain the source
          of truth for the precise per-call cost check.

        Default implementation accepts everything. Override to opt in.

        Args:
            ctx: Pre-body context with operation name, bank_id, and
                request_context (tenant already resolved).

        Returns:
            ValidationResult indicating whether the request may proceed to
            body parsing and the post-parse validators.
        """
        return ValidationResult.accept()

    # =========================================================================
    # Pre-operation validation hooks (abstract - must be implemented)
    # =========================================================================

    @abstractmethod
    async def validate_retain(self, ctx: RetainContext) -> ValidationResult:
        """
        Validate a retain operation before execution.

        Called before the retain operation is processed. Return ValidationResult.reject()
        to prevent the operation from executing.

        Args:
            ctx: Context containing all user-provided parameters:
                - bank_id: Bank identifier
                - contents: List of content dicts
                - request_context: Request context with auth info
                - document_id: Optional document ID
                - fact_type_override: Optional fact type override

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        ...

    @abstractmethod
    async def validate_recall(self, ctx: RecallContext) -> ValidationResult:
        """
        Validate a recall operation before execution.

        Called before the recall operation is processed. Return ValidationResult.reject()
        to prevent the operation from executing.

        Args:
            ctx: Context containing all user-provided parameters:
                - bank_id: Bank identifier
                - query: Search query
                - request_context: Request context with auth info
                - budget: Budget level
                - max_tokens: Maximum tokens to return
                - enable_trace: Whether to include trace info
                - fact_types: List of fact types to search
                - question_date: Optional date context for query
                - include_entities: Whether to include entity data
                - max_entity_tokens: Max tokens for entities
                - include_chunks: Whether to include chunks
                - max_chunk_tokens: Max tokens for chunks

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        ...

    @abstractmethod
    async def validate_reflect(self, ctx: ReflectContext) -> ValidationResult:
        """
        Validate a reflect operation before execution.

        Called before the reflect operation is processed. Return ValidationResult.reject()
        to prevent the operation from executing.

        Args:
            ctx: Context containing all user-provided parameters:
                - bank_id: Bank identifier
                - query: Question to answer
                - request_context: Request context with auth info
                - budget: Budget level
                - context: Optional additional context

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        ...

    # =========================================================================
    # Post-operation hooks (optional - override to implement)
    # =========================================================================

    async def on_retain_complete(self, result: RetainResult) -> None:
        """
        Called after a retain operation completes (success or failure).

        Override this method to implement post-operation logic such as:
        - Usage tracking
        - Audit logging
        - Metrics collection
        - Notifications

        Args:
            result: Result context containing:
                - All original operation parameters
                - unit_ids: List of created unit IDs (if success)
                - success: Whether the operation succeeded
                - error: Error message (if failed)
        """
        pass

    async def on_recall_complete(self, result: RecallResult) -> None:
        """
        Called after a recall operation completes (success or failure).

        Override this method to implement post-operation logic such as:
        - Usage tracking
        - Audit logging
        - Metrics collection
        - Query analytics

        Args:
            result: Result context containing:
                - All original operation parameters
                - result: RecallResultModel (if success)
                - success: Whether the operation succeeded
                - error: Error message (if failed)
        """
        pass

    async def on_reflect_complete(self, result: ReflectResultContext) -> None:
        """
        Called after a reflect operation completes (success or failure).

        Override this method to implement post-operation logic such as:
        - Usage tracking
        - Audit logging
        - Metrics collection
        - Response analytics

        Args:
            result: Result context containing:
                - All original operation parameters
                - result: ReflectResult (if success)
                - success: Whether the operation succeeded
                - error: Error message (if failed)
        """
        pass

    # =========================================================================
    # Consolidation - Pre-operation validation hook (optional - override to implement)
    # =========================================================================

    async def validate_consolidate(self, ctx: ConsolidateContext) -> ValidationResult:
        """
        Validate a consolidation operation before execution.

        Override to implement custom validation logic for consolidation.

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        return ValidationResult.accept()

    # =========================================================================
    # Consolidation - Post-operation hook (optional - override to implement)
    # =========================================================================

    async def on_consolidate_complete(self, result: ConsolidateResult) -> None:
        """
        Called after a consolidation operation completes (success or failure).

        Override to implement post-operation logic such as usage tracking or audit logging.

        Args:
            result: Result context containing:
                - bank_id: Bank identifier
                - processed: Number of memories processed
                - created: Number of mental models created
                - updated: Number of mental models updated
                - success: Whether the operation succeeded
                - error: Error message (if failed)
        """
        pass

    # =========================================================================
    # Memory review hooks (optional - default keeps everything)
    # =========================================================================

    async def filter_retain_facts(self, ctx: RetainFactsContext) -> list[MemoryReview] | None:
        """
        Review the memories a retain extracted, before they are embedded and stored.

        Return one ``MemoryReview`` per ``ctx.facts`` item, in order, to drop a memory or
        replace its tags; return None to keep them all unchanged. Runs once per extraction
        batch (see ``RetainFactsContext``). Dropping every memory of a chunk still stores
        the chunk itself.
        """
        return None

    async def filter_consolidation_actions(self, ctx: ConsolidationActionsContext) -> list[MemoryReview] | None:
        """
        Review the observation creates and updates of one consolidation batch, before they
        are written.

        Return one ``MemoryReview`` per ``ctx.actions`` item, in order, to drop an action or
        replace its tags; return None to keep them all unchanged. Runs before the batch's
        write transaction, so it may be slow without holding locks.
        """
        return None

    # =========================================================================
    # File Conversion - Post-operation hook (optional - override to implement)
    # =========================================================================

    async def on_file_convert_complete(self, result: FileConvertResult) -> None:
        """
        Called after a file is converted to markdown (before the retain step).

        Override to implement post-conversion logic such as:
        - Billing for premium parsers (e.g., Iris)
        - Usage tracking
        - Audit logging

        Args:
            result: Result context containing:
                - bank_id: Bank identifier
                - parser_name: Name of the parser used (e.g., 'markitdown', 'iris')
                - filename: Original filename
                - output_chars: Character count of the converted markdown
                - request_context: Request context with auth info
                - success: Whether the conversion succeeded
                - error: Error message (if failed)
        """
        pass

    # =========================================================================
    # Tag scope - which tagged data a caller may reach (optional - override to implement)
    # =========================================================================

    async def resolve_tag_scope(self, ctx: TagScopeContext) -> "list[TagGroup] | None":
        """
        Confine a caller to the memories whose tags satisfy these groups.

        Override to isolate callers that share a bank by tag — e.g. a caller who may
        read only ``user:dan`` and the shared ``kind:rule`` scope returns
        ``[TagGroupLeaf(tags=["user:dan", "kind:rule"], match="any_strict")]``.

        The engine AND-s the returned groups into every tag-scoped operation, on
        top of whatever filter the caller asked for, so a caller can narrow its
        scope but never widen it:

        - filtered reads (recall, reflect and its tools, memory / document /
          mental-model lists, observation scopes, tag lists, graph, timeseries,
          entities, the knowledge-base tree, search and export) only see rows
          inside the scope; directives keep applying when untagged;
        - reads and writes of one item by id (a memory, a document and its
          chunks, a mental model or knowledge node, a directive) answer 404 when
          the item's tags fall outside it;
        - a mental model created or updated by the caller records the scope in its
          trigger (``scope_tag_groups``), which every refresh AND-s in, so it can
          never be built from memories the caller could not read itself;
        - whole-bank operations (export, clone, import, bank-wide clears, deleting
          the bank, changing its config, mission or disposition, running or retrying
          consolidation on request) are refused (403): they cannot be narrowed.

        A ``_strict`` match is almost always what you want: the non-strict modes
        also admit untagged rows, and an untagged mental model is built from the
        whole bank.

        Called once per operation; background work running with
        ``request_context.internal`` is never scoped.

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - request_context: Request context with auth info

        Returns:
            Tag groups every reachable row must satisfy (AND-ed), or None for no
            restriction.
        """
        return None

    async def resolve_write_tag_scope(self, ctx: TagScopeContext) -> "list[str] | None":
        """
        The tags a caller may write in a bank, as shell-style patterns (``user:dan``, ``project:*``).

        Reading and writing are separate permissions: a caller can read the shared
        ``kind:rule`` scope without being allowed to change it. Return the tags the caller
        may write; the engine then refuses (403) any write that would produce or touch a
        tag outside them:

        - a retain (text or files) whose item or document tags fall outside them, whose
          explicit ``observation_scopes`` do, or whose retain strategy has an entity label
          with ``tag: true`` that could tag a fact outside them (checked before
          extraction, so a refused retain costs no LLM call);
        - editing, invalidating or clearing the observations of a memory, and updating,
          reprocessing or deleting a document, whose tags fall outside them;
        - creating, updating, refreshing, clearing or deleting a mental model or
          knowledge page whose tags fall outside them (including the tags it is
          given), and moving a knowledge node into a folder that holds such pages;
        - creating, updating or deleting a directive whose tags fall outside them.

        An untagged item counts as outside any scope: it belongs to everyone. As with
        the read scope, whole-bank operations are refused to a write-scoped caller.

        Return None (the default) to leave writes unrestricted.
        """
        return None

    # =========================================================================
    # Mental Model - Pre-operation validation hook (optional - override to implement)
    # =========================================================================

    async def validate_mental_model_get(self, ctx: MentalModelGetContext) -> ValidationResult:
        """
        Validate a mental model GET operation before execution.

        Override to implement custom validation logic for mental model retrieval.

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - mental_model_id: Mental model identifier
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        return ValidationResult.accept()

    async def validate_mental_model_refresh(self, ctx: MentalModelRefreshContext) -> ValidationResult:
        """
        Validate a mental model refresh/create operation before execution.

        Override to implement custom validation logic for mental model refresh.

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - mental_model_id: Mental model identifier (None for create)
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        return ValidationResult.accept()

    async def validate_mental_model_candidate(self, ctx: MentalModelCandidateContext) -> ValidationResult:
        """
        Check the document a refresh produced before it replaces the stored one.

        Runs on every non-empty candidate (full and delta refreshes), not on the
        dry run. Accepting stores the candidate unchanged. Rejecting keeps the
        stored document, its structured document and its watermark; the refusal
        is recorded on the operation and in the model's history
        (``failure_reason == "candidate_rejected"``), and automatic refreshes
        pause until an explicit one succeeds.

        A rejection is final by default: the operation fails and the worker does
        not retry it, since the same input would make the same kind of document.
        Return ``ValidationResult.reject(reason, retry=True)`` to get another
        draft instead: the refresh writes a new full document straight away,
        with ``reason`` added to the prompt, and calls this hook again with
        ``ctx.attempt`` one higher and the reasons so far in
        ``ctx.previous_rejections``. After 3 redrafts a rejection is final
        whatever ``retry`` says.

        If this hook raises, the candidate is not stored either.
        """
        return ValidationResult.accept()

    # =========================================================================
    # Mental Model - Post-operation hooks (optional - override to implement)
    # =========================================================================

    async def on_mental_model_get_complete(self, result: MentalModelGetResult) -> None:
        """
        Called after a mental model GET operation completes (success or failure).

        Override to implement post-operation logic such as tracking or audit logging.

        Args:
            result: Result context containing:
                - bank_id: Bank identifier
                - mental_model_id: Mental model identifier
                - output_tokens: Token count of the returned content
                - success: Whether the operation succeeded
                - error: Error message (if failed)
        """
        pass

    async def on_mental_model_refresh_complete(self, result: MentalModelRefreshResult) -> None:
        """
        Called after a mental model refresh operation completes (success or failure).

        Override to implement post-operation logic such as tracking or audit logging.

        Args:
            result: Result context containing:
                - bank_id: Bank identifier
                - mental_model_id: Mental model identifier
                - query_tokens: Tokens in source_query
                - output_tokens: Tokens in generated content
                - context_tokens: Tokens in context
                - facts_used: Number of facts referenced
                - mental_models_used: Number of mental models referenced
                - success: Whether the operation succeeded
                - error: Error message (if failed)
        """
        pass

    # =========================================================================
    # Memory Curation - Pre/post-operation hooks (optional - override to implement)
    # =========================================================================

    async def validate_memory_update(self, ctx: MemoryUpdateContext) -> ValidationResult:
        """
        Validate a memory curation (edit / invalidate / revert) before execution.

        Override to gate or quota curation, e.g. to reject edits when the tenant
        cannot pay for the re-embedding and re-consolidation they trigger.

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - memory_id: Memory unit identifier
                - text: New text when editing it (else None)
                - state: Requested state change (else None)
                - edits_fields: Whether any field is being edited
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        return ValidationResult.accept()

    async def on_memory_update_complete(self, result: MemoryUpdateResult) -> None:
        """
        Called after a memory curation has committed.

        Override to implement post-operation logic such as usage tracking or audit
        logging. Errors raised here are logged and do not fail the curation.

        Args:
            result: Result context containing:
                - bank_id: Bank identifier
                - memory_id: Memory unit identifier
                - action: "edit", "invalidate", "revert" or "reason"
                - reembedded_text: Text that was re-embedded (else None)
                - reembedded_tokens: Token count of reembedded_text (0 if none)
                - consolidation_submitted: Whether consolidation was queued
        """
        pass

    # =========================================================================
    # Bank Management - Validation hooks (optional - override to implement)
    # =========================================================================

    async def validate_bank_read(self, ctx: BankReadContext) -> ValidationResult:
        """
        Validate a bank read operation before execution.

        Override to implement custom validation logic for bank reads
        (get_bank_profile, get_bank_stats, and the page reads —
        knowledge_base_tree / get_knowledge_page / search_knowledge_base /
        export_knowledge_base, which expose mental-model content).

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - operation: Operation name
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        return ValidationResult.accept()

    async def validate_bank_write(self, ctx: BankWriteContext) -> ValidationResult:
        """
        Validate a bank write operation before execution.

        Override to implement custom validation logic for bank writes
        (delete_bank, update_bank, update_bank_disposition, set_bank_mission,
        clear_observations, clear_observations_for_memory,
        and the knowledge-base writes — create_knowledge_folder /
        create_knowledge_page / update_knowledge_page / rename_knowledge_node /
        move_knowledge_node / delete_knowledge_node).

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - operation: Operation name
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the operation is allowed.
        """
        return ValidationResult.accept()

    async def validate_create_bank(self, ctx: CreateBankContext) -> ValidationResult:
        """
        Validate creation of a new bank before the bank row is inserted.

        Override to implement custom validation logic for operations that
        explicitly or implicitly create a bank.

        Args:
            ctx: Context containing:
                - bank_id: Bank identifier
                - request_context: Request context with auth info

        Returns:
            ValidationResult indicating whether the bank may be created.
        """
        return ValidationResult.accept()

    async def validate_import(self, ctx: ImportContext) -> ValidationResult:
        """
        Validate a transfer-archive import (document import or bank restore) at submission.

        Override to enforce quotas or credits on imports. Imported documents are then
        reported to ``on_retain_complete`` with ``source=RetainSource.IMPORT``.

        Args:
            ctx: Context containing:
                - bank_id: Bank the archive is imported into
                - request_context: Request context with auth info
                - documents: The archive's documents (document_id, content)

        Returns:
            ValidationResult indicating whether the import may proceed.
        """
        return ValidationResult.accept()

    async def bank_list_scope(self, request_context: "RequestContext") -> BankListScope | None:
        """
        Declare which banks this request's bank list may show, so the engine reads only those.

        filter_bank_list takes the whole list, so running it means ranking every bank in the
        tenant before a page can be cut. A validator that can say up front which banks a caller
        may see returns a BankListScope instead: every bank (read one page directly), or an
        explicit set of ids or aliases (read only those banks). filter_bank_list is then not
        called for the request.

        The default returns None — nothing declared — and the engine ranks every bank and runs
        filter_bank_list, as a validator written before this hook expects.

        Args:
            request_context: Request context with auth info (already authenticated)

        Returns:
            A BankListScope, or None to run filter_bank_list over the full list.
        """
        return None

    async def filter_bank_list(self, ctx: BankListContext) -> BankListResult:
        """
        Filter the bank list after querying.

        Runs only when bank_list_scope returns None for the request.

        Unlike validate_* methods, this is a post-query filter that narrows results
        rather than a gate that blocks the operation.

        Override to implement custom filtering (e.g., restrict to allowed banks).

        Args:
            ctx: Context containing:
                - banks: List of bank dicts from the database
                - request_context: Request context with auth info

        Returns:
            BankListResult with the filtered list of banks.
        """
        return BankListResult(banks=ctx.banks)

    # =========================================================================
    # Knowledge Banks - Validation hooks (optional - override to implement)
    # =========================================================================

    async def validate_knowledge_bank_read(self, ctx: KnowledgeBankReadContext) -> ValidationResult:
        """Validate a knowledge-bank read before it runs (see KnowledgeBankReadOperation).

        A reflect on a memory bank that links a knowledge bank runs SEARCH_KNOWLEDGE_BANK for it,
        with the caller's context, and leaves out a knowledge bank this rejects instead of failing.
        """
        return ValidationResult.accept()

    async def validate_knowledge_bank_write(self, ctx: KnowledgeBankWriteContext) -> ValidationResult:
        """Validate a knowledge-bank write before it runs (see KnowledgeBankWriteOperation)."""
        return ValidationResult.accept()

    async def validate_create_knowledge_bank(self, ctx: CreateKnowledgeBankContext) -> ValidationResult:
        """Validate the creation of a knowledge bank before its row is inserted."""
        return ValidationResult.accept()

    async def knowledge_bank_list_scope(self, request_context: "RequestContext") -> BankListScope | None:
        """Which knowledge banks this request's list may show, declared before the list is read.

        Same contract as bank_list_scope. The default, every knowledge bank, never calls
        filter_knowledge_bank_list; return None to filter the full list there instead.
        """
        return BankListScope()

    async def filter_knowledge_bank_list(self, ctx: KnowledgeBankListContext) -> BankListResult:
        """Filter the knowledge bank list; runs only when knowledge_bank_list_scope returns None."""
        return BankListResult(banks=ctx.banks)

    async def on_knowledge_bank_search_complete(self, result: KnowledgeBankSearchResult) -> None:
        """Called after a knowledge-bank search returns, with what its results weigh.

        The read gate (validate_knowledge_bank_read) runs before the search and sees the bank, the
        operation and whether the search is to be reranked (``ctx.rerank``); this fires after, so an
        extension that meters search by its output tokens (``result.results_tokens``) has the figure
        it needs, and ``result.reranked`` says whether a rerank request was actually sent.
        Default: do nothing.
        """
        return None

    async def on_knowledge_bank_ingest_complete(self, result: KnowledgeBankIngestResult) -> None:
        """Called after a batch of knowledge-bank documents commits, with how many passages
        became searchable, so an extension can meter ingestion by passage. Default: do nothing."""
        return None

    async def on_knowledge_bank_delete_complete(self, result: KnowledgeBankDeleteResult) -> None:
        """Called after a knowledge-bank document or bank is deleted, with how many passages went
        with it, so an extension tracking stored passages can decrement. Default: do nothing."""
        return None

    async def filter_mcp_tools(
        self,
        bank_id: str,
        request_context: "RequestContext",
        tools: frozenset[str],
    ) -> frozenset[str]:
        """
        Filter MCP tools visible to this user on this bank.

        Called during tools/list after bank-level mcp_enabled_tools filtering.
        The input set is already narrowed by bank config — this method can only
        remove tools, never add ones the bank config excluded.

        Default: return all tools unchanged (no per-user filtering).

        Args:
            bank_id: Target bank ID (from URL path or header).
            request_context: Authenticated context with tenant_id set.
            tools: Tools remaining after bank config filtering.

        Returns:
            Subset of tools this user should see.
        """
        return tools
