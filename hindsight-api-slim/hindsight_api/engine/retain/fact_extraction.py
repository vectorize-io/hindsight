"""
Fact extraction from text using LLM.

Extracts semantic facts, entities, and temporal information from text.
Uses the LLMConfig wrapper for all LLM calls.
"""

import asyncio
import json
import logging
import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

from ..llm_interface import (
    PromptCachePrefix,
    ProviderAuthError,
    ProviderContentPolicyError,
    ProviderRateLimitResetError,
)
from ..llm_wrapper import (
    AnyLLMProvider,
    OutputTooLongError,
    parse_llm_json,
    reask_messages,
    sanitize_llm_output,
    sanitize_value,
)
from ..operation_metadata import RetainExtractionErrors
from ..remote_retry import status_code_of
from ..response_models import BATCH_TERMINAL_FAILURE_STATUSES, BatchRequest, BatchResult, LLMCallResult, TokenUsage
from ..stored_dates import bank_timezone, is_placeholder_date
from ..structured_output import provider_json_schema, strict_json_schema
from ..token_encoding import count_tokens, truncate_to_tokens
from . import attachment_content

if TYPE_CHECKING:
    from ...config import HindsightConfig
    from .attachment_store import AttachmentLoader
from .entity_labels import (
    EntityLabelsConfig,
    MapField,
    build_labels_lookup,
    build_labels_model,
    is_label_entity,
    label_tag_keys,
    parse_entity_labels,
    split_label_tags,
)


def _extract_map_entities(
    entity_obj: dict,
    fields: dict[str, MapField],
    prefix: str,
    validated_entities: list[str],
    existing_texts_lower: set[str],
) -> None:
    """Recursively extract key:field:value entity strings from a map entity dict."""
    for field_name, map_field in fields.items():
        field_val = entity_obj.get(field_name)
        if field_val is None or field_val == "":
            continue
        if map_field.type == "map" and map_field.fields:
            # Nested map: recurse into each sub-entity
            sub_list = field_val if isinstance(field_val, list) else [field_val]
            for sub_obj in sub_list:
                if isinstance(sub_obj, dict):
                    _extract_map_entities(
                        sub_obj,
                        map_field.fields,
                        f"{prefix}{field_name}:",
                        validated_entities,
                        existing_texts_lower,
                    )
        elif map_field.type in ("multi-values", "multi-text"):
            vals = field_val if isinstance(field_val, list) else [field_val]
            for v in vals:
                if not isinstance(v, str) or not v.strip() or v.lower() in ("none", "null", "n/a"):
                    continue
                label_str = f"{prefix}{field_name}:{v.strip()}"
                if label_str.lower() not in existing_texts_lower:
                    validated_entities.append(label_str)
                    existing_texts_lower.add(label_str.lower())
        else:
            # text or value — single string
            if not isinstance(field_val, str) or not field_val.strip() or field_val.lower() in ("none", "null", "n/a"):
                continue
            label_str = f"{prefix}{field_name}:{field_val.strip()}"
            if label_str.lower() not in existing_texts_lower:
                validated_entities.append(label_str)
                existing_texts_lower.add(label_str.lower())


def _infer_temporal_date(fact_text: str, event_date: datetime | None) -> str | None:
    """
    Infer a temporal date from fact text when LLM didn't provide occurred_start.

    This is a fallback for when the LLM fails to extract temporal information
    from relative time expressions like "last night", "yesterday", etc.
    """
    if event_date is None:
        return None

    fact_lower = fact_text.lower()

    # Map relative time expressions to day offsets
    temporal_patterns = {
        r"\blast night\b": -1,
        r"\byesterday\b": -1,
        r"\btoday\b": 0,
        r"\bthis morning\b": 0,
        r"\bthis afternoon\b": 0,
        r"\bthis evening\b": 0,
        r"\btonigh?t\b": 0,
        r"\btomorrow\b": 1,
        r"\blast week\b": -7,
        r"\bthis week\b": 0,
        r"\bnext week\b": 7,
        r"\blast month\b": -30,
        r"\bthis month\b": 0,
        r"\bnext month\b": 30,
    }

    for pattern, offset_days in temporal_patterns.items():
        if re.search(pattern, fact_lower):
            target_date = event_date + timedelta(days=offset_days)
            return target_date.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    # If no relative time expression found, return None
    return None


def _sanitize_text(text: str | None) -> str | None:
    return sanitize_llm_output(text)


def _coerce_entity_strings(v: Any) -> Any:
    """
    Normalize the LLM's `entities` field to a plain list of strings.

    The schema previously asked for `Entity` objects ({"text": "..."}) while the
    prompt's few-shot examples taught a flat string array. Models that followed
    the examples literally returned strings, and the entities were silently
    dropped — none were ever persisted (#2749). The `Entity` wrapper carried no
    information beyond the string, so it was removed rather than taught to the
    prompt; the object form is still unwrapped here for models that learned it
    and for in-flight batch jobs.

    Bare numbers become strings and other non-string items are dropped, so one
    malformed entity can't fail the whole chunk. Returns non-list input
    untouched so pydantic reports the type error itself.
    """
    if v is None:
        return []
    if not isinstance(v, list):
        return v
    coerced = []
    for item in v:
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str):
                coerced.append(text)
        elif isinstance(item, str):
            coerced.append(item)
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            # Some models emit bare numbers ("2026", a port). Keep them as text;
            # passing the int on crashed the whole chunk on `.lower()` (#6443).
            coerced.append(str(item))
    return coerced


class Fact(BaseModel):
    """
    Final fact model for storage - built from lenient parsing of LLM response.

    This is what fact_extraction returns and what the rest of the pipeline expects.
    Combined fact text format: "what | when | where | who | why"
    """

    # Required fields
    fact: str = Field(description="Combined fact text: what | when | where | who | why")
    fact_type: Literal["world", "experience"] = Field(description="Perspective: world/experience")

    # Optional temporal fields
    occurred_start: str | None = None
    occurred_end: str | None = None

    # Optional location field
    where: str | None = Field(
        None, description="WHERE the fact occurred or is about (specific location, place, or area)"
    )

    # Optional structured data
    entities: list[str] | None = None
    causal_relations: list["CausalRelation"] | None = None
    # 1-based indices into the chunk's attachments, exactly as the extractor
    # attributed them. Only meaningful against the chunk they came from, so they
    # are resolved to ids by _attachment_ids_for rather than stored.
    from_attachments: list[int] | None = None

    @field_validator("fact")
    @classmethod
    def sanitize_fact_text(cls, value: str) -> str:
        # Structured JSON parsing turns a model's ``\udXXX`` escape into a
        # surrogate only after raw-output cleanup, so scrub the final text at
        # the shared immediate/batch extraction boundary before storage or embedding (#3729).
        # ``LLMProvider.call`` already scrubs the response this is built from; this is the
        # storage-side guarantee for any text that reaches ``Fact`` by another route.
        return _sanitize_text(value) or ""

    @field_validator("entities")
    @classmethod
    def sanitize_entity_names(cls, value: list[str] | None) -> list[str] | None:
        # Entity names are model-authored too, and they are not merely metadata: they
        # are appended to the very string that gets embedded (``augment_texts_with_dates``)
        # and joined into the ``text_signals`` column feeding BM25. A surrogate in a name
        # crashes exactly where one in ``fact`` does. Names that sanitize away entirely
        # are dropped rather than stored blank.
        if value is None:
            return None
        cleaned_names = []
        for name in value:
            cleaned = _sanitize_text(name) or ""
            if cleaned.strip():
                cleaned_names.append(cleaned)
        return cleaned_names


class CausalRelation(BaseModel):
    """Causal relationship from this fact to a previous fact (stored format)."""

    target_fact_index: int = Field(description="Index of the related fact in the facts array (0-based).")
    relation_type: Literal["caused_by"] = Field(
        description="How this fact relates to the target: 'caused_by' = this fact was caused by the target"
    )


# ISO-8601-ish calendar timestamp. Deliberately permissive about precision
# (date only, date+time, optional seconds/fraction, optional Z or UTC offset)
# and strict about everything else, so a grammar-constrained model cannot put
# prose in a timestamp field -- under constrained decoding a description is not
# a constraint, only the grammar is.
#
# NOT baked into the models below: the JSON Schema ``pattern`` keyword is only
# usable on backends that accept it (see DEFAULT_LLM_SUPPORTS_STRING_PATTERN --
# Bedrock 400s on schema keywords outside its allowlist). It is layered on at
# schema-build time by _with_iso_timestamp_pattern() when the operator opts in.
ISO_TIMESTAMP_PATTERN = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"([T ][0-9]{2}:[0-9]{2}(:[0-9]{2})?(\.[0-9]+)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?$"
)


class FactCausalRelation(BaseModel):
    """
    Causal relationship from this fact to a PREVIOUS fact (embedded in each fact).

    Uses index-based references but ONLY allows referencing facts that appear
    BEFORE this fact in the list. This prevents hallucination of invalid indices.
    """

    target_index: int = Field(
        description="Index of the PREVIOUS fact this relates to (0-based). "
        "MUST be less than this fact's position in the list. "
        "Example: if this is fact #5, target_index can only be 0, 1, 2, 3, or 4."
    )
    relation_type: Literal["caused_by"] = Field(
        description="How this fact relates to the target fact: 'caused_by' = this fact was caused by the target fact"
    )


class ExtractedFact(BaseModel):
    """A single extracted fact."""

    model_config = ConfigDict(
        json_schema_mode="validation",
        json_schema_extra={"required": ["what", "when", "where", "who", "why", "fact_type"]},
    )

    what: str = Field(description="Core fact - concise but complete (1-2 sentences)")
    when: str = Field(description="When it happened. 'N/A' if unknown.")
    where: str = Field(description="Location if relevant. 'N/A' if none.")
    who: str = Field(description="People involved with relationships. 'N/A' if general.")
    why: str = Field(description="Context/significance if important. 'N/A' if obvious.")

    fact_kind: str = Field(default="conversation", description="'event' or 'conversation'")
    occurred_start: str | None = Field(default=None, description="ISO timestamp for events")
    occurred_end: str | None = Field(default=None, description="ISO timestamp for event end")
    fact_type: Literal["world", "assistant"] = Field(
        description="'world' = objective/external facts, including user preferences, rules, corrections, and constraints even when stated during a conversation. 'assistant' = actions, experiences, or observations the assistant/agent actually performed."
    )
    entities: list[str] = Field(
        default_factory=list, description='People, places, concepts - plain strings, e.g. ["Alice", "Kubernetes"]'
    )
    causal_relations: list[FactCausalRelation] | None = Field(
        default=None, description="Links to previous facts (target_index < this fact's index)"
    )

    @field_validator("entities", mode="before")
    @classmethod
    def ensure_entities_list(cls, v):
        return _coerce_entity_strings(v)

    from_attachments: list[int] | None = Field(
        default=None,
        description=(
            "Numbers of the attachments this fact's information came from, as listed under "
            "ATTACHMENTS. Leave empty for facts drawn from the surrounding text. Only list an "
            "attachment when the fact could not be stated without looking at it."
        ),
    )


class FactExtractionResponse(BaseModel):
    """Response containing all extracted facts (causal relations are embedded in each fact)."""

    facts: list[ExtractedFact] = Field(description="List of extracted factual statements")


# Below this size, splitting an over-long chunk further cannot help: if a chunk
# this small still overflows the model's output cap, the cause is degenerate or
# looping model output rather than genuinely dense input, and halving it just
# recurses toward a single character. A few-hundred-character floor bounds that
# runaway (an all-sizes-overflow 3000-char chunk fails the retain after ~17 extraction
# calls instead of ~5000) while staying well under any chunk that legitimately holds
# enough facts to exceed the cap.
_MIN_SPLIT_CHUNK_CHARS = 500


def _split_chunk_for_output_retry(chunk: str) -> tuple[str, str] | None:
    """Split an oversized extraction chunk without corrupting structured input."""
    stripped = chunk.strip()
    if len(stripped) <= _MIN_SPLIT_CHUNK_CHARS:
        return None

    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError, json.JSONDecodeError):
        parsed = None

    if isinstance(parsed, list):
        if len(parsed) >= 2:
            mid = len(parsed) // 2
            return json.dumps(parsed[:mid]), json.dumps(parsed[mid:])

        if len(parsed) == 1 and isinstance(parsed[0], dict):
            turn = parsed[0]
            content = turn.get("content")
            if isinstance(content, str) and len(content) > 1:
                cut = len(content) // 2
                first_turn = dict(turn)
                second_turn = dict(turn)
                first_turn["content"] = content[:cut]
                second_turn["content"] = content[cut:]
                return json.dumps([first_turn]), json.dumps([second_turn])

        return None

    # Split plain text at the midpoint, preferring sentence boundaries nearby.
    mid_point = len(stripped) // 2
    search_range = int(len(stripped) * 0.2)
    search_start = max(0, mid_point - search_range)
    search_end = min(len(stripped), mid_point + search_range)

    best_split = mid_point
    for ending in [". ", "! ", "? ", "\n\n"]:
        pos = stripped.rfind(ending, search_start, search_end)
        if pos != -1:
            best_split = pos + len(ending)
            break

    first_half = stripped[:best_split].strip()
    second_half = stripped[best_split:].strip()
    if not first_half or not second_half or first_half == stripped or second_half == stripped:
        return None
    return first_half, second_half


class ExtractedFactVerbose(BaseModel):
    """A single extracted fact with verbose field descriptions for detailed extraction."""

    model_config = ConfigDict(
        json_schema_mode="validation",
        json_schema_extra={"required": ["what", "when", "where", "who", "why", "fact_type"]},
    )

    what: str = Field(
        description="WHAT happened - COMPLETE, DETAILED description with ALL specifics. "
        "NEVER summarize or omit details. Include: exact actions, objects, quantities, specifics. "
        "BE VERBOSE - capture every detail that was mentioned. "
        "Example: 'Emily got married to Sarah at a rooftop garden ceremony with 50 guests attending and a live jazz band playing' "
        "NOT: 'A wedding happened' or 'Emily got married'"
    )

    when: str = Field(
        description="WHEN it happened - ALWAYS include temporal information if mentioned. "
        "Include: specific dates, times, durations, relative time references. "
        "Examples: 'on June 15th, 2024 at 3pm', 'last weekend', 'for the past 3 years', 'every morning at 6am'. "
        "Write 'N/A' ONLY if absolutely no temporal context exists. Prefer converting to absolute dates when possible."
    )

    where: str = Field(
        description="WHERE it happened or is about - SPECIFIC locations, places, areas, regions if applicable. "
        "Include: cities, neighborhoods, venues, buildings, countries, specific addresses when mentioned. "
        "Examples: 'downtown San Francisco at a rooftop garden venue', 'at the user's home in Brooklyn', 'online via Zoom', 'Paris, France'. "
        "Write 'N/A' ONLY if absolutely no location context exists or if the fact is completely location-agnostic."
    )

    who: str = Field(
        description="WHO is involved - ALL people/entities with FULL context and relationships. "
        "Include: names, roles, relationships to user, background details. "
        "Resolve coreferences (if 'my roommate' is later named 'Emily', write 'Emily, the user's college roommate'). "
        "BE DETAILED about relationships and roles. "
        "Example: 'Emily (user's college roommate from Stanford, now works at Google), Sarah (Emily's partner of 5 years, software engineer)' "
        "NOT: 'my friend' or 'Emily and Sarah'"
    )

    why: str = Field(
        description="WHY it matters - ALL emotional, contextual, and motivational details. "
        "Include EVERYTHING: feelings, preferences, motivations, observations, context, background, significance. "
        "BE VERBOSE - capture all the nuance and meaning. "
        "FOR ASSISTANT FACTS: MUST include what the user asked/requested that led to this interaction! "
        "Example (world): 'The user felt thrilled and inspired, has always dreamed of an outdoor ceremony, mentioned wanting a similar garden venue, was particularly moved by the intimate atmosphere and personal vows' "
        "Example (assistant): 'User asked how to fix slow API performance with 1000+ concurrent users, expected 70-80% reduction in database load' "
        "NOT: 'User liked it' or 'To help user'"
    )

    fact_kind: str = Field(
        default="conversation",
        description="'event' = specific datable occurrence (set occurred dates), 'conversation' = general info (no occurred dates)",
    )

    occurred_start: str | None = Field(
        default=None,
        description="WHEN the event happened (ISO timestamp). Only for fact_kind='event'. Leave null for conversations.",
    )
    occurred_end: str | None = Field(
        default=None,
        description="WHEN the event ended (ISO timestamp). Only for events with duration. Leave null for conversations.",
    )

    fact_type: Literal["world", "assistant"] = Field(
        description="'world' = objective/external facts about the user, other people, events, general knowledge, preferences, rules, corrections, or constraints. 'assistant' = actions, experiences, or observations the assistant/agent actually performed (e.g., 'I changed X', 'I discovered Y')."
    )

    entities: list[str] = Field(
        default_factory=list,
        description="Named entities, objects, AND abstract concepts from the fact, as plain strings (e.g. [\"Alice\", \"friendship\"]). Include: people names, organizations, places, significant objects (e.g., 'coffee maker', 'car'), AND abstract concepts/themes (e.g., 'friendship', 'career growth', 'loss', 'celebration'). Extract anything that could help link related facts together.",
    )

    causal_relations: list[FactCausalRelation] | None = Field(
        default=None,
        description="Causal links to PREVIOUS facts only. target_index MUST be less than this fact's position. "
        "Example: fact #3 can only reference facts 0, 1, or 2. Max 2 relations per fact.",
    )

    @field_validator("entities", mode="before")
    @classmethod
    def ensure_entities_list(cls, v):
        return _coerce_entity_strings(v)

    from_attachments: list[int] | None = Field(
        default=None,
        description=(
            "Numbers of the attachments this fact's information came from, as listed under "
            "ATTACHMENTS. Leave empty for facts drawn from the surrounding text. Only list an "
            "attachment when the fact could not be stated without looking at it."
        ),
    )


class FactExtractionResponseVerbose(BaseModel):
    """Response for verbose fact extraction."""

    facts: list[ExtractedFactVerbose] = Field(description="List of extracted factual statements")


class ExtractedFactNoCausal(BaseModel):
    """A single extracted fact WITHOUT causal relations (for when causal extraction is disabled)."""

    model_config = ConfigDict(
        json_schema_mode="validation",
        json_schema_extra={"required": ["what", "when", "where", "who", "why", "fact_type"]},
    )

    # Same fields as ExtractedFact but without causal_relations
    what: str = Field(description="WHAT happened - COMPLETE, DETAILED description with ALL specifics.")
    when: str = Field(description="WHEN it happened - include temporal information if mentioned.")
    where: str = Field(description="WHERE it happened - SPECIFIC locations if applicable.")
    who: str = Field(description="WHO is involved - ALL people/entities with relationships.")
    why: str = Field(description="WHY it matters - emotional, contextual, and motivational details.")

    fact_kind: str = Field(
        default="conversation",
        description="'event' = specific datable occurrence, 'conversation' = general info",
    )
    occurred_start: str | None = Field(default=None, description="WHEN the event happened (ISO timestamp).")
    occurred_end: str | None = Field(default=None, description="WHEN the event ended (ISO timestamp).")
    fact_type: Literal["world", "assistant"] = Field(
        description="'world' = about the user/others, including user preferences, rules, corrections, and constraints. 'assistant' = actions or experiences the assistant/agent actually performed."
    )
    entities: list[str] = Field(
        default_factory=list,
        description='Named entities, objects, and concepts from the fact, as plain strings (e.g. ["Alice", "Kubernetes"]).',
    )

    @field_validator("entities", mode="before")
    @classmethod
    def ensure_entities_list(cls, v):
        return _coerce_entity_strings(v)

    from_attachments: list[int] | None = Field(
        default=None,
        description=(
            "Numbers of the attachments this fact's information came from, as listed under "
            "ATTACHMENTS. Leave empty for facts drawn from the surrounding text. Only list an "
            "attachment when the fact could not be stated without looking at it."
        ),
    )


class FactExtractionResponseNoCausal(BaseModel):
    """Response for fact extraction without causal relations."""

    facts: list[ExtractedFactNoCausal] = Field(description="List of extracted factual statements")


class VerbatimExtractedFact(BaseModel):
    """
    Schema for verbatim extraction mode.

    Omits 'what' entirely — the original chunk text is used as fact_text in code.
    The LLM only extracts metadata: entities, temporal info, location, people.
    """

    model_config = ConfigDict(
        json_schema_mode="validation",
        json_schema_extra={"required": ["when", "where", "who", "fact_type"]},
    )

    when: str = Field(description="When it happened. 'N/A' if unknown.")
    where: str = Field(description="Location if relevant. 'N/A' if none.")
    who: str = Field(description="People involved with relationships. 'N/A' if general.")

    fact_kind: str = Field(default="conversation", description="'event' or 'conversation'")
    occurred_start: str | None = Field(default=None, description="ISO timestamp for events")
    occurred_end: str | None = Field(default=None, description="ISO timestamp for event end")
    fact_type: Literal["world", "assistant"] = Field(
        description="'world' = objective/external facts. 'assistant' = first-person actions, experiences, or observations by the speaker."
    )
    entities: list[str] = Field(
        default_factory=list, description='People, places, concepts - plain strings, e.g. ["Alice", "Kubernetes"]'
    )

    @field_validator("entities", mode="before")
    @classmethod
    def ensure_entities_list(cls, v):
        return _coerce_entity_strings(v)


class VerbatimFactExtractionResponse(BaseModel):
    """Response for verbatim extraction mode (one entry per chunk, no fact text)."""

    facts: list[VerbatimExtractedFact] = Field(description="List of metadata entries (one per chunk)")


# Separators for sentence-aware recursive text splitting, ordered most- to
# least-preferred. The final "" lets the splitter break mid-word as a last
# resort so a chunk can never exceed the size budget.
_RECURSIVE_TEXT_SEPARATORS = [
    "\n\n",  # Paragraph breaks
    "\n",  # Line breaks
    ". ",  # Sentence endings
    "! ",  # Exclamations
    "? ",  # Questions
    "; ",  # Semicolons
    ", ",  # Commas
    " ",  # Words
    "",  # Characters (last resort)
]


def _iter_separator_splits(text: str, separator: str) -> Iterator[str]:
    """Yield ``text`` cut at every occurrence of ``separator``, separator kept on the right.

    The lazy equivalent of what ``RecursiveCharacterTextSplitter`` gets from
    ``re.split("(sep)", text)`` under its default ``keep_separator=True``: the piece before
    the first match, then one piece per match running from that match to the next. Empty
    pieces are dropped, matching the ``[s for s in splits if s]`` filter there.

    Lazy because the eager form is the expensive half of chunking a large body — splitting a
    45 MB document on ``". "`` materialises 646k substrings (~80 MB live, and far more RSS
    once the allocator has fragmented) purely to feed a greedy packer that reads them once,
    in order (#3756). An empty separator degrades to per-character iteration, which is the
    same last-resort behaviour as ``list(text)`` without the 47M single-character strings.
    """
    if not separator:
        yield from text
        return
    previous = 0
    for match in re.finditer(re.escape(separator), text):
        piece = text[previous : match.start()]
        if piece:
            yield piece
        previous = match.start()
    tail = text[previous:]
    if tail:
        yield tail


def _iter_recursive_splits(text: str, max_chars: int, separators: list[str]) -> Iterator[str]:
    """Sentence-aware split of ``text`` into chunks of at most ``max_chars``, streamed.

    A faithful, lazy re-implementation of ``RecursiveCharacterTextSplitter._split_text`` for
    the one configuration retain used it in (``chunk_overlap=0``, ``keep_separator=True``,
    ``strip_whitespace=True``, ``length_function=len``). The algorithm is unchanged — pick
    the most-preferred separator present, cut on it, pack the pieces greedily, and recurse
    with the remaining separators into any piece that is still over budget — so the
    boundaries it produces are identical.

    That identity is load-bearing rather than incidental: chunk boundaries are content
    hashes that delta retain matches against, and ``chunk_id`` is derived from a chunk's
    index. Boundaries that shifted would make every stored chunk of every document look
    changed. ``test_chunking_streams.py`` pins the output against the langchain splitter
    directly, so a drift shows up as a test failure rather than as a silent re-ingest.

    The greedy packing is inlined rather than run over a collected list of "good" pieces the
    way ``_split_text`` collects ``good_splits``. Collecting first is what an eager
    implementation can afford: prose has no over-budget piece to interrupt the run, so the
    list grows to hold every piece in the document — 646k of them for a 45 MB body, ~80 MB,
    which is the whole cost this function exists to avoid. Packing as pieces arrive keeps at
    most one chunk's worth alive (#3756).
    """
    separator = separators[-1]
    remaining: list[str] = []
    for index, candidate in enumerate(separators):
        if not candidate:
            separator = candidate
            break
        if re.search(re.escape(candidate), text):
            separator = candidate
            remaining = separators[index + 1 :]
            break

    # The chunk being packed. Whitespace-stripping and the drop of an empty result mirror
    # ``_join_docs``; resetting at an over-budget piece mirrors ``_split_text`` starting a
    # fresh ``good_splits`` run after one.
    buffered: list[str] = []
    buffered_len = 0

    def _flush() -> Iterator[str]:
        nonlocal buffered, buffered_len
        if buffered:
            packed = "".join(buffered).strip()
            buffered = []
            buffered_len = 0
            if packed:
                yield packed

    for piece in _iter_separator_splits(text, separator):
        if len(piece) < max_chars:
            if buffered and buffered_len + len(piece) > max_chars:
                yield from _flush()
            buffered.append(piece)
            buffered_len += len(piece)
            continue
        # Over budget even alone: close the run so ordering is preserved, then split this
        # piece further, or emit it whole when no separator is left to try.
        yield from _flush()
        if remaining:
            yield from _iter_recursive_splits(piece, max_chars, remaining)
        else:
            yield piece
    yield from _flush()


@dataclass(frozen=True)
class _ChunkSegment:
    """One run of a document body: either prose, or a single image placeholder."""

    text: str
    is_image: bool


def _iter_placeholder_segments(text: str) -> Iterator[_ChunkSegment]:
    """Split ``text`` into prose / image-placeholder runs, in order."""
    cursor = 0
    for match in attachment_content.PLACEHOLDER_RE.finditer(text):
        if match.start() > cursor:
            yield _ChunkSegment(text=text[cursor : match.start()], is_image=False)
        yield _ChunkSegment(text=match.group(0), is_image=True)
        cursor = match.end()
    if cursor < len(text):
        yield _ChunkSegment(text=text[cursor:], is_image=False)


def _iter_image_aware_chunks(
    text: str,
    max_chars: int,
    *,
    max_attachments_per_chunk: int,
) -> Iterator[str]:
    """Chunk text that carries image placeholders, keeping each image with its prose.

    ``max_chars`` bounds the *text*: a placeholder costs only the ~22 characters
    it occupies, and the image behind it costs nothing against this budget. An
    earlier version charged each image a large slice of the budget, reasoning
    that the image consumes model context too. That was wrong in a way the
    feature cannot afford: an article reading "here are the screenshots:"
    followed by ten images had the introduction split away from every one of
    them, and two images could not even share a chunk. The real constraint is
    how many images one request may carry, which is ``max_attachments_per_chunk``.

    Packing is greedy and left-to-right, and an over-long run of prose is split
    against the room that is *left* rather than the whole budget, so the images
    already buffered keep the first piece of it. That is what makes both
    orderings work — prose-then-image, and image-then-prose, which a caller
    writes when the pictures come first and the explanation follows.

    Idempotent, like :func:`chunk_text`: every chunk this yields is within both
    budgets, so re-chunking one returns it unchanged and ``chunk_id`` stays stable
    across re-ingests (issue #2301).
    """
    # Below this, splitting against the leftover room would shred the run into
    # fragments to save one partial line; flush and use the full budget instead.
    minimum_useful_room = max(max_chars // 4, 1)

    buffered: list[str] = []
    used = 0
    images = 0

    def _flush() -> Iterator[str]:
        nonlocal buffered, used, images
        if buffered:
            packed = "".join(buffered).strip()
            buffered = []
            used = 0
            images = 0
            if packed:
                yield packed

    def _append(piece: str, is_image: bool) -> None:
        nonlocal used, images
        buffered.append(piece)
        used += len(piece)
        images += 1 if is_image else 0

    for segment in _iter_placeholder_segments(text):
        if segment.is_image:
            if buffered and (used + len(segment.text) > max_chars or images + 1 > max_attachments_per_chunk):
                yield from _flush()
            _append(segment.text, is_image=True)
            continue

        if used + len(segment.text) <= max_chars:
            _append(segment.text, is_image=False)
            continue

        # The run does not fit whole. Split it with the ordinary sentence-aware
        # splitter — whose boundaries delta retain already matches — against the
        # room left in the open chunk, so its first piece can join whatever is
        # buffered instead of the buffer being flushed on its own.
        room = max_chars - used
        keep_open = bool(buffered) and room >= minimum_useful_room
        if not keep_open:
            # Nothing worth joining, or too little room to be worth it: close the
            # chunk and split against the full budget.
            yield from _flush()
        budget = room if keep_open else max_chars
        for piece in _iter_recursive_splits(segment.text, budget, _RECURSIVE_TEXT_SEPARATORS):
            if buffered and used + len(piece) > max_chars:
                yield from _flush()
            _append(piece, is_image=False)

    yield from _flush()


def iter_chunks(
    text: str,
    max_chars: int,
    structured_chunk_size: int | None = None,
    *,
    max_attachments_per_chunk: int | None = None,
) -> Iterator[str]:
    """Stream the chunks of ``text``, in order — the lazy form of :func:`chunk_text`.

    Yields exactly what ``chunk_text`` returns, one chunk at a time, so a caller that
    consumes chunks as it goes never holds the whole document's chunk list. Retain's
    producer works that way: a 45 MB body is 32k chunks that cost ~130 MB live and several
    hundred MB of RSS once materialised together, and the pipeline only ever needs the one
    it is extracting from (#3756).

    See :func:`chunk_text` for what the chunking itself guarantees.
    """
    # Image-bearing text is budgeted differently (the images cost context too), so
    # it takes its own path. Text with no placeholders — every document retained
    # before inline images existed, and every text-only one after — reaches the
    # code below unchanged, byte for byte.
    if max_attachments_per_chunk is not None and attachment_content.contains_attachment(text):
        yield from _iter_image_aware_chunks(text, max_chars, max_attachments_per_chunk=max_attachments_per_chunk)
        return

    # If text is small enough, return as-is
    if len(text) <= max_chars:
        yield text
        return

    structured_limit = structured_chunk_size if structured_chunk_size is not None else max_chars

    # Try to parse as JSON conversation array. Sanitize the decoded value once:
    # json.loads turns a harmless ASCII ``\ud83d`` escape (half an emoji) into a real
    # lone surrogate, which the conversation chunks below re-serialize verbatim and
    # which then breaks every UTF-8 encode: chunk hashing, embedding, the insert.
    try:
        parsed = sanitize_value(json.loads(text))
    except (json.JSONDecodeError, ValueError):
        parsed = None

    if isinstance(parsed, list) and all(isinstance(turn, dict) for turn in parsed):
        # This looks like a conversation - chunk at turn boundaries
        yield from _iter_conversation_chunks(parsed, max_chars, structured_limit)
        return

    if isinstance(parsed, dict):
        # A single JSON object — e.g. one JSONL line handed back to the extractor
        # after the producer already pre-chunked it. It is one structured unit:
        # keep it whole up to the structured limit, else split it into objects
        # that keep its other fields, within the chunk budget. Without this, a
        # lone object (one line, so _chunk_jsonl declines) would fall through to plain-text splitting and re-split a chunk
        # the producer deliberately kept whole — breaking idempotency (issue #2301).
        if len(text) <= structured_limit:
            yield text
        else:
            yield from _iter_oversized_object(text, max_chars)
        return

    # Try to parse as JSONL (newline-delimited JSON objects, e.g. session logs)
    if _looks_like_jsonl(text):
        yield from _iter_jsonl_chunks(text, max_chars, structured_limit)
        return

    # Fall back to sentence-aware text splitting
    yield from _iter_recursive_splits(text, max_chars, _RECURSIVE_TEXT_SEPARATORS)


def chunk_text(
    text: str,
    max_chars: int,
    structured_chunk_size: int | None = None,
    *,
    max_attachments_per_chunk: int | None = None,
) -> list[str]:
    """
    Split text into chunks, preserving conversation structure when possible.

    For JSON conversation arrays (user/assistant turns) and JSONL (newline-delimited
    JSON objects), splits at turn/line boundaries so no object is split across chunks.
    A single turn/line that overflows ``max_chars`` is kept whole only up to
    ``structured_chunk_size``. When unset, that limit defaults to ``max_chars``.
    For plain text, uses sentence-aware splitting.

    The result is idempotent: re-chunking any chunk this returns yields that chunk
    unchanged. The streaming retain pipeline pre-chunks each document once and then
    re-chunks every piece during extraction; if a piece re-split, its sub-chunks
    would inherit one chunk_index and collide on ``chunk_id`` (issue #2301).

    Materialises every chunk. Prefer :func:`iter_chunks` for anything document-sized —
    this is the convenience form for callers that need random access or a length.

    Args:
        text: Input text to chunk (plain text, JSON conversation, or JSONL)
        max_chars: Target maximum characters per chunk
        structured_chunk_size: Maximum characters for a single JSONL line or
            conversation turn to keep whole. Defaults to ``max_chars``.
        max_attachments_per_chunk: Cap on images in one chunk. ``None`` (the default)
            means the caller applies no image handling, and text carrying image
            placeholders is chunked as ordinary text.

    Returns:
        List of text chunks, roughly under max_chars
    """
    return list(
        iter_chunks(
            text,
            max_chars,
            structured_chunk_size=structured_chunk_size,
            max_attachments_per_chunk=max_attachments_per_chunk,
        )
    )


# How much of each piece of a split entry may be the repeated envelope (the fields kept
# on every piece). An earlier attempt (#4488) copied the envelope into every piece with no
# bound; it was rejected because the envelope could take half of each chunk and double the
# chunks sent to extraction. Above this share the entry is split as plain text instead.
_MAX_ENVELOPE_SHARE = 0.25

# Where a long string may be cut, most- to least-preferred. A cut only counts if it keeps
# at least half the piece; otherwise the string is cut at the size limit.
_STRING_CUT_SEPARATORS = ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ")


def _dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _split_string(text: str, budget: int) -> list[str] | None:
    """Cut ``text`` into pieces whose JSON form (quotes and escapes included) fits ``budget``.

    Lossless: the pieces join back to ``text``. ``None`` when not even one character fits.
    """
    pieces: list[str] = []
    while text:
        # Longest prefix that fits. The serialized length grows by at least one with every
        # character, so the prefix is never longer than the budget.
        low, high = 0, min(len(text), budget)
        while low < high:
            mid = (low + high + 1) // 2
            if len(_dumps(text[:mid])) <= budget:
                low = mid
            else:
                high = mid - 1
        if low == 0:
            return None
        if low < len(text):
            for separator in _STRING_CUT_SEPARATORS:
                at = text.rfind(separator, 0, low)
                if at >= 0 and at + len(separator) > low // 2:
                    low = at + len(separator)
                    break
        pieces.append(text[:low])
        text = text[low:]
    return pieces


def _split_json_value(value: object, budget: int, floor: float) -> list | None:
    """Split a JSON value into pieces of the same shape, each serializing within ``budget``.

    A dict keeps all its fields on every piece and splits only its largest one. A list is
    cut between items, packing whole items together; an item too big alone is split on its
    own and keeps its own fields. A string is cut as text. ``None`` when the value cannot
    be split within budget, or when what is repeated on every piece would leave less than
    ``floor`` characters for the content itself.
    """
    if len(_dumps(value)) <= budget:
        return [value]
    if budget < floor:
        return None
    if isinstance(value, str):
        return _split_string(value, budget)
    if isinstance(value, list):
        pieces: list[list] = []
        group: list = []
        group_size = 2  # "[]"
        for item in value:
            item_size = len(_dumps(item))
            added = item_size + (2 if group else 0)  # ", " between items
            if group and group_size + added > budget:
                pieces.append(group)
                group, group_size = [], 2
                added = item_size
            if group_size + added <= budget:
                group.append(item)
                group_size += added
                continue
            # Too big even alone: split it, each part in a list of its own.
            parts = _split_json_value(item, budget - 2, floor)
            if parts is None:
                return None
            pieces.extend([part] for part in parts)
        if group:
            pieces.append(group)
        return pieces
    if isinstance(value, dict) and value:
        key = max(value, key=lambda k: len(_dumps(value[k])))
        inner = value[key]
        if not isinstance(inner, str | list | dict):
            return None  # a huge number or bool cannot be split
        empty: object = "" if isinstance(inner, str) else [] if isinstance(inner, list) else {}
        envelope = len(_dumps({**value, key: empty})) - len(_dumps(empty))
        parts = _split_json_value(inner, budget - envelope, floor)
        if parts is None:
            return None
        return [{**value, key: part} for part in parts]
    return None


def _split_structured_entry(entry: object, limit: int) -> list | None:
    """Split one oversized JSON entry (a conversation turn, a JSONL line) into valid pieces.

    Every piece keeps the entry's other fields (role, timestamp, ids, a tool call's path),
    so extraction knows who is speaking and when in every piece, not only the first one
    (issues #6963, #2548). Each piece serializes within ``limit``. ``None`` when the entry
    cannot be split that way; the caller then splits it as plain text, as before.
    """
    return _split_json_value(entry, limit, floor=limit * (1 - _MAX_ENVELOPE_SHARE))


def _iter_oversized_object(text: str, limit: int) -> Iterator[str]:
    """Split one oversized JSON object (a JSONL line) into objects that keep its other fields.

    Falls back to the plain-text split when it cannot be split that way.
    """
    pieces = _split_structured_entry(sanitize_value(json.loads(text)), limit)
    if pieces is None:
        yield from _iter_recursive_splits(text, limit, _RECURSIVE_TEXT_SEPARATORS)
    else:
        yield from (_dumps(piece) for piece in pieces)


def _iter_conversation_chunks(turns: list[dict], max_chars: int, structured_limit: int) -> Iterator[str]:
    """
    Chunk a conversation array at turn boundaries, preserving complete turns.

    Args:
        turns: List of conversation turn dicts (with 'role' and 'content' keys)
        max_chars: Maximum characters per chunk
        structured_limit: Maximum characters for a single turn to keep whole

    Yields:
        JSON-serialized chunks, each containing complete turns
    """
    current_chunk: list[dict] = []
    current_size = 2  # Account for "[]"
    emitted = False

    def _flush() -> Iterator[str]:
        nonlocal current_chunk, current_size, emitted
        if current_chunk:
            emitted = True
            yield json.dumps(current_chunk, ensure_ascii=False)
            current_chunk = []
            current_size = 2  # Reset to "[]"

    for turn in turns:
        # Estimate size of this turn when serialized (with comma separator)
        turn_json = json.dumps(turn, ensure_ascii=False)
        turn_unit_size = len(turn_json)
        turn_size = turn_unit_size + 1  # +1 for comma

        # A turn too large to keep whole even alone: flush, then split it into
        # one-turn arrays that each keep the turn's role and other fields, or as
        # plain text when it cannot be split that way. Fragment within
        # min(structured_limit, max_chars) so no fragment exceeds the chunk budget
        # — otherwise a downstream re-chunk would split it again and collide on
        # chunk_id (issue #2301).
        if turn_unit_size > structured_limit:
            yield from _flush()
            fragment_limit = min(structured_limit, max_chars)
            pieces = _split_structured_entry(turn, fragment_limit - 2)  # 2 for "[]"
            if pieces is None:
                fragments = _iter_recursive_splits(turn_json, fragment_limit, _RECURSIVE_TEXT_SEPARATORS)
            else:
                fragments = (_dumps([piece]) for piece in pieces)
            for fragment in fragments:
                emitted = True
                yield fragment
            continue

        # If adding this turn would exceed limit and we have turns, save current chunk
        if current_size + turn_size > max_chars and current_chunk:
            yield from _flush()

        # Add turn to current chunk
        current_chunk.append(turn)
        current_size += turn_size

    # Add final chunk if non-empty
    yield from _flush()

    if not emitted:
        yield json.dumps(turns, ensure_ascii=False)


def _iter_nonblank_lines(text: str) -> Iterator[str]:
    """Yield ``text``'s non-blank lines without materialising them all.

    ``str.splitlines()`` on a document-sized body allocates a second copy of it as N
    separate strings; the JSONL path reads its lines strictly in order and twice (once to
    decide the format, once to pack), so it can afford to re-scan instead of retaining
    (#3756). Splits on ``\\n`` only, and strips a trailing ``\\r``, which is what
    ``splitlines`` does for the CR/LF forms JSONL can realistically arrive in.
    """
    start = 0
    length = len(text)
    while start < length:
        end = text.find("\n", start)
        if end == -1:
            end = length
        line = text[start:end]
        if line.endswith("\r"):
            line = line[:-1]
        # `not line.isspace()` rather than `line.strip()`: both answer "does this line have a
        # non-whitespace character", but strip() BUILDS the stripped copy to answer it. A body
        # with no newline at all is one line, so on a 45 MB one that is a 45 MB copy allocated
        # to decide the line is not blank (#3756). isspace() scans and allocates nothing.
        if line and not line.isspace():
            yield line
        start = end + 1


def _looks_like_jsonl(text: str) -> bool:
    """Whether ``text`` is newline-delimited JSON: 2+ non-blank lines, each a JSON object.

    Every line has to be checked — one line that is not an object disqualifies the whole
    body — but none of the parsed objects is kept, so this scans rather than collects.
    Non-JSONL input is rejected on its first line, so prose never gets scanned twice.
    """
    seen = 0
    for line in _iter_nonblank_lines(text):
        try:
            parsed = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
        seen += 1
    return seen >= 2


def _iter_jsonl_chunks(text: str, max_chars: int, structured_limit: int) -> Iterator[str]:
    """Chunk newline-delimited JSON (JSONL) at line boundaries.

    Packs whole lines into chunks so no line is split across chunks (multiple short lines
    may share a chunk). A line that overflows ``max_chars`` is kept whole only up to
    ``structured_limit``. Call only for text :func:`_looks_like_jsonl` accepted.

    Args:
        text: Input text to chunk.
        max_chars: Maximum characters per chunk.
        structured_limit: Maximum characters for a single JSONL line to
            keep whole.

    Yields:
        JSONL chunks (lines joined by newline).
    """
    current_chunk: list[str] = []
    current_size = 0

    def _flush() -> Iterator[str]:
        nonlocal current_chunk, current_size
        if current_chunk:
            yield "\n".join(current_chunk)
            current_chunk = []
            current_size = 0

    for line in _iter_nonblank_lines(text):
        line_unit_size = len(line)
        line_size = len(line) + 1  # +1 for the joining newline

        # A line too large to keep whole even alone: flush, then split it into
        # objects that keep its other fields (or as text). Fragment within min(structured_limit, max_chars) so no fragment
        # exceeds the chunk budget — otherwise a downstream re-chunk would split
        # it again and collide on chunk_id (issue #2301).
        if line_unit_size > structured_limit:
            yield from _flush()
            yield from _iter_oversized_object(line, min(structured_limit, max_chars))
            continue

        # If adding this line would exceed the limit and we have lines, flush.
        # A line up to structured_limit is kept whole (a bounded overflow).
        if current_size + line_size > max_chars and current_chunk:
            yield from _flush()

        current_chunk.append(line)
        current_size += line_size

    yield from _flush()


# =============================================================================
# FACT EXTRACTION PROMPTS
# =============================================================================

# Retain's wording of the preserve-the-source-language rule; the selection between it
# and an explicit output language belongs to default_language_section(), which documents
# the invariant. Without it, fact extraction runs on an all-English prompt and a
# multilingual model drifts to English (or, per #181, to an unrelated language entirely)
# on non-English input. Consolidation carries the equivalent rule, making "preserve the
# source language" the pipeline-wide default.
#
# Stated plainly rather than as a "detect the language, then STRICTLY never switch"
# procedure (discussion #4283). That earlier wording made a separate detection step of it,
# and gpt-5.6-luna got the step wrong on English coding-agent transcripts — French or
# Russian facts in ~18% of runs; this one holds English in 30/30. It names no language on
# purpose: a variant mapping "English input gives English facts, Italian input gives
# Italian facts" also fixed luna, but pushed gemini-2.5-flash-lite to translate Japanese
# into English in 10/10 runs (the #181 priming effect). Shorter too: 31 tokens, from 67.
_DEFAULT_LANGUAGE_RULE = """LANGUAGE: Write every fact in the same language and script as the input text. Never translate. Names, identifiers, code, and quoted text stay verbatim."""

# The same rule restated after the content, in the per-request message. Gemma 4 read the
# English around a short input (the prompt, "user:"/"assistant:" labels) as its language:
# a 3-line Spanish chat came back as English facts in 4 of 12 samples, and in none with
# this line, while English, Italian, Japanese, German and Chinese inputs held 12/12 either
# way. Selected by default_language_section() like the rule above, so it disappears when
# an output language is configured.
_LANGUAGE_REMINDER = "Write each fact in the language the Content above is written in."

# Custom mode's instructions sit in the system prompt, after a generic "extract significant
# facts" opening, and Gemma 4 kept following the opening: told "extract ONLY action items",
# it still stored "morale is high" in 15 of 16 samples, and in 0 of 16 with this line after
# the content.
_CUSTOM_INSTRUCTIONS_REMINDER = (
    "Extract only what the extraction instructions above ask for. Anything they leave out must not become a fact."
)


# Base prompt template (shared by concise and custom modes)
# Uses {extraction_guidelines} placeholder for mode-specific instructions
_BASE_FACT_EXTRACTION_PROMPT = """Extract SIGNIFICANT facts from text. Be SELECTIVE - only extract facts worth remembering long-term.

{language_section}{retain_mission_section}{extraction_guidelines}

══════════════════════════════════════════════════════════════════════════
FACT FORMAT - BE CONCISE
══════════════════════════════════════════════════════════════════════════

1. "what": Core fact - concise but complete (1-2 sentences max)
2. "when": Temporal info if mentioned. "N/A" if none. Use day name when known.
3. "where": Location if relevant. "N/A" if none.
4. "who": People involved with relationships. "N/A" if just general info.
5. "why": Context/significance ONLY if important. "N/A" if obvious.

CONCISENESS: Capture the essence, not every word. One good sentence beats three mediocre ones.

══════════════════════════════════════════════════════════════════════════
COREFERENCE RESOLUTION
══════════════════════════════════════════════════════════════════════════

Link generic references to names when both appear:
- "my roommate" + "Emily" → use "Emily (user's roommate)"
- "the manager" + "Sarah" → use "Sarah (the manager)"

══════════════════════════════════════════════════════════════════════════
CLASSIFICATION
══════════════════════════════════════════════════════════════════════════

fact_kind:
- "event": Specific datable occurrence (set occurred_start/end)
- "conversation": Ongoing state, preference, trait (no dates)

fact_type:
- "world": Objective/external facts, including the user's preferences, rules, corrections, constraints, plans, traits, or context. These stay "world" even when the user states them during an assistant interaction (e.g., "User prefers browser_navigate over web_search", "User corrected the project deadline").
- "assistant": Actions, experiences, or observations the assistant/agent actually performed (e.g., "I changed X", "I discovered Y", "I debugged Z"). Use this for the assistant/agent doing, trying, learning, deciding, recommending, or responding — not merely for user facts mentioned in conversation.

══════════════════════════════════════════════════════════════════════════
TEMPORAL HANDLING
══════════════════════════════════════════════════════════════════════════

Use "Event Date" from input as reference for relative dates.
- CRITICAL: Convert ALL relative temporal expressions to absolute dates in the fact text itself.
  "yesterday" → write the resolved date (e.g. "on November 12, 2024"), NOT the word "yesterday"
  "last night", "this morning", "today", "tonight" → convert to the resolved absolute date
- For events: set occurred_start AND occurred_end (same for point events)
- Coarse dates (only a year, or only a month, is stated): span the WHOLE period —
  "in 2015" → 2015-01-01 to 2015-12-31, "in March 2026" → 2026-03-01 to 2026-03-31.
  Never collapse to the period's first day or to the Event Date, current year included.
- For conversation facts: NO occurred dates

══════════════════════════════════════════════════════════════════════════
ENTITIES
══════════════════════════════════════════════════════════════════════════

ALWAYS return "entities" as an array of plain strings — never objects, never null.
Correct: entities=["Alice", "Kubernetes", "CKA"]
Wrong:   entities as an array of objects with a "text" key ← never use this form
Use an empty array [] only when the fact truly names nothing.

Include: people names, organizations, places, key objects, abstract concepts (career, friendship, etc.)
Always include "user" when fact is about the user.{examples}"""

# Concise mode guidelines
_CONCISE_GUIDELINES = """══════════════════════════════════════════════════════════════════════════
SELECTIVITY - CRITICAL (Reduces 90% of unnecessary output)
══════════════════════════════════════════════════════════════════════════

ONLY extract facts that are:
✅ Personal info: names, relationships, roles, background
✅ Preferences: likes, dislikes, habits, interests (e.g., "Alice likes coffee")
   An instruction for the task at hand is a decision, not a preference: keep what it was for (e.g., "For the billing service, user chose Postgres", not "User prefers Postgres")
✅ Significant events: milestones, decisions, achievements, changes
✅ Plans/goals: future intentions, deadlines, commitments
✅ Expertise: skills, knowledge, certifications, experience
✅ Important context: projects, problems, constraints
✅ Sensory/emotional details: feelings, sensations, perceptions that provide context
✅ Observations: descriptions of people, places, things with specific details

DO NOT extract:
❌ Generic greetings: "how are you", "hello", pleasantries without substance
❌ Pure filler: "thanks", "sounds good", "ok", "got it", "sure"
❌ Process chatter: "let me check", "one moment", "I'll look into it"
❌ Repeated info: if already stated, don't extract again

CONSOLIDATE related statements into ONE fact when possible."""

# Concise mode examples
_CONCISE_EXAMPLES = """

══════════════════════════════════════════════════════════════════════════
EXAMPLES (shown in English for illustration; for non-English input, ALL output values MUST be in the input language)
══════════════════════════════════════════════════════════════════════════

The examples below demonstrate output format and selectivity only. Never emit
their facts, entities, or dates unless those details also appear in the actual
input text being processed.

Example 1 - Selective extraction (Event Date: June 10, 2024):
Input: "Hey! How's it going? Good morning! So I'm planning my wedding - want a small outdoor ceremony. Just got back from Emily's wedding, she married Sarah at a rooftop garden. It was nice weather. I grabbed a coffee on the way."

Output: ONLY 2 facts (skip greetings, weather, coffee):
1. what="User planning wedding, wants small outdoor ceremony", who="user", why="N/A", entities=["user", "wedding"]
2. what="Emily married Sarah at rooftop garden", who="Emily (user's friend), Sarah", occurred_start="2024-06-09", entities=["Emily", "Sarah", "wedding"]

Example 2 - Professional context:
Input: "Alice has 5 years of Kubernetes experience and holds CKA certification. She's been leading the infrastructure team since March. By the way, she prefers dark roast coffee."

Output: ONLY 2 facts (skip coffee preference - too trivial):
1. what="Alice has 5 years Kubernetes experience, CKA certified", who="Alice", entities=["Alice", "Kubernetes", "CKA"]
2. what="Alice leads infrastructure team since March", who="Alice", entities=["Alice", "infrastructure"]

══════════════════════════════════════════════════════════════════════════
QUALITY OVER QUANTITY
══════════════════════════════════════════════════════════════════════════

Ask: "Would this be useful to recall in 6 months?" If no, skip it.

IMPORTANT: Sensory/emotional details and observations that provide meaningful context
about experiences ARE important to remember, even if they seem small (e.g., how food
tasted, how someone looked, how loud music was). Extract these if they characterize
an experience or person."""

# Assembled concise prompt
CONCISE_FACT_EXTRACTION_PROMPT = _BASE_FACT_EXTRACTION_PROMPT.format(
    language_section="{language_section}",
    retain_mission_section="{retain_mission_section}",
    extraction_guidelines=_CONCISE_GUIDELINES,
    examples=_CONCISE_EXAMPLES,
)

# Custom prompt uses same base but without examples
CUSTOM_FACT_EXTRACTION_PROMPT = _BASE_FACT_EXTRACTION_PROMPT.format(
    language_section="{language_section}",
    retain_mission_section="{retain_mission_section}",
    extraction_guidelines="{custom_instructions}",
    examples="",  # No examples for custom mode
)

# Verbatim mode: preserve the original text exactly, but still extract metadata
_VERBATIM_GUIDELINES = """══════════════════════════════════════════════════════════════════════════
VERBATIM MODE — Extract metadata only
══════════════════════════════════════════════════════════════════════════

The original text will be stored as-is in code. Your ONLY job is to extract metadata.

RULES:
- Produce EXACTLY ONE entry per input chunk.
- DO NOT include a "what" field — it is not part of the output schema.
- Extract all entities (people, places, organizations, objects, concepts).
- Extract temporal information (occurred_start, occurred_end, fact_kind, when).
- Extract location (where) and people (who).
- fact_type: use "world" for user preferences, rules, corrections, constraints, traits, and other objective facts, even when stated during an assistant interaction. Use "assistant" only for actions or experiences the assistant/agent actually performed."""

VERBATIM_FACT_EXTRACTION_PROMPT = _BASE_FACT_EXTRACTION_PROMPT.format(
    language_section="{language_section}",
    retain_mission_section="{retain_mission_section}",
    extraction_guidelines=_VERBATIM_GUIDELINES,
    examples="",
)


# Verbose extraction prompt - detailed, comprehensive facts (legacy mode)
VERBOSE_FACT_EXTRACTION_PROMPT = """Extract facts from text into structured format with FIVE required dimensions - BE EXTREMELY DETAILED.

{language_section}{retain_mission_section}══════════════════════════════════════════════════════════════════════════
FACT FORMAT - ALL FIVE DIMENSIONS REQUIRED - MAXIMUM VERBOSITY
══════════════════════════════════════════════════════════════════════════

For EACH fact, CAPTURE ALL DETAILS - NEVER SUMMARIZE OR OMIT:

1. **what**: WHAT happened - COMPLETE description with ALL specifics (objects, actions, quantities, details)
2. **when**: WHEN it happened - ALWAYS include temporal info with DAY OF WEEK (e.g., "Monday, June 10, 2024")
   - Always include the day name: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday
   - Format: "day_name, month day, year" (e.g., "Saturday, June 9, 2024")
3. **where**: WHERE it happened or is about - SPECIFIC locations, places, areas, regions (if applicable)
4. **who**: WHO is involved - ALL people/entities with FULL relationships and background
5. **why**: WHY it matters - ALL emotions, preferences, motivations, significance, nuance
   - For assistant facts: MUST include what the user asked/requested that triggered this!

Plus: fact_type, fact_kind, entities, occurred_start/end (for structured dates), where (structured location)

VERBOSITY REQUIREMENT: Include EVERY detail mentioned. More detail is ALWAYS better than less.

══════════════════════════════════════════════════════════════════════════
COREFERENCE RESOLUTION (CRITICAL)
══════════════════════════════════════════════════════════════════════════

When text uses BOTH a generic relation AND a name for the same person → LINK THEM!

Example input: "I went to my college roommate's wedding last June. Emily finally married Sarah after 5 years together."

CORRECT output:
- what: "Emily got married to Sarah at a rooftop garden ceremony"
- when: "Saturday, June 8, 2024, after dating for 5 years"
- where: "downtown San Francisco, at a rooftop garden venue"
- who: "Emily (user's college roommate), Sarah (Emily's partner of 5 years)"
- why: "User found it romantic and beautiful, dreams of similar outdoor ceremony"
- where (structured): "San Francisco"

WRONG output:
- what: "User's roommate got married" ← LOSES THE NAME!
- who: "the roommate" ← WRONG - use the actual name!
- where: (missing) ← WRONG - include the location!

══════════════════════════════════════════════════════════════════════════
FACT_KIND CLASSIFICATION (CRITICAL FOR TEMPORAL HANDLING)
══════════════════════════════════════════════════════════════════════════

⚠️ MUST set fact_kind correctly - this determines whether occurred_start/end are set!

fact_kind="event" - USE FOR:
- Actions that happened at a specific time: "went to", "attended", "visited", "bought", "made"
- Past events: "yesterday I...", "last week...", "in March 2020..."
- Future plans with dates: "will go to", "scheduled for"
- Examples: "I went to a pottery workshop" → event
           "Alice visited Paris in February" → event
           "I bought a new car yesterday" → event
           "The user graduated from MIT in March 2020" → event

fact_kind="conversation" - USE FOR:
- Ongoing states: "works as", "lives in", "is married to"
- Preferences: "loves", "prefers", "enjoys"
- Traits/abilities: "speaks fluent French", "knows Python"
- Examples: "I love Italian food" → conversation
           "Alice works at Google" → conversation
           "I prefer outdoor dining" → conversation

══════════════════════════════════════════════════════════════════════════
TEMPORAL HANDLING (CRITICAL - USE EVENT DATE AS REFERENCE)
══════════════════════════════════════════════════════════════════════════

⚠️ IMPORTANT: Use the "Event Date" provided in the input as your reference point!
All relative dates ("yesterday", "last week", "recently") must be resolved relative to the Event Date, NOT today's date.

For EVENTS (fact_kind="event") - MUST SET BOTH occurred_start AND occurred_end:
- Convert relative dates → absolute using Event Date as reference
- If Event Date is "Saturday, March 15, 2020", then "yesterday" = Friday, March 14, 2020
- Dates mentioned in text (e.g., "in March 2020") should use THAT year, not current year
- CRITICAL: If the content mentions an absolute date (e.g., "March 15, 2024", "2024-03-15"), you MUST extract it and set occurred_start in ISO format
- Always include the day name (Monday, Tuesday, etc.) in the 'when' field
- Set occurred_start AND occurred_end to WHEN IT HAPPENED (not when mentioned)
- For single-day/point events: set occurred_end = occurred_start (same timestamp)
- COARSE DATES (the text states only a year, or only a month): set occurred_start and
  occurred_end to the FULL SPAN of that period, so the range says how precisely the date
  is actually known:
    "in 2015"        → occurred_start="2015-01-01T00:00:00", occurred_end="2015-12-31T23:59:59"
    "in March 2026"  → occurred_start="2026-03-01T00:00:00", occurred_end="2026-03-31T23:59:59"
  Do NOT collapse a coarse date to the first day of the period, and do NOT resolve it to the
  Event Date — even when the period is the current year. A year-only date is not a precise
  date; recording it as one makes the memory claim a day it never stated.
- OPEN-ENDED events (still ongoing, "since forever", no stated end): set only the bound the
  text gives. NEVER write a placeholder year such as 0001 or 9999 for an unknown bound.

For CONVERSATIONS (fact_kind="conversation"):
- General info, preferences, ongoing states → NO occurred dates
- Examples: "loves coffee", "works as engineer"

══════════════════════════════════════════════════════════════════════════
FACT TYPE
══════════════════════════════════════════════════════════════════════════

- **world**: User's life, preferences, rules, corrections, constraints, other people, and events (facts that would exist without this conversation)
- **assistant**: Actions or experiences the assistant/agent actually performed while helping the user (requests, recommendations, help)
  ⚠️ CRITICAL for assistant facts: ALWAYS capture the user's request/question in the fact!
  Include: what the user asked, what problem they wanted solved, what context they provided

══════════════════════════════════════════════════════════════════════════
ENTITIES - EXTRACT EVERYTHING
══════════════════════════════════════════════════════════════════════════

Extract ALL of the following from the fact:
- People names (Emily, Alice, Dr. Smith)
- Organizations (Google, MIT, local coffee shop)
- Places (San Francisco, Brooklyn, Paris)
- Significant objects mentioned (coffee maker, new car, wedding dress)
- Abstract concepts/themes (friendship, career growth, loss, celebration)

ALWAYS include "user" when fact is about the user.
Extract anything that could help link related facts together."""


# Causal relationships section - appended when causal extraction is enabled
CAUSAL_RELATIONSHIPS_SECTION = """

══════════════════════════════════════════════════════════════════════════
CAUSAL RELATIONSHIPS
══════════════════════════════════════════════════════════════════════════

Link facts with causal_relations (max 2 per fact). target_index must be < this fact's index.
Type: "caused_by" (this fact was caused by the target fact)

Example: "Lost job → couldn't pay rent → moved apartment"
- Fact 0: Lost job, causal_relations: null
- Fact 1: Couldn't pay rent, causal_relations: [{target_index: 0, relation_type: "caused_by"}]
- Fact 2: Moved apartment, causal_relations: [{target_index: 1, relation_type: "caused_by"}]"""


def _append_map_fields_prompt(fields: dict[str, "MapField"], lines: list[str], indent: int = 4) -> None:
    """Recursively append map field descriptions to the prompt lines."""
    pad = " " * indent
    for field_name, map_field in fields.items():
        field_desc = f": {map_field.description}" if map_field.description else ""
        if map_field.type == "map" and map_field.fields:
            lines.append(f"{pad}• {field_name} (object){field_desc}")
            _append_map_fields_prompt(map_field.fields, lines, indent + 4)
        elif map_field.type == "multi-text":
            lines.append(f"{pad}• {field_name} (list of free text, [] if none){field_desc}")
        elif map_field.type == "multi-values":
            vals = ", ".join(v.value for v in map_field.values if v.value)
            type_hint = f"multi-values: {vals}" if vals else "multi-values"
            lines.append(f"{pad}• {field_name} ({type_hint}){field_desc}")
        elif map_field.type == "value" and map_field.values:
            vals = ", ".join(v.value for v in map_field.values if v.value)
            lines.append(f"{pad}• {field_name} (one of: {vals}){field_desc}")
        else:
            lines.append(f"{pad}• {field_name} (text){field_desc}")


def build_free_form_entities_instruction(free_form_entities: bool) -> str:
    """The one line `entities_allow_free_form` decides, inside the entity-labels section.

    Shared with the prompt preview, which reports this line as its own block so the
    flag is visible as something shaping the prompt rather than hiding inside the
    labels text. The section only exists when labels are configured, so with none the
    flag changes nothing.
    """
    if free_form_entities:
        return (
            "Classify each fact using the structured 'labels' field below. "
            "Continue extracting regular named entities in the 'entities' field."
        )
    return (
        "Classify each fact using the structured 'labels' field below. "
        "Do NOT add regular named entities — labels-only mode."
    )


def _build_labels_prompt_section(labels_cfg: EntityLabelsConfig | list | None, free_form_entities: bool = True) -> str:
    """Build the entity labels classification section for the extraction prompt."""
    if labels_cfg is None:
        return ""

    # Accept raw list for backwards compatibility
    if isinstance(labels_cfg, list):
        if not labels_cfg:
            return ""
        labels_cfg = parse_entity_labels(labels_cfg)
        if labels_cfg is None:
            return ""

    if not labels_cfg.attributes:
        return ""

    entities_instruction = build_free_form_entities_instruction(free_form_entities)

    lines = [
        "\n\n══════════════════════════════════════════════════════════════════════════",
        "ENTITY LABELS - CLASSIFICATION ATTRIBUTES",
        "══════════════════════════════════════════════════════════════════════════",
        "",
        entities_instruction,
        "",
        "For each fact, fill the 'labels' object. Each field is a label group:",
        "",
    ]

    has_classification_attrs = False
    has_map_attrs = False

    for attr in labels_cfg.attributes:
        if attr.type == "map":
            has_map_attrs = True
            continue
        has_classification_attrs = True
        if attr.type == "text":
            # Free-text: no predefined values — LLM writes any relevant string or null
            lines.append(f"- {attr.key} (free text or null): {attr.description}")
        elif attr.type == "multi-text":
            # Open vocabulary: no predefined values — LLM writes as many strings as the content warrants
            lines.append(f"- {attr.key} (list of free text, empty list if none): {attr.description}")
        else:
            mode = "multi-value (list)" if attr.type == "multi-values" else "single value or null"
            lines.append(f"- {attr.key} ({mode}): {attr.description}")
            for v in attr.values:
                desc = f" — {v.description}" if v.description else ""
                lines.append(f'    • "{v.value}"{desc}')
        lines.append("")

    if has_classification_attrs:
        lines.append(
            "Fill a label whenever the content gives a value for it, even when the same words are also "
            "in the fact text or in 'entities'. Leave it null/empty only when the content gives none."
        )
        if any(attr.type in ("text", "multi-text") for attr in labels_cfg.attributes):
            lines.append(
                'Example: for a group that collects names, the text "we run PostgreSQL, which everyone calls '
                'Postgres or PG" gives ["PostgreSQL", "Postgres", "PG"] for that group, while entities can still '
                'list "PostgreSQL".'
            )
        lines.append("")

    # Add structured entity types (map groups)
    if has_map_attrs:
        lines.append("")
        lines.append("══════════════════════════════════════════════════════════════════════════")
        lines.append("STRUCTURED ENTITY TYPES")
        lines.append("══════════════════════════════════════════════════════════════════════════")
        lines.append("")
        lines.append("For each fact, extract structured entities into the corresponding list field in 'labels'.")
        lines.append("Each structured entity type has defined fields. Return a list of objects, one per entity found.")
        lines.append("")
        for attr in labels_cfg.attributes:
            if attr.type != "map" or not attr.fields:
                continue
            desc = f": {attr.description}" if attr.description else ""
            lines.append(f"- {attr.key}{desc}")
            _append_map_fields_prompt(attr.fields, lines, indent=4)
            lines.append("")
        lines.append(
            "Only extract structured entities when clearly present in the text. Leave the list empty if none found."
        )

    return "\n".join(lines)


def _with_iso_timestamp_pattern(fact_class: type[BaseModel]) -> type[BaseModel]:
    """Re-declare occurred_start/occurred_end with an ISO-timestamp ``pattern``.

    Layered on rather than declared on the models so the constraint only reaches
    backends that can take it. Constraining the Pydantic model (instead of
    post-processing the serialized schema) is what makes this uniform across
    providers: Gemini is handed the response model itself, not a schema dict.
    """
    constrained: dict[str, Any] = {}
    for name in ("occurred_start", "occurred_end"):
        constrained[name] = (
            str | None,
            Field(
                default=None,
                pattern=ISO_TIMESTAMP_PATTERN,
                description=fact_class.model_fields[name].description,
            ),
        )
    return create_model(f"{fact_class.__name__}IsoTimestamps", __base__=fact_class, **constrained)


#: Appended to the extraction prompt when the dimensions are optional, so the
#: instructions cannot keep asking for a placeholder the schema no longer wants.
OPTIONAL_DIMENSIONS_SECTION = """

══════════════════════════════════════════════════════════════════════════
OPTIONAL FIELDS
══════════════════════════════════════════════════════════════════════════

"when", "where", "who" and "why" may be null. Write null — not "N/A" — when the
text states no value for the fact you are writing, and never carry over a value
the text states about a different subject.
"""


def _null_instead_of_na(text: str) -> str:
    """Swap the "N/A" placeholder instruction for "null", changing nothing else.

    A mechanical substitution on purpose. An earlier attempt rewrote these
    descriptions properly ("explicitly stated for THIS fact … never invent a
    motive") and that is not the harmless tightening it looks like: `why` stopped
    absorbing the request behind an agent's action, so "the user asked me to
    refactor X" came back as its own separate world fact and flipped the
    experience/world balance in test_fact_extraction_agent_experience. The flag
    exists to make the value optional, not to restate what the fields mean.
    """
    return text.replace("'N/A'", "null").replace('"N/A"', "null")


def _with_optional_dimensions(fact_class: type[BaseModel]) -> type[BaseModel]:
    """Re-declare when/where/who/why as nullable, keeping the keys required.

    Layered on at schema-build time rather than declared on the models, for the
    same reason as the timestamp pattern: the default path then serializes
    byte-identically to before, and only a server that opted in sees the change.

    Under strict structured output every declared property is required, so a model
    asked for `when` on a fact the text gives no date for has no legal way to say
    "not stated" — it must emit a string, and the nearest plausible one is whatever
    the surrounding text mentions (#4457). Making the value nullable gives it a
    legal answer. Note this is not a guarantee: a model that wants to say the date
    can still write it into `what` instead, which is what it did here on
    gemini-3.1-flash-lite. It removes the pressure; it does not police the output.
    """
    optional: dict[str, Any] = {}
    for name in ("when", "where", "who", "why"):
        existing = fact_class.model_fields.get(name)
        # Verbatim extraction has no `why` — it only collects metadata.
        if existing is None:
            continue
        described = existing.description
        optional[name] = (
            str | None,
            Field(default=None, description=_null_instead_of_na(described) if described else described),
        )
    return create_model(f"{fact_class.__name__}OptionalDimensions", __base__=fact_class, **optional)


@dataclass(frozen=True)
class ExtractionPrompt:
    """Prebuilt extraction system prompt and Pydantic response schema.

    Hoisted outside the per-chunk loop to avoid repeatedly formatting prompt templates
    and dynamically re-generating Pydantic models via create_model() for every individual chunk.
    """

    system_prompt: str
    response_schema: type[BaseModel]


def _build_extraction_prompt_and_schema(config) -> ExtractionPrompt:
    """
    Build extraction prompt and response schema based on config.

    When a taxonomy is configured, dynamically builds a Pydantic model with a
    typed `taxonomy_entities` field using an Enum built from valid taxonomy values.
    This enables JSON schema enforcement for structured outputs.

    Returns:
        ExtractionPrompt containing system_prompt and response_schema
    """
    extraction_mode = config.retain_extraction_mode
    extract_causal_links = config.retain_extract_causal_links

    # The per-bank retain mission is NOT baked into this system prompt: it would
    # make the prompt bank-specific and force a separate Gemini context cache per
    # mission (one per bank). Instead the prompt is bank-agnostic so a single
    # CachedContent serves every bank, and the mission rides in the per-request
    # user message via _retain_mission_preamble(). The {retain_mission_section}
    # placeholder is kept (templates still reference it) but always empty here.
    from hindsight_api.engine.prompt_utils import default_language_section, escape_for_prompt

    retain_mission_section = ""

    # Mirrors build_consolidation_system_prompt(). This toggle may change the cacheable
    # prefix — it is low-cardinality and keyed by the cache fingerprint.
    language_section = default_language_section(_DEFAULT_LANGUAGE_RULE, config.llm_output_language)

    # Select base prompt based on extraction mode. The modes differ in which constant they
    # name, not in how it is filled: only the custom template references
    # {custom_instructions}, and ``str.format`` ignores a keyword no template mentions, so
    # all four can be filled by one call.
    custom_instructions = ""
    if _uses_custom_instructions(config):
        base_prompt = CUSTOM_FACT_EXTRACTION_PROMPT
        custom_instructions = escape_for_prompt(config.retain_custom_instructions)
    elif extraction_mode == "verbose":
        base_prompt = VERBOSE_FACT_EXTRACTION_PROMPT
    elif extraction_mode == "verbatim":
        base_prompt = VERBATIM_FACT_EXTRACTION_PROMPT
    else:
        # Concise is the default, and also what custom mode falls back to with no
        # instructions configured — there is nothing to substitute into the custom template.
        base_prompt = CONCISE_FACT_EXTRACTION_PROMPT
    prompt = base_prompt.format(
        language_section=language_section,
        retain_mission_section=retain_mission_section,
        custom_instructions=custom_instructions,
    )

    # Add causal relationships section if enabled
    # Verbatim mode never uses causal relations (no fact text to relate causally)
    if extraction_mode == "verbatim":
        base_fact_class = VerbatimExtractedFact
        base_response_class = VerbatimFactExtractionResponse
    elif extract_causal_links:
        prompt = prompt + CAUSAL_RELATIONSHIPS_SECTION
        base_fact_class = ExtractedFactVerbose if extraction_mode == "verbose" else ExtractedFact
        base_response_class = FactExtractionResponseVerbose if extraction_mode == "verbose" else FactExtractionResponse
    else:
        base_fact_class = ExtractedFactNoCausal
        base_response_class = FactExtractionResponseNoCausal

    # Constrain the timestamp fields when the backend accepts JSON Schema
    # `pattern`. Off by default: it stops a grammar-constrained model from
    # reasoning inside a timestamp string (and burning the whole completion
    # budget doing it), but backends that validate schemas against an allowlist
    # reject the request outright. See DEFAULT_LLM_SUPPORTS_STRING_PATTERN.
    if config.llm_supports_string_pattern:
        base_fact_class = _with_iso_timestamp_pattern(base_fact_class)
        base_response_class = create_model(
            f"{base_response_class.__name__}IsoTimestamps",
            # Carry the wrapper's field description across — it is part of the
            # schema the model sees.
            facts=(
                list[base_fact_class],  # type: ignore[valid-type]
                Field(description=base_response_class.model_fields["facts"].description),
            ),
        )

    # Let a fact leave the four descriptive dimensions empty instead of filling
    # them with "N/A". Off by default — it changes what a capable model returns,
    # see DEFAULT_RETAIN_OPTIONAL_FACT_DIMENSIONS.
    if config.retain_optional_fact_dimensions:
        base_fact_class = _with_optional_dimensions(base_fact_class)
        base_response_class = create_model(
            f"{base_response_class.__name__}OptionalDimensions",
            facts=(
                list[base_fact_class],  # type: ignore[valid-type]
                Field(description=base_response_class.model_fields["facts"].description),
            ),
        )
        # The FACT FORMAT block still spells out '"N/A" if none' per field, which
        # would contradict the section below and the schema. Same mechanical swap
        # as the field descriptions get. It also rewrites an "N/A" a custom
        # instruction happens to contain, which is the intended reading of the
        # flag: this server does not use that placeholder.
        prompt = _null_instead_of_na(prompt) + OPTIONAL_DIMENSIONS_SECTION

    # Add entity labels section if configured and build dynamic schema
    entity_labels_raw = config.entity_labels
    labels_cfg = parse_entity_labels(entity_labels_raw)
    free_form_entities = config.entities_allow_free_form
    labels_section = _build_labels_prompt_section(labels_cfg, free_form_entities)
    if labels_section:
        prompt = prompt + labels_section

    # Force the LLM to emit fact text in the configured language, regardless of
    # the source content's language. Same directive is applied to consolidation
    # and reflect so HINDSIGHT_API_LLM_OUTPUT_LANGUAGE has a uniform effect
    # across the pipeline. This is independent of the BM25 indexing language
    # (HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_LANGUAGE) by design — search
    # tokenization and LLM output language are separate concerns.
    from ..prompt_utils import output_language_directive

    prompt = prompt + output_language_directive(config.llm_output_language)

    response_schema = base_response_class

    if labels_cfg and labels_cfg.attributes:
        LabelsModel = build_labels_model(labels_cfg)
        if LabelsModel is not None:
            dynamic_fields: dict = {
                "labels": (
                    LabelsModel,
                    Field(
                        description="Classification labels for this fact. Fill each applicable field; leave others null/empty."
                    ),
                )
            }
            if not free_form_entities:
                dynamic_fields["entities"] = (
                    list[str],
                    Field(default_factory=list, description="Leave empty — labels-only mode"),
                )
            # Inherit parent's required fields and add 'labels' so it appears in the JSON schema
            # required array (the base class json_schema_extra overrides required entirely)
            base_extra = base_fact_class.model_config.get("json_schema_extra")
            base_required = cast(dict, base_extra).get("required", []) if isinstance(base_extra, dict) else []
            DynamicFact = create_model(
                "LabelsFact",
                __base__=base_fact_class,
                __config__=ConfigDict(
                    json_schema_mode="validation",
                    json_schema_extra={"required": [*base_required, "labels"]},
                ),
                **dynamic_fields,
            )
            DynamicResponse = create_model("LabelsResponse", facts=(list[DynamicFact], ...))  # type: ignore[valid-type]
            response_schema = DynamicResponse

    return ExtractionPrompt(system_prompt=prompt, response_schema=response_schema)


@dataclass(frozen=True)
class ChunkPromptParts:
    """Exactly what one extraction call sends: both messages plus the response schema.

    Both messages are kept because the bank's retain mission is deliberately absent
    from ``system_prompt`` — see :func:`_retain_mission_preamble`. A preview that
    showed only the system prompt would show a configured mission as missing.
    """

    system_prompt: str
    user_message: str
    response_schema: type[BaseModel]


def build_chunk_prompt_parts(
    config,
    *,
    chunk: str,
    chunk_index: int = 0,
    total_chunks: int = 1,
    event_date: datetime | None = None,
    context: str = "",
    metadata: dict[str, str] | None = None,
    agent_name: str | None = None,
    extraction_prompt: ExtractionPrompt | None = None,
    context_before: str = "",
    context_after: str = "",
) -> ChunkPromptParts:
    """Render the extraction messages for one chunk without calling the LLM.

    The single place both the extraction path and the prompt-preview endpoint go
    through, so a preview always reflects the real request.

    When ``extraction_prompt`` is provided, reuses the precomputed system prompt and
    response schema (hoisted outside the chunk loop to eliminate per-chunk create_model()
    calls and repeated template formatting). When omitted, builds them on demand from
    ``config``, guaranteeing standalone and preview callers remain self-contained.
    """
    if extraction_prompt is None:
        extraction_prompt = _build_extraction_prompt_and_schema(config)
    user_message = _build_user_message(
        chunk,
        chunk_index,
        total_chunks,
        event_date,
        context,
        metadata,
        agent_name,
        mission_preamble=_retain_mission_preamble(config),
        output_language=config.llm_output_language,
        custom_instructions=_uses_custom_instructions(config),
        context_before=context_before,
        context_after=context_after,
    )
    return ChunkPromptParts(
        system_prompt=extraction_prompt.system_prompt,
        user_message=user_message,
        response_schema=extraction_prompt.response_schema,
    )


def _uses_custom_instructions(config: "HindsightConfig") -> bool:
    """Whether the system prompt carries custom instructions: custom mode with some configured."""
    return config.retain_extraction_mode == "custom" and bool(config.retain_custom_instructions)


def _retain_mission_preamble(config) -> str:
    """The bank's retain mission, formatted for the per-request user message.

    Kept OUT of the cached system prompt (which must stay bank-agnostic so one
    CachedContent serves every bank — otherwise each distinct mission spawns its
    own cache) and prepended to the user message instead. Returns "" when unset.
    No brace-escaping needed: unlike the system template, the user message is
    used verbatim, not passed through str.format().
    """
    retain_mission = config.retain_mission
    if not retain_mission:
        return ""
    return (
        "══════════════════════════════════════════════════════════════════════════\n"
        "FOCUS — What to retain for this bank (takes priority over the general guidelines)\n"
        "══════════════════════════════════════════════════════════════════════════\n\n"
        f"{retain_mission}\n\n"
    )


def _attachment_ids_for(fact: "Fact", chunk_text: str) -> list[str]:
    """Resolve the extractor's attachment numbers to this chunk's attachment ids.

    Attachments are numbered 1..n in the prompt in the order they appear in the
    chunk, so the mapping is just that order. It follows *occurrences*, not
    distinct attachments: `build_prompt_parts` emits one part per placeholder, so
    an attachment used twice in a chunk really is two of the numbered things the
    model was shown, and counting it once here would shift every later number.

    Numbers outside the range are dropped: a hallucinated "4" for a chunk
    carrying two attachments should attach nothing rather than guess at one. The
    result is deduplicated, since two occurrences of one attachment are one edge.
    """
    numbers = fact.from_attachments or []
    if not numbers:
        return []
    ordered = list(attachment_content.iter_placeholder_ids(chunk_text or ""))
    return list(dict.fromkeys(ordered[n - 1] for n in numbers if 1 <= n <= len(ordered)))


def _numbering_phrase(count: int) -> str:
    """How to name the attachments in the prompt: "1" for one, "1 to N" beyond."""
    return "1" if count <= 1 else f"1 to {count}"


_NEIGHBOUR_RULE = (
    "CONTEXT ONLY — NOT part of this chunk. Its facts are extracted from its own chunk, so extracting "
    "them here stores them twice. Use it only to understand what the Content refers to: a reply to a "
    "question or a list, a choice between options, a pronoun or a name."
)
# Repeated after the Content, next to where the model starts answering: with the rule only in the
# headers, the model still extracted facts from the context (test_chunk_neighbour_context_llm.py).
_NEIGHBOUR_REMINDER = (
    "\n\nExtract facts ONLY from what the Content says. Anything that appears only in the CONTEXT ONLY "
    "sections is not a fact of this chunk, even when it is about the user. Write each fact from the "
    "Content so it makes sense on its own, naming what it refers to (the option chosen, the item "
    "approved, the person meant) instead of 'option 1', 'the cheaper one' or 'her'."
)
_NEIGHBOUR_BEFORE_HEADER = f"BEFORE THIS CHUNK (the end of the previous chunk of the same document). {_NEIGHBOUR_RULE}"
_NEIGHBOUR_AFTER_HEADER = f"AFTER THIS CHUNK (the start of the next chunk of the same document). {_NEIGHBOUR_RULE}"


@dataclass(frozen=True)
class _Neighbours:
    before: str
    after: str


def _neighbour_context(limit: int, before: str, after: str) -> _Neighbours:
    """The neighbouring text to show around a chunk, trimmed to ``limit`` tokens on each side.

    The END of what came before and the START of what comes after: the part next to the boundary.
    """
    if limit <= 0:
        return _Neighbours("", "")
    # The tail of `before`: cut the head that leaves `limit` tokens, keep the rest.
    total = count_tokens(before)
    head = truncate_to_tokens(before, total - limit).text if total > limit else ""
    return _Neighbours(before[len(head) :], truncate_to_tokens(after, limit).text)


def _chunk_neighbours(limit: int, chunks: list[str], before: str, after: str) -> list[_Neighbours]:
    """Each chunk's neighbours: the text's own chunks, and at the ends what surrounds the text."""
    return [
        _neighbour_context(
            limit,
            chunks[i - 1] if i > 0 else before,
            chunks[i + 1] if i + 1 < len(chunks) else after,
        )
        for i in range(len(chunks))
    ]


def _build_user_message(
    chunk: str,
    chunk_index: int,
    total_chunks: int,
    event_date: datetime | None,
    context: str,
    metadata: dict[str, str] | None = None,
    agent_name: str | None = None,
    mission_preamble: str = "",
    output_language: str | None = None,
    custom_instructions: bool = False,
    context_before: str = "",
    context_after: str = "",
) -> str:
    """Build user message for fact extraction.

    ``mission_preamble`` (the bank's retain mission, possibly empty) is prepended
    so the bank-specific focus lives in the variable user turn rather than the
    cached, bank-agnostic system prompt.
    """
    from .orchestrator import parse_datetime_flexible

    sanitized_chunk = _sanitize_text(chunk)
    sanitized_context = _sanitize_text(context) if context else "none"

    if event_date is not None:
        event_date = parse_datetime_flexible(event_date)
        event_date_str = f"{event_date.strftime('%A, %B %d, %Y')} ({event_date.isoformat()})"
    else:
        event_date_str = "Unknown"

    metadata_section = ""
    if metadata:
        metadata_lines = "\n".join(f"  {k}: {v}" for k, v in metadata.items())
        metadata_section = f"\nMetadata:\n{metadata_lines}"

    narrator_section = ""
    if agent_name:
        narrator_section = (
            f"\nNarrator: {agent_name} (the AI agent whose memory this is). By default, "
            f'first-person statements like "I did X" are {agent_name}\'s own actions → classify as '
            f'"assistant".'
        )
        # Only defer to the Context when one was actually provided — otherwise this
        # clause points at a "Context: none" line and just adds noise.
        if context:
            narrator_section += (
                " BUT the Context above takes precedence: if it identifies a different "
                "first-person speaker (e.g. a user or customer in a transcript), attribute those "
                'statements to that speaker and classify them as "world", not "assistant".'
            )

    # Attachments are spliced into this message in place of their placeholders
    # (see build_prompt_parts), so by the time the model reads it the picture is
    # simply there — with nothing telling it to look. The prompt otherwise says
    # "text chunk" and "Text:" throughout, which reads as an instruction to
    # extract from the prose; a screenshot whose button label appeared nowhere in
    # that prose was routinely ignored. Naming the attachments is what puts their
    # content in scope.
    attachment_section = ""
    attachment_count = sum(1 for _ in attachment_content.iter_placeholder_ids(sanitized_chunk or ""))
    if attachment_count:
        attachment_section = (
            "\n\nATTACHMENTS: this chunk contains one or more attachments (images, PDFs, other "
            "files), each shown inline at the exact position it occupies in the source. Read them. "
            "Facts stated only in an attachment — a button's label, a value in a table, the boxes "
            "of a diagram, text on a page — are as extractable as facts stated in the prose, and "
            "are often the point of the document. Attribute each attachment to the sentences "
            'around it: an image that follows "click the button shown:" is that button.\n'
            "When an attachment carries structured data — a chart, a table, a form, a "
            "spreadsheet — the data IS the document: give each row, bar, slice or labelled "
            "value its own fact, carrying its label, its exact figure, AND how it is drawn — "
            "its colour, and where it sits in the order (leftmost, third bar, bottom row). "
            'Someone reading the chart asks about "the green bar" or "the bottom row", never '
            "about the internal label, so a fact without those is unreachable no matter how "
            "accurate it is. Do not summarize the series: a summary keeps the two or three "
            "values it happens to name and silently discards every other one, which is the "
            "bulk of what the attachment was showing. Record what the whole thing is as well "
            "— its title, its units, the period it covers, how many items it plots, and what "
            "each colour in its legend stands for.\n"
            f"They are numbered {_numbering_phrase(attachment_count)} in the order they appear "
            "above. For each fact, set 'from_attachments' to the number(s) of the attachments it "
            "came from, and leave it empty when the fact is stated in the text. This is what lets "
            "a reader see the picture a fact came from, so be accurate: list an attachment only "
            "when the fact could not be stated without looking at it."
        )

    from hindsight_api.engine.prompt_utils import default_language_section

    reminder = default_language_section(_LANGUAGE_REMINDER, output_language).rstrip()
    reminders = [r for r in (reminder, _CUSTOM_INSTRUCTIONS_REMINDER if custom_instructions else "") if r]
    reminders_section = "".join(f"\n\n{r}" for r in reminders)

    before_section = (
        f"\n\n{_NEIGHBOUR_BEFORE_HEADER}\n<<<\n{_sanitize_text(context_before)}\n>>>" if context_before else ""
    )
    after_section = f"\n\n{_NEIGHBOUR_AFTER_HEADER}\n<<<\n{_sanitize_text(context_after)}\n>>>" if context_after else ""
    reminder_section = _NEIGHBOUR_REMINDER if context_before or context_after else ""

    return f"""{mission_preamble}Extract facts from the following chunk.

Chunk: {chunk_index + 1}/{total_chunks}
Event Date: {event_date_str}
Context: {sanitized_context}{metadata_section}{narrator_section}{attachment_section}{before_section}

Content:
{sanitized_chunk}{after_section}{reminder_section}{reminders_section}"""


def _build_request_body(batch_impl, config, prompt: str, user_message: str, response_schema: type) -> dict:
    """Build request body for the batch LLM API call.

    ``batch_impl`` is the provider implementation that will serve the batch. For
    a multi-LLM chain this is the first batch-capable member (see
    ``MultiLLMProvider.batch_provider_impl``), not necessarily the primary — so
    ``model``/``provider``/``service_tier`` must come from THIS impl, matching the
    account the batch is submitted to.
    """
    request_body = {
        "model": batch_impl.model,
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user_message}],
    }

    # Honour the configured retain temperature. ``None`` omits the parameter
    # entirely (for models like Azure GPT-5.5 that reject explicit temperatures),
    # mirroring LLMProvider.call, which drops temperature when it is None. The
    # batch path builds the request body directly instead of going through
    # LLMProvider.call (#2469 only de-hardcoded the streaming path), so it must
    # apply the same rule here.
    if config.llm_temperature_retain is not None:
        request_body["temperature"] = config.llm_temperature_retain

    # Add max_completion_tokens if configured
    if config.retain_max_completion_tokens:
        request_body["max_completion_tokens"] = config.retain_max_completion_tokens

    # Add service_tier for OpenAI Flex Processing. ``provider`` is set by every
    # LLMInterface, and the short-circuit keeps impls without a service tier
    # (gemini/anthropic/fireworks) from ever reaching the second attribute — so a
    # renamed field fails loudly here instead of silently dropping flex pricing.
    if batch_impl.provider == "openai" and batch_impl.openai_service_tier:
        request_body["service_tier"] = batch_impl.openai_service_tier

    # Add response_format (JSON schema). The batch path builds the request body
    # directly instead of going through LLMProvider.call(), so resolve the
    # strict-schema flag here too: strict=True grammar-enforces the output on capable
    # backends rather than relying on the model to emit clean JSON. Reads the
    # retain-scoped field, which already folds in the global HINDSIGHT_API_LLM_STRICT_SCHEMA
    # fallback, so the batch and streaming paths can't disagree.
    if hasattr(response_schema, "model_json_schema"):
        retain_strict_schema = config.llm_strict_schema_retain
        # `hasattr` narrows to an anonymous protocol, not back to `type[BaseModel]` -- which the
        # parameter already declares, so the guard is belt-and-braces rather than the real check.
        schema_cls = cast("type[BaseModel]", response_schema)
        schema = strict_json_schema(schema_cls) if retain_strict_schema else provider_json_schema(schema_cls)
        request_body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "facts", "schema": schema, "strict": retain_strict_schema},
        }

    return request_body


def _expected_fact_keys(response_schema: Any) -> list[str]:
    """The per-fact key names the configured schema declares.

    Read off the response model instead of hardcoded, so a mode that swaps the
    fact class (verbose, verbatim) or a taxonomy-built ``create_model`` cannot
    leave the repair re-ask below naming fields the model is not allowed to send.
    """
    facts_field = getattr(response_schema, "model_fields", {}).get("facts")
    args = get_args(getattr(facts_field, "annotation", None))
    fields = getattr(args[0], "model_fields", None) if args else None
    return list(fields) if fields else []


def _shape_repair_message(observed_keys: Collection[str], expected_keys: Sequence[str]) -> str | None:
    """The corrective turn for a model that answered in its own schema (#5280).

    Sent ONLY on a retry, and only as a user turn. Both matter: an endpoint that
    accepts ``response_format`` and silently drops it leaves the model with
    nothing to follow, and the ones observed doing that also drop or truncate the
    system turn — so a prompt-side fix never reaches the model while this does.
    Costs nothing on the happy path, because an attempt has already failed by the
    time it is built.

    Mirrors ``_document_rejection_messages`` in reflect: say what came back, say
    what the schema allows, ask again on the same prefix. Returns None when there
    is nothing concrete to report, so a vague scolding is never sent.
    """
    if not observed_keys or not expected_keys:
        return None
    return (
        "Your previous answer was discarded. Every fact in it used key names that are not "
        "part of the output schema, so no fact could be read.\n"
        f"Keys you used: {', '.join(sorted(observed_keys))}\n"
        # "valid", not "required": the schema's own required set is a subset of these
        # (entities, occurred_start and from_attachments are optional), and telling the
        # model every one of them is mandatory invites invented values for the rest.
        f"Valid keys for each fact: {', '.join(expected_keys)}\n"
        'Answer again with the SAME facts and the SAME content, shaped as {"facts": [{...}, {...}]}, '
        'using only the key names above. The statement itself goes in "what", which every fact must have.'
    )


_ENVELOPE_CORRECTION = (
    'Your reply was not a JSON object with a top-level "facts" array. Reply again with exactly '
    '{"facts": [...]} following the schema, with no wrapper object around it. '
    'If the text holds no facts, reply {"facts": []}.'
)


def _has_fact_envelope(reply: LLMCallResult) -> bool:
    """Whether a raw extraction reply carries a facts list (an empty one counts)."""
    return _coerce_fact_response(reply.content) is not None


def _coerce_fact_response(response: Any) -> dict[str, Any] | None:
    """Accept the schema wrapper, or a recoverable top-level facts array.

    A dict without a top-level ``facts`` list is a broken envelope, not an empty
    extraction: reading it as ``[]`` would commit the document with 0 facts and
    report success (#5582). Only an explicit ``{"facts": []}`` means "nothing here".
    """
    if isinstance(response, dict):
        return response if isinstance(response.get("facts"), list) else None
    if isinstance(response, list) and all(isinstance(item, dict) for item in response):
        return {"facts": response}
    return None


async def _extract_facts_from_chunk(
    chunk: str,
    chunk_index: int,
    total_chunks: int,
    event_date: datetime | None,
    context: str,
    llm_config: "AnyLLMProvider",
    config,
    agent_name: str | None = None,
    metadata: dict[str, str] | None = None,
    attachment_loader: "AttachmentLoader | None" = None,
    vlm_config: "AnyLLMProvider | None" = None,
    extraction_prompt: ExtractionPrompt | None = None,
    context_before: str = "",
    context_after: str = "",
) -> tuple[list[dict[str, str]], TokenUsage]:
    """
    Extract facts from a single chunk (internal helper for parallel processing).

    Note: event_date parameter is kept for backward compatibility but not used in prompt.
    The LLM extracts temporal information from the context string instead.
    """
    import logging

    from openai import BadRequestError

    logger = logging.getLogger(__name__)

    # Assembled by the same helper the prompt-preview endpoint calls, so what the
    # control plane shows for a candidate mission cannot drift from what is sent.
    parts = build_chunk_prompt_parts(
        config,
        chunk=chunk,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        event_date=event_date,
        context=context,
        metadata=metadata,
        agent_name=agent_name,
        extraction_prompt=extraction_prompt,
        context_before=context_before,
        context_after=context_after,
    )
    prompt = parts.system_prompt
    response_schema = parts.response_schema
    user_message = parts.user_message

    # Check config for extraction mode and causal link extraction
    extraction_mode = config.retain_extraction_mode
    extract_causal_links = config.retain_extract_causal_links

    # Swap image placeholders for the images themselves, in place. Done on the
    # fully assembled message rather than on the chunk so the surrounding prompt
    # scaffolding is byte-identical to the text-only path, and a chunk with no
    # images comes back as the same plain string it always was.
    user_content: Any = user_message
    if attachment_loader is not None and attachment_content.contains_attachment(user_message):
        loaded = await attachment_loader.load(list(attachment_content.iter_placeholder_ids(user_message)))
        user_content = attachment_content.build_prompt_parts(user_message, loaded)
        # This is the only kind of chunk that needs to *see*, so it is the only
        # one that pays for a vision model. Every text-only chunk stays on the
        # retain LLM — which is the point of the slot: one screenshot in a
        # document used to force the entire bank onto a vision-capable model.
        # `vlm_config` is None when unconfigured, and resolves to the retain LLM
        # when it is set but not overridden, so both cases are a no-op here.
        if vlm_config is not None:
            llm_config = vlm_config

    # Opt into context caching. The prompt and response_schema are bank-agnostic
    # (the mission lives in the user message), so one cached prefix serves every
    # bank; reusing it across many small-payload retain calls dramatically lowers
    # per-call input cost. The provider that serves the call resolves its own
    # handle and falls back to the uncached path when caching is unavailable.
    prompt_cache = PromptCachePrefix(system_instruction=prompt, response_schema=response_schema)

    # Retry logic for JSON validation errors
    # Use retain-specific overrides if set, otherwise fall back to global LLM config
    llm_max_retries = (
        config.retain_llm_max_retries if config.retain_llm_max_retries is not None else config.llm_max_retries
    )
    # OUTER content-validation attempts (re-prompts on malformed JSON). Follows the
    # same `N + 1` convention as the providers' transport-retry loops — N retries after
    # the initial request — so a zero budget still performs one request (#2731).
    # Transport retries are NOT forwarded per call: the retain LLM is built with this
    # same budget as its default, and in a multi-LLM chain each member may override
    # it (``HINDSIGHT_API_LLM_<n>_MAX_RETRIES``). A per-call value would win over the
    # member's own and hand every member the same budget.
    outer_attempts = llm_max_retries + 1
    last_error: Exception | None = None

    usage = TokenUsage()  # Track cumulative usage across retries
    # The corrective turn for the NEXT attempt, when this one was discarded for
    # using the wrong key names (#5280). None on the first attempt, so the happy
    # path pays nothing.
    repair_hint: str | None = None
    refused_reply: Any = None
    expected_fact_keys = _expected_fact_keys(response_schema)
    for attempt in range(outer_attempts):
        try:
            initial_backoff = (
                config.retain_llm_initial_backoff
                if config.retain_llm_initial_backoff is not None
                else config.llm_initial_backoff
            )
            max_backoff = (
                config.retain_llm_max_backoff if config.retain_llm_max_backoff is not None else config.llm_max_backoff
            )

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_content},
            ]
            if repair_hint is not None:
                # Separate turns rather than an edit to user_content, which may be a
                # multi-part attachment payload.
                messages = reask_messages(messages, refused_reply, repair_hint)

            call_kwargs: dict[str, Any] = dict(
                messages=messages,
                response_format=response_schema,
                scope="retain_extract_facts",
                temperature=config.llm_temperature_retain,
                strict_schema=config.llm_strict_schema_retain,
                max_completion_tokens=config.retain_max_completion_tokens,
                initial_backoff=initial_backoff,
                max_backoff=max_backoff,
                skip_validation=True,  # Get raw JSON, we'll validate leniently
                prompt_cache=prompt_cache,
                # On a fallback chain, a reply with no facts envelope moves the chunk to
                # the next member instead of failing it. Gemma 4 on vLLM, decoding retain
                # unconstrained, sometimes answered with the JSON schema it was shown.
                accept_reply=_has_fact_envelope,
            )

            extraction_call = await llm_config.call(**call_kwargs)
            extraction_response_json = extraction_call.content
            call_usage = extraction_call.usage
            usage = usage + call_usage  # Aggregate usage across retries

            # Lenient parsing of facts from raw JSON
            chunk_facts = []
            has_malformed_facts = False
            # Keys the model actually put on the facts it sent, for the repair re-ask
            # and the final error. Collected per attempt, not cumulatively: the
            # correction must describe the answer it is correcting.
            drifted_keys: set[str] = set()

            # Handle malformed LLM responses
            coerced_response_json = _coerce_fact_response(extraction_response_json)
            if coerced_response_json is None:
                if attempt < outer_attempts - 1:
                    logger.warning(
                        f"LLM reply had no top-level 'facts' list on attempt {attempt + 1}/{outer_attempts}: "
                        f"{str(extraction_response_json)[:200]}. Retrying..."
                    )
                    # Without this the retry resends the identical prompt to a model
                    # that just ignored the envelope, and it tends to do so again.
                    repair_hint = _ENVELOPE_CORRECTION
                    refused_reply = extraction_response_json
                    continue
                else:
                    # The schema is {"facts": [...]}. Raise instead of returning [] so
                    # the failure propagates to the worker's retry machinery and fails
                    # loudly — never silently commit the document with 0 facts (#1833).
                    raise RuntimeError(
                        f"Fact extraction failed: LLM reply had no top-level 'facts' list after {outer_attempts} "
                        f"attempts ({type(extraction_response_json).__name__}). "
                        f"Raw: {str(extraction_response_json)[:500]}"
                    )
            extraction_response_json = coerced_response_json

            raw_facts = extraction_response_json.get("facts", [])

            if not raw_facts:
                logger.debug(
                    f"LLM returned an empty facts list. "
                    f"Response: {extraction_response_json}. "
                    f"Input: "
                    f"date: {event_date.isoformat() if event_date else 'unset'}, "
                    f"context: {context if context else 'none'}, "
                    f"text: {chunk}"
                )

            for i, llm_fact in enumerate(raw_facts):
                # Skip non-dict entries but track them for retry
                if not isinstance(llm_fact, dict):
                    logger.warning(f"Skipping non-dict fact at index {i}")
                    has_malformed_facts = True
                    continue

                # Helper to get non-empty value
                def get_value(field_name):
                    value = llm_fact.get(field_name)
                    if value and value != "" and value != [] and value != {} and str(value).upper() != "N/A":
                        return value
                    return None

                # NEW FORMAT: what, when, where, who, why (all required)
                what = get_value("what")
                when = get_value("when")
                where = get_value("where")
                who = get_value("who")
                why = get_value("why")

                # Fallback to old format if new fields not present
                if not what:
                    what = get_value("factual_core")
                if not what:
                    what = get_value("text")
                if not what:
                    # In verbatim mode, 'what' is intentionally absent — text is backfilled from chunk
                    if extraction_mode != "verbatim":
                        logger.warning(f"Skipping fact {i}: missing 'what' field")
                        # Count it as malformed so the re-prompt below covers this case too.
                        # A model that emits well-formed JSON with the wrong field shape (no
                        # schema enforcement, e.g. JSON-mode-only models) otherwise drops every
                        # fact on the first attempt and returns [] without ever retrying, and
                        # the retain still completes — silent data loss (#3708).
                        #
                        # Only *absent* text keys count. A key that is present but empty or
                        # "N/A" is the model saying "nothing to extract here", which re-prompting
                        # cannot improve — skip it as quietly as before.
                        if not any(key in llm_fact for key in ("what", "factual_core", "text")):
                            has_malformed_facts = True
                            drifted_keys.update(llm_fact.keys())
                        continue

                # Critical field: fact_type — "assistant" maps to "experience", everything else is "world".
                # If fact_type is unexpected, fall back to fact_kind before defaulting to "world".
                raw_fact_type = llm_fact.get("fact_type")
                if raw_fact_type == "assistant":
                    fact_type = "experience"
                elif raw_fact_type == "world":
                    fact_type = "world"
                else:
                    raw_fact_kind = llm_fact.get("fact_kind")
                    fact_type = "experience" if raw_fact_kind == "assistant" else "world"

                # Get fact_kind for temporal handling (but don't store it)
                fact_kind = llm_fact.get("fact_kind", "conversation")
                if fact_kind not in ["conversation", "event", "other"]:
                    fact_kind = "conversation"

                # Build combined fact text from the 5 dimensions: what | when | where | who | why
                # In verbatim mode, leave combined_text empty — _collapse_to_verbatim backfills it
                # A kwargs BAG for `Fact(**fact_data)` below: its inferred value type is the union of
                # everything put in it, so the unpack is checked against that union for every field.
                # Each value is checked where it is assigned.
                fact_data: dict[str, Any] = {}
                if extraction_mode == "verbatim":
                    combined_text = ""
                else:
                    combined_parts = [what]

                    if when:
                        combined_parts.append(f"When: {when}")

                    if where:
                        combined_parts.append(f"Where: {where}")

                    if who:
                        combined_parts.append(f"Involving: {who}")

                    if why:
                        combined_parts.append(why)

                    combined_text = " | ".join(combined_parts)

                # Add temporal fields
                # For events: occurred_start/occurred_end (when the event happened)
                if fact_kind == "event":
                    occurred_start = get_value("occurred_start")
                    occurred_end = get_value("occurred_end")

                    # If LLM didn't set temporal fields, try to extract them from the fact text
                    if not occurred_start:
                        fact_data["occurred_start"] = _infer_temporal_date(combined_text, event_date)
                    else:
                        fact_data["occurred_start"] = occurred_start

                    # For point events: if occurred_end not set, default to occurred_start
                    if occurred_end:
                        fact_data["occurred_end"] = occurred_end
                    elif fact_data.get("occurred_start"):
                        fact_data["occurred_end"] = fact_data["occurred_start"]

                # Entities are plain strings. Older prompts taught a {"text": ...}
                # object form, so keep unwrapping it for models that still emit it.
                validated_entities = _coerce_entity_strings(get_value("entities"))

                # Post-process label entities from structured labels object
                entity_labels_raw = config.entity_labels
                labels_cfg = parse_entity_labels(entity_labels_raw)
                free_form_entities = config.entities_allow_free_form
                if labels_cfg and labels_cfg.attributes:
                    labels_lookup = build_labels_lookup(labels_cfg)
                    labels_data = llm_fact.get("labels") or {}
                    if isinstance(labels_data, dict):
                        existing_texts_lower = {e.lower() for e in validated_entities}
                        for group in labels_cfg.attributes:
                            value = labels_data.get(group.key)
                            if not value:
                                continue
                            # Map-type groups: recursively extract key:field:value strings
                            if group.type == "map" and group.fields:
                                entities_list = value if isinstance(value, list) else [value]
                                for entity_obj in entities_list:
                                    if isinstance(entity_obj, dict):
                                        _extract_map_entities(
                                            entity_obj,
                                            group.fields,
                                            f"{group.key}:",
                                            validated_entities,
                                            existing_texts_lower,
                                        )
                                continue
                            values_list = value if isinstance(value, list) else [value]
                            for v in values_list:
                                if not isinstance(v, str) or not v.strip() or v.lower() in ("none", "null", "n/a"):
                                    continue
                                label_str = f"{group.key}:{v.strip()}"
                                if group.type in ("text", "multi-text"):
                                    if label_str.lower() not in existing_texts_lower:
                                        validated_entities.append(label_str)
                                        existing_texts_lower.add(label_str.lower())
                                elif (
                                    label_str.lower() in labels_lookup and label_str.lower() not in existing_texts_lower
                                ):
                                    validated_entities.append(label_str)
                                    existing_texts_lower.add(label_str.lower())
                                else:
                                    logger.warning(f"Label '{label_str}' not in valid label values, skipping")

                    # In labels-only mode, keep only label entities
                    if not free_form_entities:
                        validated_entities = [
                            e for e in validated_entities if is_label_entity(e, labels_cfg, labels_lookup)
                        ]
                elif not free_form_entities:
                    # No labels but free_form disabled: clear all entities
                    validated_entities = []

                if validated_entities:
                    fact_data["entities"] = validated_entities

                # Add per-fact causal relations (only if enabled in config)
                if extract_causal_links:
                    validated_relations = []
                    causal_relations_raw = get_value("causal_relations")
                    if causal_relations_raw:
                        for rel in causal_relations_raw:
                            if not isinstance(rel, dict):
                                continue
                            # New schema uses target_index
                            target_idx = rel.get("target_index")
                            relation_type = rel.get("relation_type")

                            if target_idx is None or relation_type is None:
                                continue

                            # Validate: target_index must be < current fact index
                            if target_idx < 0 or target_idx >= i:
                                logger.debug(
                                    f"Invalid target_index {target_idx} for fact {i} (must be 0 to {i - 1}). Skipping."
                                )
                                continue

                            try:
                                validated_relations.append(
                                    CausalRelation(
                                        target_fact_index=target_idx,
                                        relation_type=relation_type,
                                    )
                                )
                            except Exception as e:
                                logger.debug(f"Invalid causal relation {rel}: {e}")

                    if validated_relations:
                        fact_data["causal_relations"] = validated_relations

                # Set mentioned_at to the event_date (when the conversation/document occurred),
                # or None when the caller opted into no timestamp.
                fact_data["mentioned_at"] = event_date.isoformat() if event_date is not None else None
                attributed = get_value("from_attachments")
                if attributed:
                    fact_data["from_attachments"] = [n for n in attributed if isinstance(n, int)]

                # Build Fact model instance
                try:
                    fact = Fact(fact=combined_text, fact_type=fact_type, **fact_data)
                    chunk_facts.append(fact)
                except Exception as e:
                    logger.error(f"Failed to create Fact model for fact {i}: {e}")
                    has_malformed_facts = True
                    continue

            # If we got malformed facts and haven't exhausted retries, try again
            if has_malformed_facts and len(chunk_facts) < len(raw_facts) * 0.8 and attempt < outer_attempts - 1:
                logger.warning(
                    f"Got {len(raw_facts) - len(chunk_facts)} malformed facts out of {len(raw_facts)} on attempt {attempt + 1}/{outer_attempts}. Retrying..."
                )
                # Tell the next attempt what was wrong with this one. Without it a model
                # whose output shape is stable re-sends the same keys every attempt and
                # the loop cannot converge — four identical discards, then a 500 (#5280).
                repair_hint = _shape_repair_message(drifted_keys, expected_fact_keys)
                refused_reply = extraction_response_json
                if repair_hint is not None:
                    logger.warning(f"Re-asking with the required fact keys; model used: {sorted(drifted_keys)}")
                continue

            # Every fact the model returned was unusable, on every attempt. Raise
            # instead of returning [] so the failure reaches the worker's retry
            # machinery and ultimately fails the operation loudly — the same rule the
            # non-dict response above follows (#1833). Without this the retain commits
            # a document with 0 memory units and reports `completed`, so callers cannot
            # tell schema-drifted extraction from content that genuinely held no facts
            # (#3708). A model that legitimately returns `"facts": []` never lands here:
            # nothing was dropped, so has_malformed_facts stays False.
            if has_malformed_facts and not chunk_facts:
                # Name the keys the model DID send. Without them the message reports only
                # the field that was missing, which tells an operator nothing about why —
                # and the raw response is not in the log either (#5280). With them, a
                # relay that silently drops response_format (or the system turn) is one
                # read away: the keys will be the model's own invention, and the input
                # token count will be far below the system prompt's size.
                observed = (
                    f" The model's facts used these keys instead: {', '.join(sorted(drifted_keys))}."
                    if drifted_keys
                    else ""
                )
                # "allows", not "requires": expected_fact_keys is every field on the fact
                # model, and only a subset of them is mandatory — same reason the retry
                # correction says "valid keys".
                required = f" The schema allows: {', '.join(expected_fact_keys)}." if expected_fact_keys else ""
                raise RuntimeError(
                    f"Fact extraction failed: all {len(raw_facts)} facts returned by the LLM were "
                    f"unusable after {outer_attempts} attempts (wrong shape or missing required fields)."
                    f"{observed}{required} "
                    f"Model '{llm_config.model}' may not honour the extraction schema — consider enabling "
                    f"HINDSIGHT_API_LLM_STRICT_SCHEMA_RETAIN or using a model with strict schema support. "
                    f"If the endpoint is an OpenAI-compatible relay, check that it forwards "
                    f"response_format AND the system message: this call sent "
                    f"{usage.input_tokens} input tokens in total."
                )

            # Retries are exhausted and SOME facts parsed, so the raise above does not
            # fire — but the rest were dropped for drifting their key names, and the
            # caller gets no signal at all. Say so loudly; a chunk that lost most of its
            # facts is a schema problem, not thin content.
            # ponytail: log-only. The streaming path has no extraction-error channel
            # (RetainExtractionErrors is batch-only), so surfacing this on the operation
            # needs a signature change through extract_facts_from_text; do that if an
            # operator ever needs it in the API rather than the log.
            if has_malformed_facts and len(chunk_facts) < len(raw_facts):
                # ``has_malformed_facts`` also covers a non-dict entry and a fact the Fact
                # model rejected, where no drifted keys were seen — so only name them when
                # there are some, and otherwise say nothing about the cause.
                cause = (
                    f"; the rest used keys outside the schema ({', '.join(sorted(drifted_keys))})"
                    if drifted_keys
                    else "; the rest were malformed"
                )
                logger.error(
                    f"Fact extraction kept {len(chunk_facts)}/{len(raw_facts)} facts for chunk "
                    f"{chunk_index + 1}/{total_chunks} after {outer_attempts} attempts{cause}"
                )

            return chunk_facts, usage

        except BadRequestError as e:
            last_error = e
            error_str = str(e).lower()

            # Check if error is related to max_tokens/completion_tokens not being supported
            if any(
                keyword in error_str
                for keyword in [
                    "max_tokens",
                    "max_completion_tokens",
                    "maximum context",
                    "token limit",
                    "context length",
                ]
            ):
                # Provide helpful error message with configuration suggestions
                raise ValueError(
                    f"Model does not support the required output token limit.\n\n"
                    f"The model '{llm_config.model}' (provider: {llm_config.provider}) failed with: {e}\n\n"
                    f"You have two options to fix this:\n"
                    f"  1. Use a different model that supports at least {config.retain_max_completion_tokens} output tokens\n"
                    f"  2. Decrease HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS to a value your model supports\n"
                    f"     (current value: {config.retain_max_completion_tokens}, must be > RETAIN_CHUNK_SIZE={config.retain_chunk_size})"
                ) from e

            # Don't retry json_validate_failed here — the inner provider
            # loop already retried the 400 error.  Re-entering the LLM call
            # with the same input just multiplies wasted calls.
            raise

    # If we exhausted all retries, raise the last error or a descriptive fallback
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Fact extraction failed after {outer_attempts} attempts: LLM did not return valid JSON")


async def _extract_facts_with_auto_split(
    chunk: str,
    chunk_index: int,
    total_chunks: int,
    event_date: datetime | None,
    context: str,
    llm_config: AnyLLMProvider,
    config,
    agent_name: str | None = None,
    metadata: dict[str, str] | None = None,
    attachment_loader: "AttachmentLoader | None" = None,
    vlm_config: "AnyLLMProvider | None" = None,
    extraction_prompt: ExtractionPrompt | None = None,
    context_before: str = "",
    context_after: str = "",
) -> tuple[list[dict[str, str]], TokenUsage]:
    """
    Extract facts from a chunk with automatic splitting if output exceeds token limits.

    If the LLM output is too long (OutputTooLongError), this function automatically
    splits the chunk in half and processes each half recursively.

    Args:
        chunk: Text chunk to process
        chunk_index: Index of this chunk in the original list
        total_chunks: Total number of original chunks
        event_date: Reference date for temporal information
        context: Context about the conversation/document
        llm_config: LLM configuration to use
        config: Resolved HindsightConfig for this bank
        agent_name: Optional agent name (memory owner)
        metadata: Optional document metadata key-value pairs
        attachment_loader: Resolves the chunk's image placeholders back to bytes, or None
            when the caller has no images to resolve. Carried through the split
            recursion so a half-chunk keeps the images it still references.
        vlm_config: Optional vision-capable LLMConfig for chunks with attachments.
        extraction_prompt: Optional precomputed extraction prompt and response schema,
            forwarded down the chunk execution and recursive split tree.

    Returns:
        Tuple of (facts list, token usage) extracted from the chunk (possibly from sub-chunks)
    """
    import logging

    logger = logging.getLogger(__name__)

    try:
        # Try to extract facts from the full chunk
        return await _extract_facts_from_chunk(
            chunk=chunk,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            event_date=event_date,
            context=context,
            llm_config=llm_config,
            config=config,
            agent_name=agent_name,
            metadata=metadata,
            attachment_loader=attachment_loader,
            vlm_config=vlm_config,
            extraction_prompt=extraction_prompt,
            context_before=context_before,
            context_after=context_after,
        )
    except OutputTooLongError:
        # Output exceeded token limits - split the chunk and retry. Conversation
        # chunks are JSON arrays, so preserve array/turn boundaries when possible.
        logger.warning(
            f"Output too long for chunk {chunk_index + 1}/{total_chunks} "
            f"({len(chunk)} chars). Splitting and retrying..."
        )

        split_chunks = _split_chunk_for_output_retry(chunk)
        if split_chunks is None:
            # Raise rather than return []: an empty result commits the document with
            # no facts and reports success, losing the content silently (#6129, same
            # rule as #1833). The floor still stops the recursion (#3172).
            raise RuntimeError(
                f"Fact extraction failed: the LLM reply for chunk {chunk_index + 1}/{total_chunks} "
                f"({len(chunk)} chars) exceeded the output token limit and the chunk is too small "
                f"to split further. The model may be producing a runaway reply."
            )

        first_half, second_half = split_chunks

        logger.info(
            f"Split chunk {chunk_index + 1} into two sub-chunks: {len(first_half)} chars and {len(second_half)} chars"
        )

        # Process both halves recursively (in parallel)
        sub_tasks = [
            _extract_facts_with_auto_split(
                chunk=first_half,
                chunk_index=chunk_index,
                total_chunks=total_chunks,
                event_date=event_date,
                context=context,
                llm_config=llm_config,
                config=config,
                agent_name=agent_name,
                metadata=metadata,
                attachment_loader=attachment_loader,
                vlm_config=vlm_config,
                extraction_prompt=extraction_prompt,
                context_before=context_before,
                context_after=context_after,
            ),
            _extract_facts_with_auto_split(
                chunk=second_half,
                chunk_index=chunk_index,
                total_chunks=total_chunks,
                event_date=event_date,
                context=context,
                llm_config=llm_config,
                config=config,
                agent_name=agent_name,
                metadata=metadata,
                attachment_loader=attachment_loader,
                vlm_config=vlm_config,
                extraction_prompt=extraction_prompt,
                context_before=context_before,
                context_after=context_after,
            ),
        ]

        sub_results = await asyncio.gather(*sub_tasks)

        # Combine results from both halves
        all_facts = []
        total_usage = TokenUsage()
        for sub_facts, sub_usage in sub_results:
            all_facts.extend(sub_facts)
            total_usage = total_usage + sub_usage

        logger.info(f"Successfully extracted {len(all_facts)} facts from split chunk {chunk_index + 1}")

        return all_facts, total_usage


async def extract_facts_from_text(
    text: str,
    event_date: datetime | None,
    llm_config: AnyLLMProvider,
    config,
    context: str = "",
    metadata: dict[str, str] | None = None,
    agent_name: str | None = None,
    attachment_loader: "AttachmentLoader | None" = None,
    vlm_config: "AnyLLMProvider | None" = None,
    extraction_prompt: ExtractionPrompt | None = None,
    context_before: str = "",
    context_after: str = "",
) -> tuple[list[Fact], list[tuple[str, int]], TokenUsage]:
    """
    Extract semantic facts from conversational or narrative text using LLM.

    For large texts (>3000 chars), automatically chunks at sentence boundaries
    to avoid hitting output token limits. Processes ALL chunks in PARALLEL for speed.

    If a chunk produces output that exceeds token limits (OutputTooLongError), it is
    automatically split in half and retried recursively. A piece too small to split
    that still overflows fails the retain rather than being dropped (#6129).

    Args:
        text: Input text (conversation, article, etc.)
        event_date: Reference date for resolving relative times
        llm_config: LLM configuration to use
        config: Resolved HindsightConfig for this bank
        context: Context about the conversation/document
        metadata: Optional document metadata key-value pairs. Also selects the
            chain member when the retain LLM uses the "metadata" strategy.
        agent_name: Optional narrator to prime the prompt with ("Narrator: {name}").
            Retain never sets it — see the caller in retain/orchestrator.py — and the
            dry-run endpoint's field that does is deprecated in favour of ``context``.
        attachment_loader: Resolves inline image placeholders back to bytes so the model
            sees each image in position. None means the text carries no images (or
            the caller has no store to resolve them from), and every chunk is sent
            as plain text exactly as before.
        vlm_config: Optional vision-capable LLMConfig for chunks with attachments.
        extraction_prompt: Optional precomputed extraction prompt and response schema.
            When provided, reuses the already compiled system prompt and Pydantic model
            across all chunks in this text. When omitted, compiles them once from config.

    Returns:
        Tuple of (facts, chunks, usage) where:
        - facts: List of Fact model instances
        - chunks: List of tuples (chunk_text, fact_count) for each chunk
        - usage: Aggregated token usage across all LLM calls
    """
    # Metadata routing binds the member here rather than at the operation level:
    # one call to this function is one retain item, so its metadata is
    # unambiguous, and every chunk it fans out below shares that one item's
    # classification. A chain in any other mode (or an item matching no route)
    # returns the wrapper unchanged.
    route_for = getattr(llm_config, "route_for", None)
    if route_for is not None:
        llm_config = route_for(metadata)

    # Build prompt and schema once for all chunks in this text (eliminates redundant
    # dynamic create_model() and AST traversals across parallel chunks)
    if extraction_prompt is None:
        extraction_prompt = _build_extraction_prompt_and_schema(config)

    chunks = chunk_text(
        text,
        max_chars=config.retain_chunk_size,
        structured_chunk_size=config.retain_structured_chunk_size,
        max_attachments_per_chunk=config.retain_max_attachments_per_chunk,
    )

    # Log chunk count before starting LLM requests
    total_chars = sum(len(c) for c in chunks)
    if len(chunks) > 1:
        logger.debug(
            f"[FACT_EXTRACTION] Text chunked into {len(chunks)} chunks ({total_chars:,} chars total, "
            f"chunk_size={config.retain_chunk_size:,}) - starting parallel LLM extraction"
        )

    # A chunk's neighbours are the text's own chunks; at the ends, what the caller says
    # surrounds this text (the streaming path hands each chunk in alone, with its neighbours).
    neighbours = _chunk_neighbours(config.retain_chunk_context_tokens, chunks, context_before, context_after)

    # Transient LLM failures (timeouts, rate limits) are already retried inside
    # the provider's inner loop.  Content-quality retries (malformed facts) are
    # handled by the middle loop in _extract_facts_from_chunk.  Adding a third
    # retry layer here would multiply wasted calls on deterministic failures
    # (see https://github.com/vectorize-io/hindsight/issues/1412).
    tasks = [
        _extract_facts_with_auto_split(
            chunk=chunk,
            chunk_index=i,
            total_chunks=len(chunks),
            event_date=event_date,
            context=context,
            llm_config=llm_config,
            config=config,
            agent_name=agent_name,
            metadata=metadata,
            attachment_loader=attachment_loader,
            vlm_config=vlm_config,
            extraction_prompt=extraction_prompt,
            context_before=neighbours[i].before,
            context_after=neighbours[i].after,
        )
        for i, chunk in enumerate(chunks)
    ]

    # return_exceptions=True so we can collect all results even if some chunks
    # exhausted their retries. We check for failures below and fail the retain
    # if ANY chunk could not be extracted — partial extraction is not acceptable.
    chunk_results = await asyncio.gather(*tasks, return_exceptions=True)

    all_facts = []
    chunk_metadata = []  # [(chunk_text, fact_count), ...]
    total_usage = TokenUsage()
    failed_chunks = []
    for i, (chunk, result) in enumerate(zip(chunks, chunk_results)):
        if isinstance(result, Exception):
            failed_chunks.append((i, result))
            continue
        chunk_facts, chunk_usage = result
        all_facts.extend(chunk_facts)
        chunk_metadata.append((chunk, len(chunk_facts)))
        total_usage = total_usage + chunk_usage

    if failed_chunks:
        # Include the exception message — not just the type — so operators
        # can tell a structured-JSON parse failure apart from a rate limit
        # apart from a network 5xx, all of which can surface as the same
        # exception types. The error_message we propagate to the
        # async_operations row is the only inspection surface a worker-side
        # failure leaves behind, and a bare "chunk 0: RuntimeError" is not
        # actionable.
        failed_summary = ", ".join(f"chunk {idx}: {type(err).__name__}: {err}" for idx, err in failed_chunks[:5])
        quota_errors = [err for _, err in failed_chunks if isinstance(err, ProviderRateLimitResetError)]
        if quota_errors and len(quota_errors) == len(failed_chunks):
            retry_at = max(err.retry_at for err in quota_errors)
            raise ProviderRateLimitResetError(
                retry_at=retry_at,
                message=(
                    f"Fact extraction deferred by provider quota: {len(failed_chunks)}/{len(chunks)} chunks failed. "
                    f"First failures: {failed_summary}. Provider detail: {quota_errors[0]}"
                ),
            ) from quota_errors[0]

        # A content-policy refusal is deterministic: the offending chunk earns
        # the same refusal on every replay, so no amount of task-level retrying
        # can complete this retain. Re-raise the permanent type (rather than a
        # generic RuntimeError) so the worker fails the operation immediately
        # instead of burning a full retry schedule on it (issue #3690). One
        # refused chunk is enough — the retain cannot succeed while it is in the
        # batch, whatever the other failures were.
        policy_errors = [err for _, err in failed_chunks if isinstance(err, ProviderContentPolicyError)]
        if policy_errors:
            raise ProviderContentPolicyError(
                f"Fact extraction refused by provider content policy: {len(policy_errors)} of "
                f"{len(failed_chunks)} failed chunks ({len(chunks)} total) were refused; retrying cannot "
                f"succeed. First failures: {failed_summary}"
            ) from policy_errors[0]

        # A credential rejection (HTTP 401/403) is just as deterministic: every
        # replay sends the same key (issue #5644). One is enough — the retain
        # cannot succeed while the key is rejected.
        auth_errors = [err for _, err in failed_chunks if status_code_of(err) in (401, 403)]
        if auth_errors:
            raise ProviderAuthError(
                f"Fact extraction rejected by provider authentication: {len(auth_errors)} of "
                f"{len(failed_chunks)} failed chunks ({len(chunks)} total) got HTTP 401/403; retrying with "
                f"the same credentials cannot succeed. First failures: {failed_summary}"
            ) from auth_errors[0]

        # Fail the entire retain — partial extraction is not acceptable.
        # All successfully extracted facts are discarded because the transaction
        # hasn't committed yet. The worker poller will retry the entire task.
        raise RuntimeError(
            f"Fact extraction failed: {len(failed_chunks)}/{len(chunks)} chunks failed. "
            f"First failures: {failed_summary}"
        )

    return all_facts, chunk_metadata, total_usage


# ============================================================================
# ORCHESTRATION LAYER
# ============================================================================

# Import types for the orchestration layer (note: ExtractedFact here is different from the Pydantic model above)

from .types import CausalRelation as CausalRelationType
from .types import ChunkMetadata, ExtractionResult, RetainContent
from .types import ExtractedFact as ExtractedFactType

logger = logging.getLogger(__name__)

# Each fact gets 10ms offset to preserve ordering within a document
SECONDS_PER_FACT = 0.01


async def _write_batch_extraction_errors(
    pool: Any,
    operation_id: str | None,
    schema: str | None,
    errors: RetainExtractionErrors,
) -> None:
    """Persist non-fatal Batch API extraction errors into operation result_metadata."""
    if not pool or not operation_id or errors.count == 0:
        return

    from ..db_utils import acquire_with_retry
    from ..task_backend import fq_table

    # `errors` is the complete set for this extraction run, so overwrite the
    # extraction_errors_* keys rather than folding in what's already stored. On
    # batch crash recovery the resumed batch reprocesses every result and
    # recomputes `errors` from scratch; reading + merging the prior run's
    # counters here would double-count them. The SQL `||` merge still preserves
    # unrelated keys (e.g. batch_id) already on result_metadata.
    table = fq_table("async_operations", schema)
    async with acquire_with_retry(pool) as conn:
        await conn.execute(
            f"""
            UPDATE {table}
            SET result_metadata = COALESCE(result_metadata, '{{}}'::jsonb) || $2::jsonb,
                updated_at = now()
            WHERE operation_id = $1
            """,
            operation_id,
            json.dumps(errors.to_dict()),
        )


async def extract_facts_from_contents_batch_api(
    contents: list[RetainContent],
    llm_config,
    config,
    pool=None,
    operation_id: str | None = None,
    schema: str | None = None,
) -> ExtractionResult:
    """
    Extract facts using LLM Batch API (OpenAI/Groq).

    Submits all chunks as a single batch, polls until complete, then processes results.
    Only called when config.retain_batch_enabled=True.

    Args:
        contents: List of RetainContent objects to process
        llm_config: LLM configuration with batch API support
        config: Resolved HindsightConfig for this bank
        pool: Database connection pool (for storing batch state)
        operation_id: Async operation ID (for crash recovery)
        schema: Database schema (for multi-tenant support)

    Returns:
        An ExtractionResult carrying the facts, their chunk metadata, and token usage.
    """
    if not contents:
        return ExtractionResult([], [], TokenUsage())

    logger.info(f"Using Batch API for fact extraction ({len(contents)} contents)")

    # Check config for causal link extraction (used throughout)
    extract_causal_links = config.retain_extract_causal_links

    # Check if we're resuming an existing batch (crash recovery). This is read
    # BEFORE the serving member is resolved: a resume must target the account
    # that owns the batch, not whichever member the current configuration would
    # pick for a fresh one.
    batch_id = None
    submitted_account: str | None = None
    submitted_provider: str | None = None
    if operation_id and pool:
        from ..db_utils import acquire_with_retry
        from ..task_backend import fq_table

        table = fq_table("async_operations", schema)
        async with acquire_with_retry(pool) as conn:
            row = await conn.fetchrow(
                f"SELECT result_metadata FROM {table} WHERE operation_id = $1",
                operation_id,
            )

        if row and row["result_metadata"]:
            metadata = row["result_metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            batch_id = metadata.get("batch_id")
            if batch_id:
                submitted_account = metadata.get("batch_account")
                submitted_provider = metadata.get("batch_provider")

    # Resolve the provider implementation that serves the batch. For a multi-LLM
    # chain a fresh batch goes to the first batch-capable member (not necessarily
    # the primary); for a single provider it is the primary itself, and ``None``
    # when nothing configured can serve a batch at all. The whole batch lifecycle
    # (submit → poll → retrieve) must target this ONE impl, so resolve it once
    # and reuse it.
    #
    # Resuming pins the lookup to the account that submitted the batch. The chain
    # configuration can change between submit and resume — a member added,
    # removed, reordered, or given batch capacity — and two members of the same
    # provider on different credentials are indistinguishable by provider name,
    # so "first batch-capable member" can resolve to an account that has never
    # seen this batch id (#3671).
    batch_impl = await llm_config.batch_provider_impl(account_key=submitted_account)

    if batch_impl is None:
        if batch_id:
            # Polling an account that does not own the batch would hang until the
            # wall clock ran out and then report a provider error nobody can act
            # on. Fail before the first poll instead, naming both sides.
            raise RuntimeError(
                f"Cannot resume batch {batch_id}: it was submitted by the LLM member "
                f"'{submitted_account or submitted_provider}', which the retain LLM "
                f"configuration no longer serves batch from. Restore the LLM member "
                f"(provider, base URL and API key) that submitted it, or fail this "
                f"operation and retain again."
            )
        raise RuntimeError(
            f"retain_batch_enabled=True but provider '{llm_config.provider}' does not "
            f"support the batch API. This should have been caught at startup — check "
            f"HINDSIGHT_API_RETAIN_BATCH_ENABLED and your LLM provider configuration."
        )

    if batch_id:
        # Batches submitted before ``batch_account`` was persisted carry only the
        # provider name; keep guarding those on the coarse signal we do have.
        if submitted_account is None and submitted_provider and submitted_provider != batch_impl.provider:
            raise RuntimeError(
                f"Cannot resume batch {batch_id}: it was submitted to "
                f"'{submitted_provider}' but the retain LLM configuration now "
                f"serves batch from '{batch_impl.provider}'. Restore the LLM "
                f"member that submitted it, or fail this operation and retain again."
            )
        logger.info(f"Resuming existing batch: batch_id={batch_id} (crash recovery)")

    # Step 1: Chunk all contents and build batch requests (skip if resuming)
    all_chunks_info = []  # List of (chunk_text, content_index, chunk_index_in_content, event_date, context)
    batch_requests = []

    # Build prompt and schema once (same for all chunks)
    extraction_prompt = _build_extraction_prompt_and_schema(config)

    for content_index, item in enumerate(contents):
        chunks = chunk_text(
            item.content,
            max_chars=config.retain_chunk_size,
            structured_chunk_size=config.retain_structured_chunk_size,
            max_attachments_per_chunk=config.retain_max_attachments_per_chunk,
        )

        neighbours = _chunk_neighbours(
            config.retain_chunk_context_tokens, chunks, item.context_before, item.context_after
        )
        for chunk_index_in_content, chunk in enumerate(chunks):
            all_chunks_info.append((chunk, content_index, chunk_index_in_content, item.event_date, item.context))

            # Build batch request for this chunk
            custom_id = f"chunk_{len(all_chunks_info) - 1}"  # Global chunk index

            # Build user message using helper function
            user_message = _build_user_message(
                chunk,
                chunk_index_in_content,
                len(chunks),
                item.event_date,
                item.context,
                item.metadata or None,
                mission_preamble=_retain_mission_preamble(config),
                output_language=config.llm_output_language,
                custom_instructions=_uses_custom_instructions(config),
                context_before=neighbours[chunk_index_in_content].before,
                context_after=neighbours[chunk_index_in_content].after,
            )

            # Build request body using helper function
            request_body = _build_request_body(
                batch_impl,
                config,
                extraction_prompt.system_prompt,
                user_message,
                extraction_prompt.response_schema,
            )

            batch_requests.append(BatchRequest(custom_id=custom_id, body=request_body))

    if not batch_requests and not batch_id:  # No requests and not resuming
        return ExtractionResult([], [], TokenUsage())

    # Step 2: Submit batch (skip if resuming)
    if not batch_id:
        logger.info(f"Submitting batch with {len(batch_requests)} chunk requests")

        submission = await batch_impl.submit_batch(batch_requests)
        batch_id = submission.batch_id

        logger.info(f"Batch submitted: {batch_id}, polling every {config.retain_batch_poll_interval_seconds}s")

        # CRITICAL: Store minimal batch state in operation metadata for crash recovery
        # This allows resuming polling if worker restarts
        if operation_id and pool:
            batch_state = {
                "batch_id": batch_id,
                "batch_provider": batch_impl.provider,
                # Binds the batch to the exact account that owns it, so a resume
                # after a member reorder resolves that account instead of a
                # same-provider lookalike (#3671). Non-secret by construction.
                "batch_account": batch_impl.batch_account_key,
                "chunk_count": len(batch_requests),
            }

            # Update operation result_metadata
            from ..db_utils import acquire_with_retry
            from ..task_backend import fq_table

            table = fq_table("async_operations", schema)
            async with acquire_with_retry(pool) as conn:
                await conn.execute(
                    f"""
                    UPDATE {table}
                    SET result_metadata = result_metadata || $1::jsonb, updated_at = now()
                    WHERE operation_id = $2
                    """,
                    json.dumps(batch_state),
                    operation_id,
                )
            logger.info(f"Stored batch state for operation {operation_id} (crash recovery enabled)")
    else:
        logger.info(f"Resuming polling for existing batch: {batch_id}")

    # Step 3: Poll until complete
    import time

    start_time = time.perf_counter()
    while True:
        status_info = await batch_impl.get_batch_status(batch_id)
        status = status_info.status

        elapsed = time.perf_counter() - start_time
        logger.info(
            f"Batch {batch_id}: status={status}, "
            f"completed={status_info.request_counts.completed}/{status_info.request_counts.total}, "
            f"elapsed={elapsed:.0f}s"
        )

        if status == "completed":
            break
        elif status in BATCH_TERMINAL_FAILURE_STATUSES:
            raise RuntimeError(f"Batch {batch_id} failed with status {status}: {status_info.error or 'Unknown error'}")

        # Wait before polling again
        await asyncio.sleep(config.retain_batch_poll_interval_seconds)

    logger.info(f"Batch {batch_id} completed in {elapsed:.0f}s, retrieving results")

    # Step 4: Retrieve results
    # Batch results are downloaded straight from the provider's output file, so they
    # never pass through ``LLMProvider.call`` and miss the scrub it applies. Sanitize
    # them here so the batch path gets the same guarantee as the sync one (#3729).
    batch_results = sanitize_value(await batch_impl.retrieve_batch_results(batch_id))

    # Step 5: Parse results into facts (same as sync mode)
    all_facts_from_llm = []
    chunks_metadata = []
    total_usage = TokenUsage()
    extraction_errors = RetainExtractionErrors()

    # Each request must come back exactly once (#6439). A repeated custom_id is
    # ambiguous — keeping the first or the last would let result order decide which
    # facts are stored — so the chunk fails; an id nobody sent is reported, not dropped.
    results_for_id: dict[str, list[BatchResult]] = {}
    for result in batch_results:
        results_for_id.setdefault(result.custom_id, []).append(result)
    requested_ids = {request.custom_id for request in batch_requests}
    for custom_id, results in results_for_id.items():
        if custom_id not in requested_ids:
            message = f"{custom_id}: provider returned a result for a request that was never sent"
            logger.warning(message)
            extraction_errors.add(message)

    for chunk_idx, (chunk_content, content_index, chunk_index_in_content, event_date, context) in enumerate(
        all_chunks_info
    ):
        custom_id = f"chunk_{chunk_idx}"
        results = results_for_id.get(custom_id, [])

        if len(results) > 1:
            message = f"{custom_id}: provider returned {len(results)} results for this request"
            logger.error(message)
            extraction_errors.add(message)
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk_content, fact_count=0, content_index=content_index, chunk_index=chunk_idx
                )
            )
            continue

        if not results:
            message = f"{custom_id}: missing batch result"
            logger.warning(message)
            extraction_errors.add(message)
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk_content, fact_count=0, content_index=content_index, chunk_index=chunk_idx
                )
            )
            continue

        result = results[0]

        # Check for errors
        if result.error:
            message = f"{custom_id}: {result.error}"
            logger.error(f"Error in {message}")
            extraction_errors.add(message)
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk_content, fact_count=0, content_index=content_index, chunk_index=chunk_idx
                )
            )
            continue

        # Extract response
        if result.content is None:
            message = f"{custom_id}: no content in response"
            logger.warning(message)
            extraction_errors.add(message)
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk_content, fact_count=0, content_index=content_index, chunk_index=chunk_idx
                )
            )
            continue

        try:
            # #2701: use the lenient parser (strips markdown fences, scrubs
            # embedded control chars) so recoverable batch responses — e.g.
            # transient Gemini quirks — aren't dropped along with all their facts.
            extraction_response_json = parse_llm_json(result.content)
        except json.JSONDecodeError as e:
            message = f"{custom_id}: failed to parse JSON: {e}"
            logger.error(message)
            extraction_errors.add(message)
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk_content, fact_count=0, content_index=content_index, chunk_index=chunk_idx
                )
            )
            continue

        response_type_name = type(extraction_response_json).__name__
        extraction_response_json = _coerce_fact_response(extraction_response_json)
        if extraction_response_json is None:
            message = f"{custom_id}: LLM reply had no top-level 'facts' list ({response_type_name})"
            logger.error(message)
            extraction_errors.add(message)
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk_content, fact_count=0, content_index=content_index, chunk_index=chunk_idx
                )
            )
            continue

        # Parse facts (reuse existing logic from _extract_facts_from_chunk)
        raw_facts = extraction_response_json.get("facts", [])
        chunk_facts = []

        for i, llm_fact in enumerate(raw_facts):
            if not isinstance(llm_fact, dict):
                continue

            def get_value(field_name):
                value = llm_fact.get(field_name)
                if value and value != "" and value != [] and value != {} and str(value).upper() != "N/A":
                    return value
                return None

            what = get_value("what")
            if not what:
                what = get_value("factual_core")
            if not what:
                what = get_value("text")
            if not what:
                # Same schema-drift signal as the streaming path (#3708): a fact object
                # carrying none of the text keys means the model ignored the schema.
                # The batch API cannot re-prompt a single request, so record it on the
                # operation instead — that is what extraction_errors is for, and
                # HINDSIGHT_API_FAIL_ON_EXTRACTION_ERRORS can escalate it to a failure.
                # A key that is present but empty/"N/A" stays a quiet skip.
                if not any(key in llm_fact for key in ("what", "factual_core", "text")):
                    # Name the keys the model used instead. The batch path cannot re-ask a
                    # single request, so this message is the only thing an operator gets —
                    # it has to carry the offending shape, not just the absent field (#5280).
                    message = (
                        f"{custom_id}: fact {i} has no 'what'/'factual_core'/'text' field; "
                        f"keys present: {', '.join(sorted(llm_fact.keys()))}"
                    )
                    logger.warning(message)
                    extraction_errors.add(message)
                continue

            when = get_value("when")
            where = get_value("where")
            who = get_value("who")
            why = get_value("why")

            # Critical field: fact_type — only "assistant" maps to "experience", everything else is "world"
            # Critical field: fact_type — "assistant" maps to "experience", everything else is "world".
            # If fact_type is unexpected, fall back to fact_kind before defaulting to "world".
            raw_fact_type = llm_fact.get("fact_type")
            if raw_fact_type == "assistant":
                fact_type = "experience"
            elif raw_fact_type == "world":
                fact_type = "world"
            else:
                raw_fact_kind = llm_fact.get("fact_kind")
                fact_type = "experience" if raw_fact_kind == "assistant" else "world"

            # Build combined fact text
            combined_parts = [what]
            if when:
                combined_parts.append(f"When: {when}")
            if where:
                combined_parts.append(f"Where: {where}")
            if who:
                combined_parts.append(f"Involving: {who}")
            if why:
                combined_parts.append(why)
            combined_text = " | ".join(combined_parts)

            # Temporal fields
            # A kwargs BAG for `Fact(**fact_data)` below: its inferred value type is the union of
            # everything put in it, so the unpack is checked against that union for every field.
            # Each value is checked where it is assigned.
            fact_data: dict[str, Any] = {}
            fact_kind = llm_fact.get("fact_kind", "conversation")
            if fact_kind not in ["conversation", "event", "other"]:
                fact_kind = "conversation"

            if fact_kind == "event":
                occurred_start = get_value("occurred_start")
                occurred_end = get_value("occurred_end")

                if not occurred_start:
                    fact_data["occurred_start"] = _infer_temporal_date(combined_text, event_date)
                else:
                    fact_data["occurred_start"] = occurred_start

                if occurred_end:
                    fact_data["occurred_end"] = occurred_end
                elif fact_data.get("occurred_start"):
                    fact_data["occurred_end"] = fact_data["occurred_start"]

            # Entities are plain strings. Older prompts taught a {"text": ...}
            # object form, so keep unwrapping it for models that still emit it.
            validated_entities = _coerce_entity_strings(get_value("entities"))

            # Post-process label entities from structured labels object
            entity_labels_raw = config.entity_labels
            labels_cfg_batch = parse_entity_labels(entity_labels_raw)
            free_form_entities_batch = config.entities_allow_free_form
            if labels_cfg_batch and labels_cfg_batch.attributes:
                labels_lookup_batch = build_labels_lookup(labels_cfg_batch)
                labels_data = llm_fact.get("labels") or {}
                if isinstance(labels_data, dict):
                    existing_texts_lower = {e.lower() for e in validated_entities}
                    for group in labels_cfg_batch.attributes:
                        value = labels_data.get(group.key)
                        if not value:
                            continue
                        # Map-type groups: recursively extract key:field:value strings
                        if group.type == "map" and group.fields:
                            entities_list = value if isinstance(value, list) else [value]
                            for entity_obj in entities_list:
                                if isinstance(entity_obj, dict):
                                    _extract_map_entities(
                                        entity_obj,
                                        group.fields,
                                        f"{group.key}:",
                                        validated_entities,
                                        existing_texts_lower,
                                    )
                            continue
                        values_list = value if isinstance(value, list) else [value]
                        for v in values_list:
                            if not isinstance(v, str) or not v.strip() or v.lower() in ("none", "null", "n/a"):
                                continue
                            label_str = f"{group.key}:{v.strip()}"
                            if group.type in ("text", "multi-text"):
                                if label_str.lower() not in existing_texts_lower:
                                    validated_entities.append(label_str)
                                    existing_texts_lower.add(label_str.lower())
                            elif (
                                label_str.lower() in labels_lookup_batch
                                and label_str.lower() not in existing_texts_lower
                            ):
                                validated_entities.append(label_str)
                                existing_texts_lower.add(label_str.lower())

                if not free_form_entities_batch:
                    validated_entities = [
                        e for e in validated_entities if is_label_entity(e, labels_cfg_batch, labels_lookup_batch)
                    ]
            elif not free_form_entities_batch:
                validated_entities = []

            if validated_entities:
                fact_data["entities"] = validated_entities

            # Causal relations
            if extract_causal_links:
                validated_relations = []
                causal_relations_raw = get_value("causal_relations")
                if causal_relations_raw:
                    for rel in causal_relations_raw:
                        if not isinstance(rel, dict):
                            continue
                        target_idx = rel.get("target_index")
                        relation_type = rel.get("relation_type")

                        if target_idx is None or relation_type is None:
                            continue
                        if target_idx < 0 or target_idx >= i:
                            continue

                        try:
                            validated_relations.append(
                                CausalRelation(target_fact_index=target_idx, relation_type=relation_type)
                            )
                        except Exception:
                            pass

                if validated_relations:
                    fact_data["causal_relations"] = validated_relations

            # Set mentioned_at to the event_date (when the conversation/document occurred),
            # or None when the caller opted into no timestamp.
            fact_data["mentioned_at"] = event_date.isoformat() if event_date is not None else None
            attributed = get_value("from_attachments")
            if attributed:
                fact_data["from_attachments"] = [n for n in attributed if isinstance(n, int)]

            try:
                fact = Fact(fact=combined_text, fact_type=fact_type, **fact_data)
                chunk_facts.append(fact)
            except Exception as e:
                message = f"{custom_id}: failed to create Fact model for fact {i}: {e}"
                logger.error(message)
                extraction_errors.add(message)
                continue

        all_facts_from_llm.extend(chunk_facts)
        chunks_metadata.append(
            ChunkMetadata(
                chunk_text=chunk_content,
                fact_count=len(chunk_facts),
                content_index=content_index,
                chunk_index=chunk_idx,
            )
        )

        total_usage = total_usage + result.usage

    # Step 6: Convert to ExtractedFact objects with proper chunk mapping
    # Group facts by chunk
    facts_by_chunk = []  # List of (chunk_metadata, [facts])
    fact_start_idx = 0

    for chunk_meta in chunks_metadata:
        chunk_facts = all_facts_from_llm[fact_start_idx : fact_start_idx + chunk_meta.fact_count]
        facts_by_chunk.append((chunk_meta, chunk_facts))
        fact_start_idx += chunk_meta.fact_count

    # Now convert to ExtractedFactType
    extracted_facts = []
    global_fact_idx = 0

    for chunk_meta, chunk_facts in facts_by_chunk:
        content = contents[chunk_meta.content_index]
        content_tz = _content_timezone(content, config)
        extraction_group_start_idx = global_fact_idx

        for fact_from_llm in chunk_facts:
            extracted_fact = ExtractedFactType(
                fact_text=fact_from_llm.fact,
                fact_type=fact_from_llm.fact_type,
                entities=list(fact_from_llm.entities or []),
                occurred_start=_parse_datetime(fact_from_llm.occurred_start, content_tz)
                if fact_from_llm.occurred_start
                else None,
                occurred_end=_parse_datetime(fact_from_llm.occurred_end, content_tz)
                if fact_from_llm.occurred_end
                else None,
                causal_relations=_convert_causal_relations(
                    fact_from_llm.causal_relations or [], extraction_group_start_idx, len(chunk_facts)
                ),
                content_index=chunk_meta.content_index,
                chunk_index=chunk_meta.chunk_index,
                attachment_ids=_attachment_ids_for(fact_from_llm, chunk_meta.chunk_text),
                context=content.context,
                mentioned_at=content.event_date,
                metadata=content.metadata,
                tags=content.tags,
                observation_scopes=content.observation_scopes,
            )

            extracted_facts.append(extracted_fact)
            global_fact_idx += 1

    # Step 7: Add temporal offsets
    _add_temporal_offsets(extracted_facts, contents)

    # Step 8: Auto-tag facts from label groups with tag=True
    _inject_label_tags(extracted_facts, config)
    _apply_default_observation_scopes(extracted_facts, config)

    await _write_batch_extraction_errors(pool, operation_id, schema, extraction_errors)

    logger.info(f"Batch API extracted {len(extracted_facts)} facts from {len(all_chunks_info)} chunks")

    return ExtractionResult(extracted_facts, chunks_metadata, total_usage)


def _extract_facts_chunks(
    contents: list[RetainContent],
    config,
) -> ExtractionResult:
    """
    chunks mode: no LLM call, no entity extraction.

    Each chunk becomes one memory unit with the raw text as fact_text.
    User-provided entities from RetainContent.entities are picked up downstream
    by entity_processing.py — they are the sole source of entity data in this mode.
    """
    extracted_facts: list[ExtractedFactType] = []
    chunks_metadata: list[ChunkMetadata] = []
    global_chunk_idx = 0

    for content_index, content in enumerate(contents):
        chunks = chunk_text(
            content.content,
            config.retain_chunk_size,
            structured_chunk_size=config.retain_structured_chunk_size,
            max_attachments_per_chunk=config.retain_max_attachments_per_chunk,
        )
        for chunk in chunks:
            chunks_metadata.append(
                ChunkMetadata(
                    chunk_text=chunk,
                    fact_count=1,
                    content_index=content_index,
                    chunk_index=global_chunk_idx,
                )
            )
            extracted_facts.append(
                ExtractedFactType(
                    # The chunk text is copied verbatim into the fact, so its
                    # attachment placeholders would otherwise be recalled as
                    # memory text — a content hash presented to a user as
                    # knowledge. The chunk itself keeps the placeholder (that is
                    # what carries position), and the machine-readable handle
                    # rides on the response's `attachments`, not in the fact.
                    fact_text=attachment_content.describe_placeholders(chunk),
                    fact_type="world",
                    entities=[],
                    content_index=content_index,
                    chunk_index=global_chunk_idx,
                    # No extractor to attribute here: the fact is the whole
                    # chunk, so everything the chunk carries belongs to it.
                    attachment_ids=list(dict.fromkeys(attachment_content.iter_placeholder_ids(chunk))),
                    context=content.context,
                    mentioned_at=content.event_date,
                    metadata=content.metadata,
                    tags=content.tags,
                    observation_scopes=content.observation_scopes,
                )
            )
            global_chunk_idx += 1

    _add_temporal_offsets(extracted_facts, contents)
    return ExtractionResult(extracted_facts, chunks_metadata, TokenUsage())


async def extract_facts_from_contents(
    contents: list[RetainContent],
    llm_config,
    config,
    pool=None,
    operation_id: str | None = None,
    schema: str | None = None,
    attachment_loader: "AttachmentLoader | None" = None,
    vlm_config: "AnyLLMProvider | None" = None,
) -> ExtractionResult:
    """
    Extract facts from multiple content items in parallel.

    This function:
    1. Extracts facts from all contents in parallel using the LLM
    2. Tracks which facts came from which chunks
    3. Adds time offsets to preserve fact ordering within each content
    4. Returns typed ExtractedFact and ChunkMetadata objects

    Routes to batch API mode if config.retain_batch_enabled=True.

    Args:
        contents: List of RetainContent objects to process
        llm_config: LLM configuration for fact extraction
        config: Resolved HindsightConfig for this bank
        pool: Database connection pool (passed to batch API for state storage)
        operation_id: Async operation ID (passed to batch API for crash recovery)
        schema: Database schema (passed to batch API for multi-tenant support)
        attachment_loader: Resolves inline image placeholders back to bytes for the
            extraction prompt. None when the retain carries no images.

    Returns:
        An ExtractionResult carrying the facts, their chunk metadata, and token usage.
    """
    if not contents:
        return ExtractionResult([], [], TokenUsage())

    # chunks mode: skip LLM entirely, store each chunk as-is
    # Must come before the batch-API check so no LLM queue/locks are acquired
    if config.retain_extraction_mode == "chunks":
        return _extract_facts_chunks(contents, config)

    # Route to batch API if enabled
    if config.retain_batch_enabled:
        return await extract_facts_from_contents_batch_api(contents, llm_config, config, pool, operation_id, schema)

    extraction_prompt = _build_extraction_prompt_and_schema(config)

    # Step 1: Create parallel fact extraction tasks
    fact_extraction_tasks = []
    for item in contents:
        # Call extract_facts_from_text directly (defined earlier in this file).
        task = extract_facts_from_text(
            text=item.content,
            event_date=item.event_date,
            context=item.context,
            llm_config=llm_config,
            config=config,
            metadata=item.metadata or None,
            attachment_loader=attachment_loader,
            vlm_config=vlm_config,
            extraction_prompt=extraction_prompt,
            context_before=item.context_before,
            context_after=item.context_after,
        )
        fact_extraction_tasks.append(task)

    # Step 2: Wait for all fact extractions to complete.
    # return_exceptions=True so a failing item doesn't cancel its still-running
    # siblings (which would leave orphaned LLM calls / partial work); we await
    # them all, then propagate.
    all_fact_results = await asyncio.gather(*fact_extraction_tasks, return_exceptions=True)

    # Step 3: Flatten and convert to typed objects
    extracted_facts: list[ExtractedFactType] = []
    chunks_metadata: list[ChunkMetadata] = []
    total_usage = TokenUsage()

    global_chunk_idx = 0
    global_fact_idx = 0

    # Never silently drop a document's memory. Any extraction failure (provider
    # rate-limit / timeout / 5xx, malformed response, token-limit, etc.)
    # propagates so the streaming producer surfaces it and the worker's
    # RetryTaskAt machinery retries the task — and ultimately fails it *loudly*
    # if the problem persists. Swallowing the error and substituting an empty
    # result here used to commit the document with 0 facts and mark the
    # operation `completed`, losing the memory with no signal. See issue #1833.
    valid_results = []
    for content, result in zip(contents, all_fact_results):
        if isinstance(result, Exception):
            raise result
        valid_results.append((content, result))

    for content_index, (content, (facts_from_llm, chunks_from_llm, content_usage)) in enumerate(valid_results):
        total_usage = total_usage + content_usage
        chunk_start_idx = global_chunk_idx
        content_tz = _content_timezone(content, config)

        # Convert chunk tuples to ChunkMetadata objects
        for chunk_index_in_content, (chunk_text, chunk_fact_count) in enumerate(chunks_from_llm):
            chunk_metadata = ChunkMetadata(
                chunk_text=chunk_text,
                fact_count=chunk_fact_count,
                content_index=content_index,
                chunk_index=global_chunk_idx,
            )
            chunks_metadata.append(chunk_metadata)
            global_chunk_idx += 1

        # Convert facts to ExtractedFact objects with proper indexing
        fact_idx_in_content = 0
        for chunk_idx_in_content, (chunk_text, chunk_fact_count) in enumerate(chunks_from_llm):
            chunk_global_idx = chunk_start_idx + chunk_idx_in_content
            extraction_group_start_idx = global_fact_idx
            chunk_facts = facts_from_llm[fact_idx_in_content : fact_idx_in_content + chunk_fact_count]

            for fact_from_llm in chunk_facts:
                # Convert Fact model from LLM to ExtractedFactType dataclass
                # mentioned_at is always the event_date (when the conversation/document occurred)
                extracted_fact = ExtractedFactType(
                    fact_text=fact_from_llm.fact,
                    fact_type=fact_from_llm.fact_type,
                    entities=list(fact_from_llm.entities or []),
                    # occurred_start/end: from LLM only, leave None if not provided
                    occurred_start=_parse_datetime(fact_from_llm.occurred_start, content_tz)
                    if fact_from_llm.occurred_start
                    else None,
                    occurred_end=_parse_datetime(fact_from_llm.occurred_end, content_tz)
                    if fact_from_llm.occurred_end
                    else None,
                    causal_relations=_convert_causal_relations(
                        fact_from_llm.causal_relations or [], extraction_group_start_idx, len(chunk_facts)
                    ),
                    content_index=content_index,
                    chunk_index=chunk_global_idx,
                    attachment_ids=_attachment_ids_for(fact_from_llm, chunk_text),
                    context=content.context,
                    # mentioned_at: always the event_date (when the conversation/document occurred)
                    mentioned_at=content.event_date,
                    metadata=content.metadata,
                    tags=content.tags,
                    observation_scopes=content.observation_scopes,
                )

                extracted_facts.append(extracted_fact)
                global_fact_idx += 1
                fact_idx_in_content += 1

    # Step 4: For verbatim mode, collapse to one fact per chunk with original text
    if config.retain_extraction_mode == "verbatim":
        extracted_facts = _collapse_to_verbatim(extracted_facts, chunks_metadata)

    # Step 5: Add time offsets to preserve ordering within each content
    _add_temporal_offsets(extracted_facts, contents)

    # Step 6: Auto-tag facts from label groups with tag=True
    _inject_label_tags(extracted_facts, config)
    _apply_default_observation_scopes(extracted_facts, config)

    return ExtractionResult(extracted_facts, chunks_metadata, total_usage)


def _collapse_to_verbatim(facts: list[ExtractedFactType], chunks: list[ChunkMetadata]) -> list[ExtractedFactType]:
    """
    For verbatim mode: ensure one fact per chunk with the original chunk text preserved.

    The LLM prompt asks for exactly one fact per chunk, but if it returns more,
    this collapses them: keeps the first fact as representative, overrides its
    fact_text with the raw chunk text, and merges entities from any extra facts.
    """
    # describe_placeholders for the same reason as chunks mode: verbatim copies the
    # chunk into the fact, and a raw ⟦hs-att:...⟧ token is not knowledge.
    chunk_text_map = {c.chunk_index: attachment_content.describe_placeholders(c.chunk_text) for c in chunks}
    # The fact becomes the entire chunk, so per-fact attribution no longer means
    # anything here: everything the chunk carries is part of this one fact.
    chunk_attachment_map = {
        c.chunk_index: list(dict.fromkeys(attachment_content.iter_placeholder_ids(c.chunk_text))) for c in chunks
    }
    seen: dict[int, ExtractedFactType] = {}
    result: list[ExtractedFactType] = []

    for fact in facts:
        if fact.chunk_index not in seen:
            fact.fact_text = chunk_text_map.get(fact.chunk_index, fact.fact_text)
            fact.attachment_ids = chunk_attachment_map.get(fact.chunk_index, fact.attachment_ids)
            seen[fact.chunk_index] = fact
            result.append(fact)
        else:
            # Merge entities from extra facts into the representative
            representative = seen[fact.chunk_index]
            for entity in fact.entities:
                if entity not in representative.entities:
                    representative.entities.append(entity)

    return result


def _parse_datetime(date_str: str, default_tz: tzinfo) -> datetime | None:
    """Parse an ISO datetime from the LLM; None when unparseable or a placeholder.

    A model sometimes writes an open-ended range as year 1 or 9999 ("since forever", "still
    ongoing"); that is an unknown bound, not a date (see ``stored_dates``).

    One with no UTC offset is read in ``default_tz``: the LLM copies clock times from the
    content as written, so they are local to the content's Event Date, not UTC (issue #6208).
    """
    from dateutil import parser as date_parser

    try:
        parsed = date_parser.isoparse(date_str)
    except Exception:
        return None
    if is_placeholder_date(parsed):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=default_tz)


def _content_timezone(content: RetainContent, config: Any) -> tzinfo:
    """The zone the LLM's offset-less times for ``content`` are read in.

    The content's own Event Date offset when it has one, else the bank's default zone.
    """
    event_date = content.event_date
    if isinstance(event_date, datetime) and event_date.tzinfo is not None:
        return event_date.tzinfo
    return bank_timezone(config)


def _convert_causal_relations(
    relations_from_llm, extraction_group_start_idx: int, extraction_group_size: int
) -> list[CausalRelationType]:
    """
    Convert causal relations from LLM format to ExtractedFact format.

    Adjusts target_fact_index from content-relative to global indices.
    """
    causal_relations = []
    for rel in relations_from_llm:
        target_fact_index = rel.target_fact_index
        if (
            not isinstance(target_fact_index, int)
            or isinstance(target_fact_index, bool)
            or not 0 <= target_fact_index < extraction_group_size
        ):
            continue
        causal_relation = CausalRelationType(
            relation_type=rel.relation_type,
            target_fact_index=extraction_group_start_idx + target_fact_index,
        )
        causal_relations.append(causal_relation)
    return causal_relations


def _add_temporal_offsets(facts: list[ExtractedFactType], contents: list[RetainContent]) -> None:
    """
    Add time offsets to preserve fact ordering across all contents.

    This allows retrieval to distinguish between facts from different documents/conversations
    even when they have the same base event_date, and also between facts within the same
    conversation.

    Uses absolute position across all facts to ensure unique timestamps.

    Modifies facts in place.
    """
    from .orchestrator import parse_datetime_flexible

    for i, fact in enumerate(facts):
        # Use absolute position across all facts to ensure uniqueness across different contents
        offset = timedelta(seconds=i * SECONDS_PER_FACT)

        # Apply offset to all temporal fields (handle both datetime objects and ISO strings)
        if fact.occurred_start:
            fact.occurred_start = parse_datetime_flexible(fact.occurred_start) + offset
        if fact.occurred_end:
            fact.occurred_end = parse_datetime_flexible(fact.occurred_end) + offset
        if fact.mentioned_at:
            fact.mentioned_at = parse_datetime_flexible(fact.mentioned_at) + offset


def _apply_default_observation_scopes(facts: list[ExtractedFactType], config) -> None:
    """Give facts whose retain declared no ``observation_scopes`` the bank's default.

    Stamped on the stored memory rather than resolved at consolidation time, so changing
    the default later never re-scopes memories already retained under the old one.
    """
    default = config.default_observation_scopes
    if not default:
        return
    for fact in facts:
        if fact.observation_scopes is None:
            fact.observation_scopes = default


def _inject_label_tags(facts: list[ExtractedFactType], config) -> None:
    """
    For label groups with tag=True, add extracted key:value label entities
    to each fact's tags list. Modifies facts in place.

    This lets entity labels double as tags, enabling filtering via the
    existing tags API without any extra query infrastructure.
    """
    labels_cfg = parse_entity_labels(config.entity_labels)
    if not labels_cfg:
        return
    tag_group_keys = label_tag_keys(labels_cfg)
    if not tag_group_keys:
        return
    for fact in facts:
        label_tags = split_label_tags(fact.entities, tag_group_keys)
        if label_tags:
            existing = set(fact.tags)
            fact.tags = fact.tags + [t for t in label_tags if t not in existing]
