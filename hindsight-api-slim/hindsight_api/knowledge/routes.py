"""HTTP routes for knowledge banks: ``/v1/default/knowledge-banks``."""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal
from urllib.parse import quote

import aiohttp
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..api.admission import admit_for
from ..api.content_disposition import content_disposition
from ..config import get_config
from ..engine.aiohttp_session import UpstreamHTTPError
from ..engine.search.tags import TagGroup, TagsMatch
from ..extensions.operation_validator import OperationValidationError
from ..models import RequestContext
from ..pagination import TRIM_TO_PAGE, trim_to
from .bank_config import KnowledgeBankOverrides, KnowledgeBankSettings
from .service import (
    IngestItem,
    IngestResult,
    KnowledgeBankConfig,
    KnowledgeBankError,
    KnowledgeBankInfo,
    KnowledgeService,
    SearchRequest,
    SearchResultItem,
    SearchTrace,
    get_knowledge_service,
)
from .store import ArmName, KnowledgeDocument, KnowledgePassage, SearchFilters, SearchHit

PREFIX = "/v1/default/knowledge-banks"


# --- models ---------------------------------------------------------------------------------


class KnowledgeBankConfigResponse(BaseModel):
    bank_id: str
    config: KnowledgeBankSettings = Field(
        description="Every per-bank ingest setting as the bank splits files with it: its override, else "
        "the server's default."
    )
    overrides: KnowledgeBankOverrides = Field(description="Only the settings this bank overrides.")


class KnowledgeBankConfigUpdate(BaseModel):
    updates: dict[str, Any] = Field(
        description="Settings to override (named as in `config`); a null value clears that override. "
        "Each change applies to files ingested after it: re-uploading an unchanged file re-splits it."
    )


class CreateKnowledgeBankRequest(BaseModel):
    bank_id: str = Field(description="Id of the new knowledge bank. It shares the id space of memory banks.")


class KnowledgeBankResponse(BaseModel):
    bank_id: str
    created_at: datetime | None
    document_count: int
    passage_count: int
    ready_count: int
    pending_count: int
    failed_count: int
    documents_by_media_type: dict[str, int]
    last_document_at: datetime | None = Field(
        default=None, description="When a document was last added or changed; null for an empty bank"
    )


class KnowledgeBankListResponse(BaseModel):
    banks: list[KnowledgeBankResponse]
    total: int = Field(description="Knowledge banks matching `q`, before paging")
    limit: int
    offset: int


class KnowledgeDeletedResponse(BaseModel):
    deleted: bool = True


_STRATEGY_FIELD = Field(
    default=None,
    description="Ingestion strategy for this item (one of the server's `HINDSIGHT_API_KB_INGEST_STRATEGIES`). Omit "
    "it and the server's default applies. A file whose type the strategy does not map is chunked as it is.",
)


class KnowledgeIngestTextItem(BaseModel):
    document_id: str | None = Field(default=None, description="Stable id; ingesting it again replaces the document.")
    text: str = Field(min_length=1)
    filename: str | None = Field(default=None, description="Defaults to <document_id>.md.")
    tags: list[str] = Field(default_factory=list)
    strategy: str | None = _STRATEGY_FIELD


class KnowledgeIngestRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    items: list[KnowledgeIngestTextItem] = Field(min_length=1, max_length=100)
    async_: bool = Field(
        default=False,
        alias="async",
        description="If true, queue each document and return at once (202), as the file ingest always does. "
        "If false, return once every document is searchable (default: false).",
    )


class KnowledgeIngestFileOptions(BaseModel):
    document_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    strategy: str | None = _STRATEGY_FIELD


class KnowledgeIngestFilesOptions(BaseModel):
    """The multipart ``request`` field: one entry per file, in order (or none)."""

    files: list[KnowledgeIngestFileOptions] = Field(default_factory=list)


class KnowledgeIngestResponse(BaseModel):
    document_ids: list[str] = Field(description="Every document ingested, in request order.")
    operation_ids: list[str] = Field(
        description="For each document that was queued, the one background operation that processes the whole "
        "ingest (the same id for all of them). Empty for a sync ingest."
    )
    unchanged_document_ids: list[str] = Field(
        default_factory=list, description="Documents identical to what is stored: nothing was queued for them."
    )


class KnowledgePassageResponse(BaseModel):
    index: int
    media_type: Literal["document", "image", "audio", "video", "text"] = Field(title="Knowledge Media Type")
    text: str | None = None
    page: int | None = Field(default=None, description="1-based page number (PDF pages and images).")
    start_ms: int | None = Field(default=None, description="Window start, for audio and video.")
    end_ms: int | None = None
    passage_url: str | None = Field(
        default=None, description="API path that streams this passage's page image or audio/video clip."
    )


class KnowledgeDocumentResponse(BaseModel):
    document_id: str
    filename: str | None
    content_type: str
    media_type: Literal["document", "image", "audio", "video", "text"] = Field(title="Knowledge Media Type")
    size_bytes: int
    status: Literal["pending", "processing", "ready", "failed"] = Field(title="Knowledge Document Status")
    error: str | None
    passage_count: int
    tags: list[str]
    created_at: datetime | None
    updated_at: datetime | None
    document_url: str = Field(description="API path that streams the original file.")
    source_document_id: str | None = Field(
        default=None, description="The document a pre-processing strategy split this one out of."
    )


class KnowledgeDocumentDetailResponse(KnowledgeDocumentResponse):
    passages: list[KnowledgePassageResponse]


class KnowledgeDocumentListResponse(BaseModel):
    documents: list[KnowledgeDocumentResponse]
    total: int


class KnowledgeTimeseriesBucket(BaseModel):
    time: datetime
    documents: int = Field(description="Documents first written in this bucket.")
    passages: int = Field(description="Passages those documents hold now.")


class KnowledgeTimeseriesResponse(BaseModel):
    bank_id: str
    period: Literal["1d", "7d", "30d", "90d"]
    trunc: Literal["hour", "day"]
    buckets: list[KnowledgeTimeseriesBucket]


class KnowledgeSearchRequest(BaseModel):
    query: str | None = Field(default=None, description="Text query.")
    query_image: str | None = Field(default=None, description="Base64 image to search with (alone or with text).")
    query_video: str | None = Field(
        default=None,
        description="Base64 MP4 clip to search with. Text, image and video can be combined: they are "
        "embedded together as one query.",
    )
    budget: Literal["low", "mid", "high"] = Field(
        default="mid",
        description="How deep the search ranks before `max_tokens` picks from it: low is fastest, high reaches "
        "the most candidates (as memory-bank recall's budget).",
    )
    max_tokens: int = Field(
        default=4096,
        ge=1,
        le=1_000_000,
        description="What the results may weigh in all, as the tokens of their text. Hits come best first, each "
        "text hit with the passages around it joined into its `text`, as many as fit; the rest of the budget widens the "
        "best hits' context. An image, page or clip costs a small fixed amount plus its text.",
    )
    tags: list[str] | None = Field(
        default=None, description="Filter by document tags, matched as memory-bank recall matches memory tags."
    )
    tags_match: TagsMatch = Field(
        default="any",
        description="How to match tags: 'any' (OR, includes untagged), 'all' (AND, includes untagged), "
        "'any_strict' (OR, excludes untagged), 'all_strict' (AND, excludes untagged), "
        "'exact' (set-equality, excludes untagged). With 'exact' and no tags (or []), only untagged documents match.",
    )
    tag_groups: list[TagGroup] | None = Field(
        default=None,
        description="Compound tag filter using boolean groups, as memory-bank recall takes it. Groups in the list "
        "are AND-ed. Each group is a leaf {tags, match} or compound {and: [...]}, {or: [...]}, {not: ...}. A leaf "
        "may set resolve='fuzzy' to match its tags against this bank's document tags by trigram similarity.",
    )
    document_ids: list[str] | None = None
    media_types: list[Literal["document", "image", "audio", "video", "text"]] | None = Field(
        default=None, title="Knowledge Media Types"
    )
    enable_reranking: bool | None = Field(
        default=None,
        description="false keeps the search's own order; true reranks the best hits when the server has a "
        "knowledge reranker (HINDSIGHT_API_KB_RERANKER_URL); without one, true does nothing. Unset follows the "
        "server's HINDSIGHT_API_KB_ENABLE_RERANKING (default true).",
    )
    trace: bool = Field(
        default=False,
        description="Also return how the search ranked and what the token budget kept: every ranked "
        "candidate with its score step by step, the keyword words and their weights, and each phase's time.",
    )


class KnowledgeTagItem(BaseModel):
    tag: str
    count: int = Field(description="How many of the bank's documents carry this tag")


class KnowledgeTagsResponse(BaseModel):
    """One page of a knowledge bank's document tags, most used first (as memory-bank `list_tags`)."""

    items: list[KnowledgeTagItem]
    total: int = Field(description="Distinct tags matching `q`, past this page too")
    limit: int
    offset: int


class KnowledgeSearchResult(KnowledgePassageResponse):
    document_id: str
    filename: str | None
    tags: list[str]
    document_url: str


class KnowledgeSearchTraceHit(BaseModel):
    """One ranked candidate: its score step by step, and what the token budget did with it."""

    rank: int = Field(description="Its place among all scored candidates, from 1")
    outcome: Literal["returned", "merged", "over_budget", "below_depth"] = Field(
        description="returned: a result of its own; merged: inside a better hit's text (merged_into_rank); "
        "over_budget: nothing of it fit in max_tokens; below_depth: ranked past what the budget level keeps"
    )
    result_rank: int | None = Field(default=None, description="Its place in `results`, from 1, when returned")
    merged_into_rank: int | None = Field(default=None, description="The rank of the hit whose text holds it")
    document_id: str
    filename: str | None
    index: int
    media_type: Literal["document", "image", "audio", "video", "text"] = Field(title="Knowledge Media Type")
    page: int | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    snippet: str | None = Field(default=None, description="The start of the passage's own text")
    score: float = Field(description="The final score it was ranked by; comparable within this search only")
    found_by: list[str] = Field(
        description="The candidate searches that found it: vector, extra_vectors, keyword, document "
        "(a text passage of one of the best documents)"
    )
    similarity: float = Field(description="Cosine similarity of the query and the passage's main vector")
    roles: dict[str, float] = Field(
        description="Best similarity of each extra vector (band, page_text, unit, sentence)"
    )
    passage_score: float = Field(description="The similarity with the extra vectors mixed in")
    with_document: float = Field(description="Averaged with its document's best passage score")
    keyword: float = Field(description="Keyword score: the summed IDF of the query words it contains")


class KnowledgeTraceArmHit(BaseModel):
    document_id: str
    index: int
    score: float = Field(description="Its score in this search: cosine similarity, or ts_rank_cd for keywords")


class KnowledgeTraceArm(BaseModel):
    """One candidate search, with its own list, best first."""

    name: ArmName
    results: list[KnowledgeTraceArmHit]


class KnowledgeTraceBudgetStep(BaseModel):
    """One step of filling max_tokens, in order."""

    action: Literal["window", "alone", "media", "merged", "widened", "skipped"] = Field(
        description="window: a text hit with its free neighbours; alone: no room for its neighbours; media: an "
        "image, page or clip; merged: already inside a better hit's result; widened: leftover budget added a "
        "passage to a result (5 at most); skipped: nothing of it fit"
    )
    rank: int = Field(description="The candidate's rank")
    document_id: str
    first: int = Field(description="The window's first passage after this step")
    last: int = Field(description="The window's last passage after this step")
    tokens: int = Field(description="Tokens this step added")
    total: int = Field(description="Tokens used after this step")
    into_rank: int | None = Field(default=None, description="For merged: the rank of the hit whose result holds it")


class KnowledgeSearchTrace(BaseModel):
    budget: Literal["low", "mid", "high"]
    depth: int = Field(description="How many of the scored candidates the budget level keeps for max_tokens")
    max_tokens: int
    tokens_used: int = Field(description="What the results weigh, in tokens of their text")
    candidates: int = Field(description="Passages the candidate searches found, before scoring")
    keyword_weight: float = Field(description="The keyword score's share of the final score")
    keyword_terms: dict[str, float] = Field(
        description="Each query word the keyword search used, with its IDF; a word less than half as rare (IDF) "
        "as the query's rarest word is left out, unless its IDF reaches 2 (in under ~13% of the bank's passages)"
    )
    timings_ms: dict[str, float] = Field(
        description="Each phase's time: open_bank, embed, store.search (and its store.* parts), rerank, context"
    )
    candidate_searches: list[KnowledgeTraceArm] = Field(description="Step 1: each candidate search's own list")
    hits: list[KnowledgeSearchTraceHit] = Field(description="Steps 2-3: every candidate scored, best first")
    budget_steps: list[KnowledgeTraceBudgetStep] = Field(description="Step 4: how max_tokens was filled, in order")


class KnowledgeSearchResponse(BaseModel):
    """Results best first. Ranks are what a caller compares: scores are fused per query and mean nothing
    across responses, so a result does not carry one; ``trace: true`` returns them, step by step."""

    results: list[KnowledgeSearchResult]
    trace: KnowledgeSearchTrace | None = None


# --- mapping --------------------------------------------------------------------------------


def _doc_url(bank_id: str, document_id: str) -> str:
    return f"{PREFIX}/{quote(bank_id, safe='')}/documents/{quote(document_id, safe='')}"


def bank_response(info: KnowledgeBankInfo) -> KnowledgeBankResponse:
    s = info.stats
    return KnowledgeBankResponse(
        bank_id=info.bank_id,
        created_at=info.created_at,
        document_count=s.document_count,
        passage_count=s.passage_count,
        ready_count=s.ready_count,
        pending_count=s.pending_count,
        failed_count=s.failed_count,
        documents_by_media_type=s.by_media_type,
        last_document_at=s.last_document_at,
    )


def document_response(bank_id: str, d: KnowledgeDocument) -> KnowledgeDocumentResponse:
    return KnowledgeDocumentResponse(
        document_id=d.document_id,
        filename=d.filename,
        content_type=d.content_type,
        media_type=d.media_type,
        size_bytes=d.size_bytes,
        status=d.status,
        error=d.error,
        passage_count=d.passage_count,
        tags=d.tags,
        created_at=d.created_at,
        updated_at=d.updated_at,
        document_url=f"{_doc_url(bank_id, d.document_id)}/file",
        source_document_id=d.source_document_id,
    )


def passage_response(bank_id: str, d: KnowledgeDocument, p: KnowledgePassage) -> KnowledgePassageResponse:
    return KnowledgePassageResponse(
        index=p.index,
        media_type=d.media_type,
        text=p.text,
        page=p.page,
        start_ms=p.start_ms,
        end_ms=p.end_ms,
        passage_url=f"{_doc_url(bank_id, d.document_id)}/passages/{p.index}/media" if p.media_key else None,
    )


def search_result(bank_id: str, hit: SearchHit) -> KnowledgeSearchResult:
    d = hit.document
    return KnowledgeSearchResult(
        **passage_response(bank_id, d, hit.passage).model_dump(),
        document_id=d.document_id,
        filename=d.filename,
        tags=d.tags,
        document_url=f"{_doc_url(bank_id, d.document_id)}/file",
    )


def item_result(bank_id: str, item: SearchResultItem) -> KnowledgeSearchResult:
    """A hit as the API returns it: a text hit's ``text`` is the run of passages the budget gave it, the
    matched one (``index``) and the text around it; a context field beside it said the same thing twice."""
    result = search_result(bank_id, item.hit)
    if item.context is not None:
        result.text = item.context
    return result


#: How much of a passage's own text a trace shows: enough to recognise it.
TRACE_SNIPPET_CHARS = 200


def trace_response(body: KnowledgeSearchRequest, trace: SearchTrace, returned: list[SearchHit]) -> KnowledgeSearchTrace:
    scored = trace.store.scored or [t.hit for t in trace.hits]
    rank_of = {id(h): n for n, h in enumerate(scored, 1)}
    result_rank = {id(hit): n for n, hit in enumerate(returned, 1)}
    outcome_of = {id(t.hit): t for t in trace.hits}
    hits = []
    for n, h in enumerate(scored, 1):
        traced, explain, text = outcome_of.get(id(h)), h.explain, h.passage.text
        hits.append(
            KnowledgeSearchTraceHit(
                rank=n,
                outcome=traced.outcome if traced else "below_depth",
                result_rank=result_rank.get(id(h)),
                merged_into_rank=rank_of.get(id(traced.merged_into)) if traced and traced.merged_into else None,
                document_id=h.document.document_id,
                filename=h.document.filename,
                index=h.passage.index,
                media_type=h.document.media_type,
                page=h.passage.page,
                start_ms=h.passage.start_ms,
                end_ms=h.passage.end_ms,
                snippet=text[:TRACE_SNIPPET_CHARS] if text else None,
                score=h.score,
                found_by=explain.found_by if explain else [],
                similarity=explain.similarity if explain else h.score,
                roles=explain.roles if explain else {},
                passage_score=explain.passage_score if explain else h.score,
                with_document=explain.with_document if explain else h.score,
                keyword=explain.keyword if explain else 0.0,
            )
        )
    return KnowledgeSearchTrace(
        budget=body.budget,
        depth=len(trace.hits),
        max_tokens=body.max_tokens,
        tokens_used=trace.tokens_used,
        candidates=trace.store.candidates,
        keyword_weight=trace.store.keyword_weight,
        keyword_terms=trace.store.keyword_terms,
        timings_ms={phase: round(seconds * 1000, 1) for phase, seconds in trace.seconds.items()},
        candidate_searches=[
            KnowledgeTraceArm(
                name=name,
                results=[KnowledgeTraceArmHit(document_id=a.document_id, index=a.index, score=a.score) for a in arm],
            )
            for name, arm in trace.store.arms.items()
        ],
        hits=hits,
        budget_steps=[
            KnowledgeTraceBudgetStep(
                action=st.action,
                rank=rank_of.get(id(st.hit), 0),
                document_id=st.document_id,
                first=st.first,
                last=st.last,
                tokens=st.tokens,
                total=st.total,
                into_rank=rank_of.get(id(st.into)) if st.into is not None else None,
            )
            for st in trace.budget_steps
        ],
    )


def config_response(state: KnowledgeBankConfig) -> KnowledgeBankConfigResponse:
    return KnowledgeBankConfigResponse(bank_id=state.bank_id, config=state.settings, overrides=state.overrides)


def _ingest_response(result: IngestResult) -> KnowledgeIngestResponse:
    return KnowledgeIngestResponse(
        document_ids=result.document_ids,
        operation_ids=[op for op in result.operation_ids if op is not None],
        unchanged_document_ids=result.unchanged_document_ids,
    )


def _content_type(upload: UploadFile) -> str:
    """The upload's type; a generic one is guessed from the filename, so a download comes back typed."""
    declared = (upload.content_type or "").split(";")[0].strip()
    if declared and declared != "application/octet-stream":
        return declared
    return mimetypes.guess_type(upload.filename or "")[0] or "application/octet-stream"


def _http_error(exc: Exception) -> HTTPException:
    # A store shedding the call (indexing behind its writers) is "not now": 503 with Retry-After, the
    # memory banks' own rule, not a 500 that tells a bulk ingest its request is broken. Imported here:
    # api/http.py builds this router, so a module-level import would load the whole of it first.
    from ..api.http import _store_unavailable

    unavailable = _store_unavailable(exc)
    if unavailable is not None:
        return unavailable
    if isinstance(exc, KnowledgeBankError):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    if isinstance(exc, OperationValidationError):
        return HTTPException(status_code=exc.status_code, detail=exc.reason)
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, aiohttp.ClientError | UpstreamHTTPError):
        # The embedder is a remote server here: its outage is ours to report, not a crash.
        return HTTPException(status_code=503, detail=f"knowledge embedder unavailable: {exc}")
    if isinstance(exc, TimeoutError):
        # The embedder's or the database's: a statement past the command timeout raises it too, and
        # calling every timeout an embedder outage sent a failed bank delete looking at the wrong thing.
        return HTTPException(status_code=503, detail="timed out waiting for the embedder or the database")
    raise exc


def _content_disposition(filename: str | None) -> dict[str, str]:
    if not filename:
        return {}
    return {"Content-Disposition": content_disposition("inline", filename)}


# --- router ---------------------------------------------------------------------------------


def _require_enabled() -> None:
    # Checked per request rather than at mount time, so a test (or an operator) can flip the flag
    # without rebuilding the app; with it off the server answers as if the routes did not exist.
    if not get_config().enable_kb:
        raise HTTPException(status_code=404, detail="Not Found")


def _require_config_writes() -> None:
    # The memory banks' switch for per-bank config writes covers these too: an operator who froze
    # bank settings froze all of them.
    if not get_config().enable_bank_config_api:
        raise HTTPException(
            status_code=404,
            detail="Bank configuration API is disabled. Set HINDSIGHT_API_ENABLE_BANK_CONFIG_API=true to re-enable.",
        )


def build_router(get_request_context: Callable[..., RequestContext]) -> APIRouter:
    router = APIRouter(
        prefix=PREFIX,
        tags=["Knowledge Banks"],
        dependencies=[Depends(_require_enabled)],
    )

    def service(request: Request) -> KnowledgeService:
        return get_knowledge_service(request.app.state.memory)

    @router.post(
        "",
        response_model=KnowledgeBankResponse,
        summary="Create a knowledge bank",
        operation_id="create_knowledge_bank",
    )
    async def create_bank(
        body: CreateKnowledgeBankRequest, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeBankResponse:
        try:
            return bank_response(await service(request).create_bank(body.bank_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.get(
        "",
        response_model=KnowledgeBankListResponse,
        summary="List knowledge banks",
        operation_id="list_knowledge_banks",
    )
    async def list_banks(
        request: Request,
        limit: Annotated[
            int,
            Query(
                ge=0, description="Maximum number of knowledge banks to return. Values above 1000 are trimmed to 1000."
            ),
            TRIM_TO_PAGE,
        ] = 100,
        offset: int = Query(default=0, ge=0),
        q: str | None = Query(default=None, description="Part of the bank id, case-insensitive"),
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeBankListResponse:
        try:
            page = await service(request).list_banks(rc, limit=limit, offset=offset, q=q)
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeBankListResponse(
            banks=[bank_response(b) for b in page.banks], total=page.total, limit=limit, offset=offset
        )

    @router.get(
        "/{bank_id}",
        response_model=KnowledgeBankResponse,
        summary="Get a knowledge bank",
        operation_id="get_knowledge_bank",
    )
    async def get_bank(
        bank_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeBankResponse:
        try:
            return bank_response(await service(request).get_bank(bank_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.delete(
        "/{bank_id}",
        response_model=KnowledgeDeletedResponse,
        summary="Delete a knowledge bank and everything in it",
        operation_id="delete_knowledge_bank",
    )
    async def delete_bank(
        bank_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeDeletedResponse:
        try:
            await service(request).delete_bank(bank_id, rc)
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeDeletedResponse()

    # `overrides` lists only what the bank sets: its unset fields are left out, not sent as null.
    @router.get(
        "/{bank_id}/config",
        response_model=KnowledgeBankConfigResponse,
        response_model_exclude_none=True,
        summary="Get a knowledge bank's ingest settings",
        operation_id="get_knowledge_bank_config",
    )
    async def get_bank_config(
        bank_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeBankConfigResponse:
        try:
            return config_response(await service(request).get_bank_config(bank_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.patch(
        "/{bank_id}/config",
        response_model=KnowledgeBankConfigResponse,
        response_model_exclude_none=True,
        summary="Override a knowledge bank's ingest settings",
        operation_id="update_knowledge_bank_config",
        dependencies=[Depends(_require_config_writes)],
    )
    async def update_bank_config(
        bank_id: str,
        body: KnowledgeBankConfigUpdate,
        request: Request,
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeBankConfigResponse:
        try:
            return config_response(await service(request).update_bank_config(bank_id, body.updates, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.delete(
        "/{bank_id}/config",
        response_model=KnowledgeBankConfigResponse,
        response_model_exclude_none=True,
        summary="Reset a knowledge bank's ingest settings to the server's",
        operation_id="reset_knowledge_bank_config",
        dependencies=[Depends(_require_config_writes)],
    )
    async def reset_bank_config(
        bank_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeBankConfigResponse:
        try:
            return config_response(await service(request).reset_bank_config(bank_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.get(
        "/{bank_id}/stats/timeseries",
        response_model=KnowledgeTimeseriesResponse,
        summary="Documents and passages added over time",
        operation_id="get_knowledge_bank_timeseries",
    )
    async def get_timeseries(
        bank_id: str,
        request: Request,
        period: Literal["1d", "7d", "30d", "90d"] = Query(default="7d"),
        media_type: Literal["document", "image", "audio", "video", "text"] | None = Query(
            default=None, description="Only documents of this media type."
        ),
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeTimeseriesResponse:
        trunc: Literal["hour", "day"] = "hour" if period == "1d" else "day"
        try:
            buckets = await service(request).timeseries(bank_id, period, trunc, rc, media_type=media_type)
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeTimeseriesResponse(
            bank_id=bank_id,
            period=period,
            trunc=trunc,
            buckets=[
                KnowledgeTimeseriesBucket(time=b.time, documents=b.documents, passages=b.passages) for b in buckets
            ],
        )

    @router.post(
        "/{bank_id}/files/ingest",
        response_model=KnowledgeIngestResponse,
        status_code=202,
        summary="Ingest files (PDF, images, audio, video, text, Office)",
        description="Each file becomes one document, chunked into passages (or pre-processed first by the "
        "extension its ingestion strategy maps its type to) and embedded in the background. Poll the operation "
        "(GET /v1/default/knowledge-banks/{bank_id}/operations/{operation_id}), or the document's status, to "
        "know when it is searchable.",
        operation_id="ingest_knowledge_files",
    )
    async def ingest_files(
        bank_id: str,
        request: Request,
        files: list[UploadFile] = File(...),
        options: str | None = Form(default=None, alias="request"),
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeIngestResponse:
        try:
            parsed = (
                KnowledgeIngestFilesOptions.model_validate(json.loads(options))
                if options
                else KnowledgeIngestFilesOptions()
            )
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid 'request' field: {exc}") from exc
        if parsed.files and len(parsed.files) != len(files):
            raise HTTPException(status_code=400, detail="'request.files' must have one entry per file")
        items = []
        for i, upload in enumerate(files):
            opts = parsed.files[i] if parsed.files else KnowledgeIngestFileOptions()
            items.append(
                IngestItem(
                    # Not read: Starlette spooled it to disk, and the service reads it from there in pieces.
                    data=b"",
                    file=upload.file,
                    filename=upload.filename,
                    content_type=_content_type(upload),
                    document_id=opts.document_id,
                    tags=opts.tags,
                    strategy=opts.strategy,
                )
            )
        try:
            result = await service(request).ingest(bank_id, items, rc)
        except Exception as exc:
            raise _http_error(exc) from exc
        return _ingest_response(result)

    @router.post(
        "/{bank_id}/ingest",
        response_model=KnowledgeIngestResponse,
        summary="Ingest text documents",
        description="Synchronous by default: returns once every document is searchable. With `async: true` "
        "each document is queued instead (202) and its operation returned.",
        responses={202: {"model": KnowledgeIngestResponse, "description": "Queued (`async: true`)"}},
        operation_id="ingest_knowledge_texts",
    )
    async def ingest_texts(
        bank_id: str,
        body: KnowledgeIngestRequest,
        request: Request,
        response: Response,
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeIngestResponse:
        items = [
            IngestItem(
                data=d.text.encode(),
                filename=d.filename,
                content_type="text/markdown",
                document_id=d.document_id,
                tags=d.tags,
                strategy=d.strategy,
            )
            for d in body.items
        ]
        try:
            result = await service(request).ingest(bank_id, items, rc, wait=not body.async_)
        except Exception as exc:
            raise _http_error(exc) from exc
        if body.async_:
            response.status_code = 202
        return _ingest_response(result)

    @router.get(
        "/{bank_id}/documents",
        response_model=KnowledgeDocumentListResponse,
        summary="List documents",
        operation_id="list_knowledge_documents",
    )
    async def list_documents(
        bank_id: str,
        request: Request,
        limit: Annotated[
            int,
            Query(ge=1, description="Maximum number of documents to return. Values above 500 are trimmed to 500."),
            trim_to(500),
        ] = 50,
        offset: int = Query(default=0, ge=0),
        q: str | None = Query(default=None, description="Substring of the id or filename."),
        status: str | None = Query(default=None),
        media_type: str | None = Query(default=None),
        tags: list[str] | None = Query(default=None),
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeDocumentListResponse:
        try:
            page = await service(request).list_documents(
                bank_id, rc, limit=limit, offset=offset, query=q, status=status, media_type=media_type, tags=tags
            )
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeDocumentListResponse(
            documents=[document_response(bank_id, d) for d in page.documents], total=page.total
        )

    # Document ids may contain "/" (#6910), so they use the :path converter like the memory-bank
    # document routes (#92). The suffixed routes go first: the bare GET would otherwise swallow
    # ".../file" and ".../passages/{index}/media" into the id.
    @router.get(
        "/{bank_id}/documents/{document_id:path}/file",
        summary="Download a document's original file",
        operation_id="get_knowledge_document_file",
        response_class=StreamingResponse,
    )
    async def get_file(
        bank_id: str, document_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> StreamingResponse:
        try:
            opened = await service(request).open_file(bank_id, document_id, rc)
        except Exception as exc:
            raise _http_error(exc) from exc
        return StreamingResponse(
            opened.stream, media_type=opened.content_type, headers=_content_disposition(opened.filename)
        )

    @router.get(
        "/{bank_id}/documents/{document_id:path}/passages/{index}/media",
        summary="Stream a passage's media (page image, image, audio or video window)",
        operation_id="get_knowledge_passage_media",
        response_class=StreamingResponse,
    )
    async def get_passage_media(
        bank_id: str, document_id: str, index: int, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> StreamingResponse:
        try:
            opened = await service(request).open_passage_media(bank_id, document_id, index, rc)
        except Exception as exc:
            raise _http_error(exc) from exc
        return StreamingResponse(
            opened.stream, media_type=opened.content_type, headers={"Cache-Control": "private, max-age=3600"}
        )

    @router.get(
        "/{bank_id}/documents/{document_id:path}",
        response_model=KnowledgeDocumentDetailResponse,
        summary="Get a document and its passages",
        operation_id="get_knowledge_document",
    )
    async def get_document(
        bank_id: str, document_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeDocumentDetailResponse:
        try:
            detail = await service(request).get_document(bank_id, document_id, rc)
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeDocumentDetailResponse(
            **document_response(bank_id, detail.document).model_dump(),
            passages=[passage_response(bank_id, detail.document, p) for p in detail.passages],
        )

    @router.delete(
        "/{bank_id}/documents/{document_id:path}",
        response_model=KnowledgeDeletedResponse,
        summary="Delete a document",
        operation_id="delete_knowledge_document",
    )
    async def delete_document(
        bank_id: str, document_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> KnowledgeDeletedResponse:
        try:
            await service(request).delete_document(bank_id, document_id, rc)
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeDeletedResponse()

    # --- background jobs: a knowledge bank's own, since /v1/default/banks/{bank_id}/operations is
    # memory banks only. Same job table, engine code and response shapes as the memory routes.
    from ..api.http import (
        CancelOperationResponse,
        DeleteOperationResponse,
        OperationResponse,
        OperationsListResponse,
        OperationStatusResponse,
        RetryOperationResponse,
    )

    def _operation_uuid(operation_id: str) -> None:
        try:
            uuid.UUID(operation_id)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid operation_id format: {operation_id}") from None

    @router.get(
        "/{bank_id}/operations",
        response_model=OperationsListResponse,
        summary="List a knowledge bank's background operations, most recent first",
        operation_id="list_knowledge_bank_operations",
    )
    async def list_operations(
        bank_id: str,
        request: Request,
        status: str | None = Query(
            default=None, description="Filter by status: pending, processing, completed, failed, or cancelled"
        ),
        type: str | None = Query(default=None, description="Filter by operation type"),
        limit: Annotated[
            int,
            Query(ge=1, description="Maximum number of operations to return. Values above 100 are trimmed to 100."),
            trim_to(100),
        ] = 20,
        offset: int = Query(default=0, ge=0),
        exclude_parents: bool = Query(default=False, description="Exclude parent batch operations from results"),
        rc: RequestContext = Depends(get_request_context),
    ) -> OperationsListResponse:
        try:
            result = await service(request).list_operations(
                bank_id,
                rc,
                status=status,
                task_type=type,
                limit=limit,
                offset=offset,
                exclude_parents=exclude_parents,
            )
        except Exception as exc:
            raise _http_error(exc) from exc
        return OperationsListResponse(
            bank_id=bank_id,
            total=result["total"],
            limit=limit,
            offset=offset,
            operations=[OperationResponse(**op) for op in result["operations"]],
        )

    @router.get(
        "/{bank_id}/operations/{operation_id}",
        response_model=OperationStatusResponse,
        summary="Get a knowledge bank operation's status",
        operation_id="get_knowledge_bank_operation",
    )
    async def get_operation(
        bank_id: str,
        operation_id: str,
        request: Request,
        include_payload: bool = Query(default=False, description="Include the raw task payload in the response."),
        rc: RequestContext = Depends(get_request_context),
    ) -> OperationStatusResponse:
        _operation_uuid(operation_id)
        try:
            result = await service(request).get_operation(bank_id, operation_id, rc, include_payload=include_payload)
        except Exception as exc:
            raise _http_error(exc) from exc
        return OperationStatusResponse(**result)

    @router.delete(
        "/{bank_id}/operations/{operation_id}",
        response_model=CancelOperationResponse,
        summary="Cancel a pending or in-flight knowledge bank operation",
        operation_id="cancel_knowledge_bank_operation",
    )
    async def cancel_operation(
        bank_id: str, operation_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> CancelOperationResponse:
        _operation_uuid(operation_id)
        try:
            return CancelOperationResponse(**await service(request).cancel_operation(bank_id, operation_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.post(
        "/{bank_id}/operations/{operation_id}/retry",
        response_model=RetryOperationResponse,
        summary="Retry a failed or cancelled knowledge bank operation",
        operation_id="retry_knowledge_bank_operation",
    )
    async def retry_operation(
        bank_id: str, operation_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> RetryOperationResponse:
        _operation_uuid(operation_id)
        try:
            return RetryOperationResponse(**await service(request).retry_operation(bank_id, operation_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.delete(
        "/{bank_id}/operations/{operation_id}/delete",
        response_model=DeleteOperationResponse,
        summary="Delete a finished knowledge bank operation's record",
        operation_id="delete_knowledge_bank_operation",
    )
    async def delete_operation(
        bank_id: str, operation_id: str, request: Request, rc: RequestContext = Depends(get_request_context)
    ) -> DeleteOperationResponse:
        _operation_uuid(operation_id)
        try:
            return DeleteOperationResponse(**await service(request).delete_operation(bank_id, operation_id, rc))
        except Exception as exc:
            raise _http_error(exc) from exc

    @router.get(
        "/{bank_id}/tags",
        response_model=KnowledgeTagsResponse,
        summary="List a knowledge bank's document tags, with how many documents carry each",
        operation_id="list_knowledge_bank_tags",
    )
    async def list_tags(
        bank_id: str,
        request: Request,
        q: str | None = Query(
            default=None,
            description="Wildcard pattern to filter tags (e.g. 'team:*'). Use '*' as wildcard. Case-insensitive.",
        ),
        limit: Annotated[
            int,
            Query(ge=0, description="Maximum number of tags to return. Values above 1000 are trimmed to 1000."),
            TRIM_TO_PAGE,
        ] = 100,
        offset: int = Query(default=0, ge=0),
        rc: RequestContext = Depends(get_request_context),
    ) -> KnowledgeTagsResponse:
        try:
            page = await service(request).list_tags(bank_id, rc, pattern=q, limit=limit, offset=offset)
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeTagsResponse(
            items=[KnowledgeTagItem(tag=t.tag, count=t.documents) for t in page.tags],
            total=page.total,
            limit=limit,
            offset=offset,
        )

    @router.post(
        "/{bank_id}/search",
        response_model=KnowledgeSearchResponse,
        summary="Search passages by meaning: a text, image or video query, alone or combined",
        operation_id="search_knowledge_bank",
    )
    async def search(
        bank_id: str,
        body: KnowledgeSearchRequest,
        request: Request,
        rc: RequestContext = Depends(get_request_context),
        _admit: None = Depends(admit_for("kb_search")),
    ) -> KnowledgeSearchResponse:
        try:
            image = base64.b64decode(body.query_image, validate=True) if body.query_image else None
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="query_image must be base64") from exc
        try:
            video = base64.b64decode(body.query_video, validate=True) if body.query_video else None
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="query_video must be base64") from exc
        filters = SearchFilters(
            tags=body.tags,
            tags_match=body.tags_match,
            tag_groups=body.tag_groups,
            document_ids=body.document_ids,
            media_types=list(body.media_types) if body.media_types else None,
        )
        trace = SearchTrace() if body.trace else None
        # Imported here for the reason `_http_error` gives.
        from ..api.http import run_task_cancellable_on_disconnect

        try:
            # A caller who hangs up stops the search (499) instead of leaving it to run.
            hits = await run_task_cancellable_on_disconnect(
                request,
                service(request).search(
                    bank_id,
                    SearchRequest(
                        query=body.query,
                        query_image=image,
                        query_video=video,
                        filters=filters,
                        max_tokens=body.max_tokens,
                        budget=body.budget,
                        enable_reranking=body.enable_reranking,
                    ),
                    rc,
                    trace,
                ),
                operation="kb_search",
                bank_id=bank_id,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise _http_error(exc) from exc
        return KnowledgeSearchResponse(
            results=[item_result(bank_id, h) for h in hits],
            trace=trace_response(body, trace, [h.hit for h in hits]) if trace is not None else None,
        )

    return router
