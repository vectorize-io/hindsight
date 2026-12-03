"""An append keeps the stored chunks as they are, even when the chunker now cuts differently (#7212).

A changed chunk size stands in for a changed chunker: both move every boundary of a re-cut body.
Before the fix the append re-cut the whole stored body, so every chunk after the first moved
boundary counted as changed, was re-extracted, and its facts were dated at the append.

The frozen cases run the append under every setting that shapes the cut or the delta write: chunk
and structured chunk size, a strategy's own size, the delta batch size, the extraction modes, a
sync and an async (queued) retain, an explicit date, a one-chunk document and two appends in a row.
The fallback cases are the shapes where freezing does not apply; they must still append correctly.
"""

import dataclasses
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.memories import set_memories
from hindsight_api.engine.retain import fact_extraction
from hindsight_api.engine.retain.chunk_storage import compute_chunk_hash
from hindsight_api.engine.retain.fact_extraction import chunk_text
from hindsight_api.engine.retain.orchestrator import _chunk_ends_body
from tests.test_memories_extension import InMemoryMemories

TAIL_TEXT = "One more short message."
#: The stored text's date. Far from the test's clock, so a fact wrongly dated at the append shows.
SEED_DATE = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _ts() -> float:
    return datetime.now(timezone.utc).timestamp()


def _paragraph(i: int) -> str:
    return " ".join(f"Topic {i} fact {k}: the garden bed number {i} gets watered on day {k}." for k in range(8))


def _plain_text() -> tuple[str, str]:
    return "\n\n".join(_paragraph(i) for i in range(10)), TAIL_TEXT


def _turns() -> list[dict]:
    """The shape of #7212: assistant turns too long for one chunk."""
    turns = []
    for i in range(6):
        ts = f"2026-03-{i + 1:02d}T10:00:00Z"
        turns.append({"role": "user", "content": f"How does garden bed {i} work?", "timestamp": ts})
        turns.append({"role": "assistant", "content": _paragraph(i) * 3, "timestamp": ts})
    return turns


_TAIL_TURN = {"role": "user", "content": TAIL_TEXT, "timestamp": "2026-04-01T10:00:00Z"}


def _conversation() -> tuple[str, str]:
    return json.dumps(_turns()), json.dumps([_TAIL_TURN])


def _jsonl() -> tuple[str, str]:
    return "\n".join(json.dumps(t) for t in _turns()), json.dumps(_TAIL_TURN)


def _one_chunk() -> tuple[str, str]:
    return _paragraph(0), TAIL_TEXT


@dataclass
class Case:
    make_body: Callable[[], tuple[str, str]]
    seed_config: dict[str, Any]
    append_config: dict[str, Any]
    #: extra fields on the appended item (strategy, timestamp)
    append_item: dict[str, Any] = field(default_factory=dict)
    seed_item: dict[str, Any] = field(default_factory=dict)
    #: how the retains are sent: the engine call, a queued operation, or the HTTP API sync/async
    transport: str = "engine"
    appends: int = 1
    #: server-level settings (not overridable per bank), set on the server config for the test
    server_config: dict[str, Any] = field(default_factory=dict)
    #: the item carries its own date, so facts of the re-cut chunk take that date by design
    explicit_date: bool = False


_SMALL = {"retain_chunk_size": 1000}
_LARGE = {"retain_chunk_size": 2500}

FROZEN_CASES = {
    "plain_text": Case(_plain_text, _SMALL, _LARGE),
    "conversation": Case(_conversation, _SMALL, _LARGE),
    "jsonl": Case(_jsonl, _SMALL, _LARGE),
    "structured_chunk_size_changes": Case(
        _conversation,
        {"retain_chunk_size": 2500, "retain_structured_chunk_size": 1000},
        {"retain_chunk_size": 2500, "retain_structured_chunk_size": 2500},
    ),
    "strategy_sets_the_size": Case(
        _conversation,
        {"retain_strategies": {"small": {"retain_chunk_size": 1000}}},
        {"retain_strategies": {"small": {"retain_chunk_size": 2500}}},
        seed_item={"strategy": "small"},
        append_item={"strategy": "small"},
    ),
    "delta_batch_of_one_chunk": Case(_conversation, _SMALL, {**_LARGE, "retain_chunk_batch_size": 1}),
    "extraction_mode_verbatim": Case(
        _conversation,
        {**_SMALL, "retain_extraction_mode": "verbatim"},
        {**_LARGE, "retain_extraction_mode": "verbatim"},
    ),
    "extraction_mode_chunks": Case(
        _conversation, {**_SMALL, "retain_extraction_mode": "chunks"}, {**_LARGE, "retain_extraction_mode": "chunks"}
    ),
    "queued_async_retain": Case(_conversation, _SMALL, _LARGE, transport="queued"),
    "http_sync_retain": Case(_conversation, _SMALL, _LARGE, transport="http_sync"),
    "http_async_retain": Case(_conversation, _SMALL, _LARGE, transport="http_async"),
    "no_neighbour_context": Case(_conversation, _SMALL, _LARGE, server_config={"retain_chunk_context_tokens": 0}),
    "wide_neighbour_context": Case(_conversation, _SMALL, _LARGE, server_config={"retain_chunk_context_tokens": 4000}),
    "two_appends_in_a_row": Case(_conversation, _SMALL, _LARGE, appends=2),
    "explicit_date_on_the_append": Case(
        _conversation,
        _SMALL,
        _LARGE,
        append_item={"event_date": datetime(2026, 4, 1, 10, tzinfo=timezone.utc)},
        explicit_date=True,
    ),
    "one_chunk_document": Case(_one_chunk, _SMALL, _LARGE),
}


async def _chunks(memory, bank_id, document_id, request_context) -> list[str]:
    page = await memory.list_document_chunks(bank_id, document_id, limit=1000, request_context=request_context)
    return [c["chunk_text"] for c in sorted(page["items"], key=lambda c: c["chunk_index"])]


async def _units(memory, bank_id, document_id, request_context) -> list[dict]:
    page = await memory.list_memory_units(
        bank_id, document_id=document_id, fact_type=["world", "experience"], limit=1000, request_context=request_context
    )
    return page["items"]


def _chunk_index(unit: dict) -> int:
    return int(unit["chunk_id"].rsplit("_", 1)[1])


async def _retain(memory, bank_id, item, request_context, *, transport: str, api_client=None) -> None:
    if transport == "queued":
        await memory.submit_async_retain(bank_id, [item], request_context=request_context)
    elif transport in ("http_sync", "http_async"):
        if "event_date" in item:  # the HTTP API names the date `timestamp`
            item = {**{k: v for k, v in item.items() if k != "event_date"}, "timestamp": item["event_date"].isoformat()}
        response = await api_client.post(
            f"/v1/default/banks/{bank_id}/memories",
            json={"items": [item], "async": transport == "http_async"},
        )
        assert response.status_code == 200, response.text
    else:
        await memory.retain_batch_async(bank_id=bank_id, contents=[item], request_context=request_context)


class _StoreOwnedWithChunkHashes(InMemoryMemories):
    """The in-repo store-owned store, completed where the delta path needs it: the chunk hashes a
    real store reports on its document record (see ``document_chunk_state``) -- without them an
    append never tries delta -- and a ``retain`` that writes the facts and answers. It keeps no
    chunk or date per fact, so on this store the test checks the chunks and the body; the facts and
    their dates are checked on Postgres."""

    async def retain(self, bank_id, unit_ids, facts, document_id=None, **_kwargs):
        await self.index_facts(bank_id, unit_ids, facts, document_id=document_id)
        return {"seq": 0, "new_entities": 0}

    async def get_document_record(self, *, bank_id, document_id, include_text=False):
        record = await super().get_document_record(bank_id=bank_id, document_id=document_id, include_text=include_text)
        if record is not None:
            texts = self.documents[str(document_id)]["chunk_texts"]
            record["chunk_hashes"] = [compute_chunk_hash(t) for t in texts]
        return record


@pytest.fixture(params=["postgres", "store_owned"])
def store(request) -> Iterator[str]:
    """Run against Postgres and against a store that owns its documents and chunks itself."""
    if request.param == "store_owned":
        set_memories(_StoreOwnedWithChunkHashes({}))
        yield request.param
        set_memories(None)
    else:
        yield request.param


async def run_frozen_case(
    memory,
    request_context,
    case: Case,
    monkeypatch,
    api_client=None,
    *,
    check_facts: bool = True,
    before_append: Callable[[], None] | None = None,
) -> None:
    """Store a document, change the cut, append, and check only the last chunk was re-cut."""
    for name, value in case.server_config.items():
        monkeypatch.setattr(memory._config_resolver._global_config, name, value)
    clear_config_cache()

    body, tail = case.make_body()
    bank_id = f"test_append_freeze_{_ts()}"
    document_id = "long-conversation"
    try:
        await memory.update_bank_config(bank_id, case.seed_config, request_context=request_context)
        await _retain(
            memory,
            bank_id,
            {"content": body, "document_id": document_id, "event_date": SEED_DATE, **case.seed_item},
            request_context,
            transport=case.transport,
            api_client=api_client,
        )
        stored = await _chunks(memory, bank_id, document_id, request_context)
        units_before = await _units(memory, bank_id, document_id, request_context) if check_facts else []
        assert units_before or not check_facts

        # The cut changes: re-cutting the stored body now would move every boundary.
        await memory.update_bank_config(bank_id, case.append_config, request_context=request_context)
        if before_append is not None:
            before_append()
        for n in range(case.appends):
            before_this = await _chunks(memory, bank_id, document_id, request_context)
            await _retain(
                memory,
                bank_id,
                {"content": tail, "document_id": document_id, "update_mode": "append", **case.append_item},
                request_context,
                transport=case.transport,
                api_client=api_client,
            )
            after = await _chunks(memory, bank_id, document_id, request_context)
            # Every chunk but the last is kept byte for byte; the last is re-cut with the new text.
            assert after[: len(before_this) - 1] == before_this[:-1], f"append {n + 1} re-cut a stored chunk"
            assert TAIL_TEXT in after[-1]

        doc = await memory.get_document(document_id, bank_id, request_context=request_context)
        assert doc["original_text"].count(TAIL_TEXT) == case.appends, "every append must land exactly once"

        if not check_facts:
            return
        units_after = await _units(memory, bank_id, document_id, request_context)
        kept = {u["id"] for u in units_before} & {u["id"] for u in units_after}
        # Only the facts of the one re-cut chunk were replaced: every fact of an earlier chunk is kept.
        frozen_facts = {u["id"] for u in units_before if _chunk_index(u) < len(stored) - 1}
        assert frozen_facts <= kept, f"{len(frozen_facts - kept)} facts of untouched chunks were replaced"
        # A kept fact keeps its exact date.
        before_dates = {u["id"]: u["mentioned_at"] for u in units_before}
        after_by_id = {u["id"]: u for u in units_after}
        assert all(after_by_id[i]["mentioned_at"] == before_dates[i] for i in kept)
        if not case.explicit_date:
            # The re-cut chunk's facts are new rows dated when that chunk was first retained, the new
            # turn's facts included: it shares the one piece with the old text, and a piece has one
            # date. By design (#7212): back-dating the new turn beats re-dating the stored text.
            first_retained = min(
                datetime.fromisoformat(u["mentioned_at"]) for u in units_before if _chunk_index(u) == len(stored) - 1
            )
            assert first_retained - SEED_DATE < timedelta(seconds=5)
            replaced = [u for u in units_after if u["id"] not in kept]
            assert replaced
            # (plus the milliseconds extraction adds per fact to keep their order)
            assert all(
                timedelta(0) <= datetime.fromisoformat(u["mentioned_at"]) - first_retained < timedelta(seconds=5)
                for u in replaced
            ), [u["mentioned_at"] for u in replaced]
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(FROZEN_CASES.values()), ids=list(FROZEN_CASES))
async def test_append_after_a_chunker_change_re_cuts_only_the_last_chunk(
    memory, request_context, api_client, store, case: Case, monkeypatch
):
    await run_frozen_case(memory, request_context, case, monkeypatch, api_client, check_facts=store == "postgres")


@pytest.mark.asyncio
async def test_append_under_the_batch_api_sends_only_the_re_cut_chunk(memory, request_context, monkeypatch):
    """With HINDSIGHT_API_RETAIN_BATCH_ENABLED the chunks go to the provider's batch API in one job.
    The job must hold only the re-cut chunk and the new text, under the stored date. The mock LLM has
    no batch API, so the job is answered by the ordinary extraction it would otherwise run."""
    sent: list = []
    finished_at: list[datetime] = []
    real_extract = fact_extraction.extract_facts_from_contents

    async def batch_api(contents, llm_config, config, pool=None, operation_id=None, schema=None):
        sent.append(list(contents))
        try:
            return await real_extract(contents, llm_config, dataclasses.replace(config, retain_batch_enabled=False))
        finally:
            finished_at.append(datetime.now(timezone.utc))

    monkeypatch.setattr(fact_extraction, "extract_facts_from_contents_batch_api", batch_api)
    monkeypatch.setattr(memory._config_resolver._global_config, "retain_batch_enabled", True)
    clear_config_cache()
    seed_jobs: list[int] = []
    await run_frozen_case(
        memory,
        request_context,
        FROZEN_CASES["conversation"],
        monkeypatch,
        before_append=lambda: seed_jobs.append(len(sent)),
    )
    appended = [c for job in sent[seed_jobs[0] :] for c in job]
    assert 1 <= len(appended) <= 2, f"the append sent {len(appended)} chunks to the batch API"
    # Dated when the stored text was first retained: no later than the seed's last job finished.
    seed_done = finished_at[seed_jobs[0] - 1]
    assert all(c.event_date is not None and c.event_date <= seed_done for c in appended), [
        c.event_date for c in appended
    ]


# ---- shapes where the append cannot freeze: it re-cuts the whole body as before, and stays correct


async def _append_and_check(memory, request_context, bank_id, document_id, body, items) -> None:
    await memory.retain_batch_async(
        bank_id=bank_id, contents=[{"content": body, "document_id": document_id}], request_context=request_context
    )
    await memory.update_bank_config(bank_id, _LARGE, request_context=request_context)
    await memory.retain_batch_async(bank_id=bank_id, contents=items, request_context=request_context)
    chunks = await _chunks(memory, bank_id, document_id, request_context)
    assert any(TAIL_TEXT in c for c in chunks if c) or not any(chunks), "the appended text must be chunked"
    assert await _units(memory, bank_id, document_id, request_context), "the document must keep facts"


@pytest.mark.asyncio
async def test_append_of_items_with_different_fields_falls_back(memory, request_context):
    """Appended items whose tags differ stay separate items, so there is no single tail to cut."""
    bank_id = f"test_append_freeze_fields_{_ts()}"
    document_id = "doc"
    body, _ = _plain_text()
    try:
        await memory.update_bank_config(bank_id, _SMALL, request_context=request_context)
        await _append_and_check(
            memory,
            request_context,
            bank_id,
            document_id,
            body,
            [
                {"content": TAIL_TEXT, "document_id": document_id, "update_mode": "append", "tags": ["a"]},
                {"content": "And another one.", "document_id": document_id, "update_mode": "append", "tags": ["b"]},
            ],
        )
        doc = await memory.get_document(document_id, bank_id, request_context=request_context)
        assert "And another one." in doc["original_text"]
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
async def test_oversized_append_falls_back(memory, request_context, monkeypatch):
    """An append split into slices (HINDSIGHT_API_RETAIN_BATCH_TOKENS) keeps its own slice path."""
    bank_id = f"test_append_freeze_oversized_{_ts()}"
    document_id = "doc"
    body, _ = _plain_text()
    try:
        await memory.update_bank_config(bank_id, _SMALL, request_context=request_context)
        await memory.retain_batch_async(
            bank_id=bank_id, contents=[{"content": body, "document_id": document_id}], request_context=request_context
        )
        monkeypatch.setenv("HINDSIGHT_API_RETAIN_BATCH_TOKENS", "300")
        clear_config_cache()
        big_tail = TAIL_TEXT + " " + "\n\n".join(_paragraph(100 + i) for i in range(4))
        await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": big_tail, "document_id": document_id, "update_mode": "append"}],
            request_context=request_context,
        )
        doc = await memory.get_document(document_id, bank_id, request_context=request_context)
        assert doc["original_text"].startswith(body[:200])
        assert doc["original_text"].count(TAIL_TEXT) == 1
        chunks = await _chunks(memory, bank_id, document_id, request_context)
        assert any(TAIL_TEXT in c for c in chunks)
    finally:
        monkeypatch.delenv("HINDSIGHT_API_RETAIN_BATCH_TOKENS", raising=False)
        clear_config_cache()
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible  # reads the attachment rows to prove the image survived
async def test_append_to_a_document_with_attachments_keeps_them(memory, api_client, request_context):
    """An image sits in a chunk the append must not touch. Both knobs that shape a cut with
    attachments change in between: the chunk size and how many attachments one chunk may hold."""
    from tests.test_delta_retain_attachments import (
        DOCUMENT_ID,
        OTHER,
        OTHER_BYTES,
        PNG,
        PNG_BYTES,
        _assert_held,
        _image,
        _text,
    )

    bank_id = f"test_append_freeze_att_{_ts()}"
    try:
        config = {"retain_chunk_size": 200, "retain_max_attachments_per_chunk": 1}
        response = await api_client.patch(f"/v1/default/banks/{bank_id}/config", json={"updates": config})
        assert response.status_code == 200, response.text
        blocks = [_text("First section. " * 30), _image(PNG_BYTES), _text("Second section. " * 30)]
        blocks += [_image(OTHER_BYTES), _text("Third section. " * 30)]
        response = await api_client.post(
            f"/v1/default/banks/{bank_id}/memories",
            json={"items": [{"content": blocks, "document_id": DOCUMENT_ID}], "async": False},
        )
        assert response.status_code == 200, response.text
        stored = await _chunks(memory, bank_id, DOCUMENT_ID, request_context)
        assert len(stored) > 2, "the document must split for the append to have chunks to keep"
        await _assert_held(memory, bank_id, PNG, OTHER)

        config = {"retain_chunk_size": 600, "retain_max_attachments_per_chunk": 4}
        response = await api_client.patch(f"/v1/default/banks/{bank_id}/config", json={"updates": config})
        assert response.status_code == 200, response.text
        response = await api_client.post(
            f"/v1/default/banks/{bank_id}/memories",
            json={
                "items": [{"content": TAIL_TEXT, "document_id": DOCUMENT_ID, "update_mode": "append"}],
                "async": False,
            },
        )
        assert response.status_code == 200, response.text

        after = await _chunks(memory, bank_id, DOCUMENT_ID, request_context)
        assert after[: len(stored) - 1] == stored[:-1], "the append re-cut a stored chunk"
        assert TAIL_TEXT in after[-1]
        await _assert_held(memory, bank_id, PNG, OTHER)
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


# ---- the check that decides whether the stored chunks can be kept: does the last one end the body?

_ENDS_BODY_SHAPES = {
    # the issue's shape: a long turn cut into pieces, the last piece short
    "short_last_piece_of_a_long_turn": json.dumps(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "word " * 190 + "end."}]
    ),
    # a Python client's json.dumps escapes non-ASCII; the chunker writes it unescaped
    "escaped_non_ascii": json.dumps([{"role": "user", "content": f"Città {i} è bella, perché?"} for i in range(60)]),
    "raw_non_ascii": json.dumps(
        [{"role": "user", "content": f"Città {i} è bella, perché?"} for i in range(60)], ensure_ascii=False
    ),
    "jsonl": "\n".join(json.dumps({"role": "user", "content": f"turn {i} " * 20}) for i in range(30)),
    "plain_text": " ".join(f"Sentence {i} about gardens." for i in range(400)),
    # a turn that repeats ("continue") must not make a middle chunk look like the end
    "repeated_turns": json.dumps(
        [
            turn
            for i in range(20)
            for turn in (
                {"role": "assistant", "content": f"Step {i}: " + "dig the bed and water it. " * 4},
                {"role": "user", "content": "continue"},
            )
        ]
    ),
    # turns long enough to be cut into pieces, with "continue" alone in a chunk between them
    "split_turns_and_repeated_turns": json.dumps(
        [
            turn
            for i in range(4)
            for turn in (
                {"role": "assistant", "content": " ".join(f"Turn {i} sentence {k} is unique." for k in range(80))},
                {"role": "user", "content": "continue"},
            )
        ]
    ),
}


@pytest.mark.parametrize("body", list(_ENDS_BODY_SHAPES.values()), ids=list(_ENDS_BODY_SHAPES))
def test_the_last_chunk_ends_the_body_and_a_middle_one_does_not(body: str):
    """A middle chunk stands for a partly written document (an interrupted retain left the chunks
    after it unwritten): the append must then re-cut the whole body, so those still get extracted.
    The end-to-end fallback is `test_append_to_partially_written_document_saves_batch_by_batch`."""
    chunks = chunk_text(body, 900)
    assert len(chunks) > 2
    ends = [_chunk_ends_body(body, chunk, chunks[i - 1] if i else None) for i, chunk in enumerate(chunks)]
    assert ends == [False] * (len(chunks) - 1) + [True], ends
