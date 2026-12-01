"""An oversized JSON entry is split into valid entries that keep its other fields.

A conversation turn, JSONL line or lone JSON object larger than the structured chunk size
used to be cut as plain text: only the first piece kept ``role`` and ``timestamp``, so
extraction guessed the speaker of every later piece (issues #6963, #2548). Now the entry's
largest field is split and every piece carries the rest of the entry, within the limit.
"""

import json
import random

import pytest

from hindsight_api.engine.retain.fact_extraction import (
    _RECURSIVE_TEXT_SEPARATORS,
    _iter_recursive_splits,
    chunk_text,
)


def _assert_within(chunks: list[str], limit: int) -> None:
    for chunk in chunks:
        assert len(chunk) <= limit, f"{len(chunk)} > {limit}: {chunk[:80]!r}"


def _assert_rechunk_stable(chunks: list[str], max_chars: int, structured: int | None) -> None:
    for chunk in chunks:
        assert chunk_text(chunk, max_chars, structured_chunk_size=structured) == [chunk]


def test_long_string_turn_keeps_role_and_timestamp_on_every_piece():
    content = ("The assistant recommends Postgres for this workload. " * 120).strip()
    turns = [
        {"role": "user", "content": "Which database?"},
        # Field order matters: role before the content, timestamp after it.
        {"role": "assistant", "content": content, "timestamp": "2026-06-15T17:22:29Z"},
    ]
    chunks = chunk_text(json.dumps(turns), 1000)

    assert json.loads(chunks[0]) == [turns[0]]
    pieces = [json.loads(chunk) for chunk in chunks[1:]]
    assert len(pieces) > 1
    for piece in pieces:
        assert len(piece) == 1
        assert list(piece[0]) == ["role", "content", "timestamp"]
        assert piece[0]["role"] == "assistant"
        assert piece[0]["timestamp"] == "2026-06-15T17:22:29Z"
    assert "".join(piece[0]["content"] for piece in pieces) == content
    _assert_within(chunks, 1000)
    _assert_rechunk_stable(chunks, 1000, None)


def test_list_content_keeps_whole_parts_together():
    parts = [{"type": "text", "text": f"Part {i}: " + "word " * 40} for i in range(30)]
    turns = [{"role": "assistant", "content": parts}]
    chunks = chunk_text(json.dumps(turns), 1000)

    pieces = [json.loads(chunk)[0] for chunk in chunks]
    assert len(pieces) > 1
    assert all(piece["role"] == "assistant" for piece in pieces)
    # Every part arrives whole, in order, and several share a piece.
    assert [part for piece in pieces for part in piece["content"]] == parts
    assert all(len(piece["content"]) > 1 for piece in pieces[:-1])
    _assert_within(chunks, 1000)


def test_nested_envelope_and_tool_call_path_survive_on_every_piece():
    write = {
        "type": "toolCall",
        "id": "functions.write:21",
        "name": "write",
        "arguments": {"content": "def f():\n    return 1\n" * 300, "path": "/repo/src/app.py"},
    }
    line = {
        "type": "message",
        "id": "1d908012",
        "timestamp": "2026-06-20T01:54:38.248Z",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "Writing the file."}, write]},
    }
    document = "\n".join([json.dumps({"type": "session"}), json.dumps(line), json.dumps({"type": "end"})])
    chunks = chunk_text(document, 1000)

    assert json.loads(chunks[0]) == {"type": "session"}
    assert json.loads(chunks[-1]) == {"type": "end"}
    pieces = [json.loads(chunk) for chunk in chunks[1:-1]]
    for piece in pieces:
        assert piece["timestamp"] == "2026-06-20T01:54:38.248Z"
        assert piece["id"] == "1d908012"
        assert piece["message"]["role"] == "assistant"
    calls = [part for piece in pieces for part in piece["message"]["content"] if part["type"] == "toolCall"]
    assert len(calls) > 1
    for call in calls:
        assert call["arguments"]["path"] == "/repo/src/app.py"
        assert call["name"] == "write"
    assert "".join(call["arguments"]["content"] for call in calls) == write["arguments"]["content"]
    _assert_within(chunks, 1000)
    _assert_rechunk_stable(chunks, 1000, None)


def test_heavy_escaping_never_overflows():
    content = 'She said "no".\n\tTab\\slash café 日本語 🙂 ' * 200
    turns = [{"role": "user", "content": content}]
    for limit in (200, 257, 1000):
        chunks = chunk_text(json.dumps(turns), limit)
        _assert_within(chunks, limit)
        assert "".join(json.loads(chunk)[0]["content"] for chunk in chunks) == content
        _assert_rechunk_stable(chunks, limit, None)


def test_small_limits_fall_back_to_the_plain_text_split():
    # At 100 characters the role envelope would be a third of every piece.
    turns = [{"role": "user", "content": "word " * 200}]
    chunks = chunk_text(json.dumps(turns), 100)
    assert chunks == list(_iter_recursive_splits(json.dumps(turns[0]), 100, _RECURSIVE_TEXT_SEPARATORS))
    _assert_within(chunks, 100)


def test_single_json_object_is_split_into_objects():
    obj = {"role": "user", "timestamp": "2026-01-01T00:00:00Z", "content": "a single object " * 300}
    chunks = chunk_text(json.dumps(obj), 1000)

    pieces = [json.loads(chunk) for chunk in chunks]
    assert len(pieces) > 1
    assert all(piece["role"] == "user" and piece["timestamp"] == obj["timestamp"] for piece in pieces)
    assert "".join(piece["content"] for piece in pieces) == obj["content"]
    _assert_within(chunks, 1000)


def test_structured_limit_below_chunk_size_bounds_the_pieces():
    turns = [{"role": "user", "content": "sentence here. " * 200}]
    chunks = chunk_text(json.dumps(turns), 3000, structured_chunk_size=500)
    _assert_within(chunks, 500)
    assert all(json.loads(chunk)[0]["role"] == "user" for chunk in chunks)


def test_envelope_too_big_to_repeat_falls_back_to_the_plain_text_split():
    # The other fields would take most of every piece: repeating them is not worth it.
    turn = {"role": "user", "note": "n" * 400, "content": "c" * 3000}
    chunks = chunk_text(json.dumps([turn]), 1000)
    expected = list(_iter_recursive_splits(json.dumps(turn, ensure_ascii=False), 1000, _RECURSIVE_TEXT_SEPARATORS))
    assert chunks == expected


def test_entries_that_fit_are_unchanged():
    turns = [{"role": "user", "content": "short"}, {"role": "assistant", "content": "also short"}]
    assert chunk_text(json.dumps(turns), 1000) == [json.dumps(turns)]


@pytest.mark.parametrize("seed", range(20))
def test_no_piece_overflows_and_nothing_is_lost(seed: int):
    rng = random.Random(seed)
    alphabet = ["word ", "\n", "\n\n", ". ", '"', "\\", "\t", "é", "日", "🙂", "x" * 30]
    content = "".join(rng.choice(alphabet) for _ in range(rng.randint(200, 2000)))
    use_parts = rng.random() < 0.5
    if use_parts:
        body: object = [{"type": "text", "text": content[i : i + 300]} for i in range(0, len(content), 300)]
    else:
        body = content
    turn = {"role": "assistant", "content": body, "timestamp": "2026-03-01T10:00:00Z"}
    # Large enough that the ~75-character envelope stays under a quarter of every piece.
    max_chars = rng.choice([800, 1000, 3000])
    structured = rng.choice([None, max_chars // 2, max_chars, max_chars * 3])
    structured_limit = structured if structured is not None else max_chars
    document = json.dumps([turn], ensure_ascii=False)

    chunks = chunk_text(document, max_chars, structured_chunk_size=structured)
    if len(document) > max(max_chars, structured_limit):
        _assert_within(chunks, min(structured_limit, max_chars))
    else:
        assert len(chunks) == 1  # fits whole: kept whole, as before
    _assert_rechunk_stable(chunks, max_chars, structured)

    pieces = [json.loads(chunk)[0] for chunk in chunks]
    assert all(piece["role"] == "assistant" and piece["timestamp"] == turn["timestamp"] for piece in pieces)
    if use_parts:
        text = "".join(part["text"] for piece in pieces for part in piece["content"])
    else:
        text = "".join(piece["content"] for piece in pieces)
    assert text == content
