"""What the reflect model reads of a tool result (engine/reflect/presentation.py)."""

from hindsight_api.engine.reflect.presentation import ToolResultPresenter, compact_timestamp


def _observations(*ids: str) -> dict:
    return {
        "query": "q",
        "count": len(ids),
        "observations": [
            {
                "id": i,
                "text": f"fact {i}",
                "fact_type": "observation",
                "mentioned_at": "2026-03-07T12:34:56.789+00:00",
                "occurred_start": "2026-03-01T00:00:00+00:00",
                "occurred_end": "2026-03-01T00:00:00+00:00",
                "source_fact_ids": [f"src-{i}"],
            }
            for i in ids
        ],
    }


def test_dates_keep_their_minute():
    assert compact_timestamp("2026-03-07T12:34:56.789+00:00") == "2026-03-07 12:34"
    assert compact_timestamp("2026-03-07T12:34:56Z") == "2026-03-07 12:34"
    # Another offset is converted too: the prompt names one zone for every time (#6441).
    assert compact_timestamp("2026-03-07T12:34:56+02:00") == "2026-03-07 10:34"
    assert compact_timestamp(None) is None


def test_observation_is_written_short_but_keeps_every_fact():
    item = ToolResultPresenter().present(_observations("uuid-a"))["observations"][0]
    assert item == {
        "id": "o1",
        "text": "fact uuid-a",
        "mentioned_at": "2026-03-07 12:34",
        "occurred_start": "2026-03-01 00:00",
        "source_fact_ids": ["f1"],
    }


def test_a_distinct_occurred_end_and_a_mixed_fact_type_are_kept():
    out = ToolResultPresenter().present(
        {
            "memories": [
                {
                    "id": "m",
                    "text": "t",
                    "fact_type": "experience",
                    "occurred_start": "2026-03-01T00:00:00+00:00",
                    "occurred_end": "2026-03-04T00:00:00+00:00",
                }
            ]
        }
    )
    assert out["memories"][0]["fact_type"] == "experience"
    assert out["memories"][0]["occurred_end"] == "2026-03-04 00:00"


def test_aliases_the_model_writes_back_resolve_to_real_ids():
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a", "uuid-b"))
    args = {"memory_ids": ["o2", "o1", "unknown"], "query": "o1 again", "reason": "o2"}
    assert presenter.resolve(args) == {
        "memory_ids": ["uuid-b", "uuid-a", "unknown"],
        "query": "o1 again",
        "reason": "o2",
    }


def test_aliases_cited_in_the_answer_become_real_ids():
    """The answer and a mental model's content outlive the reflect, its aliases do not (#4876)."""
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a", "uuid-b"))
    args = {
        "answer": "o1 contradicts o2 (see [o2]); c9 and vitamin C1 are untouched",
        "markdown": "## o1\n\no2 supersedes o1.",
    }
    assert presenter.resolve(args) == {
        "answer": "uuid-a contradicts uuid-b (see [uuid-b]); c9 and vitamin C1 are untouched",
        "markdown": "## uuid-a\n\nuuid-b supersedes uuid-a.",
    }
    assert presenter.resolve_text("o10 is not o1") == "o10 is not uuid-a"


def test_an_alias_inside_an_identifier_is_left_alone():
    """Low aliases are handed out in nearly every reflect, so a ``\\b`` match also hit
    identifiers in the facts: ``tra64-v1-c2-ui1`` came back as ``tra64-v1-<chunk id>-ui1``
    and ``admin@f5-1.example.org`` as ``admin@<uuid>-1.example.org`` (#6150)."""
    presenter = ToolResultPresenter()
    presenter.present({"memories": [{"id": f"fact-{n}", "text": "x"} for n in range(1, 6)]})
    presenter.present(_observations("uuid-a"))
    presenter.present({"chunks": {"bank_doc-a_0": {"chunk_text": "a"}, "bank_doc-b_0": {"chunk_text": "b"}}})
    # A range is left as written too: it never named the aliases between its ends.
    for text in (
        "tra64-v1-c2-ui1",
        "runtime tra64-v1-c2",
        "o1-preview",
        "src/c2/x",
        "c2.example",
        "ns:c2",
        "c1-c2",
        "ssh admin@f5-1.example.org",
        "f5@host",
        "user@f5",
    ):
        assert presenter.resolve_text(text) == text
    # The done answer and a refreshed page's markdown go through the same path.
    assert presenter.resolve(
        {"answer": "Candidate tra64-v1-c2-ui1 (runtime tra64-v1-c2), cited [c2]", "markdown": "f5-2.example.org: f5"}
    ) == {
        "answer": "Candidate tra64-v1-c2-ui1 (runtime tra64-v1-c2), cited [bank_doc-b_0]",
        "markdown": "f5-2.example.org: fact-5",
    }


def test_an_alias_followed_by_punctuation_still_resolves():
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a"))
    assert presenter.resolve_text("o1, (o1), [o1], `o1`, o1's, o1: and o1.\n- o1") == (
        "uuid-a, (uuid-a), [uuid-a], `uuid-a`, uuid-a's, uuid-a: and uuid-a.\n- uuid-a"
    )


def test_an_item_already_shown_is_referenced_not_repeated():
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a"))
    again = presenter.present(_observations("uuid-a", "uuid-b"))
    assert [o["id"] for o in again["observations"]] == ["o2"]
    assert again["already_shown"] == {"observations": ["o1"]}


def test_a_search_that_matched_only_seen_items_is_not_shown_as_empty():
    """An empty list beside `already_shown` read as "nothing found".

    A page refresh's repeat search came back as `"observations": []` plus the aliases it
    matched, and the model wrote "the search returned no results" although it had matched
    observations on the topic. With every match already shown, the list is left out.
    """
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a", "uuid-b"))
    again = presenter.present(_observations("uuid-b", "uuid-a"))
    assert "observations" not in again
    assert again["already_shown"] == {"observations": ["o2", "o1"]}


def test_a_search_that_found_nothing_still_says_so():
    assert ToolResultPresenter().present(_observations())["observations"] == []


def test_reading_a_page_seen_as_a_snippet_returns_its_text():
    """The dedupe keys on the shape, not the id alone.

    `search_mental_models` shows the best hits whole and the rest as snippets, so
    the SAME page id legitimately comes back twice: once truncated, once in full
    from the `read_mental_models` the model then issues. Keying on the id alone
    answered that read with `already_shown` and an empty list — the model asked
    for the page and was handed nothing, which the system story
    `test_37_mental_model_reads` caught end to end.
    """
    presenter = ToolResultPresenter()
    presenter.present({"mental_models": [{"id": "uuid-a", "snippet": "Alice lives in", "content_chars": 407}]})

    read = presenter.present({"mental_models": [{"id": "uuid-a", "content": "Alice lives in Berlin."}]})

    assert [p["content"] for p in read["mental_models"]] == ["Alice lives in Berlin."]
    assert "already_shown" not in read
    # A second read of the same page is still a back-reference.
    assert presenter.present({"mental_models": [{"id": "uuid-a", "content": "Alice lives in Berlin."}]}) == {
        "already_shown": {"mental_models": ["p1"]},
    }


def test_chunks_lose_their_long_keys_and_bookkeeping():
    out = ToolResultPresenter().present(
        {
            "memories": [],
            "chunks": {
                "bank_doc-uuid_3": {"chunk_text": "a", "chunk_index": 3, "truncated": False},
                "bank_doc-uuid_4": {"chunk_text": "b", "chunk_index": 4, "truncated": True},
            },
        }
    )
    assert out["chunks"] == {"c1": {"chunk_text": "a"}, "c2": {"chunk_text": "b", "truncated": True}}


def test_error_results_pass_through_untouched():
    error = {"error": "recall requires a query parameter"}
    assert ToolResultPresenter().present(error) is error


def test_drop_unseen_ids_keeps_only_uuids_the_model_read():
    seen = "3f2a9c1e-0b4d-4e6f-8a1b-2c3d4e5f6a7b"
    presenter = ToolResultPresenter()
    presenter.see("asked about 11111111-2222-4333-8444-555555555555")
    presenter.present({"memories": [{"id": seen, "text": "x"}]})

    text = f"{seen.upper()} 11111111-2222-4333-8444-555555555555 3f2a9c1e-0000-4e6f-8a1b-2c3d4e5f6a7b"
    assert presenter.drop_unseen_ids(text) == f"{seen.upper()} 11111111-2222-4333-8444-555555555555 [unverified id]"
