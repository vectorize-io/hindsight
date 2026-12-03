"""Walking the document list with `cursor` (#7184).

Callers that read every document (export, the CLI's dated listing, the coding-agents sync) paged
with `offset`: each page re-sorted every row up to it and re-counted the whole bank. A `cursor`
resumes right after the previous page's last row and carries the first page's `total`.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone

import httpx
import pytest
import pytest_asyncio

from hindsight_api import RequestContext
from hindsight_api.api import create_app

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


@pytest_asyncio.fixture
async def api_client(memory):
    app = create_app(memory, initialize_memory=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest_asyncio.fixture
async def bank_with_ties(memory):
    """Nine documents in groups of three that share both timestamps, so only `id` orders a group.

    Raw SQL on purpose: retain stamps each document with its own write time, and a tie on the sort
    key is the case the cursor must get right."""
    bank_id = f"doc_cursor_{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id, request_context=RequestContext())
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    async with memory._pool.acquire() as conn:
        for i in range(9):
            at = base - timedelta(minutes=i // 3)
            await conn.execute(
                "INSERT INTO documents (id, bank_id, original_text, content_hash, created_at, updated_at) "
                "VALUES ($1, $2, 'text', $1, $3, $3)",
                f"doc-{i}",
                bank_id,
                at,
            )
    yield bank_id
    async with memory._pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE bank_id = $1", bank_id)


async def _walk(
    client: httpx.AsyncClient,
    bank_id: str,
    *,
    params: dict[str, str] | None = None,
    between_pages: Callable[[], Awaitable[None]] | None = None,
) -> list[dict]:
    """Every page of a cursor walk, as the list of page bodies."""
    pages = []
    cursor = None
    while True:
        query = dict(params or {}, limit=2) | ({"cursor": cursor} if cursor else {})
        response = await client.get(f"/v1/default/banks/{bank_id}/documents", params=query)
        assert response.status_code == 200, response.text
        pages.append(response.json())
        cursor = pages[-1].get("next_cursor")
        if not cursor:
            return pages
        if between_pages is not None:
            await between_pages()


async def _offset_order(client: httpx.AsyncClient, bank_id: str, params: dict[str, str] | None = None) -> list[str]:
    response = await client.get(f"/v1/default/banks/{bank_id}/documents", params=dict(params or {}, limit=100))
    return [item["id"] for item in response.json()["items"]]


async def test_a_cursor_walk_returns_every_document_once_in_listing_order(api_client, bank_with_ties):
    pages = await _walk(api_client, bank_with_ties)

    ids = [item["id"] for page in pages for item in page["items"]]
    assert ids == await _offset_order(api_client, bank_with_ties)
    assert len(ids) == len(set(ids)) == 9
    # Every page reports the first page's count, and the last page hands out no cursor.
    assert [page["total"] for page in pages] == [9] * len(pages)
    assert pages[-1].get("next_cursor") is None


async def test_a_cursor_walk_follows_a_time_window(api_client, bank_with_ties):
    window = {"time_field": "created_at", "start_date": "2025-01-01T00:00:00Z"}
    pages = await _walk(api_client, bank_with_ties, params=window)

    assert [item["id"] for page in pages for item in page["items"]] == await _offset_order(
        api_client, bank_with_ties, window
    )


async def test_a_document_deleted_behind_the_cursor_does_not_skip_a_live_one(api_client, memory, bank_with_ties):
    expected = await _offset_order(api_client, bank_with_ties)
    deleted = []

    async def delete_the_first_document():
        if not deleted:
            deleted.append(expected[0])
            # Raw SQL: the race under test is one row vanishing between two pages of a walk.
            async with memory._pool.acquire() as conn:
                await conn.execute("DELETE FROM documents WHERE bank_id = $1 AND id = $2", bank_with_ties, expected[0])

    pages = await _walk(api_client, bank_with_ties, between_pages=delete_the_first_document)

    assert [item["id"] for page in pages for item in page["items"]] == expected


@pytest.mark.parametrize(
    "params",
    [
        {"cursor": "not-a-cursor"},
        {"cursor": "eyJzZXJ2ZWQiOiAxfQ=="},  # valid base64 and JSON, but not a cursor we issued
        {
            "cursor": "eyJzZXJ2ZWQiOiAtNSwgInRvdGFsIjogOSwgImFmdGVyIjogWyIyMDI2LTAxLTAxVDAwOjAwOjAwKzAwOjAwIiwgIjIwMjYtMDEtMDFUMDA6MDA6MDArMDA6MDAiLCAiZG9jLTAiXX0="
        },  # well-formed, but a negative position
    ],
)
async def test_a_cursor_we_did_not_issue_is_a_400(api_client, bank_with_ties, params):
    response = await api_client.get(f"/v1/default/banks/{bank_with_ties}/documents", params=params)
    assert response.status_code == 400
    assert "cursor" in response.json()["detail"]


async def test_cursor_and_offset_together_is_a_400(api_client, bank_with_ties):
    first = (await api_client.get(f"/v1/default/banks/{bank_with_ties}/documents", params={"limit": 2})).json()
    response = await api_client.get(
        f"/v1/default/banks/{bank_with_ties}/documents",
        params={"limit": 2, "offset": 2, "cursor": first["next_cursor"]},
    )
    assert response.status_code == 400


async def test_a_cursor_from_another_ordering_is_a_400(api_client, bank_with_ties):
    windowed = (
        await api_client.get(
            f"/v1/default/banks/{bank_with_ties}/documents", params={"limit": 2, "time_field": "created_at"}
        )
    ).json()
    response = await api_client.get(
        f"/v1/default/banks/{bank_with_ties}/documents", params={"limit": 2, "cursor": windowed["next_cursor"]}
    )
    assert response.status_code == 400
    assert "time_field" in response.json()["detail"]
