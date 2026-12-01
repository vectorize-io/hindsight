"""A failed retain logs the shape of its input, not the caller's text (#7067).

The content is personal data that has not been through redaction yet, and application logs
usually have wider access and longer retention than the database.
"""

import logging

import httpx
import pytest

SECRET = "Alice's salary is ninety thousand euros"


async def _failing_retain(memory, monkeypatch, caplog, level: int) -> str:
    from hindsight_api.api import create_app

    async def boom(*args, **kwargs):
        raise RuntimeError("constraint refused the write")

    monkeypatch.setattr(memory, "retain_batch_async", boom)
    app = create_app(memory, initialize_memory=False)
    with caplog.at_level(level, logger="hindsight_api.api.http"):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/v1/default/banks/log-privacy-test/memories",
                json={"items": [{"content": SECRET, "context": "chat with Alice"}], "async": False},
            )
    assert resp.status_code == 500
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)


@pytest.mark.asyncio
async def test_the_error_log_carries_no_content_by_default(memory, monkeypatch, caplog):
    log = await _failing_retain(memory, monkeypatch, caplog, logging.INFO)
    assert "(retain)" in log
    assert f"content_length={len(SECRET)}" in log
    assert "salary" not in log
    assert "Alice" not in log


@pytest.mark.asyncio
async def test_debug_logging_adds_the_content_preview(memory, monkeypatch, caplog):
    log = await _failing_retain(memory, monkeypatch, caplog, logging.DEBUG)
    assert "salary" in log
    assert "chat with Alice" in log
