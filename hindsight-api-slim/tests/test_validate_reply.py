"""validate_reply: an array or object field sent as a JSON string is decoded (#7075)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

from hindsight_api.engine.consolidation.consolidator import _FactBatchResponse
from hindsight_api.engine.llm_wrapper import validate_reply
from hindsight_api.engine.providers.litellm_llm import LiteLLMLLM


class _Reply(BaseModel):
    text: str = ""
    items: list[int] = []


def test_string_that_swallows_its_siblings_gives_them_back():
    # The shape Claude Haiku 5.5 on Bedrock sent: the rest of the reply inside the facts string.
    reply = {
        "facts": '[{"fact_id":"F1","about":"Eli","new":["Eli lives in Osaka."]}],"deletes":[{"observation_id":"O2"}]}'
    }
    result = validate_reply(_FactBatchResponse, reply)
    assert [f.fact_id for f in result.facts] == ["F1"]
    assert result.facts[0].new == ["Eli lives in Osaka."]
    assert [d.observation_id for d in result.deletes] == ["O2"]


def test_string_with_trailing_noise_is_read_as_one_value():
    assert validate_reply(_Reply, {"items": "[1, 2]\n\n"}).items == [1, 2]
    assert validate_reply(_Reply, {"items": "[1, 2]}"}).items == [1, 2]


def test_a_real_string_field_is_never_decoded():
    assert validate_reply(_Reply, {"text": "[1, 2]", "items": []}).text == "[1, 2]"


def test_a_string_that_is_not_json_still_fails():
    with pytest.raises(ValidationError):
        validate_reply(_Reply, {"items": "one, two"})


def test_the_callers_reply_is_left_as_it_was():
    reply = {"items": "[1, 2]"}
    validate_reply(_Reply, reply)
    assert reply == {"items": "[1, 2]"}


async def test_bedrock_path_accepts_the_stringified_reply_in_one_call(monkeypatch):
    """Bedrock goes through the LiteLLM provider: the reply is accepted, not retried."""
    provider = LiteLLMLLM(
        provider="bedrock", api_key=None, base_url=None, model="bedrock/us.anthropic.claude-haiku-5-5"
    )
    calls = 0

    async def _fake(**kwargs):
        nonlocal calls
        calls += 1
        response = MagicMock(usage=None, model="haiku")
        response.choices = [MagicMock(finish_reason="stop")]
        response.choices[0].message.content = '{"facts": "[{\\"fact_id\\": \\"F1\\"}], \\"deletes\\": []}"}'
        response.choices[0].message.tool_calls = None
        return response

    monkeypatch.setattr(provider, "_acompletion", _fake)
    result = (
        await provider.call(
            messages=[{"role": "user", "content": "hi"}], response_format=_FactBatchResponse, max_retries=2
        )
    ).content
    assert [f.fact_id for f in result.facts] == ["F1"]
    assert calls == 1


def test_no_provider_validates_a_structured_reply_on_its_own():
    """Every provider goes through validate_reply, so a new one can't bring the #7075 rejection back."""
    providers = Path(__file__).parent.parent / "hindsight_api" / "engine" / "providers"
    # mock_llm builds its replies itself; nothing a model wrote reaches it.
    offenders = [
        p.name
        for p in sorted(providers.glob("*.py"))
        if p.name != "mock_llm.py" and "response_format.model_validate(" in p.read_text()
    ]
    assert offenders == []
