"""get_memory / update_memory returned a dict before #6550; dict-style reads keep working, with a warning."""

import pytest

import hindsight_client  # noqa: F401  (importing the wrapper installs the compat shim)
from hindsight_client_api.models.memory_unit_response import MemoryUnitResponse


def _memory() -> MemoryUnitResponse:
    return MemoryUnitResponse.from_dict(
        {
            "id": "m-1",
            "text": "Alice plays cello",
            "date": "2026-01-01T00:00:00+00:00",
            "type": "world",
            "entities": ["Alice"],
            "state": "invalidated",
            "invalidation_reason": "wrong",
        }
    )


def test_dict_access_reads_the_same_values_as_attributes_and_warns():
    memory = _memory()

    with pytest.warns(DeprecationWarning, match=r"memory\.text"):
        assert memory["text"] == memory.text == "Alice plays cello"
    with pytest.warns(DeprecationWarning):
        # The wire key, not the model's renamed attribute.
        assert memory["date"] == memory.var_date
    with pytest.warns(DeprecationWarning):
        assert memory["state"] == "invalidated"
    with pytest.warns(DeprecationWarning):
        assert memory.get("invalidation_reason") == "wrong"
    with pytest.warns(DeprecationWarning):
        assert memory.get("entities", []) == ["Alice"]


def test_an_unknown_key_raises_key_error_or_returns_the_default():
    memory = _memory()

    with pytest.warns(DeprecationWarning), pytest.raises(KeyError):
        memory["no_such_field"]
    with pytest.warns(DeprecationWarning):
        assert memory.get("no_such_field", "fallback") == "fallback"
    with pytest.warns(DeprecationWarning):
        assert memory.get("no_such_field") is None
