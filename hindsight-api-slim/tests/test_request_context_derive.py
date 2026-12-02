"""RequestContext.derive: a derived context keeps what an extension attached while authenticating."""

import ast
import pathlib
from dataclasses import replace

import pytest

from hindsight_api.models import RequestContext


def _authenticated() -> RequestContext:
    ctx = RequestContext(
        api_key="k", api_key_id="key-1", tenant_id="t1", extra_headers={"x-a": "1"}, authenticated_schema="tenant_t1"
    )
    # What a TenantExtension may attach during authentication: not a declared field.
    ctx.allowed_bank_ids = ["bank-a"]
    return ctx


def test_replace_drops_extension_attributes():
    """Why derive exists: the copy replace builds has no attribute the extension set."""
    assert not hasattr(replace(_authenticated(), internal=False), "allowed_bank_ids")


def test_derive_keeps_extension_attributes_and_applies_changes():
    ctx = _authenticated()
    derived = ctx.derive(internal=False, sub_operation=True)

    assert derived is not ctx
    assert derived.allowed_bank_ids == ["bank-a"]
    assert derived.sub_operation is True and derived.internal is False
    assert (derived.api_key_id, derived.tenant_id, derived.authenticated_schema) == ("key-1", "t1", "tenant_t1")
    assert ctx.sub_operation is False  # the original is untouched


def test_derive_shares_unchanged_values_like_replace():
    ctx = _authenticated()
    assert ctx.derive(internal=True).extra_headers is replace(ctx, internal=True).extra_headers


def test_derive_rejects_an_unknown_field():
    with pytest.raises(TypeError, match="no field"):
        _authenticated().derive(internal_ctx=True)


def test_no_request_context_is_copied_with_replace():
    """Every place that derives a caller context goes through derive, so the next one does too."""
    root = pathlib.Path(__file__).resolve().parents[1] / "hindsight_api"
    offenders = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None)) == "replace"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and ("context" in node.args[0].id or "ctx" in node.args[0].id)
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []
