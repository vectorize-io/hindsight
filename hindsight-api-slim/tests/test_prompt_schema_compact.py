"""Schemas pasted into a prompt are compact JSON, in every provider (#6427).

Pretty-printing a response schema with ``indent=2`` adds kilobytes of whitespace to
every call: input tokens, and request bodies that corporate gateways with strict size
limits (e.g. 20 KB) reject. The fix touched ten providers at once, so this guard runs
over the whole engine instead of one provider's test: the next provider that pastes a
schema with ``indent=`` fails here.
"""

import ast
from pathlib import Path

import hindsight_api.engine as engine_pkg

_ENGINE_DIR = Path(engine_pkg.__file__).parent


def _dumps_with_indent_of_a_schema(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps"):
            continue
        if not node.args or "schema" not in ast.unparse(node.args[0]).lower():
            continue
        if any(kw.arg == "indent" for kw in node.keywords):
            lines.append(node.lineno)
    return lines


def test_no_schema_is_pretty_printed_into_a_prompt():
    offenders = [
        f"{path.relative_to(_ENGINE_DIR)}:{line}"
        for path in sorted(_ENGINE_DIR.rglob("*.py"))
        for line in _dumps_with_indent_of_a_schema(ast.parse(path.read_text()))
    ]
    assert not offenders, f"schema serialized with indent= (use separators=(',', ':')): {offenders}"
