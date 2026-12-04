"""How a retrieval tool's result is written into the reflect prompt.

The tools return the full serialized records; this decides what the MODEL reads.
Measured on the refresh-cost eval, the fact text was a fifth of the synthesis
prompt. The rest was the frame around it: a 36-character UUID per item, full
ISO timestamps to the microsecond, a ``fact_type`` that is the same on every
item of a list, chunk keys built from the bank id plus a document UUID, and
items the model had already been shown by an earlier search. Every one of those
is re-sent on every later turn of the loop.

So, per reflect:

* ids become short aliases (``f1`` fact, ``o1`` observation, ``p1`` page,
  ``c1`` chunk), and every alias the model writes back — in ``done``, in
  ``expand``, and in the answer text itself — is resolved to the real id before
  anything reads it. The aliases mean nothing outside this one reflect, so none
  may reach the caller or a stored mental model (#4876). The API trace keeps the
  raw output; only the prompt is shortened.
* a full UUID in the final answer that the model was never shown — not a
  retrieved id, not in any tool result, not in its prompt — was made up or
  garbled (by the model or by the length rewrite), so it is replaced before it
  can pose as a citation (#5166). A UUID the model did read, a request id
  quoted in a memory say, passes untouched.
* timestamps keep their minute (``2026-03-07 12:00``), in the bank's zone,
  dropping seconds, microseconds and the offset: the system prompt names the zone
  once, beside "now" (#6441). Dates are evidence: supersession is decided by
  them, so they are shortened, never dropped.
* ``occurred_end`` is dropped when it equals ``occurred_start``; a list's
  constant ``fact_type`` (every observation is an observation) is dropped.
* chunk ``chunk_index`` is dropped, and ``truncated`` kept only when true.
* an item already shown earlier in this reflect is listed by alias under
  ``already_shown`` instead of being written out again: the model has it, and
  that a later search matched it too is still said. A list left empty that way is
  dropped, so a search that matched only seen items does not read as empty.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, tzinfo
from typing import Any

from ..stored_dates import finite_utc

_ALIAS_RE = re.compile(r"^[fopc]\d+$")
#: An alias cited in prose: a token of its own, not part of an identifier such as
#: ``tra64-v1-c2-ui1``, ``o1-preview``, ``src/c2/x``, ``c2.example`` or ``admin@f5-1``.
#: Punctuation after it (``o1.``, ``o1:``, ``[o1]``) still ends a citation. This was
#: ``\b[fopc]\d+\b`` (#5246), which also matched at ``-``, ``.``, ``/``, ``:`` and ``@``,
#: and low aliases exist in nearly every reflect, so identifiers in the answer came back
#: with a real id spliced into them (#6150). Only an explicit form like ``[o1]`` was not
#: chosen instead: no prompt asks for brackets, and models cite aliases bare.
_ALIAS_IN_TEXT_RE = re.compile(r"(?<![\w./:@-])[fopc]\d+(?![\w/@-]|[.:]\w)")
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
#: What an id the model was never shown is replaced with in the answer.
_UNVERIFIED_ID = "[unverified id]"
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$")
_DATE_FIELDS = ("mentioned_at", "occurred_start", "occurred_end", "updated_at", "created_at")
#: Result lists and the alias prefix of their items.
_LISTS = {"memories": "f", "observations": "o", "mental_models": "p"}
#: A list's constant type field, dropped because the list key already says it.
_CONSTANT_TYPE = {"observations": "observation"}


def compact_timestamp(value: Any, tz: tzinfo = UTC) -> Any:
    """``2026-03-07T12:00:00.123+00:00`` -> ``2026-03-07 12:00`` in ``tz``; other values unchanged.

    A value with no offset is read as UTC, as stored times are everywhere else.
    """
    if not isinstance(value, str) or not _TIMESTAMP_RE.match(value):
        return value
    moment = finite_utc(datetime.fromisoformat(value))
    return moment.astimezone(tz).strftime("%Y-%m-%d %H:%M") if moment else value


class ToolResultPresenter:
    """Per-reflect state: the alias table and which items the model has already read."""

    def __init__(self, tz: tzinfo = UTC) -> None:
        #: The bank's zone, the one every timestamp is shown in.
        self._tz = tz
        self._alias_by_id: dict[str, str] = {}
        self._id_by_alias: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        self._shown: set[tuple[str, str, bool]] = set()
        self._seen_uuids: set[str] = set()

    def see(self, text: str) -> None:
        """Record the UUIDs in text the model reads, so the answer may repeat them."""
        self._seen_uuids.update(m.lower() for m in _UUID_RE.findall(text))

    def drop_unseen_ids(self, text: str) -> str:
        """Replace every UUID in ``text`` the model was never shown (#5166)."""
        return _UUID_RE.sub(lambda m: m.group(0) if m.group(0).lower() in self._seen_uuids else _UNVERIFIED_ID, text)

    def alias(self, raw_id: str, prefix: str) -> str:
        existing = self._alias_by_id.get(raw_id)
        if existing is not None:
            return existing
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        alias = f"{prefix}{self._counters[prefix]}"
        self._alias_by_id[raw_id] = alias
        self._id_by_alias[alias] = raw_id
        return alias

    def aliases(self, prefix: str) -> list[str]:
        """Every alias handed out under ``prefix`` ("f" facts, "o" observations, "p" pages), in order."""
        return [f"{prefix}{n}" for n in range(1, self._counters.get(prefix, 0) + 1)]

    def resolve(self, value: Any) -> Any:
        """Map every alias in a tool call's arguments back to its real id.

        Only exact alias strings are touched (a list element or a whole value), so
        free text — a query that happens to contain ``f1`` — is left alone.
        """
        if isinstance(value, str):
            return self._id_by_alias.get(value, value) if _ALIAS_RE.match(value) else value
        if isinstance(value, list):
            return [self.resolve(v) for v in value]
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in value.items():
                if k in ("query", "reason"):
                    out[k] = v
                elif k in ("answer", "markdown"):
                    # Prose that outlives the run: aliases inside it become real ids too.
                    out[k] = self._resolve_prose(v)
                else:
                    out[k] = self.resolve(v)
            return out
        return value

    def resolve_text(self, text: str) -> str:
        """Swap every alias cited in free text for its real id.

        Only tokens that are aliases of this reflect are touched, so a word like
        ``c3`` that was never handed out stays as written. So does an alias inside
        an identifier: the ``c2`` of ``tra64-v1-c2-ui1`` is not a citation.
        """
        return _ALIAS_IN_TEXT_RE.sub(lambda m: self._id_by_alias.get(m.group(0), m.group(0)), text)

    def _resolve_prose(self, value: Any) -> Any:
        """``resolve_text`` over every string of an answer or a structured document."""
        if isinstance(value, str):
            return self.resolve_text(value)
        if isinstance(value, list):
            return [self._resolve_prose(v) for v in value]
        if isinstance(value, dict):
            return {k: self._resolve_prose(v) for k, v in value.items()}
        return value

    def present(self, output: Any) -> Any:
        """The prompt form of one tool result. Never mutates ``output``."""
        # The raw output, not the presented one: an aliased id resolves back to
        # its UUID, so the answer may cite it in full.
        self.see(json.dumps(output, default=str))
        if not isinstance(output, dict) or "error" in output:
            return output
        shown: dict[str, list[str]] = {}
        out: dict[str, Any] = {}
        for key, value in output.items():
            if key in _LISTS and isinstance(value, list):
                items = []
                for item in value:
                    if not isinstance(item, dict) or "id" not in item:
                        items.append(item)
                        continue
                    alias = self.alias(str(item["id"]), _LISTS[key])
                    # Keyed by the list AND by whether this is the full text: a mental
                    # model comes back as a snippet from a search and as full text from
                    # a read, and the read is the one the model asked for. Keying on the
                    # id alone suppressed that read entirely — the page came back as
                    # `already_shown` and the model never saw more than the snippet.
                    seen_key = (key, str(item["id"]), "content" in item)
                    if seen_key in self._shown:
                        shown.setdefault(key, []).append(alias)
                        continue
                    self._shown.add(seen_key)
                    items.append(self._present_item(item, key, alias))
                # A search whose every match was already shown says so under
                # `already_shown` alone: next to it, the model read an empty list as a
                # search that returned no results.
                if items or key not in shown:
                    out[key] = items
            elif key == "chunks" and isinstance(value, dict):
                out[key] = {self.alias(str(cid), "c"): self._present_chunk(chunk) for cid, chunk in value.items()}
            elif key == "source_facts" and isinstance(value, dict):
                out[key] = {
                    self.alias(str(fid), "f"): self._present_item(fact, "memories", self.alias(str(fid), "f"))
                    for fid, fact in value.items()
                }
            elif key == "count":
                continue  # the length of the list right below it
            else:
                out[key] = value
        if shown:
            out["already_shown"] = shown
        return out

    def _present_item(self, item: dict[str, Any], list_key: str, alias: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        constant = _CONSTANT_TYPE.get(list_key)
        for field, value in item.items():
            if field == "id":
                out["id"] = alias
            elif field in ("fact_type", "type") and constant is not None and value == constant:
                continue
            elif field == "source_fact_ids" and isinstance(value, list):
                out[field] = [self.alias(str(v), "f") for v in value]
            elif field in _DATE_FIELDS:
                out[field] = compact_timestamp(value, self._tz)
            else:
                out[field] = value
        if "occurred_end" in out and out.get("occurred_end") == out.get("occurred_start"):
            del out["occurred_end"]
        return out

    def _present_chunk(self, chunk: Any) -> Any:
        if not isinstance(chunk, dict):
            return chunk
        out = {
            k: compact_timestamp(v, self._tz) if k in _DATE_FIELDS else v
            for k, v in chunk.items()
            if k not in ("chunk_index", "truncated")
        }
        if chunk.get("truncated"):
            out["truncated"] = True
        return out
