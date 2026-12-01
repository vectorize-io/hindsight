"""The single-memory read must agree with the listing row for the same memory."""

from __future__ import annotations

from hindsight_client import Hindsight
from hindsight_client_api import MemoryUnitListItem

# Fields both reads return under the same name. The detail view names the fact
# type `type` and lists entities instead of joining them; those two are compared
# separately. Renaming them would break existing detail-view callers.
SHARED_FIELDS = (
    "id",
    "text",
    "context",
    "date",
    "document_id",
    "chunk_id",
    "mentioned_at",
    "occurred_start",
    "occurred_end",
    "tags",
    "metadata",
    "state",
    "invalidation_reason",
    "invalidated_at",
    "edited_at",
    "consolidated_at",
    "consolidation_failed_at",
)


async def assert_detail_matches_listing(client: Hindsight, bank_id: str, row: MemoryUnitListItem) -> None:
    """Fetch ``row`` alone and assert it says what its listing row said."""
    # by_alias: the client models rename the wire field `date` to `var_date`. mode="json":
    # the detail's `state` is an enum, the listing's a plain string; compare their wire form.
    listed = row.model_dump(by_alias=True, mode="json")
    detail_model = await client.memory.get_memory(bank_id, row.id)
    detail = detail_model.model_dump(by_alias=True, mode="json")

    assert {f: detail[f] for f in SHARED_FIELDS} == {f: listed[f] for f in SHARED_FIELDS}
    assert detail_model.type == row.fact_type
    assert ", ".join(detail_model.entities) == row.entities
