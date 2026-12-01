"""Mark existing knowledge-ingest parent operations as parents

An async knowledge ingest queues one parent operation plus its children, but the parent was written
without ``is_parent: true``. The operations list (``exclude_parents``) and get-operation (child list,
self-healing status) key on that marker, so those parents were listed next to their children and
showed none. New parents carry it; this backfills the ones already written. A parent is the
``knowledge_ingest`` row with ``num_sub_batches`` (children carry ``total_sub_batches`` instead).
Knowledge banks do not ship on Oracle (see k7b1c2d3e4f5), so the Oracle half matches no rows today;
it keeps the two dialects' data in step if they ever do.

Revision ID: b7e4c1a9d2f6
Revises: kbtok1a2b3c4
Create Date: 2026-12-01
"""

from collections.abc import Sequence

from alembic import context, op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "b7e4c1a9d2f6"
down_revision: str | Sequence[str] | None = "kbtok1a2b3c4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _pg_schema_prefix() -> str:
    """Schema-qualifier for raw SQL on PG (multi-tenant search_path)."""
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _pg_upgrade() -> None:
    schema = _pg_schema_prefix()
    op.execute(
        f"UPDATE {schema}async_operations "
        "SET result_metadata = result_metadata || '{\"is_parent\": true}'::jsonb "
        "WHERE operation_type = 'knowledge_ingest' AND result_metadata ? 'num_sub_batches' "
        "AND NOT result_metadata ? 'is_parent'"
    )


def _pg_downgrade() -> None:
    # Data backfill: the marker is also what new parents are written with, so leave it.
    pass


def _oracle_upgrade() -> None:
    # RETURNING CLOB: without it JSON_MERGEPATCH returns VARCHAR2(4000) and truncates (see engine/db/oracle.py).
    op.execute(
        "UPDATE async_operations "
        "SET result_metadata = JSON_MERGEPATCH(result_metadata, '{\"is_parent\": true}' RETURNING CLOB) "
        "WHERE operation_type = 'knowledge_ingest' AND JSON_EXISTS(result_metadata, '$.num_sub_batches') "
        "AND NOT JSON_EXISTS(result_metadata, '$.is_parent')"
    )


def _oracle_downgrade() -> None:
    # Same as PG: the backfilled marker is left in place.
    pass


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
