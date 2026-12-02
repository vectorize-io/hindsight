"""Count, per memory, the consolidation runs a provider outage stopped on it

A single memory whose consolidation call keeps failing with an outage-shaped error (5xx,
timeout, connection error, 402) retries the whole operation later instead of being marked
failed (#7025). Without a count, a memory that fails that way every time holds its bank's
consolidation back forever. The count lets it give up after
``HINDSIGHT_API_CONSOLIDATION_MAX_OUTAGE_RETRIES`` runs. ``consolidation_outage_at`` is when the
count last went up: it goes up at most once per retry-backoff cap, so a few quick retries at the
start of an outage cannot use the bound up in minutes. NULL reads as 0 / never, so no backfill.

Revision ID: d4f8b2e6a1c9
Revises: c0a5f7e2d913
Create Date: 2026-12-02
"""

from collections.abc import Sequence

from alembic import context, op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "d4f8b2e6a1c9"
down_revision: str | Sequence[str] | None = "c0a5f7e2d913"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _pg_schema_prefix() -> str:
    """Schema-qualifier for raw SQL on PG (multi-tenant search_path)."""
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


# The curation archive mirrors memory_units column for column (curation moves rows between them).
_TABLES = ("memory_units", "invalidated_memory_units")


def _pg_upgrade() -> None:
    schema = _pg_schema_prefix()
    for table in _TABLES:
        op.execute(
            f"ALTER TABLE {schema}{table} "
            "ADD COLUMN IF NOT EXISTS consolidation_outage_failures INTEGER, "
            "ADD COLUMN IF NOT EXISTS consolidation_outage_at TIMESTAMP WITH TIME ZONE"
        )


def _pg_downgrade() -> None:
    schema = _pg_schema_prefix()
    for table in _TABLES:
        op.execute(
            f"ALTER TABLE {schema}{table} "
            "DROP COLUMN IF EXISTS consolidation_outage_failures, DROP COLUMN IF EXISTS consolidation_outage_at"
        )


def _oracle_upgrade() -> None:
    for table in _TABLES:
        op.execute(
            f"ALTER TABLE {table} ADD (consolidation_outage_failures NUMBER(10), "
            "consolidation_outage_at TIMESTAMP WITH TIME ZONE)"
        )


def _oracle_downgrade() -> None:
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} DROP (consolidation_outage_failures, consolidation_outage_at)")


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
