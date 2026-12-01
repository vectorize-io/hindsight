"""Cancel pending consolidations that have no task to run

A consolidation row with no task_payload is never claimed by a worker, yet until #7017 it
counted as "a consolidation is already queued", so every later consolidation of its bank was
skipped and the bank stopped consolidating for good. Submit now ignores such rows; this closes
the ones already out there, so they stop showing as pending forever and stop hiding the bank
from the consolidation reconcile (which skips a bank with a consolidation in flight). Cancelled,
not failed: nothing ran, and the bank's unconsolidated memories are picked up by the next run.

Revision ID: c0a5f7e2d913
Revises: b7e4c1a9d2f6
Create Date: 2026-12-01
"""

from collections.abc import Sequence

from alembic import context, op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "c0a5f7e2d913"
down_revision: str | Sequence[str] | None = "b7e4c1a9d2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REASON = (
    "Cancelled: queued without a task, so no worker could run it (#7017). The next consolidation picks up its work."
)


def _cancel_sql(table: str) -> str:
    return (
        f"UPDATE {table} SET status = 'cancelled', error_message = '{_REASON}', "
        f"completed_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP "
        f"WHERE operation_type = 'consolidation' AND status = 'pending' AND task_payload IS NULL"
    )


def _pg_schema_prefix() -> str:
    """Schema-qualifier for raw SQL on PG (multi-tenant search_path)."""
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _pg_upgrade() -> None:
    op.execute(_cancel_sql(f"{_pg_schema_prefix()}async_operations"))


def _oracle_upgrade() -> None:
    op.execute(_cancel_sql("async_operations"))


def _downgrade() -> None:
    # Data repair: the cancelled rows had nothing to run, so there is nothing to restore.
    pass


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_downgrade, oracle=_downgrade)
