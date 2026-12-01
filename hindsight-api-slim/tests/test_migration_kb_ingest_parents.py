"""Regression for the knowledge-ingest parent backfill (``b7e4c1a9d2f6``, #6929).

Parents written before ``KnowledgeIngestParentMetadata`` carried ``is_parent`` get it; their children,
and other operation types, are left as they were.

Uses a database of its own (the ``fresh_db_url`` fixture) so it controls exactly which migrations have
run and never stamps the shared test database.
"""

import json
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

pytestmark = pytest.mark.xdist_group("migration-kb-ingest-parents-pg0")

_SCRIPT_LOCATION = str(Path(__file__).parent.parent / "hindsight_api" / "alembic")
_REVISION = "b7e4c1a9d2f6"
_PRE_REVISION = "kbtok1a2b3c4"
_BANK_ID = "migration-kb-ingest-parents"

_PARENT = {"document_ids": ["a"], "num_sub_batches": 1}
_CHILD = {"parent_operation_id": "p", "sub_batch_index": 1, "total_sub_batches": 1, "document_ids": ["a"]}
# A batch retain row shaped like an old parent, but not a knowledge ingest: out of scope.
_OTHER = {"items_count": 1, "total_tokens": 1, "num_sub_batches": 1}


def test_old_knowledge_ingest_parents_are_marked_and_nothing_else(fresh_db_url):
    cfg = Config()
    cfg.set_main_option("script_location", _SCRIPT_LOCATION)
    cfg.set_main_option("sqlalchemy.url", fresh_db_url)
    cfg.set_main_option("prepend_sys_path", ".")
    cfg.set_main_option("path_separator", "os")
    # Schema up, seed rows in the old shape, then step back over this revision and re-apply it so the
    # seeded rows go through the backfill (its downgrade is a no-op).
    command.upgrade(cfg, _REVISION)
    rows = {
        "parent": ("knowledge_ingest", _PARENT),
        "child": ("knowledge_ingest", _CHILD),
        "other": ("batch_retain", _OTHER),
    }
    ids = {name: uuid.uuid4() for name in rows}
    engine = create_engine(fresh_db_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO banks (bank_id) VALUES (:b)"), {"b": _BANK_ID})
            for name, (op_type, meta) in rows.items():
                conn.execute(
                    text(
                        "INSERT INTO async_operations (operation_id, bank_id, operation_type, result_metadata) "
                        "VALUES (:id, :bank, :type, CAST(:meta AS jsonb))"
                    ),
                    {"id": ids[name], "bank": _BANK_ID, "type": op_type, "meta": json.dumps(meta)},
                )
        command.downgrade(cfg, _PRE_REVISION)
        command.upgrade(cfg, _REVISION)
        with engine.connect() as conn:
            got = {
                name: conn.execute(
                    text("SELECT result_metadata FROM async_operations WHERE operation_id = :id"), {"id": ids[name]}
                ).scalar_one()
                for name in rows
            }
    finally:
        engine.dispose()
    assert got == {"parent": {**_PARENT, "is_parent": True}, "child": _CHILD, "other": _OTHER}
