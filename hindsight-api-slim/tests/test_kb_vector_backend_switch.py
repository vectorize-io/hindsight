"""A vector backend switch over existing knowledge-bank passages refuses to start, as memory banks do.

The knowledge store builds its vector indexes itself on first use; the startup reconcile
(`ensure_vector_extension`) only has to refuse when passages already sit under an index of another type.
"""

import pytest
from sqlalchemy import create_engine, text

from hindsight_api.migrations import ensure_vector_extension, run_migrations


def _reset(engine, schema: str) -> None:
    with engine.connect() as conn:
        conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        conn.commit()


def _kb_on_ivfflat(engine, schema: str, *, rows: int) -> None:
    """Passages under an index that is not the configured pgvector's HNSW: the state a backend switch leaves."""
    with engine.connect() as conn:
        conn.execute(text(f'ALTER TABLE "{schema}".kb_passages ALTER COLUMN embedding TYPE vector(3)'))
        conn.execute(text("SET session_replication_role = replica"))  # skip the kb_documents foreign key
        for i in range(rows):
            conn.execute(
                text(
                    f'INSERT INTO "{schema}".kb_passages (bank_id, document_id, idx, modality, embedding) '
                    "VALUES ('b', 'd', :i, 'text', '[1,0,0]')"
                ),
                {"i": i},
            )
        conn.execute(text("SET session_replication_role = DEFAULT"))
        conn.execute(
            text(f'CREATE INDEX idx_kbp_emb_x ON "{schema}".kb_passages USING ivfflat (embedding vector_cosine_ops)')
        )
        conn.commit()


@pytest.mark.xdist_group("vecidx_pg0")
def test_populated_kb_passages_refuse_a_vector_backend_switch(fresh_db_url):
    schema = "kbvec_populated"
    engine = create_engine(fresh_db_url)
    try:
        _reset(engine, schema)
        run_migrations(fresh_db_url, schema=schema)
        _kb_on_ivfflat(engine, schema, rows=2)

        with pytest.raises(RuntimeError, match=r"(?s)kb_passages\(2 rows\).*delete the knowledge banks"):
            ensure_vector_extension(fresh_db_url, vector_extension="pgvector", schema=schema)
    finally:
        _reset(engine, schema)
        engine.dispose()


@pytest.mark.xdist_group("vecidx_pg0")
def test_empty_kb_passages_leave_the_rebuild_to_the_store(fresh_db_url):
    schema = "kbvec_empty"
    engine = create_engine(fresh_db_url)
    try:
        _reset(engine, schema)
        run_migrations(fresh_db_url, schema=schema)
        _kb_on_ivfflat(engine, schema, rows=0)

        ensure_vector_extension(fresh_db_url, vector_extension="pgvector", schema=schema)  # no error
    finally:
        _reset(engine, schema)
        engine.dispose()
