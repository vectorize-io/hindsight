"""Knowledge-bank keyword and vector search on every text-search and vector backend (#7057).

The SQL each backend gets is checked here without a database. The live test runs the whole path —
startup reconcile, ingest, keyword and vector search — against a real database with the backend's
extension, and is skipped unless ``KB_BACKEND_TEST_DSN`` names one. The backends come from the usual
``HINDSIGHT_API_TEXT_SEARCH_EXTENSION`` / ``HINDSIGHT_API_VECTOR_EXTENSION``; the databases from
``docker/docker-compose/<backend>`` (pg_search, pg_textsearch, pgroonga, vchord, timescale for
pgvectorscale, alloydb for scann). For example:

    KB_BACKEND_TEST_DSN=postgresql://hindsight_user:hindsight_password@localhost:5437/hindsight_db \\
    HINDSIGHT_API_TEXT_SEARCH_EXTENSION=pg_search \\
    HINDSIGHT_API_TEXT_SEARCH_EXTENSION_PG_SEARCH_TOKENIZER=jieba \\
    uv run pytest tests/test_knowledge_search_backends.py -n0

(AlloyDB Omni refuses asyncpg's SSL probe: add ``?sslmode=disable`` to its DSN.)
"""

import os
import uuid

import asyncpg
import pytest

from hindsight_api.config import clear_config_cache, get_config
from hindsight_api.engine.sql.postgresql import page_bm25_arm
from hindsight_api.knowledge.store import (
    KnowledgeDocument,
    KnowledgePassage,
    PassageReplacement,
    PostgresKnowledgeStore,
    SearchFilters,
    StoreSearchTrace,
)
from hindsight_api.migrations import ensure_text_search_extension, ensure_vector_extension, run_migrations
from hindsight_api.schema_context import _current_schema

# --- the SQL each backend gets (no database) ------------------------------------------------------


def _kb_arm(extension: str, **kwargs):
    return page_bm25_arm(extension, table_alias="x", text_param="$5", table="kb_passages", **kwargs)


def test_kb_keyword_arms_aim_at_the_passages_index():
    vchord = _kb_arm("vchord")
    assert "to_bm25query('idx_kb_passages_search', tokenize($5, 'llmlingua2'))" in vchord.order_by
    assert "x.search_vector <&>" in vchord.match_filter

    textsearch = _kb_arm("pg_textsearch")
    assert textsearch.order_by == "x.text <@> to_bm25query($5, 'idx_kb_passages_search') ASC"
    # Matches only: `<@>` ranks every row, a passage without the words at 0.
    assert textsearch.match_filter == "AND x.text <@> to_bm25query($5, 'idx_kb_passages_search') < 0"
    # The store names the index with its schema: a tenant's schema is not on the search_path.
    qualified = _kb_arm("vchord", index_name="tenant_a.idx_kb_passages_search")
    assert "to_bm25query('tenant_a.idx_kb_passages_search'" in qualified.order_by

    pgroonga = _kb_arm("pgroonga")
    assert pgroonga.order_by == "pgroonga_score(x.tableoid, x.ctid) DESC, x.document_id, x.idx"
    assert pgroonga.match_filter.startswith("AND x.text &@~ ")

    pg_search = _kb_arm("pg_search", pg_search_function_schema="pdb", pg_search_tokenizer="jieba")
    assert pg_search.order_by == "pdb.score(x.search_vector) DESC"
    assert pg_search.match_filter.startswith("AND x.search_vector @@@ pdb.boolean(should => ")
    assert "pdb.term(f, t)" in pg_search.match_filter and "VALUES ('text')" in pg_search.match_filter


@pytest.mark.parametrize("extension", ["native", "vchord", "pg_textsearch", "pgroonga", "pg_search"])
def test_mental_model_arms_are_unchanged_by_the_table_parameter(extension):
    assert page_bm25_arm(extension, table_alias="mm", text_param="$3") == page_bm25_arm(
        extension, table_alias="mm", text_param="$3", table="mental_models"
    )


def test_kb_native_and_oracle_have_no_arm_here():
    """The store searches native itself (IDF-weighted words); knowledge banks are PostgreSQL-only."""
    with pytest.raises(ValueError):
        _kb_arm("native")
    with pytest.raises(ValueError):
        _kb_arm("pgroonga", backend_type="oracle")


@pytest.mark.parametrize(
    ("extension", "dimension", "using", "distance"),
    [
        ("pgvector", 768, "hnsw (embedding vector_cosine_ops)", "(p.embedding <=> $1::vector)"),
        (
            "pgvector",
            3072,
            "hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops)",
            "(p.embedding::halfvec(3072) <=> $1::halfvec(3072))",
        ),
        (
            "pgvectorscale",
            3072,
            "diskann (embedding vector_cosine_ops) WITH (num_neighbors = 50)",
            "(p.embedding <=> $1::vector)",
        ),
        ("vchord", 3072, "vchordrq (embedding vector_cosine_ops)", "(p.embedding <=> $1::vector)"),
        ("scann", 768, None, "(p.embedding <=> $1::vector)"),
    ],
)
def test_kb_vector_index_follows_the_vector_extension(monkeypatch, extension, dimension, using, distance):
    monkeypatch.setenv("HINDSIGHT_API_VECTOR_EXTENSION", extension)
    clear_config_cache()
    store = PostgresKnowledgeStore(None)
    store._dimension = dimension
    assert store._index_using() == using
    assert store._distance("$1") == distance


class _IndexConn:
    """Answers the reconcile's catalog read with ``indexes`` and records every other statement."""

    def __init__(self, indexes: dict[str, str], rows: int = 0) -> None:
        self.indexes, self.rows, self.statements = indexes, rows, []

    async def fetch(self, sql, *args):
        if "pg_indexes" in sql:
            return [{"indexname": n, "indexdef": d} for n, d in self.indexes.items()]
        return [{"bank_id": "b1"}]

    async def fetchval(self, sql, *args):
        return self.rows

    async def execute(self, sql, *args):
        self.statements.append(" ".join(sql.split()))


@pytest.fixture
def no_queue_index(monkeypatch):
    """create_index_without_queueing needs a real connection's savepoints; record its DDL instead."""
    from hindsight_api.knowledge import store as store_mod

    async def create(conn, ddl):
        await conn.execute(ddl)

    monkeypatch.setattr(store_mod, "create_index_without_queueing", create)


async def _reconcile(monkeypatch, extension: str, conn: _IndexConn) -> list[str]:
    monkeypatch.setenv("HINDSIGHT_API_VECTOR_EXTENSION", extension)
    clear_config_cache()
    store = PostgresKnowledgeStore(None)
    store._dimension = 768
    await store._reconcile_vector_indexes(conn, "public", "kb_passages")
    return conn.statements


_HNSW = "CREATE INDEX idx_kbp_emb_x ON public.kb_passages USING hnsw (embedding vector_cosine_ops) WHERE ..."


async def test_vector_reconcile_leaves_matching_indexes_alone(monkeypatch, no_queue_index):
    assert await _reconcile(monkeypatch, "pgvector", _IndexConn({"idx_kbp_emb_x": _HNSW})) == []


async def test_vector_reconcile_rebuilds_the_banks_indexes_on_a_new_backend(monkeypatch, no_queue_index):
    statements = await _reconcile(monkeypatch, "vchord", _IndexConn({"idx_kbp_emb_x": _HNSW}))
    assert statements[0] == "DROP INDEX IF EXISTS public.idx_kbp_emb_x"
    assert "USING vchordrq (embedding vector_cosine_ops) WHERE bank_id = 'b1'" in statements[1]


async def test_vector_reconcile_moves_scann_to_one_table_index_past_its_row_minimum(monkeypatch, no_queue_index):
    few = await _reconcile(monkeypatch, "scann", _IndexConn({"idx_kbp_emb_x": _HNSW}, rows=10))
    assert few == ["DROP INDEX IF EXISTS public.idx_kbp_emb_x"]  # exact scan until AlloyDB can build it

    enough = await _reconcile(monkeypatch, "scann", _IndexConn({}, rows=20_000))
    assert enough == [
        "CREATE INDEX IF NOT EXISTS idx_kb_passages_embedding ON public.kb_passages "
        "USING scann (embedding cosine) WITH (mode = 'AUTO')"
    ]


# --- live: a real database with the backend's extension -------------------------------------------

DSN = os.getenv("KB_BACKEND_TEST_DSN")
DIM = 8


def _vector(axis: int) -> list[float]:
    return [1.0 if i == axis else 0.0 for i in range(DIM)]


def _document(document_id: str, passages: int) -> KnowledgeDocument:
    return KnowledgeDocument(
        document_id=document_id,
        filename=f"{document_id}.txt",
        content_type="text/plain",
        media_type="text",
        size_bytes=1,
        storage_key=None,
        content_hash=document_id,
        status="processing",
        error=None,
        passage_count=passages,
        tags=[],
    )


async def _ingest(store: PostgresKnowledgeStore, bank_id: str, document_id: str, texts: list[str], axis: int) -> None:
    await store.put_documents(bank_id, [_document(document_id, len(texts))])
    passages = [
        KnowledgePassage(index=i, modality="text", text=t, embedding=_vector(axis)) for i, t in enumerate(texts)
    ]
    await store.replace_passages(bank_id, [PassageReplacement(document_id=document_id, passages=passages)])


def _use(monkeypatch, text_search: str, vector: str) -> None:
    monkeypatch.setenv("HINDSIGHT_API_TEXT_SEARCH_EXTENSION", text_search)
    monkeypatch.setenv("HINDSIGHT_API_VECTOR_EXTENSION", vector)
    clear_config_cache()


async def _keyword_hits(store: PostgresKnowledgeStore, bank_id: str, query: str) -> set[str]:
    """Documents the keyword search found, the query vector pointing away from every passage."""
    trace = StoreSearchTrace()
    await store.search(bank_id, _vector(7), top_k=10, filters=SearchFilters(), query_text=query, trace=trace)
    return {hit.document_id for hit in trace.arms.get("keyword", [])}


@pytest.mark.skipif(not DSN, reason="KB_BACKEND_TEST_DSN not set")
async def test_knowledge_search_on_the_configured_backends(monkeypatch):
    """What a deployment goes through: knowledge passages written on the default backends, then the
    configured ones switched on. The startup reconcile converts the existing passages in place, and
    keyword and vector search find both those and new ones."""
    assert DSN is not None
    text_search, vector = get_config().text_search_extension, get_config().vector_extension
    tokenizer = get_config().text_search_extension_pg_search_tokenizer
    schema = f"kbbe_{uuid.uuid4().hex[:8]}"
    pool = await asyncpg.create_pool(DSN, min_size=1, max_size=4)
    token = _current_schema.set(schema)
    try:
        # 1. As before #7057: native keywords, pgvector HNSW.
        _use(monkeypatch, "native", "pgvector")
        run_migrations(DSN, schema=schema)
        ensure_text_search_extension(DSN, text_search_extension="native", schema=schema)

        async def provider():
            return pool

        bank_id = "kb-backends"
        async with pool.acquire() as conn:
            await conn.execute(
                f"INSERT INTO {schema}.banks (bank_id, name, disposition, mission, internal_id, kind) "
                "VALUES ($1, $1, '{}'::jsonb, '', $2, 'knowledge')",
                bank_id,
                uuid.uuid4(),
            )
        before = PostgresKnowledgeStore(provider)
        await before.ensure_ready(DIM)
        await before.bank_created(bank_id)
        await _ingest(before, bank_id, "old", ["The zanzibar protocol manual", "知识库检索的说明"], axis=0)

        # 2. The configured backends, as a restart with them set would do.
        _use(monkeypatch, text_search, vector)
        ensure_vector_extension(DSN, vector_extension=vector, schema=schema)
        ensure_text_search_extension(
            DSN, text_search_extension=text_search, schema=schema, pg_search_tokenizer=tokenizer
        )
        store = PostgresKnowledgeStore(provider)
        await store.ensure_ready(DIM)
        await _ingest(store, bank_id, "new", ["A zanzibar walkthrough for beginners"], axis=1)

        # Keyword search: the converted passages and the new one.
        assert await _keyword_hits(store, bank_id, "zanzibar") == {"old", "new"}
        assert await _keyword_hits(store, bank_id, "nothing-matches-this") == set()
        if text_search == "pgroonga" or (text_search == "pg_search" and tokenizer):
            # The reason for #7057: CJK text has no whitespace to split on.
            assert await _keyword_hits(store, bank_id, "检索") == {"old"}

        # Vector search: each document's passages come first for their own direction.
        for axis, document_id in ((0, "old"), (1, "new")):
            result = await store.search(bank_id, _vector(axis), top_k=1, filters=SearchFilters())
            assert [h.document.document_id for h in result.hits] == [document_id]

        async with pool.acquire() as conn:
            indexes = {
                r["indexname"]: r["indexdef"]
                for r in await conn.fetch(
                    "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = $1 "
                    "AND tablename IN ('kb_passages', 'kb_passage_vectors')",
                    schema,
                )
            }
        keyword_am = {"native": "gin", "vchord": "bm25", "pg_textsearch": "bm25", "pgroonga": "pgroonga"}
        assert f" USING {keyword_am.get(text_search, 'bm25')} " in indexes["idx_kb_passages_search"]
        vector_indexes = [d for n, d in indexes.items() if n.startswith(("idx_kbp_emb_", "idx_kbv_emb_"))]
        if vector == "scann":
            assert vector_indexes == []  # one ScaNN index per table, built past AlloyDB's row minimum
        else:
            am = {"pgvector": "hnsw", "pgvectorscale": "diskann", "vchord": "vchordrq"}[vector]
            assert len(vector_indexes) == 2 and all(f" USING {am} " in d for d in vector_indexes)
    finally:
        _current_schema.reset(token)
        async with pool.acquire() as conn:
            await conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        await pool.close()
