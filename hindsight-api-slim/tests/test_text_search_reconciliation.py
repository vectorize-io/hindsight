"""Regression coverage for runtime text-search reconciliation.

``ensure_text_search_extension`` issues DDL against a live database at startup,
so these tests drive it through a fake connection that records every statement.
The assertions are about *which* statements are emitted (and that they are all
re-executable), not about a real schema — the shapes themselves are covered by
the migration suites.
"""

import re
from contextlib import contextmanager
from dataclasses import dataclass

import pytest

from hindsight_api import migrations
from hindsight_api._text_search import mental_models_text_document

_COUNT_TABLE = re.compile(r"SELECT COUNT\(\*\) FROM \S+\.(\w+)")
# Statements that change the schema; each one must be safely re-executable
# because replicas boot concurrently and all run this reconciliation.
_DDL_PREFIXES = ("ALTER", "CREATE", "DROP")


class _Result:
    def __init__(self, *, scalar=None, row=None):
        self._scalar = scalar
        self._row = row

    def scalar(self):
        return self._scalar

    def fetchone(self):
        return self._row


@dataclass(frozen=True)
class _TableState:
    column: str | None
    index: str | None
    rows: int
    indexdef: str = ""


class _Connection:
    def __init__(self, tables: dict[str, _TableState]):
        self.tables = tables
        self.statements: list[str] = []
        self.table_checks: list[str] = []
        self.commits = 0

    def execute(self, statement, params=None):
        sql = str(statement)
        self.statements.append(sql)
        if "information_schema.tables" in sql:
            table_name = params["table_name"]
            self.table_checks.append(table_name)
            return _Result(scalar=table_name in self.tables)
        if "information_schema.columns" in sql:
            column_type = self.tables[params["table_name"]].column
            return _Result(row=("USER-DEFINED", column_type) if column_type else None)
        if "pg_get_indexdef" in sql:
            table = self.tables[params["table_name"]]
            return _Result(row=(table.index, table.indexdef) if table.index else None)
        count_target = _COUNT_TABLE.search(" ".join(sql.split()))
        if count_target:
            return _Result(scalar=self.tables[count_target.group(1)].rows)
        return _Result()

    def commit(self):
        self.commits += 1

    @property
    def ddl(self) -> list[str]:
        normalized = (" ".join(s.split()) for s in self.statements)
        return [s for s in normalized if s.startswith(_DDL_PREFIXES)]


class _Engine:
    def __init__(self, conn):
        self.conn = conn

    @contextmanager
    def connect(self):
        yield self.conn


def _connect(monkeypatch, tables: dict[str, _TableState]) -> _Connection:
    conn = _Connection(tables)
    monkeypatch.setattr(migrations, "create_engine", lambda *args, **kwargs: _Engine(conn))
    return conn


def _run(monkeypatch, tables: dict[str, _TableState], extension="pgroonga", store_owned_memories=False) -> _Connection:
    conn = _connect(monkeypatch, tables)
    migrations.ensure_text_search_extension(
        "postgresql://unused", text_search_extension=extension, store_owned_memories=store_owned_memories
    )
    return conn


def _assert_no_schema_changes(conn: _Connection) -> None:
    assert conn.ddl == []
    assert conn.commits == 0


def test_populated_legacy_mental_models_converts_to_pgroonga(monkeypatch):
    """The one populated transition that is allowed: the derived tsvector that
    reconciliation used to skip (it checked the pre-rename `reflections` name)
    is replaced by the pgroonga expression index. Nothing needs a backfill."""
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="text", index="pgroonga", rows=20),
            "mental_models": _TableState(column="tsvector", index="gin", rows=5),
        },
    )

    assert conn.table_checks == ["memory_units", "mental_models", "kb_passages"]
    assert conn.ddl == [
        "DROP INDEX IF EXISTS public.idx_mental_models_text_search",
        "ALTER TABLE public.mental_models DROP COLUMN IF EXISTS search_vector",
        "CREATE EXTENSION IF NOT EXISTS pgroonga CASCADE",
        "ALTER TABLE public.mental_models ADD COLUMN IF NOT EXISTS search_vector TEXT",
        "CREATE INDEX IF NOT EXISTS idx_mental_models_text_search ON public.mental_models "
        f"USING pgroonga ({mental_models_text_document()}) "
        "WITH (tokenizer='TokenBigram', normalizer='NormalizerNFKC150')",
    ]
    # memory_units already matched, so it is left alone entirely.
    assert not any("memory_units" in statement for statement in conn.ddl)
    assert conn.commits == 1


def test_pgroonga_state_is_idempotent(monkeypatch):
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="text", index="pgroonga", rows=20),
            "mental_models": _TableState(column="text", index="pgroonga", rows=5),
        },
    )

    assert conn.table_checks == ["memory_units", "mental_models", "kb_passages"]
    _assert_no_schema_changes(conn)


def test_populated_memory_units_backend_switch_remains_fail_closed(monkeypatch):
    conn = _connect(
        monkeypatch,
        {
            "memory_units": _TableState(column="tsvector", index="gin", rows=20),
            "mental_models": _TableState(column="tsvector", index="gin", rows=5),
        },
    )

    with pytest.raises(RuntimeError, match=r"memory_units\(20 rows\)"):
        migrations.ensure_text_search_extension("postgresql://unused", text_search_extension="pgroonga")

    _assert_no_schema_changes(conn)


def test_populated_unknown_mental_model_index_remains_fail_closed(monkeypatch):
    """Only the native tsvector/GIN shape is derived-only; anything else may hold
    values the reconciler cannot recompute, so it must still refuse."""
    conn = _connect(
        monkeypatch,
        {
            "memory_units": _TableState(column="text", index="pgroonga", rows=20),
            "mental_models": _TableState(column="tsvector", index="bm25", rows=5),
        },
    )

    with pytest.raises(RuntimeError, match=r"mental_models\(5 rows\)"):
        migrations.ensure_text_search_extension("postgresql://unused", text_search_extension="pgroonga")

    _assert_no_schema_changes(conn)


def test_populated_mental_models_backfill_backend_remains_fail_closed(monkeypatch):
    """vchord's bm25vector must be tokenized per row on write, so converting a
    populated table would leave every existing row unsearchable."""
    conn = _connect(
        monkeypatch,
        {
            "memory_units": _TableState(column="bm25vector", index="bm25", rows=20),
            "mental_models": _TableState(column="tsvector", index="gin", rows=5),
        },
    )

    with pytest.raises(RuntimeError, match=r"mental_models\(5 rows\)"):
        migrations.ensure_text_search_extension("postgresql://unused", text_search_extension="vchord")

    _assert_no_schema_changes(conn)


def test_empty_mental_models_native_reconcile_creates_generated_projection(monkeypatch):
    """No write path fills mental_models.search_vector for native, so the column
    has to generate itself (see pg_search_vector_expr's native_inline=False)."""
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="tsvector", index="gin", rows=0),
            "mental_models": _TableState(column="text", index="pgroonga", rows=0),
        },
        extension="native",
    )

    assert (
        "ALTER TABLE public.mental_models ADD COLUMN IF NOT EXISTS search_vector tsvector "
        f"GENERATED ALWAYS AS ( to_tsvector('english', {mental_models_text_document()}) ) STORED" in conn.ddl
    )
    assert conn.commits == 1


def test_empty_memory_units_native_reconcile_creates_plain_column(monkeypatch):
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="text", index="pgroonga", rows=0),
            "mental_models": _TableState(column="tsvector", index="gin", rows=0),
        },
        extension="native",
    )

    assert "ALTER TABLE public.memory_units ADD COLUMN IF NOT EXISTS search_vector tsvector" in conn.ddl


@pytest.mark.parametrize("extension", ["native", "vchord", "pg_textsearch", "pgroonga", "pg_search"])
def test_reconcile_ddl_is_re_executable(monkeypatch, extension):
    """Replicas boot concurrently during a rolling restart and each runs this
    reconciliation, so the loser of the race must not crash on DDL the winner
    already committed."""
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column=None, index=None, rows=0),
            "mental_models": _TableState(column=None, index=None, rows=0),
        },
        extension=extension,
    )

    assert conn.ddl, "expected reconciliation to emit DDL"
    for statement in conn.ddl:
        assert re.match(
            r"(CREATE (INDEX|EXTENSION) IF NOT EXISTS|DROP INDEX IF EXISTS"
            r"|ALTER TABLE \S+ (ADD|DROP) COLUMN IF (NOT )?EXISTS)",
            statement,
        ), f"non re-executable DDL: {statement}"


@pytest.mark.parametrize("extension", ["native", "vchord", "pg_textsearch", "pgroonga", "pg_search"])
def test_store_owned_memories_drops_mental_models_bm25_index_and_reconciles_nothing(monkeypatch, extension):
    """A custom store answers page search, so the mental_models BM25 index has no reader —
    yet on native Postgres maintains it on every page write. memory_units holds no rows at all."""
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="text", index="pgroonga", rows=0),
            "mental_models": _TableState(column="tsvector", index="gin", rows=5),
        },
        extension=extension,
        store_owned_memories=True,
    )

    assert conn.table_checks == ["kb_passages"]
    assert conn.ddl == ["DROP INDEX IF EXISTS public.idx_mental_models_text_search"]


def test_populated_mental_models_missing_index_is_rebuilt_in_place(monkeypatch):
    """What a deployment leaves behind when it moves from a custom store back to Postgres: the
    column is in shape and populated, only the index is gone. Rebuilding it needs no backfill, so
    it must neither refuse (as a backend switch would) nor drop the column."""
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="tsvector", index="gin", rows=20),
            "mental_models": _TableState(column="tsvector", index=None, rows=5),
        },
        extension="native",
    )

    assert conn.ddl == [
        "CREATE INDEX IF NOT EXISTS idx_mental_models_text_search ON public.mental_models USING gin(search_vector)"
    ]
    assert conn.commits == 1


def test_populated_missing_pgroonga_index_ensures_the_extension_first(monkeypatch):
    conn = _run(
        monkeypatch,
        {
            "memory_units": _TableState(column="text", index="pgroonga", rows=20),
            "mental_models": _TableState(column="text", index=None, rows=5),
        },
    )

    assert conn.ddl == [
        "CREATE EXTENSION IF NOT EXISTS pgroonga CASCADE",
        "CREATE INDEX IF NOT EXISTS idx_mental_models_text_search ON public.mental_models "
        f"USING pgroonga ({mental_models_text_document()}) "
        "WITH (tokenizer='TokenBigram', normalizer='NormalizerNFKC150')",
    ]


# --- knowledge-bank passages (#7057) ------------------------------------------------------------

_MEMORY_NATIVE = {
    "memory_units": _TableState(column="tsvector", index="gin", rows=20),
    "mental_models": _TableState(column="tsvector", index="gin", rows=5),
}


def _memory_on(extension: str) -> dict[str, _TableState]:
    column, index = {
        "native": ("tsvector", "gin"),
        "vchord": ("bm25vector", "bm25"),
        "pg_textsearch": ("text", "bm25"),
        "pgroonga": ("text", "pgroonga"),
        "pg_search": ("text", "bm25"),
    }[extension]
    indexdef = "WITH (key_field='id')" if extension == "pg_search" else ""
    state = _TableState(column=column, index=index, rows=3, indexdef=indexdef)
    return {"memory_units": state, "mental_models": state}


def _statements(conn: _Connection) -> list[str]:
    return [" ".join(s.split()) for s in conn.statements]


def test_kb_passages_as_migrated_is_left_alone_on_native(monkeypatch):
    """The default: the migration's tsvector column and GIN index, under their original name
    idx_kb_passages_search, already match — no DDL, no second index under a new name."""
    conn = _run(
        monkeypatch,
        {**_MEMORY_NATIVE, "kb_passages": _TableState(column="tsvector", index="gin", rows=50)},
        extension="native",
    )

    assert conn.table_checks == ["memory_units", "mental_models", "kb_passages"]
    _assert_no_schema_changes(conn)


@pytest.mark.parametrize(
    ("extension", "column_ddl", "index_ddl"),
    [
        (
            "pg_search",
            "ALTER TABLE public.kb_passages ADD COLUMN IF NOT EXISTS search_vector TEXT GENERATED ALWAYS AS "
            "((length(bank_id)::text || ':' || bank_id || length(document_id)::text || ':' || document_id "
            "|| ':' || idx::text)) STORED",
            "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages "
            "USING bm25 (search_vector, text) WITH (key_field='search_vector')",
        ),
        (
            "pg_textsearch",
            "ALTER TABLE public.kb_passages ADD COLUMN IF NOT EXISTS search_vector TEXT",
            "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages "
            "USING bm25(text) WITH (text_config='simple')",
        ),
        (
            "pgroonga",
            "ALTER TABLE public.kb_passages ADD COLUMN IF NOT EXISTS search_vector TEXT",
            "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages "
            "USING pgroonga (text) WITH (tokenizer='TokenBigram', normalizer='NormalizerNFKC150')",
        ),
        (
            "vchord",
            "ALTER TABLE public.kb_passages ADD COLUMN IF NOT EXISTS search_vector bm25_catalog.bm25vector",
            "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages "
            "USING bm25 (search_vector bm25_catalog.bm25_ops)",
        ),
    ],
)
def test_populated_native_kb_passages_converts_in_place(monkeypatch, extension, column_ddl, index_ddl):
    """A deployment with knowledge-bank passages that runs another backend: unlike the memory tables
    the passages convert in place (everything derives from their text), or it could not boot."""
    conn = _run(
        monkeypatch,
        {**_memory_on(extension), "kb_passages": _TableState(column="tsvector", index="gin", rows=50)},
        extension=extension,
    )

    assert "DROP INDEX IF EXISTS public.idx_kb_passages_search" in conn.ddl
    assert "ALTER TABLE public.kb_passages DROP COLUMN IF EXISTS search_vector" in conn.ddl
    assert column_ddl in conn.ddl
    assert conn.ddl[-1] == index_ddl
    assert not any("memory_units" in s or "mental_models" in s for s in conn.ddl)


def test_vchord_kb_passages_are_tokenized_for_existing_rows(monkeypatch):
    conn = _run(
        monkeypatch,
        {**_memory_on("vchord"), "kb_passages": _TableState(column="tsvector", index="gin", rows=50)},
        extension="vchord",
    )

    assert (
        "UPDATE public.kb_passages SET search_vector = "
        "tokenize(COALESCE(text, ''), 'llmlingua2')::bm25_catalog.bm25vector" in _statements(conn)
    )


def test_kb_passages_back_to_native_refills_the_simple_words(monkeypatch):
    conn = _run(
        monkeypatch,
        {**_MEMORY_NATIVE, "kb_passages": _TableState(column="text", index="pgroonga", rows=50)},
        extension="native",
    )

    statements = _statements(conn)
    assert "ALTER TABLE public.kb_passages ADD COLUMN IF NOT EXISTS search_vector tsvector" in statements
    assert "UPDATE public.kb_passages SET search_vector = to_tsvector('simple', coalesce(text, ''))" in statements
    assert (
        conn.ddl[-1]
        == "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages USING gin(search_vector)"
    )


def test_kb_passages_pg_search_tokenizer_reaches_the_index(monkeypatch):
    conn = _connect(
        monkeypatch,
        {**_memory_on("pg_search"), "kb_passages": _TableState(column="tsvector", index="gin", rows=0)},
    )
    migrations.ensure_text_search_extension(
        "postgresql://unused", text_search_extension="pg_search", pg_search_tokenizer="jieba"
    )

    assert conn.ddl[-1] == (
        "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages "
        "USING bm25 (search_vector, (text::pdb.jieba)) WITH (key_field='search_vector')"
    )


def test_store_owned_memories_still_reconciles_kb_passages(monkeypatch):
    """A custom memories store owns the memories, not the knowledge banks."""
    conn = _run(
        monkeypatch,
        {**_MEMORY_NATIVE, "kb_passages": _TableState(column="tsvector", index="gin", rows=50)},
        extension="pgroonga",
        store_owned_memories=True,
    )

    assert conn.table_checks == ["kb_passages"]
    assert conn.ddl[0] == "DROP INDEX IF EXISTS public.idx_mental_models_text_search"
    assert conn.ddl[-1].startswith(
        "CREATE INDEX IF NOT EXISTS idx_kb_passages_search ON public.kb_passages USING pgroonga"
    )
