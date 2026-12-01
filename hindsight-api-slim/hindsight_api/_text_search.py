"""Text-search SQL shapes shared by index DDL and the queries that must hit it.

A PostgreSQL expression index is only selectable when the query repeats the
indexed expression verbatim, so the DDL (``migrations.py`` and the Alembic
versions) and the read arms (``engine/sql/postgresql.py``) cannot be allowed to
drift. Both sides call the helpers here — same idea as
``_pg_search.pg_search_bm25_columns``.
"""


def mental_models_text_document(alias: str | None = None) -> str:
    """The ``mental_models`` full-text document: model/page name + content.

    Mirrors the generating expression of the native tsvector column created by
    the ``n9i0j1k2l3m4`` (learnings / pinned_reflections) migration, so every
    backend indexes and queries the exact same document. ``content`` is NOT NULL,
    hence the deliberate lack of a ``COALESCE`` around it.

    ``alias`` qualifies the columns for queries that join the table (``mm``);
    leave it unset for DDL, where the expression is already table-scoped.
    """
    prefix = f"{alias}." if alias else ""
    return f"(COALESCE({prefix}name, '') || ' ' || {prefix}content)"


def text_search_index_name(table_name: str) -> str:
    """The text-search index of a table the reconcile covers: ``idx_<table>_text_search``, except
    ``kb_passages``, whose index was named ``idx_kb_passages_search`` by the ``k7b1c2d3e4f5`` migration
    before the reconcile covered it. Kept, so its existing native GIN index is recognised as is rather
    than built a second time under a new name."""
    if table_name == "kb_passages":
        return "idx_kb_passages_search"
    return f"idx_{table_name.replace('.', '_')}_text_search"


def kb_passages_search_key() -> str:
    """A unique key for a ``kb_passages`` row, which ParadeDB's ``key_field`` needs: the table's primary
    key is ``(bank_id, document_id, idx)`` and pg_search takes one column. On pg_search the table's
    ``search_vector`` is generated from this. Length-prefixed, so no two rows share a key whatever their
    ids hold."""
    return (
        "(length(bank_id)::text || ':' || bank_id || length(document_id)::text || ':' || document_id"
        " || ':' || idx::text)"
    )
