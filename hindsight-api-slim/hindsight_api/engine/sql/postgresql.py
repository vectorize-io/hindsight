"""PostgreSQL SQL dialect implementation.

Provides PostgreSQL-specific SQL fragments for parameter binding, JSON operators,
vector distance (pgvector), full-text search (VectorChord BM25 / tsvector),
and other non-portable patterns.
"""

from dataclasses import dataclass

from ..._text_search import mental_models_text_document, text_search_index_name
from .base import SQLDialect, bm25_score_gate


@dataclass(frozen=True)
class PageBm25Arm:
    """Backend-specific BM25 clauses for the page full-text arm.

    ``order_by`` is the arm's ranking expression (distance-based backends order by
    the raw, index-friendly ``ASC`` distance rather than a negated score).
    ``match_filter`` is a WHERE predicate that keeps only genuine term matches,
    already prefixed with ``AND `` — empty when the backend ranks every row and
    needs no gate.

    There is deliberately no raw-score field: each backend's operator returns its
    own scale (``ts_rank_cd``, a negated distance, ``paradedb.score``), and the
    caller ranks off ``order_by`` and normalizes the rank instead, so the score it
    reports means the same thing on every backend.
    """

    order_by: str
    match_filter: str


def pg_search_should(fn: str, fields: tuple[str, ...], text_param: str, tokenizer: str, max_query_terms: int) -> str:
    """The ``paradedb.boolean(should => ...)`` clause array for a pg_search BM25 arm.

    With a configured tokenizer, the query is tokenized in SQL by the index's own
    tokenizer and only its distinct word tokens are searched — multi-char words
    first (single CJK chars are mostly particles: 的 了 在), capped at
    ``max_query_terms`` — as exact term queries over ``fields``. This replaced
    matching the raw sentence, which ORs every token, whitespace and punctuation
    included: jieba emits " " as a term that matches every row containing a space,
    and a long Chinese question fanned out over the global index (#4313). Terms
    rather than a re-joined ``match`` string, because re-joining reintroduces that
    whitespace term.

    ngram tokenizers emit overlapping grams, so pruning them would just keep the
    query's first few characters; they, and the ParadeDB default tokenizer (which
    keeps a CJK run as one token), keep the raw ``match``. ``tokenizer`` is the
    normalized config value (``normalize_pg_search_tokenizer``, a whitelist), so it
    is safe to inline — it is the same ``pdb.<tokenizer>`` the index DDL uses.
    """
    if tokenizer and not tokenizer.startswith(("ngram", "edge_ngram")):
        cap = f" LIMIT {max_query_terms}" if max_query_terms > 0 else ""
        values = ", ".join(f"('{f}')" for f in fields)
        return (
            f"ARRAY(SELECT {fn}.term(f, t) FROM ("
            f"SELECT t FROM unnest({text_param}::text::pdb.{tokenizer}::text[]) WITH ORDINALITY u(t, o)"
            f" WHERE t !~ '^[[:space:][:punct:]]*$'"
            f" GROUP BY t ORDER BY char_length(t) > 1 DESC, min(o){cap}"
            f") k CROSS JOIN (VALUES {values}) v(f))"
        )
    return "ARRAY[" + ", ".join(f"{fn}.match('{f}', {text_param})" for f in fields) + "]"


def page_bm25_arm(
    text_search_extension: str,
    *,
    table_alias: str,
    text_param: str,
    pg_search_function_schema: str = "paradedb",
    pg_search_tokenizer: str = "",
    max_query_terms: int = 0,
    backend_type: str = "postgresql",
    table: str = "mental_models",
    index_name: str | None = None,
) -> PageBm25Arm:
    """BM25 clauses for ``search_pages`` on a given text-search backend.

    Mirrors :meth:`PostgreSQLDialect.build_bm25_arm` (the memory-recall BM25 arm)
    but targets the ``mental_models`` BM25 index (``idx_mental_models_text_search``
    over the page ``name`` + ``content``) that backs pages. Without this
    dispatch the native tsvector SQL (``ts_rank_cd`` / ``@@``) is sent to every
    backend and 500s wherever ``mental_models.search_vector`` is not a tsvector
    (see issue #3268).

    ``table_alias`` is the alias the ``mental_models`` row carries in the query
    (``mm``); ``text_param`` is the bind placeholder holding the query text.

    For the ``native`` backend, ``text_param`` must be bound to the output of
    :meth:`prepare_bm25_text` (disjunctive ``" | "`` tokens). ``websearch_to_tsquery``
    was originally used here as an error-free parser for raw strings (#2455), but
    its default conjunctive AND (``&``) across space-separated words caused
    multi-word natural-language queries to return 0 BM25 candidates.

    ``pgroonga`` queries the multilingual expression index over ``name +
    content``; ``ensure_text_search_extension`` reconciles ``mental_models`` to
    that shape (dummy TEXT ``search_vector``) like every other pgroonga table.

    ``table="kb_passages"`` targets the knowledge-bank passages instead (knowledge/store.py), whose
    index is ``idx_kb_passages_search`` over the one ``text`` column, keyed on pg_search by the
    generated ``search_vector`` (``kb_passages_search_key``). Their native search is the store's own
    (IDF-weighted ``simple`` words) and never comes here.

    ``index_name`` overrides the index vchord and pg_textsearch name in ``to_bm25query``: the store
    passes it schema-qualified, as an unqualified name resolves only through ``search_path``, which
    does not hold a tenant's schema.
    """
    a = table_alias
    p = text_param
    kb = table == "kb_passages"
    index = index_name or text_search_index_name(table)
    if kb and (backend_type == "oracle" or text_search_extension == "native"):
        raise ValueError("kb_passages has no Oracle or native BM25 arm here: the store searches native itself")

    if backend_type == "oracle":
        # Oracle Text: CONTAINS/SCORE over the CTXSYS.CONTEXT index
        # idx_mental_models_text_search on mental_models(content), the same shape the
        # memory-recall arm uses on memory_units(text). ``text_param`` carries the
        # OR-joined, escaped terms from OracleDialect.prepare_bm25_text. The PG
        # text-search extensions do not exist here, so this wins over them.
        return PageBm25Arm(
            order_by="SCORE(1) DESC",
            # ACCUM instead of the OR the dialect joins terms with: pages matching more
            # query terms rank higher, which OR (max of term scores) does not do.
            match_filter=f"AND CONTAINS({a}.content, REPLACE({p}, ' OR ', ' ACCUM '), 1) > 0",
        )

    if text_search_extension == "vchord":
        # VectorChord BM25 over the bm25vector search_vector column, identical to
        # build_bm25_arm's vchord form. This only returns rows because the
        # mental_models write path now tokenizes search_vector for vchord
        # (pg_search_vector_expr, native_inline=False) the same way memory_units
        # does — the column is plain, not generated, so it must be filled on write.
        # <&> is the NEGATIVE score (lower = more relevant); negate it.
        # The scalar subquery makes the query an InitPlan, built once per statement:
        # tokenize() is STABLE, so inline it would run again for every row (#5408).
        expr = f"-({a}.search_vector <&> (SELECT to_bm25query('{index}', tokenize({p}, 'llmlingua2'))))"
        return PageBm25Arm(
            order_by=f"{expr} DESC",
            # Gate on a positive score: the operator ranks every row, so a bare
            # LIMIT would pad the arm with zero-score non-matches.
            match_filter=f"AND {expr} > 0",
        )

    if text_search_extension == "pg_search":
        # ParadeDB pg_search: BM25 index over (id, name, content), key_field='id'.
        # Fan the query across both indexed text fields with paradedb.boolean.
        key = f"{a}.search_vector" if kb else f"{a}.id"
        score = f"{pg_search_function_schema}.score({key})"
        should = pg_search_should(
            pg_search_function_schema, ("text",) if kb else ("name", "content"), p, pg_search_tokenizer, max_query_terms
        )
        return PageBm25Arm(
            order_by=f"{score} DESC",
            match_filter=f"AND {key} @@@ {pg_search_function_schema}.boolean(should => {should})",
        )

    if text_search_extension == "pg_textsearch":
        # Timescale pg_textsearch: BM25 index over the `content` column. `<@>` is a
        # distance (lower = closer), so negate it for a higher-is-better score and
        # order by the raw ASC distance so the index drives the ordering.
        distance = f"{a}.{'text' if kb else 'content'} <@> to_bm25query({p}, '{index}')"
        return PageBm25Arm(
            order_by=f"{distance} ASC",
            # The passages' keyword arm keeps matches only: `<@>` ranks every row (a non-match scores 0),
            # so the arm's LIMIT filled with passages holding none of the words, and each counted as a
            # keyword hit in the fused score.
            match_filter=f"AND {distance} < 0" if kb else "",
        )

    if text_search_extension == "pgroonga":
        # Same operator/score pair as build_bm25_arm's pgroonga form. The filter
        # repeats idx_mental_models_text_search's indexed expression verbatim (via
        # the shared helper) so the planner can select that expression index —
        # pgroonga_score() only returns a real score off a pgroonga index scan and
        # silently reads 0 for every row otherwise, so the id tiebreak keeps the
        # arm's ordering deterministic if the planner ever picks another plan.
        # Tokenize with pgroonga_tokenize (TokenBigram + NormalizerNFKC150) and join
        # with disjunctive OR. Joining with OR aligns candidate recall with native
        # tsvector's '|' recall strategy; precision is restored downstream via BM25
        # ranking, RRF fusion, and Cross-Encoder reranking.
        score = f"pgroonga_score({a}.tableoid, {a}.ctid)"
        document = f"{a}.text" if kb else mental_models_text_document(a)
        query_expr = (
            f"(SELECT string_agg(pgroonga_query_escape(elem->>'value'), ' OR ') "
            f"FROM unnest(pgroonga_tokenize({p}, 'tokenizer', 'TokenBigram', 'normalizer', 'NormalizerNFKC150')) AS elem)"
        )
        return PageBm25Arm(
            order_by=f"{score} DESC, " + (f"{a}.document_id, {a}.idx" if kb else f"{a}.id"),
            match_filter=f"AND {document} &@~ {query_expr}",
        )

    # native: generated tsvector over name + content.
    # The generating expression hard-codes the 'english' config (see the
    # learnings/pinned_reflections migration), so query with 'english' regardless
    # of the configured native language.
    #
    # to_tsquery over disjunctive OR tokens prepared via prepare_bm25_text.
    # websearch_to_tsquery was originally used here as an error-free parser for
    # raw strings (#2455), but its default conjunctive AND (&) across words caused
    # multi-word queries to return 0 hits. Joining tokens with OR aligns candidate
    # generation with memory recall (build_bm25_arm); ranking is then ts_rank_cd,
    # fused with the vector arm when the search has an embedding to fuse with
    # (search_pages runs no reranker either way).
    score = f"ts_rank_cd({a}.search_vector, to_tsquery('english', {p}))"
    return PageBm25Arm(
        order_by=f"{score} DESC",
        match_filter=f"AND {a}.search_vector @@ to_tsquery('english', {p})",
    )


class PostgreSQLDialect(SQLDialect):
    """SQL dialect for PostgreSQL (asyncpg)."""

    # -- Parameter binding -----------------------------------------------

    def param(self, n: int) -> str:
        return f"${n}"

    # -- Type casting ----------------------------------------------------

    def cast(self, param: str, type_name: str) -> str:
        return f"{param}::{type_name}"

    # -- Vector operations -----------------------------------------------

    def vector_distance(self, col: str, param: str) -> str:
        return f"{col} <=> {param}::vector"

    def vector_similarity(self, col: str, param: str) -> str:
        return f"1 - ({col} <=> {param}::vector)"

    # -- JSON operations -------------------------------------------------

    def json_extract_text(self, col: str, key: str) -> str:
        return f"{col} ->> '{key}'"

    def json_contains(self, col: str, param: str) -> str:
        return f"{col} @> {param}::jsonb"

    def json_merge(self, col: str, param: str) -> str:
        return f"{col} || {param}::jsonb"

    # -- Text search -----------------------------------------------------

    def text_search_score(self, col: str, query_param: str, *, index_name: str | None = None) -> str:
        if index_name:
            # VectorChord BM25
            return f"-({col} <@> to_bm25query({query_param}, '{index_name}'))"
        # Fallback to tsvector
        return f"ts_rank_cd({col}, to_tsquery({query_param}))"

    def text_search_order(self, col: str, query_param: str, *, index_name: str | None = None) -> str:
        if index_name:
            # VectorChord BM25 — lower distance = better, so ASC
            return f"{col} <@> to_bm25query({query_param}, '{index_name}') ASC"
        return f"ts_rank_cd({col}, to_tsquery({query_param})) DESC"

    # -- Fuzzy string matching -------------------------------------------

    def similarity(self, col: str, param: str) -> str:
        return f"similarity({col}, {param})"

    # -- Upsert ----------------------------------------------------------

    def upsert(
        self,
        table: str,
        columns: list[str],
        conflict_columns: list[str],
        update_columns: list[str],
    ) -> str:
        col_list = ", ".join(columns)
        placeholders = ", ".join(f"${i + 1}" for i in range(len(columns)))
        conflict = ", ".join(conflict_columns)

        if not update_columns:
            return f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) ON CONFLICT ({conflict}) DO NOTHING"

        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_columns)
        return (
            f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) ON CONFLICT ({conflict}) DO UPDATE SET {updates}"
        )

    # -- Bulk operations -------------------------------------------------

    def bulk_unnest(self, param_types: list[tuple[str, str]]) -> str:
        args = ", ".join(f"{p}::{t}" for p, t in param_types)
        return f"unnest({args})"

    # -- Pagination ------------------------------------------------------

    def limit_offset(self, limit_param: str, offset_param: str) -> str:
        return f"LIMIT {limit_param} OFFSET {offset_param}"

    # -- RETURNING clause ------------------------------------------------

    def returning(self, columns: list[str]) -> str:
        return f"RETURNING {', '.join(columns)}"

    # -- Pattern matching ------------------------------------------------

    def ilike(self, col: str, param: str) -> str:
        return f"{col} ILIKE {param}"

    # -- Array operations ------------------------------------------------

    def array_any(self, param: str) -> str:
        return f"= ANY({param})"

    def array_all(self, param: str) -> str:
        return f"!= ALL({param})"

    def array_contains(self, col: str, param: str) -> str:
        return f"{col} @> {param}::varchar[]"

    # -- Locking ---------------------------------------------------------

    def for_update_skip_locked(self) -> str:
        return "FOR UPDATE SKIP LOCKED"

    # -- UUID generation -------------------------------------------------

    def generate_uuid(self) -> str:
        return "gen_random_uuid()"

    # -- Misc ------------------------------------------------------------

    def greatest(self, *args: str) -> str:
        return f"GREATEST({', '.join(args)})"

    def current_timestamp(self) -> str:
        return "now()"

    def array_agg(self, expr: str) -> str:
        return f"array_agg({expr})"

    # -- Retrieval query arms ----------------------------------------------

    def build_semantic_arm(
        self,
        *,
        table: str,
        cols: str,
        fact_type: str,
        embedding_param: str,
        bank_id_param: str,
        fetch_limit: int,
        min_similarity: float,
        tags_clause: str = "",
        groups_clause: str = "",
        extra_where: str = "",
    ) -> str:
        return (
            f"(SELECT {cols},"
            f"        1 - (embedding <=> {embedding_param}::vector) AS similarity,"
            f"        NULL::float AS bm25_score,"
            f"        'semantic' AS source"
            f" FROM {table}"
            f" WHERE bank_id = {bank_id_param}"
            f"   AND fact_type = '{fact_type}'"
            f"   AND embedding IS NOT NULL"
            f"   AND (1 - (embedding <=> {embedding_param}::vector)) >= {min_similarity}"
            f"   {tags_clause}"
            f"   {groups_clause}"
            f"   {extra_where}"
            f" ORDER BY embedding <=> {embedding_param}::vector"
            f" LIMIT {fetch_limit})"
        )

    def build_bm25_arm(
        self,
        *,
        table: str,
        cols: str,
        fact_type: str,
        bank_id_param: str,
        limit_param: str,
        text_param: str,
        tags_clause: str = "",
        groups_clause: str = "",
        arm_index: int = 0,
        text_search_extension: str = "native",
        bm25_language: str = "english",
        bm25_min_score: float = 0.0,
        pg_search_function_schema: str = "paradedb",
        pg_search_tokenizer: str = "",
        max_query_terms: int = 0,
        extra_where: str = "",
    ) -> str:
        # Whether the branch's own WHERE enforces ``bm25_min_score``. Branches that
        # cannot (their score is only valid in the target list, or re-evaluating it
        # in WHERE would cost a second computation) get the floor applied by the
        # outer wrapper below instead.
        floor_in_where = False

        if text_search_extension == "vchord":
            # <&> returns the NEGATIVE BM25 score (lower = more relevant), negate
            # for a positive score where higher = more relevant.
            # The scalar subquery makes the query an InitPlan, built once per
            # statement: tokenize() is STABLE, so inline it would be re-run for
            # every row, three times (target list, WHERE, ORDER BY) — #5408.
            bm25_score_expr = f"-(search_vector <&> (SELECT to_bm25query('idx_memory_units_text_search', tokenize({text_param}, 'llmlingua2'))))"
            bm25_order_by = f"{bm25_score_expr} DESC"
            # Unlike native tsvector (which has a boolean `@@` match gate), the
            # VectorChord operator ranks *every* document, so a bare ORDER BY ...
            # LIMIT pads the result with zero-score, non-matching rows. Gate on the
            # score so only genuine term matches survive into fusion/reranking.
            # With no caller floor that gate is `> 0` (structural: keep genuine
            # matches only); with one it becomes the caller's inclusive floor,
            # which subsumes it.
            bm25_where_filter = f"AND {bm25_score_expr} {bm25_score_gate(bm25_min_score)}"
            floor_in_where = True
        elif text_search_extension == "pg_textsearch":
            bm25_score_expr = f"-(text <@> to_bm25query({text_param}, 'idx_memory_units_text_search'))"
            bm25_order_by = f"text <@> to_bm25query({text_param}, 'idx_memory_units_text_search') ASC"
            bm25_where_filter = ""
        elif text_search_extension == "pgroonga":
            # &@~ accepts pgroonga's query syntax. Tokenize the raw query with
            # pgroonga_tokenize using TokenBigram + NormalizerNFKC150 (the same
            # configuration as the index DDL) and aggregate tokens with disjunctive OR.
            # Joining with OR aligns PGroonga with native tsvector's '|' candidate
            # generation strategy (broadening recall across all scripts); precision
            # is restored downstream via BM25 score ranking, multi-arm RRF fusion,
            # and Cross-Encoder reranking.
            bm25_score_expr = "pgroonga_score(tableoid, ctid)"
            bm25_order_by = f"{bm25_score_expr} DESC"
            query_expr = (
                f"(SELECT string_agg(pgroonga_query_escape(elem->>'value'), ' OR ') "
                f"FROM unnest(pgroonga_tokenize({text_param}, 'tokenizer', 'TokenBigram', 'normalizer', 'NormalizerNFKC150')) AS elem)"
            )
            bm25_where_filter = (
                f"AND (COALESCE(text, '') || ' ' || COALESCE(context, '') || ' ' || COALESCE(text_signals, '')) "
                f"&@~ {query_expr}"
            )
        elif text_search_extension == "pg_search":
            # ParadeDB pg_search: BM25 index over (id, text, context, text_signals)
            # with key_field='id'. The @@@ operator on the key_field requires a
            # field-qualified query (`text:foo`); to keep the bind-parameter form,
            # we fan the query out with paradedb.boolean over `text` and
            # `text_signals` (`context` is left out: it multiplies the postings
            # scanned for little recall signal — #4313).
            bm25_score_expr = f"{pg_search_function_schema}.score(id)"
            bm25_order_by = f"{pg_search_function_schema}.score(id) DESC"
            should = pg_search_should(
                pg_search_function_schema, ("text", "text_signals"), text_param, pg_search_tokenizer, max_query_terms
            )
            bm25_where_filter = f"AND id @@@ {pg_search_function_schema}.boolean(should => {should})"
        else:  # native tsvector
            # bm25_language is validated as a PG identifier in HindsightConfig.validate(),
            # so embedding it as a SQL literal here is safe.
            bm25_score_expr = f"ts_rank_cd(search_vector, to_tsquery('{bm25_language}', {text_param}))"
            # ts_rank_cd yields few distinct scores, so the LIMIT cut lands inside a
            # tie group; without `id` a parallel plan keeps a different subset each
            # call (#6056). Free here: every match is scored and sorted anyway. The
            # other backends above are left alone: they can hand back the top rows
            # from the index in score order, and a second key can cost them that.
            bm25_order_by = f"{bm25_score_expr} DESC, id"
            bm25_where_filter = f"AND search_vector @@ to_tsquery('{bm25_language}', {text_param})"

        arm = (
            f"(SELECT {cols},"
            f"        NULL::float AS similarity,"
            f"        {bm25_score_expr} AS bm25_score,"
            f"        'bm25' AS source"
            f" FROM {table}"
            f" WHERE bank_id = {bank_id_param}"
            f"   AND fact_type = '{fact_type}'"
            f"   {bm25_where_filter}"
            f"   {tags_clause}"
            f"   {groups_clause}"
            f"   {extra_where}"
            f" ORDER BY {bm25_order_by}"
            f" LIMIT {limit_param})"
        )

        if floor_in_where or bm25_min_score <= 0:
            # Either the branch already gated on the floor, or there is no caller
            # floor to apply and the branch's own boolean match gate (`@@`, `&@~`,
            # `@@@`) is the only filter — the default, and unchanged by this path.
            return arm

        # Apply the caller's floor from the outside. pgroonga's `pgroonga_score()`
        # and pg_search's `<schema>.score()` are only valid in the target list, and
        # re-evaluating native's `ts_rank_cd` or pg_textsearch's `<@>` in WHERE
        # would compute the score twice per row (and, for `<@>`, forfeit the index
        # scan the ORDER BY relies on). Every arm orders by score DESC, so filtering
        # the ordered LIMIT slice keeps exactly the rows an inner predicate would:
        # when at least `limit` rows clear the floor the slice is entirely above it,
        # and otherwise both forms return precisely the rows that clear it.
        return f"(SELECT * FROM {arm} AS bm25_arm_{arm_index} WHERE bm25_score {bm25_score_gate(bm25_min_score)})"

    def prepare_bm25_text(
        self,
        tokens: list[str],
        query_text: str,
        *,
        text_search_extension: str = "native",
        max_query_terms: int | None = None,
    ) -> str:
        if text_search_extension in ("vchord", "pg_textsearch", "pg_search", "pgroonga"):
            return query_text
        if max_query_terms is not None and max_query_terms > 0:
            tokens = tokens[:max_query_terms]
        # native tsvector: join tokens with OR operator
        return " | ".join(tokens)
