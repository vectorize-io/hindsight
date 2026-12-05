"""Import documents from a transfer archive by replaying the deterministic retain pipeline.

For each batch of documents the importer rebuilds the extracted facts, re-embeds
them with the *target* bank's embedding model, then runs entity resolution
(Phase 1) and the fact/link insert (Phase 2) — exactly the steps a multi-item
retain runs after LLM extraction. No LLM is called. Temporal/semantic/causal links and entity merges
are therefore computed relative to the target bank's existing memories.

The archive is read as it is replayed, never parsed whole: documents one entry at a
time, observations and history rows one array item at a time (#5524). What still
grows with the bank is one new unit id per fact, which observations need to find
their sources.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import logging
import re
import uuid
import zipfile
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import IO, TYPE_CHECKING, Any, Literal, cast

from ...schema_context import get_current_schema
from .. import bank_aliases
from ..causal_links import CANONICAL_CAUSAL_LINK_TYPE, LEGACY_CAUSAL_LINK_TYPES
from ..db.ops_postgresql import pg_search_vector_expr
from ..db_utils import acquire_with_retry, as_connection
from ..retain import (
    bank_utils,
    chunk_storage,
    embedding_processing,
    fact_extraction,
    fact_storage,
    orchestrator,
)
from ..retain.types import (
    CausalRelation,
    ChunkMetadata,
    ExtractedFact,
    ProcessedFact,
    RetainContent,
    pack_embedding,
)
from ..schema import fq_table
from .schema import (
    HISTORY_TABLES,
    SCHEMA_VERSION,
    BankRowsJSONEncoding,
    TransferAttachment,
    TransferDocument,
    TransferFact,
    TransferManifest,
    TransferObservation,
    TransferObservationSource,
    TransferPage,
    TransferScope,
    standalone_mental_models,
)

if TYPE_CHECKING:
    # Type-only: the runtime import stays inside the functions that need it, because
    # ``..memories`` imports back into the engine.
    from ..memories.base import MemoriesExtension

logger = logging.getLogger(__name__)

OnConflict = Literal["skip", "replace", "new-id"]
_VALID_CONFLICT_MODES: tuple[OnConflict, ...] = ("skip", "replace", "new-id")

#: Texts per embedding call for the import phases that are sized by the *bank* rather
#: than by a document: mental models arrive as one list covering the whole archive, and
#: observations in ``_OBSERVATION_BATCH_SIZE`` slices of theirs. Slicing here, above the provider, bounds peak memory for every
#: provider — including in-process ones with nothing downstream to slice for them
#: (issue #3891). Retain bounds itself the same way (#3763).
_EMBED_BATCH_SIZE = 128

#: Documents written per transaction. One document per transaction made an import a
#: long run of tiny round trips (an embedding call, an entity-resolution pass and a
#: commit per document); a batch shares all three, the way a multi-item retain does.
_DOCUMENT_BATCH_SIZE = 50

#: Facts per document batch. A batch is one insert, so its size is facts x embedding
#: width: fifty fact-heavy documents with wide embeddings can outgrow PostgreSQL's 1 GB
#: protocol message. A batch closes at whichever bound it reaches first; one document
#: always rides whole, since its facts share one transaction and causal ordinals.
_FACT_BATCH_SIZE = 2000

#: Observations per transaction, for the same 1 GB limit: the whole set in one insert
#: was ~40K x 3072 floats, which PostgreSQL rejected with ``invalid message length``
#: (#5418). Also bounds how many embeddings are held in memory at once.
_OBSERVATION_BATCH_SIZE = 500

#: Characters read at a time from a JSON-array entry (observations, history rows).
_JSON_READ_CHARS = 1 << 20

#: Verbatim rows per ``executemany`` when restoring a bank-scoped table.
_RESTORE_BATCH_SIZE = 500

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

#: A transfer archive: the bytes, or a seekable binary file holding them (an upload, a temp file).
Archive = bytes | IO[bytes]


class BankRestoreRefusedError(ValueError):
    """A whole-bank restore refused its target, and would refuse it again on every run.

    The target bank exists, another restore created it first, or the archive asks for the
    bank config but carries no bank row. A rerun finds the same bank, or the same archive,
    and refuses the same way. A ``ValueError`` like before, so existing handlers keep
    catching it; the worker reads the type to fail the operation at once instead of
    retrying it.
    """


@dataclass
class ImportedDocument:
    """A single document successfully imported, with the units it produced.

    Built after the import by :func:`iter_imported_documents`, so the engine can fire
    the post-retain extension hook (usage tracking / metrics / notifications) once per
    imported document, mirroring how retain reports each completed document.
    """

    document_id: str
    unit_ids: list[str]
    content: str
    tags: list[str]


@dataclass
class ImportResult:
    """Outcome of importing a transfer archive into a bank."""

    documents_imported: int = 0
    documents_skipped: int = 0
    facts_imported: int = 0
    observations_imported: int = 0
    # Observations dropped because some source fact was not imported in this run.
    observations_skipped: int = 0
    mental_models_imported: int = 0
    knowledge_pages_imported: int = 0
    #: Pages pushed into the STORE's index. Zero when Postgres owns it (the column writes feed it
    #: instead), so a nonzero value is proof the store-owned path ran.
    knowledge_pages_indexed: int = 0
    skipped_document_ids: list[str] = field(default_factory=list)
    # Original id -> freshly generated id, for documents imported under "new-id".
    remapped_document_ids: dict[str, str] = field(default_factory=dict)
    # Source document id -> the new unit id of each of its facts, by ordinal (None
    # for a fact the replay dropped). Every imported document has an entry. Resolves
    # observation sources, and the post-retain hook's unit ids.
    fact_unit_ids: dict[str, list[str | None]] = field(default_factory=dict)
    # Source memory-unit id -> regenerated target id, kept only for the ids the
    # caller asked for: the ones mental-model evidence and restored rows cite.
    remapped_unit_ids: dict[str, str] = field(default_factory=dict)


@dataclass
class _ObservationOutcome:
    """Counts from the observation import pass."""

    imported: int = 0
    skipped: int = 0
    remapped_unit_ids: dict[str, str] = field(default_factory=dict)


@dataclass
class FactLifecycle:
    """One imported fact's source consolidation state, to restore onto its new unit."""

    unit_id: str
    created_at: datetime | None
    consolidated_at: datetime | None
    consolidation_failed_at: datetime | None


@dataclass
class _ImportedFactBatch:
    """Inserted fact IDs paired with their ordinals in the source archive."""

    unit_ids: list[str]
    original_ordinals: list[int]


@dataclass
class ParsedArchive:
    """A transfer archive after parsing/validation."""

    manifest: TransferManifest
    documents: list[TransferDocument]
    observations: list[TransferObservation] = field(default_factory=list)
    mental_models: list[dict] = field(default_factory=list)
    knowledge_pages: list[TransferPage] = field(default_factory=list)


def _open_archive(archive: Archive, *, produced_by: str) -> zipfile.ZipFile:
    """Open a transfer archive, rejecting non-archives as caller errors.

    Both failure modes here are a wrong file, not a server fault, so they must
    surface as ``ValueError`` (the API maps that to a 400 with the message) —
    a bare ``zipfile.BadZipFile`` or a missing manifest would otherwise escape
    as an opaque 500 or an unexplained "manifest.json is missing".

    Args:
        archive: The uploaded bytes, or a seekable file holding them. A file is read
            entry by entry as the import needs it, never loaded whole.
        produced_by: How the caller obtains a valid archive, named in the error.
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive) if isinstance(archive, bytes) else archive, "r")
    except zipfile.BadZipFile as e:
        raise ValueError(f"Invalid transfer archive: the uploaded file is not a readable .zip ({e})") from e
    if "manifest.json" not in zf.NameToInfo:
        zf.close()
        raise ValueError(
            f"Invalid transfer archive: manifest.json is missing. This endpoint only accepts a .zip produced "
            f"by {produced_by} — it is not a way to upload a zip of ordinary files (PDF, text, Markdown). "
            f"Use the file upload / retain endpoint for those."
        )
    return zf


#: A manifest is a handful of ids and counts; nothing real comes near this.
_MAX_MANIFEST_BYTES = 1024 * 1024


def _read_manifest(zf: zipfile.ZipFile) -> TransferManifest:
    # The declared size bounds what ``zf.read`` decompresses, so checking it first
    # keeps a tiny upload from expanding into memory.
    if zf.getinfo("manifest.json").file_size > _MAX_MANIFEST_BYTES:
        raise ValueError(f"Invalid transfer archive: manifest.json is larger than {_MAX_MANIFEST_BYTES} bytes")
    manifest = TransferManifest.model_validate_json(zf.read("manifest.json"))
    if manifest.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported transfer archive schema version {manifest.schema_version} "
            f"(this build supports {SCHEMA_VERSION})"
        )
    return manifest


def _iter_documents(zf: zipfile.ZipFile) -> Iterator[TransferDocument]:
    """The archive's documents in entry order, one parsed at a time."""
    for name in sorted(n for n in zf.NameToInfo if n.startswith("documents/") and n.endswith(".json")):
        yield TransferDocument.model_validate_json(zf.read(name))


def _iter_json_array(zf: zipfile.ZipFile, name: str) -> Iterator[Any]:
    """The items of a top-level JSON array entry, decoded one at a time.

    ``observations.json`` and the history tables are one array each, sized by the
    bank; ``json.loads`` on them held every row at once. A missing entry is empty.
    """
    if name not in zf.NameToInfo:
        return
    decoder = json.JSONDecoder()
    with zf.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8") as text:
        buf, pos, opened, eof = "", 0, False, False
        while True:
            while pos < len(buf) and (buf[pos].isspace() or (opened and buf[pos] == ",")):
                pos += 1
            if pos < len(buf) and not opened:
                if buf[pos] != "[":
                    raise ValueError(f"Invalid transfer archive: {name} is not a JSON array")
                opened = True
                pos += 1
                continue
            if pos < len(buf) and buf[pos] == "]":
                return
            if pos < len(buf):
                try:
                    item, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    item, end = None, -1
                # An item ending exactly at the buffer's end may be a number cut short.
                if end != -1 and (end < len(buf) or eof):
                    yield item
                    pos = end
                    continue
            if eof:
                raise ValueError(f"Invalid transfer archive: {name} is not a complete JSON array")
            # Read at least as much as is buffered, so an item larger than one read
            # costs a few re-parses rather than one per read.
            chunk = text.read(max(_JSON_READ_CHARS, len(buf) - pos))
            eof = not chunk
            buf, pos = buf[pos:] + chunk, 0


def _read_json(zf: zipfile.ZipFile, name: str) -> list[Any]:
    """A small JSON array entry read whole (mental models, the page tree), or [] when absent."""
    return json.loads(zf.read(name)) if name in zf.NameToInfo else []


def parse_archive(archive: Archive) -> ParsedArchive:
    """Parse a whole transfer archive into memory, to inspect one.

    The import path does not use this: it reads entries as it replays them.
    """
    with _open_archive(archive, produced_by="the document export endpoint") as zf:
        return ParsedArchive(
            manifest=_read_manifest(zf),
            documents=list(_iter_documents(zf)),
            observations=[TransferObservation.model_validate(o) for o in _iter_json_array(zf, "observations.json")],
            mental_models=_read_json(zf, "mental_models.json"),
            knowledge_pages=[TransferPage.model_validate(p) for p in _read_json(zf, "knowledge_pages.json")],
        )


def iter_archive_documents(archive: Archive) -> Iterator[TransferDocument]:
    """Validate a document archive and yield its documents one at a time.

    What submission runs, so a malformed archive is a 400 rather than a failed task.
    """
    with _open_archive(archive, produced_by="the document export endpoint") as zf:
        _read_manifest(zf)
        yield from _iter_documents(zf)


def read_bank_manifest(archive: Archive) -> TransferManifest:
    """The manifest of a whole-bank archive; raises ``ValueError`` for any other archive."""
    with _open_archive(archive, produced_by="the bank export endpoint") as zf:
        manifest = _read_manifest(zf)
    if manifest.archive_type != "bank":
        raise ValueError(
            f"Not a whole-bank archive (archive_type={manifest.archive_type!r}); use import_documents instead"
        )
    return manifest


def iter_imported_documents(
    archive: Archive, fact_unit_ids: dict[str, list[str | None]], remapped_document_ids: dict[str, str]
) -> Iterator[ImportedDocument]:
    """Re-read the archive to describe each document an import wrote, one at a time.

    The post-retain hook needs each document's text; holding it for every document
    until the import ended kept the bank's whole text in memory.
    """
    with _open_archive(archive, produced_by="the document export endpoint") as zf:
        for document in _iter_documents(zf):
            unit_ids = fact_unit_ids.get(document.id)
            if unit_ids is None:
                continue
            yield ImportedDocument(
                document_id=remapped_document_ids.get(document.id, document.id),
                unit_ids=[unit_id for unit_id in unit_ids if unit_id is not None],
                content=document.original_text or "",
                tags=list(document.tags),
            )


def _referenced_ids(*row_lists: Iterable[dict]) -> set[str]:
    """Every uuid-shaped string in these rows, JSON nested as text included.

    The unit ids a later remap can ask for: the replay keeps source -> new id only for
    these, instead of one entry per fact and observation in the bank. The rows may be a
    stream; only the ids are kept.
    """
    return {match for rows in row_lists for row in rows for match in _UUID_RE.findall(json.dumps(row, default=str))}


async def import_documents(
    *,
    backend: Any,
    embeddings_model: Any,
    entity_resolver: Any,
    config: Any,
    format_date_fn: Any,
    bank_id: str,
    archive: Archive,
    on_conflict: OnConflict = "skip",
    ops: Any = None,
    outbox_callback_factory: Any = None,
) -> ImportResult:
    """Import every document in ``archive`` into ``bank_id``.

    Args:
        backend: Database backend (provides ``acquire()`` and ``ops``).
        embeddings_model: Target bank's embedding model (used to re-embed facts).
        entity_resolver: Shared entity resolver for the target bank.
        config: Resolved bank config for the target bank.
        format_date_fn: Date formatter used when augmenting fact text for embedding
            (must match retain so embeddings are consistent).
        bank_id: Target bank.
        archive: A ZIP archive produced by ``export_documents``, as bytes or a file.
        on_conflict: How to handle a document id that already exists in the target
            bank — ``skip`` (default), ``replace`` (delete old data and re-import),
            or ``new-id`` (import under a freshly generated id).
        ops: Backend ``DataAccessOps``. Defaults to ``backend.ops``.

    Returns:
        An :class:`ImportResult` with per-document counts.
    """
    if on_conflict not in _VALID_CONFLICT_MODES:
        raise ValueError(f"Invalid on_conflict '{on_conflict}'; expected one of {_VALID_CONFLICT_MODES}")
    if ops is None:
        ops = backend.ops

    with _open_archive(archive, produced_by="the document export endpoint") as zf:
        _read_manifest(zf)
        mental_models: list[dict] = _read_json(zf, "mental_models.json")
        knowledge_pages = [TransferPage.model_validate(p) for p in _read_json(zf, "knowledge_pages.json")]
        if knowledge_pages and not mental_models:
            raise ValueError("Pages require their backing mental models in the transfer archive")
        # Document transfer merges into an existing target bank. Reuse the logical
        # mental-model ids, but always pin the carried rows to the destination bank;
        # otherwise ON CONFLICT can silently match the source-bank row on same-schema
        # transfers and leave the imported page without a backing model.
        for row in mental_models:
            row["bank_id"] = bank_id
        result = await _replay_documents(
            zf,
            backend=backend,
            embeddings_model=embeddings_model,
            entity_resolver=entity_resolver,
            config=config,
            format_date_fn=format_date_fn,
            bank_id=bank_id,
            on_conflict=on_conflict,
            ops=ops,
            outbox_callback_factory=outbox_callback_factory,
            keep_unit_ids=_referenced_ids(mental_models),
        )

    if mental_models or knowledge_pages:
        # Facts and observations were replayed under fresh ids: point the models'
        # based_on evidence at them, as the whole-bank restore does (#5298).
        _remap_mental_model_evidence(mental_models, result.remapped_unit_ids)
        mm_embeddings = await _regenerate_mental_model_embeddings(embeddings_model, mental_models)
        # Each step gets the backend, not one connection held across all of them: it holds
        # one only around its own database calls, so row preparation and the store round
        # trip run with none (#6732). Nothing here is one transaction, so nothing is lost.
        # Document archives serialize bank-row JSON values directly. Keep
        # JSON strings as raw JSON here; treating them as decoded values
        # would encode an object such as trigger_data as a JSON string,
        # which later makes mental-model listing/tree endpoints fail.
        result.mental_models_imported = await _restore_mental_models(
            backend, mental_models, knowledge_pages, bank_rows_json_encoding="serialized"
        )
        await _apply_mental_model_derived_state(backend, bank_id, mm_embeddings, config)
        result.knowledge_pages_imported = await _restore_pages(backend, bank_id, knowledge_pages)
        # After the tree AND its mental models exist: the index is derived from rows that
        # must already be there, and is read back from them rather than from the archive.
        result.knowledge_pages_indexed = await _index_restored_pages(backend, bank_id, knowledge_pages, mm_embeddings)

    logger.info(
        "[transfer] Imported %d document(s), %d fact(s), %d observation(s) into bank %s "
        "(%d docs skipped, %d observations skipped, %d mental model(s), %d page(s))",
        result.documents_imported,
        result.facts_imported,
        result.observations_imported,
        bank_id,
        result.documents_skipped,
        result.observations_skipped,
        result.mental_models_imported,
        result.knowledge_pages_imported,
    )
    return result


async def _replay_documents(
    zf: zipfile.ZipFile,
    *,
    backend: Any,
    embeddings_model: Any,
    entity_resolver: Any,
    config: Any,
    format_date_fn: Any,
    bank_id: str,
    on_conflict: OnConflict,
    ops: Any,
    outbox_callback_factory: Any,
    keep_unit_ids: set[str],
) -> ImportResult:
    """Replay the archive's documents, then its observations, one bounded batch at a time.

    Shared by both imports. Mental models and pages are the caller's: a
    whole-bank restore owns those rows and remaps their evidence itself (#3833).
    ``keep_unit_ids`` names the source unit ids whose new id the caller will ask for.
    """
    result = ImportResult()
    for batch in _document_batches(_iter_documents(zf)):
        to_import: list[tuple[TransferDocument, str]] = []
        # One existence check for the whole batch: a store whose reads are round trips answers a
        # batch in one, where asking per document paid one each.
        existing = await _existing_document_ids(backend, bank_id, [d.id for d in batch])
        for document in batch:
            target_id = _target_id_given(document.id, document.id in existing, on_conflict)
            if target_id is None:
                result.documents_skipped += 1
                result.skipped_document_ids.append(document.id)
                continue
            if target_id != document.id:
                result.remapped_document_ids[document.id] = target_id
            to_import.append((document, target_id))
        if not to_import:
            continue
        imported_batch = await _import_document_batch(
            backend=backend,
            entity_resolver=entity_resolver,
            config=config,
            bank_id=bank_id,
            prepared=await _prepare_documents(embeddings_model, format_date_fn, to_import),
            ops=ops,
            outbox_callback_factory=outbox_callback_factory,
        )
        for (document, _target_id), imported_facts in zip(to_import, imported_batch, strict=True):
            result.documents_imported += 1
            result.facts_imported += len(imported_facts.unit_ids)
            unit_ids: list[str | None] = [None] * len(document.facts)
            for ordinal, unit_id in zip(imported_facts.original_ordinals, imported_facts.unit_ids, strict=True):
                unit_ids[ordinal] = unit_id
                source_id = document.facts[ordinal].source_id
                if source_id is not None and source_id in keep_unit_ids:
                    result.remapped_unit_ids[source_id] = unit_id
            result.fact_unit_ids[document.id] = unit_ids

    outcome = await _import_observations(
        backend=backend,
        embeddings_model=embeddings_model,
        bank_id=bank_id,
        observations=(TransferObservation.model_validate(o) for o in _iter_json_array(zf, "observations.json")),
        fact_unit_ids=result.fact_unit_ids,
        keep_unit_ids=keep_unit_ids,
        ops=ops,
    )
    result.observations_imported = outcome.imported
    result.observations_skipped = outcome.skipped
    result.remapped_unit_ids.update(outcome.remapped_unit_ids)
    return result


def _document_batches(documents: Iterable[TransferDocument]) -> Iterator[list[TransferDocument]]:
    """Split documents into batches of at most ``_DOCUMENT_BATCH_SIZE`` documents and
    ``_FACT_BATCH_SIZE`` facts; a document with more facts than that gets a batch alone."""
    batch: list[TransferDocument] = []
    facts = 0
    for document in documents:
        if batch and (len(batch) >= _DOCUMENT_BATCH_SIZE or facts + len(document.facts) > _FACT_BATCH_SIZE):
            yield batch
            batch, facts = [], 0
        batch.append(document)
        facts += len(document.facts)
    if batch:
        yield batch


# Bank-level config/state tables restored verbatim from a whole-bank archive.
# Order matters for foreign keys: banks (parent) is restored before any child.
_BANK_CHILD_TABLES = ("mental_models", "directives", "webhooks")
# Child-history carried verbatim; restored after its parent (mental_models) so the
# foreign key resolves. Surrogate ids were dropped on export (the target reassigns
# them), so these restore via fresh IDENTITY values.


@dataclass
class BankImportResult:
    """Outcome of importing a whole-bank archive."""

    bank_id: str
    documents_imported: int = 0
    facts_imported: int = 0
    observations_imported: int = 0
    mental_models_imported: int = 0
    mental_model_history_imported: int = 0
    knowledge_pages_imported: int = 0
    #: Pages pushed into the STORE's index. Zero when Postgres owns it (the column writes feed it
    #: instead), so a nonzero value is proof the store-owned path ran.
    knowledge_pages_indexed: int = 0
    directives_imported: int = 0
    webhooks_imported: int = 0
    history_rows_imported: int = 0
    attachments_imported: int = 0
    operations_imported: int = 0
    #: Maintenance-queue rows restored. Rows whose unit or entity the replay did
    #: not reproduce are dropped rather than restored against a stale id.
    maintenance_queue_rows_imported: int = 0
    invalidated_memories_imported: int = 0
    #: Source document id -> new unit id per fact ordinal, for the post-retain hook (as on ImportResult).
    fact_unit_ids: dict[str, list[str | None]] = field(default_factory=dict)


@dataclass
class ParsedBankArchive:
    """The bank-level sections of a whole-bank archive.

    Documents, observations, history rows and attachment bytes are not here: they
    are read from the archive as they are restored.
    """

    manifest: TransferManifest
    # table name -> list of verbatim row dicts (banks, mental_models, directives, webhooks)
    bank_rows: dict[str, list[dict]] = field(default_factory=dict)
    # Typed page tree (folders + pages), restored parent-first.
    knowledge_pages: list[TransferPage] = field(default_factory=list)
    # Attachment rows paired with the archive entries holding their bytes.
    attachments: list[TransferAttachment] = field(default_factory=list)

    @property
    def scope(self) -> TransferScope:
        """What the producer put in the archive.

        A pre-scope archive carried data and bank config, and declared its history
        through ``includes_history`` — so that is what it reads back as.
        """
        declared = self.manifest.scope
        if declared is None:
            return TransferScope(data=True, bank_config=True, history=self.manifest.includes_history)
        return TransferScope(data=declared.data, bank_config=declared.bank_config, history=declared.history)


def parse_bank_archive(zf: zipfile.ZipFile) -> ParsedBankArchive:
    """Parse the bank-level sections of a whole-bank archive (``archive_type='bank'``)."""
    manifest = _read_manifest(zf)
    if manifest.archive_type != "bank":
        raise ValueError(
            f"Not a whole-bank archive (archive_type={manifest.archive_type!r}); use import_documents instead"
        )
    bank_rows = {table: _read_json(zf, f"{table}.json") for table in ("banks", *_BANK_CHILD_TABLES)}
    # Typed tree — absent on pre-tree archives, which restore with no pages.
    knowledge_pages = [TransferPage.model_validate(p) for p in _read_json(zf, "knowledge_pages.json")]
    attachments = [TransferAttachment.model_validate(a) for a in _read_json(zf, "attachments.json")]
    for attachment in attachments:
        if attachment.entry not in zf.NameToInfo:
            raise ValueError(
                f"Invalid transfer archive: attachment {attachment.short_id} names entry "
                f"{attachment.entry!r}, which the archive does not contain"
            )
    return ParsedBankArchive(
        manifest=manifest,
        bank_rows=bank_rows,
        knowledge_pages=knowledge_pages,
        attachments=attachments,
    )


def _resolve_bank_rows_json_encoding(manifest: TransferManifest) -> BankRowsJSONEncoding:
    """Resolve row JSON provenance, including the released v1 archive contract."""
    return manifest.bank_rows_json_encoding or "decoded"


async def _restore_mental_models(
    conn_or_backend: Any,
    rows: list[dict],
    knowledge_pages: list[TransferPage],
    *,
    bank_rows_json_encoding: BankRowsJSONEncoding,
) -> int:
    """Restore every mental_models row; return how many standalone models were imported.

    Rows backing a page are restored too (the pages need them) but are
    counted under ``knowledge_pages_imported``, not as mental models.
    """
    standalone = standalone_mental_models(rows, knowledge_pages)
    standalone_ids = {str(row["id"]) for row in standalone}
    await _restore_rows(
        conn_or_backend,
        "mental_models",
        [row for row in rows if str(row["id"]) not in standalone_ids],
        bank_rows_json_encoding=bank_rows_json_encoding,
    )
    return await _restore_rows(
        conn_or_backend, "mental_models", standalone, bank_rows_json_encoding=bank_rows_json_encoding
    )


async def _restore_rows(
    conn_or_backend: Any,
    table: str,
    rows: Iterable[dict],
    *,
    bank_rows_json_encoding: BankRowsJSONEncoding = "decoded",
    fq: Callable[[str], str] = fq_table,
) -> int:
    """Insert verbatim rows into a bank-scoped table, coercing JSON-encoded values
    back to the column's type (timestamps, uuids, jsonb). ``ON CONFLICT DO NOTHING``
    keeps an import idempotent and safe to re-run against a partially-filled target.

    ``rows`` may be a stream: they are written ``_RESTORE_BATCH_SIZE`` at a time, one
    ``executemany`` per run of rows sharing a column set.

    Given a backend rather than a connection, each database call takes its own short hold,
    so decoding and coercing the next batch runs with no pooled connection held (#6732).

    ``fq`` resolves the table name. Only the Postgres memories store passes its own, to
    restore the one store-owned table carried this way (the curation archive)."""
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return 0
    from ..schema import _is_oracle

    oracle = _is_oracle()
    async with as_connection(conn_or_backend) as conn:
        if oracle:
            # No information_schema on Oracle; the backend sets CURRENT_SCHEMA per session.
            col_rows = await conn.fetch(
                "SELECT LOWER(column_name) AS column_name, LOWER(data_type) AS data_type FROM all_tab_columns "
                "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND table_name = UPPER($1)",
                table,
            )
        else:
            col_rows = await conn.fetch(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = $1 AND table_name = $2",
                get_current_schema(),
                table,
            )
    col_types = {r["column_name"]: r["data_type"] for r in col_rows}
    inserted = 0
    pending_sql: str | None = None
    pending: list[tuple[Any, ...]] = []
    for row in itertools.chain((first,), rows):
        cols = [c for c in row if c in col_types]
        placeholders: list[str] = []
        values: list[Any] = []
        for position, col in enumerate(cols, start=1):
            data_type = col_types[col]
            value = row[col]
            if data_type in ("jsonb", "json"):
                # asyncpg has no JSON codec on these raw connections; pass JSON
                # text and cast. Provenance is required because a decoded JSON
                # scalar containing JSON text is indistinguishable from a raw
                # serialized object after the outer archive JSON is parsed.
                if value is not None and (bank_rows_json_encoding == "decoded" or not isinstance(value, str)):
                    value = json.dumps(value)
                values.append(value)
                placeholders.append(f"${position}::jsonb")
                continue
            if value is not None and isinstance(value, str):
                # Oracle reports e.g. "timestamp(6) with time zone".
                if data_type.startswith("timestamp"):
                    value = datetime.fromisoformat(value)
                elif data_type == "date":
                    value = date.fromisoformat(value)
                elif data_type == "uuid":
                    value = uuid.UUID(value)
            placeholders.append(f"${position}")
            values.append(value)
        # Oracle folds unquoted DDL identifiers to upper case; quoted lower case would not match.
        col_list = ", ".join(f'"{c.upper()}"' if oracle else f'"{c}"' for c in cols)
        sql = f"INSERT INTO {fq(table)} ({col_list}) VALUES ({', '.join(placeholders)}) ON CONFLICT DO NOTHING"
        if pending and (sql != pending_sql or len(pending) >= _RESTORE_BATCH_SIZE):
            async with as_connection(conn_or_backend) as conn:
                await conn.executemany(cast(str, pending_sql), pending)
            pending = []
        pending_sql = sql
        pending.append(tuple(values))
        inserted += 1
    async with as_connection(conn_or_backend) as conn:
        await conn.executemany(cast(str, pending_sql), pending)
    return inserted


async def _embed_in_batches(embeddings_model: Any, texts: list[str]) -> list[list[float]]:
    """Embed ``texts`` in ``_EMBED_BATCH_SIZE`` slices, preserving input order."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _EMBED_BATCH_SIZE):
        vectors.extend(
            await embedding_processing.generate_embeddings_batch(
                embeddings_model, texts[start : start + _EMBED_BATCH_SIZE]
            )
        )
    return vectors


async def _regenerate_mental_model_embeddings(embeddings_model: Any, mm_rows: list[dict]) -> dict[str, list[float]]:
    """Re-embed each restored mental model with the *target* model.

    Export strips the source embedding (target-derived). Embeds the same
    ``"{name} {content}"`` text ``create_mental_model`` embeds so a restored model
    ranks identically to a freshly written one. Runs off-connection (no DB conn is
    held across the embedding call — see the retain path); returns id -> vector
    literal for the caller to apply once the rows are restored.
    """
    if not mm_rows:
        return {}
    texts = [f"{(r.get('name') or '')} {(r.get('content') or '')}" for r in mm_rows]
    vectors = await _embed_in_batches(embeddings_model, texts)
    # The vectors themselves, not the ``str(...)`` Postgres wants: a store-owned bank indexes the
    # same vector, and re-parsing a repr to recover it would be lossy for nothing. The one caller
    # that needs the literal stringifies at its own INSERT.
    return {r["id"]: list(v) for r, v in zip(mm_rows, vectors, strict=True)}


async def _apply_mental_model_derived_state(
    conn_or_backend: Any,
    bank_id: str,
    mm_embeddings: dict[str, list[float]],
    config: Any,
) -> None:
    """Write the regenerated embedding (and vchord lexical state) onto restored models.

    ``search_vector`` is rebuilt only for vchord: native's column is GENERATED and
    already repopulated when the row was inserted, and pg_search / pg_textsearch /
    pgroonga index the base ``name`` / ``content`` columns directly. Same
    per-backend expression the live mental-model writes use (``pg_search_vector_expr``).
    """
    if not mm_embeddings:
        return
    sv_expr = pg_search_vector_expr(
        config, text_col="name", context_col="content", signals_col=None, native_inline=False
    )
    sv_clause = f", search_vector = {sv_expr}" if sv_expr else ""
    async with as_connection(conn_or_backend) as conn:
        for mm_id, vector in mm_embeddings.items():
            await conn.execute(
                f"UPDATE {fq_table('mental_models')} SET embedding = $3::vector{sv_clause} "
                f"WHERE bank_id = $1 AND id = $2",
                bank_id,
                mm_id,
                str(vector),
            )


def _topological_page_order(pages: list[TransferPage]) -> list[TransferPage]:
    """Order nodes parents-before-children so the self-referential ``parent_id`` FK
    always resolves on insert. A node whose parent is absent from the archive (only
    possible in a corrupt export) or part of a cycle is emitted last so the FK, not
    a silent drop, surfaces it."""
    by_id = {p.id: p for p in pages}
    ordered: list[TransferPage] = []
    placed: set[str] = set()
    remaining = list(pages)
    while remaining:
        ready = [p for p in remaining if p.parent_id is None or p.parent_id not in by_id or p.parent_id in placed]
        if not ready:
            # Unresolvable parents (cycle / dangling) — emit the rest as-is.
            ordered.extend(remaining)
            break
        for p in ready:
            ordered.append(p)
            placed.add(p.id)
        ready_ids = {p.id for p in ready}
        remaining = [p for p in remaining if p.id not in ready_ids]
    return ordered


async def _index_restored_pages(
    conn_or_backend: Any,
    bank_id: str,
    pages: list[TransferPage],
    mm_embeddings: dict[str, list[float]],
) -> int:
    """Push restored pages into the store's search index.

    Restoring a page writes its row and rebuilds the Postgres derived columns. For a bank whose
    store owns the knowledge index that is the wrong half: search routes to the store, the store
    was never told these pages exist, and it answers with an empty list rather than an error. The
    bank reads back perfectly -- tree, bodies, everything -- and is findable by nothing, which is
    why it survives a restore that looks entirely successful.

    Rows are read back rather than taken from the archive, matching the live write path: both index
    ``"{name} {content}"``, and a second place assembling that string differently is a second place
    for the index to disagree with the row it is derived from.
    """
    from ..memories import PageEntry, get_memories

    store = get_memories()
    if not store.store_owned_for(bank_id):
        return 0
    mm_ids = [p.mental_model_id for p in pages if p.kind == "page" and p.mental_model_id]
    if not mm_ids:
        return 0

    async with as_connection(conn_or_backend) as conn:
        rows = await conn.fetch(
            f"SELECT id, name, content, tags, last_refreshed_at FROM {fq_table('mental_models')} "
            f"WHERE bank_id = $1 AND id = ANY($2::text[])",
            bank_id,
            mm_ids,
        )
    # The store round trip below runs with the connection released.
    entries = [
        PageEntry(
            page_id=r["id"],
            index_text=f"{r['name'] or ''} {r['content'] or ''}",
            # A page whose re-embed produced nothing is still indexed, for text search only:
            # better findable by its words than findable by nothing.
            embedding=mm_embeddings.get(r["id"]),
            tags=list(r["tags"] or []),
            updated_at=r["last_refreshed_at"],
        )
        for r in rows
    ]
    if entries:
        await store.index_pages(bank_id, entries)
    return len(entries)


async def _restore_pages(conn_or_backend: Any, bank_id: str, pages: list[TransferPage]) -> int:
    """Restore the page tree into ``bank_id`` parents-first.

    IDs, ``parent_id``, ``mental_model_id``, ``managed``, ``sort_order``, name and
    timestamps are preserved; ``bank_id`` is applied to the target. Pages are
    restored after their backing mental models (the caller sequences that), and
    folders before their children (topological order here). ``ON CONFLICT DO
    NOTHING`` keeps the import idempotent.
    """
    if not pages:
        return 0
    async with as_connection(conn_or_backend) as conn:
        inserted = 0
        id_map: dict[str, str] = {}
        for page in pages:
            # Page ids are globally unique within a schema, unlike the
            # bank-scoped mental-model ids. A document transfer is a merge, so a
            # source page can already exist in the target schema; remap only those
            # collisions and rewrite parent links below.
            page_id = page.id
            if await conn.fetchval(
                f"SELECT 1 FROM {fq_table('knowledge_pages')} WHERE id = $1 AND bank_id <> $2", page_id, bank_id
            ):
                page_id = str(uuid.uuid4())
            id_map[page.id] = page_id
        for page in _topological_page_order(pages):
            await conn.execute(
                f"""
                INSERT INTO {fq_table("knowledge_pages")}
                    (id, bank_id, parent_id, kind, name, mental_model_id, sort_order, managed, created_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, COALESCE($9, now()), COALESCE($10, now()))
                ON CONFLICT DO NOTHING
                """,
                id_map[page.id],
                bank_id,
                id_map.get(page.parent_id) if page.parent_id else None,
                page.kind,
                page.name,
                page.mental_model_id,
                page.sort_order,
                page.managed,
                page.created_at,
                page.updated_at,
            )
            inserted += 1
        return inserted


#: async_operations statuses that mean "the worker still owes this work".
_LIVE_OPERATION_STATUSES = ("pending", "processing")


@dataclass
class _RestoredOperational:
    """How many operational rows a restore wrote, per kind."""

    operations: int = 0
    queue_rows: int = 0


def _remapped_document_id(row: dict, document_id_map: dict[str, str]) -> str | None:
    """The target's id for the document this row belongs to.

    Unchanged unless the import wrote the document under a fresh id (``new-id``).
    """
    document_id = row.get("document_id")
    if not isinstance(document_id, str):
        return None
    return document_id_map.get(document_id, document_id)


def _drop_ids(rows: list[dict], column: str = "id") -> None:
    """Drop a globally-unique surrogate id so the column DEFAULT mints a fresh one.

    Restoring these verbatim is not idempotence, it is silent data loss: the
    target's ``INSERT ... ON CONFLICT DO NOTHING`` matches the *source* row that
    is still present on a same-instance transfer, writes nothing, and reports the
    row as imported. Bank-scoped ids (mental models, whose PK is ``(bank_id, id)``)
    are not affected and keep their ids, which mental-model history relies on.
    """
    for row in rows:
        row.pop(column, None)


def _pinned(rows: Iterable[dict], bank_id: str) -> Iterator[dict]:
    """``rows`` with ``bank_id`` set to the bank being restored.

    Every row of a restore belongs to that one bank, so the value is always set here
    rather than carried from the archive. Tables without a ``bank_id`` column ignore the
    key (:func:`_restore_rows` writes only the table's columns).
    """
    for row in rows:
        row["bank_id"] = bank_id
        yield row


def _retargeted_history(rows: Iterable[dict], bank_id: str) -> Iterator[dict]:
    """History rows moved to ``bank_id``, their schema-wide ids dropped (see :func:`_drop_ids`)."""
    for row in _pinned(rows, bank_id):
        row.pop("id", None)
        yield row


def _iter_data_rows(zf: zipfile.ZipFile, table: str, bank_id: str) -> Iterator[dict]:
    """The rows of ``data/<table>.json`` one at a time, moved to ``bank_id``.

    These tables grow with the bank — the operation log holds a row per operation —
    so they are never read whole (#5737). Absent on pre-scope archives: empty.
    """
    return _pinned(_iter_json_array(zf, f"data/{table}.json"), bank_id)


def _without(rows: Iterable[dict], column: str) -> Iterator[dict]:
    """:func:`_drop_ids` for a stream of rows."""
    for row in rows:
        row.pop(column, None)
        yield row


def _in_batches(rows: Iterable[dict], size: int = _RESTORE_BATCH_SIZE) -> Iterator[list[dict]]:
    """``rows`` as lists of at most ``size``, for writes that need a batch rather than a stream."""
    rows = iter(rows)
    while batch := list(itertools.islice(rows, size)):
        yield batch


def _finished_operations(rows: Iterable[dict]) -> Iterator[dict]:
    """The operations log minus anything still in flight at export time.

    ``async_operations`` is also the task queue, so a restored ``pending`` row is
    work the target's worker would actually *run* — re-firing the source bank's
    webhooks, re-running its retains — against a bank that never asked for it.

    They were first restored as ``cancelled`` to keep the record, which turned out
    to be worse than dropping them: a clone runs *inside* one of these operations,
    so every copy arrived holding a cancelled "clone_bank" row explaining that it
    had been interrupted — describing, confusingly, the very operation that had
    just succeeded. In-flight work belongs to the bank that was exported, never to
    the copy, so the copy's log is the finished work only.
    """
    return (row for row in rows if row.get("status") not in _LIVE_OPERATION_STATUSES)


async def _restore_attachments(
    conn_or_backend: Any,
    bank_id: str,
    attachments: list[TransferAttachment],
    zf: zipfile.ZipFile,
    file_storage: Any,
    document_id_map: dict[str, str],
) -> int:
    """Write attachment bytes into the target's file storage and record the rows.

    The storage key is recomputed rather than carried: it encodes the tenant, the
    bank (``bank_storage_prefix``) and the owning document, so the source's key
    would point a renamed clone — or a different tenant — at the source's blob,
    which bank deletion then sweeps out from under it. ``document_id_map`` is what
    an ``new-id`` import renamed each document to, so a copy lands under the
    document the target actually wrote. Each blob is read from ``zf`` as it is written.
    """
    if not attachments:
        return 0
    if file_storage is None:
        raise ValueError(
            f"Archive carries {len(attachments)} attachment(s) but no file storage was supplied to the import"
        )
    from ..retain.attachment_store import attachment_storage_key

    restored = 0
    for attachment in attachments:
        document_id = document_id_map.get(attachment.document_id, attachment.document_id)
        key = attachment_storage_key(bank_id, document_id, attachment.attachment_hash)
        await file_storage.store(
            file_data=zf.read(attachment.entry),
            key=key,
            metadata={"content_type": attachment.media_type, "bank_id": bank_id},
        )
        async with as_connection(conn_or_backend) as conn:
            await conn.execute(
                f"""
            INSERT INTO {fq_table("attachments")}
                (bank_id, document_id, attachment_hash, short_id, media_type, byte_size, storage_key, kind,
                 filename, created_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, COALESCE($10, now()))
            ON CONFLICT DO NOTHING
            """,
                bank_id,
                document_id,
                attachment.attachment_hash,
                attachment.short_id,
                attachment.media_type,
                attachment.byte_size,
                key,
                attachment.kind,
                attachment.filename,
                attachment.created_at,
            )
        restored += 1
    return restored


async def _restore_operational_rows(
    conn_or_backend: Any,
    zf: zipfile.ZipFile,
    bank_id: str,
    *,
    drop_operation_ids: bool,
    unit_id_map: dict[str, str],
    bank_rows_json_encoding: BankRowsJSONEncoding,
) -> _RestoredOperational:
    """Restore the operations log and the maintenance queues, streamed from the archive.

    Queue rows are work-to-do keyed by ids
    the replay regenerated: a row whose unit or entity did not come back is
    dropped rather than restored against an id that means nothing here — the
    target re-enqueues its own maintenance as the import writes land.

    ``drop_operation_ids`` when restoring under a new bank id: operation ids are unique
    across the schema, and the source's rows may still be here (see :func:`_drop_ids`).
    """
    # The rows are the copy's history, not its work: ``task_payload`` is the task the
    # source bank ran, so it is not carried, and retrying a restored operation cannot
    # re-run the source's work in the copy (same reason as :func:`_finished_operations`).
    operations = _without(_finished_operations(_iter_data_rows(zf, "async_operations", bank_id)), "task_payload")
    if drop_operation_ids:
        operations = _without(operations, "operation_id")
    restored_ops = await _restore_rows(
        conn_or_backend, "async_operations", operations, bank_rows_json_encoding=bank_rows_json_encoding
    )

    # A claim belongs to a worker on the source deployment; here the row is just queued.
    graph_rows = (
        {**row, "unit_id": mapped, "claimed_at": None}
        for row in _iter_data_rows(zf, "graph_maintenance_queue", bank_id)
        if (mapped := unit_id_map.get(str(row.get("unit_id"))))
    )
    queue_restored = await _restore_rows(
        conn_or_backend, "graph_maintenance_queue", graph_rows, bank_rows_json_encoding=bank_rows_json_encoding
    )

    from ..memories import get_memories

    for batch in _in_batches(_iter_data_rows(zf, "entity_maintenance_queue", bank_id)):
        async with as_connection(conn_or_backend) as conn:
            entity_ids = await get_memories().resolve_entity_ids_by_name(
                conn=conn,
                fq_table=fq_table,
                bank_id=bank_id,
                names={row["canonical_name"] for row in batch if row.get("canonical_name")},
            )
        entity_rows = [
            {"bank_id": bank_id, "entity_id": entity_ids[row["canonical_name"]], "enqueued_at": row.get("enqueued_at")}
            for row in batch
            if row.get("canonical_name") in entity_ids
        ]
        queue_restored += await _restore_rows(
            conn_or_backend, "entity_maintenance_queue", entity_rows, bank_rows_json_encoding=bank_rows_json_encoding
        )
    return _RestoredOperational(operations=restored_ops, queue_rows=queue_restored)


async def _restore_invalidated_units(
    conn_or_backend: Any,
    bank_id: str,
    rows: Iterable[dict],
    *,
    unit_id_map: dict[str, str],
    document_id_map: dict[str, str],
    bank_rows_json_encoding: BankRowsJSONEncoding,
) -> int:
    """Restore the curation archive into the store that holds it, so invalidated facts stay revertable.

    Rows go through the memories store: for a store-owned bank the archive lives in the store,
    and writing them to Postgres (as this once did) reported them imported while get-archived and
    revert found nothing (#4969). A store that cannot restore an archive imports none, loudly.
    ``rows`` may be a stream; the store is handed it a batch at a time.
    """
    from ..memories import get_memories

    restored = 0
    batches = _in_batches(rows)
    for batch in batches:
        try:
            async with as_connection(conn_or_backend) as conn:
                restored += await get_memories().restore_archived_memories(
                    conn=conn,
                    fq_table=fq_table,
                    bank_id=bank_id,
                    rows=batch,
                    unit_id_map=unit_id_map,
                    document_id_map=document_id_map,
                    bank_rows_json_encoding=bank_rows_json_encoding,
                )
        except NotImplementedError:
            logger.warning(
                "[transfer] The memories store cannot restore archived memories; %d archived fact(s) of bank %s "
                "were not imported",
                len(batch) + sum(len(rest) for rest in batches),
                bank_id,
            )
            return 0
    return restored


def _remap_causal_link_snapshot(snapshot: Any, unit_id_map: dict[str, str]) -> list[dict]:
    """Point a curation archive's causal-edge snapshot at the replayed units.

    Both endpoints must map: an edge to a unit the target does not have cannot be
    rematerialized on revert, and ``memory_links`` would reject it anyway.
    """
    if isinstance(snapshot, str):
        try:
            snapshot = json.loads(snapshot)
        except json.JSONDecodeError:
            return []
    if not isinstance(snapshot, list):
        return []
    remapped: list[dict] = []
    for edge in snapshot:
        if not isinstance(edge, dict):
            continue
        source = unit_id_map.get(str(edge.get("from_unit_id")))
        target = unit_id_map.get(str(edge.get("to_unit_id")))
        if source and target:
            remapped.append({**edge, "from_unit_id": source, "to_unit_id": target})
    return remapped


async def import_bank(
    *,
    backend: Any,
    embeddings_model: Any,
    entity_resolver: Any,
    resolve_config: Callable[[], Awaitable[Any]],
    format_date_fn: Any,
    archive: Archive,
    target_bank_id: str | None = None,
    scope: TransferScope | None = None,
    file_storage: Any = None,
    ops: Any = None,
    on_bank_created: Callable[[Any], Awaitable[None]] | None = None,
) -> BankImportResult:
    """Restore a whole bank from a ``export_bank`` archive into the target instance.

    Re-embeds facts with the *target* instance's embedding model and rebuilds links,
    entities and search/vector indexes — the path for migrating a bank to an instance
    configured with a different embedding model / vector / text-search backend.

    The **target bank must not already exist**: import restores a complete bank
    (config + facts + mental models + …) and is not a merge. If a bank with the
    target id is present, this raises — delete it first or pass ``target_bank_id``
    for a fresh id. Two restores racing into the same fresh id do not merge either: the
    one whose bank row loses raises and writes nothing. A migration restores *exact* state, so unlike the document
    import it fires no retain webhooks and triggers no consolidation/graph
    maintenance: observations and mental models are restored as exported.

    ``scope`` narrows what is restored (see :class:`TransferScope`); it can only
    take away — a component the archive does not carry cannot be restored by
    asking for it. The default restores everything the archive holds.

    Takes ``resolve_config`` rather than a resolved config because the only correct
    moment to resolve one is *inside* this function, after the archive's bank row
    lands. Before that the target bank does not exist (import refuses to write into
    an existing one), so any config a caller resolved carries global + tenant values
    and none of the bank's own — which is exactly the bug in #3236.

    ``on_bank_created`` runs on the connection that creates the bank row, in the same
    transaction, so whatever it records is committed exactly when the bank exists. The
    engine uses it to mark the bank as this operation's own, which is what lets a retry
    after a crash discard the half-restored bank instead of refusing it.
    """
    with _open_archive(archive, produced_by="the bank export endpoint") as zf:
        return await _restore_bank(
            zf,
            backend=backend,
            embeddings_model=embeddings_model,
            entity_resolver=entity_resolver,
            resolve_config=resolve_config,
            format_date_fn=format_date_fn,
            target_bank_id=target_bank_id,
            scope=scope,
            file_storage=file_storage,
            ops=ops if ops is not None else backend.ops,
            on_bank_created=on_bank_created,
        )


async def _restore_bank(
    zf: zipfile.ZipFile,
    *,
    backend: Any,
    embeddings_model: Any,
    entity_resolver: Any,
    resolve_config: Callable[[], Awaitable[Any]],
    format_date_fn: Any,
    target_bank_id: str | None,
    scope: TransferScope | None,
    file_storage: Any,
    ops: Any,
    on_bank_created: Callable[[Any], Awaitable[None]] | None,
) -> BankImportResult:
    """:func:`import_bank`, reading the archive from the open ``zf``."""
    parsed = parse_bank_archive(zf)
    archive_scope = parsed.scope
    requested = scope or archive_scope
    # The intersection: what was asked for, of what is actually in the archive.
    restoring = TransferScope(
        data=requested.data and archive_scope.data,
        bank_config=requested.bank_config and archive_scope.bank_config,
        history=requested.history and archive_scope.history,
    )
    bank_rows_json_encoding = _resolve_bank_rows_json_encoding(parsed.manifest)
    source_bank_id = parsed.manifest.source_bank_id
    bank_id = target_bank_id or source_bank_id

    # Every row lands in the bank being restored. This used to run only when the
    # restore changed the bank id; setting it always gives every row one rule.
    # History and data rows get the same treatment as they stream in (_pinned).
    for rows in parsed.bank_rows.values():
        for row in rows:
            row["bank_id"] = bank_id
    if bank_id != source_bank_id:
        # Ids that are unique across the whole schema rather than within the bank.
        # Their source rows are still present on a same-instance transfer, where
        # ON CONFLICT DO NOTHING would silently skip the copy (see _drop_ids).
        for table in ("directives", "webhooks"):
            _drop_ids(parsed.bank_rows.get(table, []))

    # `internal_id` is a globally-unique (banks_internal_id_unique) local identifier
    # used only for per-bank index naming — it is NOT part of the bank's logical
    # state and nothing in the archive references it. Replace it with a fresh one:
    # keeping the source value makes the banks INSERT collide with the source bank
    # on a same-instance re-import, where `ON CONFLICT DO NOTHING` then silently
    # skips the parent row and every child (mental_models, …) trips its bank_id
    # foreign key. See #3270. Minted here, not by the column default, so the
    # restore can tell the row it wrote from one a concurrent restore wrote first.
    minted_internal_id = str(uuid.uuid4())
    for row in parsed.bank_rows.get("banks", []):
        row["internal_id"] = minted_internal_id
        # A bank's default display name is its id (see create_bank_row_on_conn),
        # so restoring under a new id would leave the copy showing the *source's*
        # id as its name — two banks reading as the same one in any list that
        # shows names. Follow the rename only when the name is that default: a
        # name someone actually chose is theirs, and is kept.
        if bank_id != source_bank_id and row.get("name") == source_bank_id:
            row["name"] = bank_id

    # The bank row below bypasses the engine's create path, which is what gives a bank its storage
    # in a store that owns one. Without it a bank restored with no documents has none, and the
    # first read or delete of it fails rather than finding an empty bank. A no-op for Postgres.
    # BEFORE the row, for the same reason as `_ensure_bank_exists`: once the row commits the bank
    # is readable, and a read landing before its storage exists faults. Outside the transaction
    # so no connection is held across the store's round trip; idempotent, so ensuring for a bank
    # that turns out to exist already (refused just below) changes nothing.
    from ..memories import get_memories

    await get_memories().ensure_bank_storage(bank_id)

    async with acquire_with_retry(backend) as conn:
        async with conn.transaction():
            # Refuse to import into an existing bank — this restores a whole bank, it
            # does not merge. Merging would silently mix the archive's config/mental
            # models/webhooks with whatever is already there (and global-unique ids
            # like webhooks/directives would collide).
            if await conn.fetchval(f"SELECT 1 FROM {fq_table('banks')} WHERE bank_id = $1", bank_id):
                raise BankRestoreRefusedError(
                    f"Target bank '{bank_id}' already exists; import-bank restores into a fresh bank "
                    f"(it is not a merge). Delete the bank first, or pass a different target bank id."
                )
            # The config path below writes the archived banks row itself, past the create
            # path's alias check, so the check runs here for both paths.
            await bank_aliases.refuse_alias_as_bank_id_on_conn(conn, bank_id)
            # Bank row first — children (documents, mental_models, …) FK to it. Without
            # the config component there is no row to restore, so the bank is created
            # with this instance's defaults and the data lands inside it.
            if restoring.bank_config:
                await _restore_rows(
                    conn,
                    "banks",
                    parsed.bank_rows.get("banks", []),
                    bank_rows_json_encoding=bank_rows_json_encoding,
                )
            else:
                created = await bank_utils.create_bank_row_on_conn(conn, bank_id, ops=ops)
            internal_id = await conn.fetchval(
                f"SELECT internal_id FROM {fq_table('banks')} WHERE bank_id = $1", bank_id
            )
            if internal_id is None:
                raise BankRestoreRefusedError("The archive's bank config carries no bank row to restore.")
            if restoring.bank_config:
                created = str(internal_id) == minted_internal_id
            # Two restores into the same fresh id both pass the existence check above,
            # since neither has committed. The loser's insert waits for the winner and
            # then inserts nothing; carrying on would write a second copy of every fact
            # into the winner's bank. Refused before `on_bank_created`, so the loser
            # never marks the bank as its own (a crash-retry would delete it).
            if not created:
                raise BankRestoreRefusedError(
                    f"Target bank '{bank_id}' was created by another restore while this one ran; "
                    f"nothing was restored. Pass a different target bank id to restore this archive too."
                )
            if on_bank_created is not None:
                await on_bank_created(conn)
            # The restored banks row bypasses the fresh-INSERT gate that normally
            # creates per-bank vector indexes, so create them explicitly here while
            # the bank is still empty (facts are imported below, so the build is
            # instant). get_or_create_bank_profile would NOT do this: the row now
            # exists, so it takes the SELECT branch and skips index creation —
            # leaving the restored bank falling back to the global index +
            # post-filter (slower, under-returning recall). See #2645.
            #
            # A no-op when a size threshold is set: entitlement is by size then, and
            # the restored rows land through the normal import path, where the
            # maintenance operation picks them up (#3485). Also a no-op when a custom
            # store owns this bank's memories — the restored facts go to the store, so
            # there is nothing here to index (#4615). Both are decided inside
            # create_bank_vector_indexes, so this call stays unconditional.
            await bank_utils.create_bank_vector_indexes(conn, bank_id, str(internal_id), ops=ops)

    # Only now does the bank row — and with it the archive's own config — exist, so
    # this is where the config the documents are replayed with has to come from.
    # Until #3236 the import ran on a config resolved before the restore, which
    # could not contain the bank's `entity_labels`: every label entity was
    # classified as a regular one, which both exposed label values to fuzzy merging
    # (#3187) and left them inside the trigram index that the partial index is
    # supposed to keep them out of (#3208), so an imported bank silently lost that
    # fix.
    config = await resolve_config()

    result = BankImportResult(bank_id=bank_id)
    unit_id_map: dict[str, str] = {}
    document_id_map: dict[str, str] = {}

    if restoring.data:
        doc_result = await _replay_documents(
            zf,
            backend=backend,
            embeddings_model=embeddings_model,
            entity_resolver=entity_resolver,
            config=config,
            format_date_fn=format_date_fn,
            bank_id=bank_id,
            on_conflict="skip",
            ops=ops,
            outbox_callback_factory=None,
            # Every unit id the rows restored below can cite, so only those are remapped.
            keep_unit_ids=_referenced_ids(
                parsed.bank_rows.get("mental_models", []),
                _iter_json_array(zf, "mental_model_history.json"),
                _iter_json_array(zf, "data/graph_maintenance_queue.json"),
                _iter_json_array(zf, "data/invalidated_memory_units.json"),
            ),
        )
        result.documents_imported = doc_result.documents_imported
        result.facts_imported = doc_result.facts_imported
        result.observations_imported = doc_result.observations_imported
        result.fact_unit_ids = doc_result.fact_unit_ids
        unit_id_map = doc_result.remapped_unit_ids
        document_id_map = doc_result.remapped_document_ids

    # Facts and observations are replayed with fresh ids, but mental-model rows
    # keep their ids and are restored verbatim below. Repair their grounding
    # references before insertion so current and historical based_on data points
    # at the target bank's units rather than the source bank's units.
    _remap_mental_model_evidence(parsed.bank_rows.get("mental_models", []), unit_id_map)

    # Re-embed restored mental models off-connection (the source embedding was
    # stripped on export), so no DB connection is held across the embedding call.
    mm_rows = parsed.bank_rows.get("mental_models", []) if restoring.data else []
    mm_embeddings = await _regenerate_mental_model_embeddings(embeddings_model, mm_rows)

    # No connection is held across this block: each restore step below is handed the backend
    # and holds one only around its own database calls. The block used to hold one throughout,
    # pinning it while the archive's JSON streams were decoded and rows prepared (#6732). It was
    # never one transaction, so short holds keep every guarantee it had.
    if restoring.data:
        # After the documents: an attachment row names the document that owns
        # it, and the queue/curation rows are keyed by units the replay has
        # just written.
        result.attachments_imported = await _restore_attachments(
            backend, bank_id, parsed.attachments, zf, file_storage, document_id_map
        )
        operational = await _restore_operational_rows(
            backend,
            zf,
            bank_id,
            drop_operation_ids=bank_id != source_bank_id,
            unit_id_map=unit_id_map,
            bank_rows_json_encoding=bank_rows_json_encoding,
        )
        result.operations_imported = operational.operations
        result.maintenance_queue_rows_imported = operational.queue_rows
        result.invalidated_memories_imported = await _restore_invalidated_units(
            backend,
            bank_id,
            _iter_data_rows(zf, "invalidated_memory_units", bank_id),
            unit_id_map=unit_id_map,
            document_id_map=document_id_map,
            bank_rows_json_encoding=bank_rows_json_encoding,
        )

        # Synthesized knowledge rides with the memories: the evidence remapped
        # just above points at the facts the replay has now written, so these
        # rows are only coherent alongside them.
        result.mental_models_imported = await _restore_mental_models(
            backend, mm_rows, parsed.knowledge_pages, bank_rows_json_encoding=bank_rows_json_encoding
        )
        # Apply the regenerated embedding + backend-specific lexical state onto the
        # restored rows (native search_vector already repopulated on insert).
        await _apply_mental_model_derived_state(backend, bank_id, mm_embeddings, config)
        # Restored after mental_models so the (mental_model_id, bank_id) FK resolves.
        # Streamed: every refresh stores a full snapshot, so the history can run to
        # gigabytes (#6259).
        result.mental_model_history_imported = await _restore_rows(
            backend,
            "mental_model_history",
            _remapped_evidence(
                _retargeted_history(_iter_json_array(zf, "mental_model_history.json"), bank_id), unit_id_map
            ),
            bank_rows_json_encoding=bank_rows_json_encoding,
        )
        # Page tree after its backing mental models exist (page FK) and
        # parents-first (self-referential parent_id FK).
        result.knowledge_pages_imported = await _restore_pages(backend, bank_id, parsed.knowledge_pages)
        # After the tree AND its mental models exist: the index is derived from rows that
        # must already be there, and is read back from them rather than from the archive.
        result.knowledge_pages_indexed = await _index_restored_pages(
            backend, bank_id, parsed.knowledge_pages, mm_embeddings
        )

    if restoring.bank_config:
        result.directives_imported = await _restore_rows(
            backend,
            "directives",
            parsed.bank_rows.get("directives", []),
            bank_rows_json_encoding=bank_rows_json_encoding,
        )
        result.webhooks_imported = await _restore_rows(
            backend,
            "webhooks",
            parsed.bank_rows.get("webhooks", []),
            bank_rows_json_encoding=bank_rows_json_encoding,
        )

    if restoring.history:
        for table in HISTORY_TABLES:
            rows: Iterable[dict] = _iter_json_array(zf, f"history/{table}.json")
            rows = _retargeted_history(rows, bank_id) if bank_id != source_bank_id else _pinned(rows, bank_id)
            result.history_rows_imported += await _restore_rows(
                backend,
                table,
                rows,
                bank_rows_json_encoding=bank_rows_json_encoding,
            )

    logger.info(
        "[transfer] Imported bank %s (data=%s, bank_config=%s, history=%s): %d doc(s), %d fact(s), "
        "%d observation(s), %d attachment(s), %d operation(s), %d queue row(s), %d invalidated fact(s), "
        "%d mental model(s), %d mm-history row(s), %d page(s), %d directive(s), %d webhook(s), "
        "%d history row(s)",
        bank_id,
        restoring.data,
        restoring.bank_config,
        restoring.history,
        result.documents_imported,
        result.facts_imported,
        result.observations_imported,
        result.attachments_imported,
        result.operations_imported,
        result.maintenance_queue_rows_imported,
        result.invalidated_memories_imported,
        result.mental_models_imported,
        result.mental_model_history_imported,
        result.knowledge_pages_imported,
        result.directives_imported,
        result.webhooks_imported,
        result.history_rows_imported,
    )
    return result


async def _resolve_target_id(backend: Any, bank_id: str, document_id: str, on_conflict: OnConflict) -> str | None:
    """Decide the document id to write under, or ``None`` to skip.

    Returns the original id when there is no conflict, a fresh id under
    ``new-id``, the original id under ``replace`` (the insert path cascades the
    old data away), or ``None`` under ``skip`` when the document already exists.
    """
    # Ask whichever store actually holds the document. A bank whose document store is external
    # leaves the SQL `documents` table empty, so a query there would find nothing and EVERY conflict
    # mode would go inert: `skip` re-importing the document it was asked to leave alone, `new-id`
    # keeping the original id instead of duplicating under a fresh one, and `replace` degenerating
    # to a plain insert — silently, the import reporting success either way.
    from ..memories import get_memories

    exists = await get_memories().transfer_document_exists(
        backend=backend, fq_table=fq_table, bank_id=bank_id, document_id=document_id
    )
    return _target_id_given(document_id, exists, on_conflict)


def _target_id_given(document_id: str, exists: bool, on_conflict: OnConflict) -> str | None:
    """The document id to write under given whether it already exists, or ``None`` to skip."""
    if not exists:
        return document_id
    if on_conflict == "skip":
        return None
    if on_conflict == "new-id":
        return str(uuid.uuid4())
    return document_id  # replace


async def _existing_document_ids(backend: Any, bank_id: str, document_ids: list[str]) -> set[str]:
    """Which of a batch's document ids the bank already holds, asked of the store once per batch."""
    from ..memories import get_memories

    return await get_memories().transfer_documents_existing(
        backend=backend, fq_table=fq_table, bank_id=bank_id, document_ids=document_ids
    )


@dataclass
class _PreparedDocument:
    """One archive document with its facts rebuilt and re-embedded, ready to write."""

    document: TransferDocument
    target_id: str
    extracted_facts: list[ExtractedFact]
    processed_facts: list[ProcessedFact]
    retained_index_by_original: list[int | None]
    legacy_causal_relations: list[list[CausalRelation]]
    chunk_meta: list[ChunkMetadata]


async def _prepare_documents(
    embeddings_model: Any, format_date_fn: Any, batch: list[tuple[TransferDocument, str]]
) -> list[_PreparedDocument]:
    """Rebuild every document's facts and re-embed them all in one pass."""
    extracted_per_doc = [[_to_extracted_fact(fact) for fact in document.facts] for document, _ in batch]
    texts = [
        text
        for extracted in extracted_per_doc
        for text in embedding_processing.augment_texts_with_dates(extracted, format_date_fn)
    ]
    embeddings = await _embed_in_batches(embeddings_model, texts)

    prepared: list[_PreparedDocument] = []
    offset = 0
    for (document, target_id), extracted in zip(batch, extracted_per_doc, strict=True):
        fact_batch = orchestrator._process_extracted_facts(extracted, embeddings[offset : offset + len(extracted)])
        offset += len(extracted)
        prepared.append(
            _PreparedDocument(
                document=document,
                target_id=target_id,
                extracted_facts=fact_batch.extracted_facts,
                processed_facts=fact_batch.processed_facts,
                retained_index_by_original=fact_batch.retained_index_by_original,
                legacy_causal_relations=orchestrator._remap_causal_relations(
                    _legacy_causal_relations(document), fact_batch.retained_index_by_original
                ),
                chunk_meta=[
                    ChunkMetadata(
                        chunk_text=chunk.chunk_text, fact_count=0, content_index=0, chunk_index=chunk.chunk_index
                    )
                    for chunk in document.chunks
                ],
            )
        )
    return prepared


async def _import_document_batch(
    *,
    backend: Any,
    entity_resolver: Any,
    config: Any,
    bank_id: str,
    prepared: list[_PreparedDocument],
    ops: Any,
    outbox_callback_factory: Any = None,
) -> list[_ImportedFactBatch]:
    """Insert a batch of prepared documents; map each one's fact ordinals to new unit ids.

    On Postgres the whole batch is one retain write: one entity-resolution pass and one
    transaction, each document a content item of its own (``content_index``), exactly as a
    multi-item retain writes several documents at once.
    """
    log_buffer: list[str] = []

    from ..memories import get_memories

    store = get_memories()
    if store.store_owned_for(bank_id):
        # The whole batch goes through ONE retain session: the store buffers every document's body
        # and facts and commits them as a single write, where a session per document paid one commit
        # per document — and a store that paces each bank's writes (memlake: about one per second,
        # its object store's per-object limit) turned that into days for a large restore. Unit ids
        # are minted locally, so each document still gets its own.
        ids_per_doc = await _write_documents_to_store(
            store=store,
            entity_resolver=entity_resolver,
            config=config,
            bank_id=bank_id,
            prepared=prepared,
            log_buffer=log_buffer,
        )
        # Creation times and consolidation markers for the whole batch, one call each, where a call
        # per document (and, for markers, per distinct timestamp within it) was a write each.
        created = {doc.target_id: doc.document.created_at for doc in prepared if doc.document.created_at}
        if created:
            await _restore_created_at(store, bank_id, created)
        rows = [
            row
            for doc, result_unit_ids in zip(prepared, ids_per_doc, strict=True)
            if result_unit_ids
            for row in _fact_lifecycle_rows(doc.document.facts, doc.retained_index_by_original, result_unit_ids[0])
        ]
        if rows:
            await store.restore_fact_lifecycle(conn=None, fq_table=fq_table, bank_id=bank_id, rows=rows)
        if outbox_callback_factory:
            # The retain.completed webhook for the whole batch in one transaction, after the store's
            # commit — the same deferral retain makes (#4189): the outbox is SQL and cannot share a
            # transaction with the store's commit. Factory returns None when no webhook manager exists.
            outbox_callback = outbox_callback_factory(
                [{"document_id": doc.target_id, "tags": list(doc.document.tags)} for doc in prepared]
            )
            if outbox_callback is not None:
                async with acquire_with_retry(backend) as conn:
                    async with conn.transaction():
                        await outbox_callback(conn)

        imported = [
            _imported_fact_batch(result_unit_ids, doc.retained_index_by_original)
            for doc, result_unit_ids in zip(prepared, ids_per_doc, strict=True)
        ]
        logger.debug("[transfer] Imported %d document(s):\n%s", len(prepared), "\n".join(log_buffer))
        return imported

    # One content item per document. Each fact is tagged with its document's position, and its
    # causal targets — ordinals within its own document — are shifted to positions in the batch.
    contents = [RetainContent(content=doc.document.original_text or "") for doc in prepared]
    extracted_facts: list[ExtractedFact] = []
    processed_facts: list[ProcessedFact] = []
    for content_index, doc in enumerate(prepared):
        offset = len(processed_facts)
        for extracted, processed in zip(doc.extracted_facts, doc.processed_facts, strict=True):
            extracted.content_index = processed.content_index = content_index
            processed.causal_relations = [
                CausalRelation(relation_type=r.relation_type, target_fact_index=r.target_fact_index + offset)
                for r in processed.causal_relations
            ]
        extracted_facts.extend(doc.extracted_facts)
        processed_facts.extend(doc.processed_facts)

    # Phase 1 (entity resolution + semantic ANN) on its own connection, outside
    # the write transaction — mirrors the retain pipeline.
    entity_resolver.discard_pending_stats()
    phase1 = await orchestrator._pre_resolve_phase1(
        backend,
        entity_resolver,
        bank_id,
        contents,
        processed_facts,
        config,
        log_buffer,
        skip_semantic_ann=False,
    )

    # Fire the same retain.completed webhook retain emits, transactionally inside
    # this batch's insert. Factory returns None when no webhook manager exists.
    outbox_callback = (
        outbox_callback_factory([{"document_id": doc.target_id, "tags": list(doc.document.tags)} for doc in prepared])
        if outbox_callback_factory
        else None
    )

    async with acquire_with_retry(backend) as conn:
        async with conn.transaction():
            for doc in prepared:
                document = doc.document
                # is_first_batch=True: cascade-delete any existing data for this id
                # (the "replace" path) and (re)insert the document row.
                await fact_storage.handle_document_tracking(
                    conn,
                    bank_id,
                    doc.target_id,
                    document.original_text or "",
                    True,
                    document.retain_params,
                    document.tags,
                    ops=ops,
                    store_document_text=config.store_document_text,
                )
                if document.created_at is not None:
                    # Transfer archives carry source provenance. Apply it here,
                    # without changing normal retain/upsert timestamp semantics.
                    await store.restore_document_created_at(
                        conn=conn,
                        fq_table=fq_table,
                        bank_id=bank_id,
                        document_id=doc.target_id,
                        created_at=document.created_at,
                    )

                chunk_id_map: dict[int, str] = {}
                if doc.chunk_meta:
                    chunk_id_map = await chunk_storage.store_chunks_batch(
                        conn,
                        bank_id,
                        doc.target_id,
                        doc.chunk_meta,
                        ops=ops,
                        store_document_text=config.store_document_text,
                    )

                for extracted, processed in zip(doc.extracted_facts, doc.processed_facts):
                    processed.document_id = doc.target_id
                    if chunk_id_map and extracted.chunk_index is not None:
                        chunk_id = chunk_id_map.get(extracted.chunk_index)
                        if chunk_id:
                            processed.chunk_id = chunk_id

            result_unit_ids = await orchestrator._insert_facts_and_links(
                conn,
                entity_resolver,
                bank_id,
                contents,
                extracted_facts,
                processed_facts,
                config,
                log_buffer,
                resolved_entities=phase1.entities.resolved_entities,
                entity_to_unit=phase1.entities.entity_to_unit,
                unit_to_entity_ids=phase1.entities.unit_to_entity_ids,
                semantic_ann_links=phase1.semantic_ann_links,
                skip_semantic_links=False,
                outbox_callback=outbox_callback,
                ops=ops,
            )

            lifecycle: list[FactLifecycle] = []
            for doc, unit_ids in zip(prepared, result_unit_ids, strict=True):
                # Retain writes only ``caused_by``. Restore legacy archive edges
                # separately so their distinct direction and semantics survive a
                # transfer without broadening the normal retain write contract.
                if unit_ids and doc.legacy_causal_relations:
                    await store.restore_legacy_causal_links(
                        conn=conn,
                        ops=ops,
                        bank_id=bank_id,
                        unit_ids=unit_ids,
                        causal_relations_per_fact=doc.legacy_causal_relations,
                    )
                lifecycle.extend(_fact_lifecycle_rows(doc.document.facts, doc.retained_index_by_original, unit_ids))

            # Restore the source consolidation lifecycle. A whole-bank transfer
            # preserves exact eligibility: a fact that was consolidated (or that
            # failed consolidation) in the source is never re-consolidated on the
            # target, so the maintenance reconciler sees no phantom backlog and
            # observations are not re-derived. Archives predating these fields
            # carry None for all three -> skipped here, leaving the
            # observation-driven marking in _import_observations as the only
            # (lossy) signal, exactly as before.
            if lifecycle:
                await store.restore_fact_lifecycle(conn=conn, fq_table=fq_table, bank_id=bank_id, rows=lifecycle)

    # Best-effort, and only after the acquire() block above has exited: this
    # takes its own connection, and on Oracle the write above is not committed
    # until that block exits, so flushing while still holding the connection
    # deadlocks (see the retain orchestrator for the full explanation).
    try:
        await entity_resolver.flush_pending_stats()
    except Exception:
        logger.warning("[transfer] Entity stats flush failed for %d imported document(s)", len(prepared), exc_info=True)

    logger.debug("[transfer] Imported %d document(s):\n%s", len(prepared), "\n".join(log_buffer))
    return [
        _imported_fact_batch([unit_ids], doc.retained_index_by_original)
        for doc, unit_ids in zip(prepared, result_unit_ids, strict=True)
    ]


def _imported_fact_batch(
    result_unit_ids: list[list[str]], retained_index_by_original: list[int | None]
) -> _ImportedFactBatch:
    # Single content item -> result_unit_ids[0] follows the retained fact order.
    retained_unit_ids = list(result_unit_ids[0]) if result_unit_ids else []
    return _ImportedFactBatch(
        unit_ids=retained_unit_ids,
        original_ordinals=[
            original_index
            for original_index, retained_index in enumerate(retained_index_by_original)
            if retained_index is not None
        ],
    )


async def _write_documents_to_store(
    *,
    store: MemoriesExtension,
    entity_resolver: Any,
    config: Any,
    bank_id: str,
    prepared: list[_PreparedDocument],
    log_buffer: list[str],
) -> list[list[list[str]]]:
    """Write a batch of imported documents into a store-owned bank through ONE retain session.

    Each document goes in the way retain hands one over — its body part (sent even when the archive
    has no chunks for it: the empty part is what says it has none), then its facts — and every
    document shares the session, so the store commits the batch as one write rather than one per
    document. A failure aborts the whole batch; nothing of it is written.
    Returns each document's unit ids, in ``prepared`` order.
    """
    from ..memories.base import RetainDocumentPart, document_record_metadata

    out: list[list[list[str]]] = []
    session = await store.begin_retain(bank_id=bank_id, config=config)
    try:
        for doc in prepared:
            document = doc.document
            for processed, legacy in zip(doc.processed_facts, doc.legacy_causal_relations):
                if legacy:
                    processed.causal_relations = [*processed.causal_relations, *legacy]
            text = document.original_text or ""
            content_hash = hashlib.sha256((fact_extraction._sanitize_text(text) or "").encode()).hexdigest()
            # The document body rides the session, as it does on retain: a session owns the body and
            # commits it in the same entry as the facts. A store may write facts only once it holds
            # their document's chunks, so a session handed facts alone can drop them. Sent even when the
            # archive has no chunks for the document: the empty part is what says it has none (see
            # `RetainDocumentPart.chunk_texts`).
            await session.add(
                RetainDocumentPart(
                    document_id=doc.target_id,
                    document_body=text,
                    content_hash=content_hash,
                    chunk_offset=0,
                    chunk_texts=[c.chunk_text for c in sorted(document.chunks, key=lambda c: c.chunk_index)],
                    facts=[],
                    tags=list(document.tags or []),
                    metadata=document_record_metadata(document.retain_params, None),
                )
            )
            out.append(
                await orchestrator._streaming_session_retain(
                    session=session,
                    bank_id=bank_id,
                    batch_contents=[RetainContent(content=text)],
                    batch_extracted=doc.extracted_facts,
                    batch_processed=doc.processed_facts,
                    batch_chunk_meta=doc.chunk_meta,
                    chunk_index_offset=0,
                    effective_doc_id=doc.target_id,
                    combined_content=text,
                    content_hash=content_hash,
                    merged_tags=list(document.tags or []),
                    retain_params=document.retain_params,
                    is_first_batch=True,
                    doc_tracking_done=[False],
                    doc_replace_done=[False],
                    entity_resolver=entity_resolver,
                    log_buffer=log_buffer,
                )
            )
        await session.commit()
    except BaseException:
        await session.abort()
        raise
    return out


async def _restore_created_at(store: MemoriesExtension, bank_id: str, created: dict[str, datetime]) -> None:
    """Put the archive's creation times back on imported documents, if the store keeps one."""
    try:
        if len(created) == 1:
            ((document_id, created_at),) = created.items()
            await store.restore_document_created_at(
                conn=None, fq_table=fq_table, bank_id=bank_id, document_id=document_id, created_at=created_at
            )
        else:
            await store.restore_documents_created_at(
                conn=None, fq_table=fq_table, bank_id=bank_id, created_at_by_document=created
            )
    except NotImplementedError:
        logger.info(
            "[transfer] The memories store keeps no document creation time; %d document(s) show their import time",
            len(created),
        )


def _fact_lifecycle_rows(
    facts: list[TransferFact],
    retained_index_by_original: list[int | None],
    retained_unit_ids: list[str],
) -> list[FactLifecycle]:
    """Each imported fact's source consolidation timestamps, keyed by its new unit id.

    ``retained_unit_ids`` follows the retained fact order; ``retained_index_by_original[i]``
    maps original fact ``i`` to its position there (or ``None`` if it was dropped
    on insert, e.g. a duplicate). ``created_at`` restores source provenance only
    when present (mirroring the document-row handling); ``consolidated_at`` /
    ``consolidation_failed_at`` are set verbatim — a source-``NULL`` (unconsolidated)
    fact stays eligible, which is correct.

    No ``updated_at`` stamp (see :data:`~..memories.base.META_UPDATED_AT`): this fixup
    runs in the same transaction as the insert that created the row, so the column
    already carries this transaction's timestamp. The same holds for the observation
    fixups.
    """
    rows: list[FactLifecycle] = []
    for original_index, fact in enumerate(facts):
        retained_index = retained_index_by_original[original_index]
        if retained_index is None:
            continue
        if fact.created_at is None and fact.consolidated_at is None and fact.consolidation_failed_at is None:
            # Legacy archive without lifecycle fields — nothing to restore.
            continue
        rows.append(
            FactLifecycle(
                unit_id=retained_unit_ids[retained_index],
                created_at=fact.created_at,
                consolidated_at=fact.consolidated_at,
                consolidation_failed_at=fact.consolidation_failed_at,
            )
        )
    return rows


async def _import_observations(
    *,
    backend: Any,
    embeddings_model: Any,
    bank_id: str,
    observations: Iterable[TransferObservation],
    fact_unit_ids: dict[str, list[str | None]],
    keep_unit_ids: set[str],
    ops: Any,
) -> _ObservationOutcome:
    """Insert observations whose source facts were all imported in this run.

    Observations carry no embedding, links, or entity rows — only the unit row
    plus ``source_memory_ids`` (remapped to the freshly inserted source units)
    and ``proof_count``. Their source facts are marked ``consolidated_at`` so the
    target bank's consolidator won't re-process them. Mirrors what consolidation
    writes, but driven from the archive instead of the LLM.

    Inserted as-is: imported observations are NOT merged or deduplicated against
    observations that already exist in the target bank (unlike consolidation,
    which merges related observations). Importing into a bank that already has
    observations — or importing the same archive twice — can therefore produce
    overlapping observations over the same facts.

    ``observations`` is consumed as a stream, ``_OBSERVATION_BATCH_SIZE`` at a time.
    """
    from ..memories import get_memories

    store = get_memories()
    outcome = _ObservationOutcome()

    def source_unit_id(source: TransferObservationSource) -> str | None:
        unit_ids = fact_unit_ids.get(source.document_id)
        if unit_ids is None or not 0 <= source.fact_index < len(unit_ids):
            return None
        return unit_ids[source.fact_index]

    async def write(batch: list[tuple[TransferObservation, list[str]]]) -> None:
        # Observations embed the raw text (matching consolidation), not the
        # date-augmented text used for facts.
        embeddings = await _embed_in_batches(embeddings_model, [obs.text for obs, _ in batch])
        processed = [
            ProcessedFact(
                fact_text=obs.text,
                fact_type="observation",
                embedding=pack_embedding(embedding),
                occurred_start=obs.occurred_start,
                occurred_end=obs.occurred_end,
                mentioned_at=_observation_mentioned_at(obs),
                context="",
                metadata={},
                tags=list(obs.tags),
                observation_scopes=obs.observation_scopes,
                document_id=None,
                chunk_id=None,
            )
            for (obs, _sources), embedding in zip(batch, embeddings)
        ]
        written = await store.import_transfer_observations(
            backend=backend,
            ops=ops,
            fq_table=fq_table,
            bank_id=bank_id,
            resolved=batch,
            processed=processed,
            outcome=_ObservationOutcome(),
        )
        outcome.imported += written.imported
        outcome.skipped += written.skipped
        outcome.remapped_unit_ids.update(
            (source_id, unit_id)
            for source_id, unit_id in written.remapped_unit_ids.items()
            if source_id in keep_unit_ids
        )

    # One transaction per batch: the source facts are already committed, so a batch only
    # needs its own sources, and a whole-set insert outgrew PostgreSQL's 1 GB message (#5418).
    # A failure midway leaves the earlier batches in place, as a failed document batch does;
    # an import-bank retry discards the half-restored bank and starts over.
    batch: list[tuple[TransferObservation, list[str]]] = []
    for obs in observations:
        # Drop any observation whose sources weren't all imported (e.g. a subset/skip import).
        source_ids = [source_unit_id(s) for s in obs.sources]
        if not source_ids or any(sid is None for sid in source_ids):
            outcome.skipped += 1
            continue
        batch.append((obs, [sid for sid in source_ids if sid is not None]))
        if len(batch) >= _OBSERVATION_BATCH_SIZE:
            await write(batch)
            batch = []
    if batch:
        await write(batch)
    return outcome


def _remap_based_on_ids(payload: dict[str, Any] | None, unit_id_map: dict[str, str]) -> None:
    """Rewrite memory-unit ids in a persisted reflect response after transfer.

    Mental-model rows retain their ids during a whole-bank restore, while facts
    and observations are replayed and receive new ids. The response is otherwise
    copied verbatim, so update only evidence ids and preserve all generated text
    and metadata. Older archives without source ids simply have no entries to
    rewrite.
    """
    if not payload or not unit_id_map:
        return
    based_on = payload.get("based_on")
    if not isinstance(based_on, dict):
        return
    for entries in based_on.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                source_id = entry.get("id")
                if isinstance(source_id, str) and source_id in unit_id_map:
                    entry["id"] = unit_id_map[source_id]


def _remapped_evidence(rows: Iterable[dict], unit_id_map: dict[str, str]) -> Iterator[dict]:
    """:func:`_remap_mental_model_evidence` for a stream of rows."""
    for row in rows:
        _remap_mental_model_evidence((row,), unit_id_map)
        yield row


def _remap_mental_model_evidence(rows: Iterable[dict], unit_id_map: dict[str, str]) -> None:
    """Repair current and historical mental-model reflect-response evidence.

    Handles both row shapes. A ``mental_models`` row carries the response in its
    own ``reflect_response`` column. A ``mental_model_history`` row carries one
    snapshot as a single JSONB ``content`` blob holding ``previous_content`` and
    ``previous_reflect_response`` — there is no top-level column of that name, so
    the nested payload has to be decoded, rewritten and put back.
    """
    for row in rows:
        reflect_response = _decode_json_object(row.get("reflect_response"))
        if isinstance(reflect_response, dict):
            _remap_based_on_ids(reflect_response, unit_id_map)
            row["reflect_response"] = reflect_response
        content = _decode_json_object(row.get("content"))
        if isinstance(content, dict):
            previous = _decode_json_object(content.get("previous_reflect_response"))
            if isinstance(previous, dict):
                _remap_based_on_ids(previous, unit_id_map)
                content["previous_reflect_response"] = previous
                row["content"] = content


def _decode_json_object(value: Any) -> Any:
    """Accept decoded JSONB values and one or more serialized JSON layers."""
    for _ in range(3):
        if not isinstance(value, str):
            return value
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        if decoded == value:
            return value
        value = decoded
    return value


def _observation_mentioned_at(obs: TransferObservation) -> datetime | None:
    """event_date (NOT NULL) is derived from occurred_start or mentioned_at on
    insert; fall back so the column stays populated for observations too."""
    mentioned_at = obs.mentioned_at
    if obs.occurred_start is None and mentioned_at is None:
        mentioned_at = obs.event_date or datetime.now(UTC)
    return mentioned_at


def _to_extracted_fact(fact: TransferFact) -> ExtractedFact:
    """Rebuild the retain pipeline's ExtractedFact from a serialized transfer fact."""
    # event_date is NOT NULL in the schema and is derived from occurred_start or
    # mentioned_at on insert. When neither is present, fall back to the carried
    # event_date (or now) via mentioned_at so the column stays populated.
    mentioned_at = fact.mentioned_at
    if fact.occurred_start is None and mentioned_at is None:
        mentioned_at = fact.event_date or datetime.now(UTC)

    return ExtractedFact(
        fact_text=fact.text,
        fact_type=fact.fact_type,
        entities=list(fact.entities),
        occurred_start=fact.occurred_start,
        occurred_end=fact.occurred_end,
        where=None,
        causal_relations=[
            CausalRelation(relation_type=rel.relation_type, target_fact_index=rel.target_fact_index)
            for rel in fact.causal_relations
            if rel.relation_type == CANONICAL_CAUSAL_LINK_TYPE
        ],
        content_index=0,
        # The record declares a chunk index; an imported fact always carries one by here.
        chunk_index=cast(int, fact.chunk_index),
        context=fact.context or "",
        mentioned_at=mentioned_at,
        metadata=dict(fact.metadata),
        tags=list(fact.tags),
        observation_scopes=fact.observation_scopes,
    )


def _legacy_causal_relations(document: TransferDocument) -> list[list[CausalRelation]]:
    """Return legacy archive edges for transfer-only restoration.

    Invalid archive values are excluded. The write helper repeats the explicit
    compatibility allowlist as a persistence boundary.
    """
    return [
        [
            CausalRelation(relation_type=relation.relation_type, target_fact_index=relation.target_fact_index)
            for relation in fact.causal_relations
            if relation.relation_type in LEGACY_CAUSAL_LINK_TYPES
        ]
        for fact in document.facts
    ]
