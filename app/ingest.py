"""Document ingestion: validate → store → extract → chunk → embed → index.

Uploads are stored under their content hash, so the same file is never indexed twice. Processing runs on a
single background worker; documents interrupted by a crash are re-queued on the next startup.
"""

import hashlib
import logging
import os
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from app.chunking import split_text
from app.config import SUPPORTED_EXTENSIONS, Settings
from app.db import Document, Library
from app.extract import ExtractionError, extract
from app.ml import Embedder
from app.vectors import VectorIndex

log = logging.getLogger(__name__)

_COPY_BUF = 1024 * 1024


class UploadRejected(Exception):
    """The upload is invalid. The message is shown to the user."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class DocumentBusy(Exception):
    pass


def safe_filename(name: str | None) -> str:
    # Keep only the final path component and drop control characters, so a name can never escape a directory
    name = os.path.basename((name or "").replace("\\", "/"))
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[-200:] or "untitled"


def title_from_filename(filename: str) -> str:
    return re.sub(r"[_\s]+", " ", Path(filename).stem).strip() or filename


def _looks_valid(head: bytes, ext: str) -> bool:
    if ext == ".pdf":
        return b"%PDF-" in head[:1024]
    if ext == ".docx":
        return head.startswith(b"PK\x03\x04")
    return b"\x00" not in head or head.startswith((b"\xff\xfe", b"\xfe\xff"))  # text, or UTF-16 with BOM


def embedding_text(title: str, page: int | None, text: str) -> str:
    # Prefixing the title lets questions like "what does <paper> say about X" match the right document
    return f"{title} (page {page})\n{text}" if page else f"{title}\n{text}"


class Ingestor:
    def __init__(self, settings: Settings, library: Library, vectors: VectorIndex, embedder: Embedder):
        self.settings = settings
        self.library = library
        self.vectors = vectors
        self.embedder = embedder
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self._lock = threading.Lock()
        self._processing: set[str] = set()
        self.on_ready: Callable[[str], None] | None = None  # called after a document is indexed (e.g. to summarize)

    # --- public API --------------------------------------------------------

    def add_file(self, stream: BinaryIO, filename: str | None) -> tuple[Document, bool]:
        """Store an uploaded file and queue it for indexing. Returns (document, created)."""
        filename = safe_filename(filename)
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UploadRejected(f"Unsupported file type. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

        tmp = self.settings.tmp_dir / f"{uuid.uuid4().hex}{ext}"
        try:
            digest, size, head = self._save_stream(stream, tmp)
            if size == 0:
                raise UploadRejected("The file is empty.")
            if not _looks_valid(head, ext):
                raise UploadRejected(f"The file content doesn't look like a valid {ext} file.")

            existing = self.library.get_document(digest)
            if existing:
                if existing.status == "failed":
                    self.enqueue(existing.id)
                    existing = self.library.get_document(digest)
                return existing, False

            dest = self.settings.files_dir / f"{digest}{ext}"
            os.replace(tmp, dest)
            try:
                doc = self.library.add_document(digest, filename, title_from_filename(filename), str(dest), size)
            except sqlite3.IntegrityError:  # the same file was uploaded concurrently
                return self.library.get_document(digest), False
        finally:
            tmp.unlink(missing_ok=True)

        self.enqueue(doc.id)
        return self.library.get_document(doc.id), True

    def enqueue(self, doc_id: str) -> Future:
        self.library.set_status(doc_id, "queued")
        return self._executor.submit(self._process, doc_id)

    def delete(self, doc_id: str) -> bool:
        doc = self.library.get_document(doc_id)
        if not doc:
            return False
        with self._lock:
            if doc_id in self._processing:
                raise DocumentBusy(doc_id)
            # Remove the DB row first: a queued job will then find nothing and skip the document
            self.library.delete_document(doc_id)
        self.vectors.delete_document(doc_id)
        Path(doc.file_path).unlink(missing_ok=True)
        return True

    def wait(self) -> None:
        """Block until every queued job has finished (the single worker runs jobs in order)."""
        self._executor.submit(lambda: None).result()

    def ingest_paths(self, paths: Iterable[Path]) -> list[tuple[Path, Document | None, str]]:
        """Synchronously ingest local files (used by the CLI). Returns (path, document, message) per file."""
        results = []
        for path in paths:
            try:
                with path.open("rb") as f:
                    doc, created = self.add_file(f, path.name)
                results.append((path, doc, "queued" if created else "already in library"))
            except UploadRejected as e:
                results.append((path, None, str(e)))
        self.wait()
        return [(p, self.library.get_document(d.id) if d else None, m) for p, d, m in results]

    def reconcile(self) -> None:
        """Repair state after an unclean shutdown so the SQLite store and the vector index agree."""
        for f in self.settings.tmp_dir.iterdir():
            f.unlink(missing_ok=True)

        chunk_ids = self.library.all_chunk_ids()
        vector_ids = self.vectors.all_ids()
        orphans = vector_ids - chunk_ids
        if orphans:
            log.warning("Removing %d orphaned vectors", len(orphans))
            self.vectors.delete_ids(sorted(orphans))

        missing = chunk_ids - vector_ids
        if missing:
            log.warning("Re-embedding %d chunks missing from the vector index", len(missing))
            by_doc: dict[str, list] = {}
            for chunk in self.library.get_chunks(sorted(missing)).values():
                by_doc.setdefault(chunk.doc_id, []).append(chunk)
            for doc_id, chunks in by_doc.items():
                vecs = self.embedder.embed_documents([embedding_text(c.title, c.page, c.text) for c in chunks])
                self.vectors.upsert([c.id for c in chunks], vecs, doc_id)

        for doc in self.library.documents_with_status("queued", "processing"):
            log.info("Resuming interrupted indexing of %s", doc.filename)
            self.enqueue(doc.id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # --- internals ---------------------------------------------------------

    def _save_stream(self, stream: BinaryIO, dest: Path) -> tuple[str, int, bytes]:
        sha = hashlib.sha256()
        size = 0
        head = b""
        with dest.open("wb") as out:
            while buf := stream.read(_COPY_BUF):
                size += len(buf)
                if size > self.settings.max_upload_bytes:
                    raise UploadRejected(f"File exceeds the {self.settings.max_upload_mb} MB limit.", 413)
                if len(head) < 8192:
                    head += buf[: 8192 - len(head)]
                sha.update(buf)
                out.write(buf)
        return sha.hexdigest(), size, head

    def _process(self, doc_id: str) -> None:
        with self._lock:
            doc = self.library.get_document(doc_id)
            if not doc:
                return  # deleted while queued
            self._processing.add(doc_id)
        try:
            self.library.set_status(doc_id, "processing")
            log.info("Indexing %s", doc.filename)
            extracted = extract(Path(doc.file_path))
            title = extracted.title or doc.title

            chunks: list[tuple[int, int | None, str]] = []
            for page in extracted.pages:
                for text in split_text(page.text, self.settings.chunk_size, self.settings.chunk_overlap):
                    chunks.append((len(chunks), page.number, text))

            self.vectors.delete_document(doc_id)  # clear leftovers from an earlier failed attempt
            vecs = self.embedder.embed_documents([embedding_text(title, page, text) for _, page, text in chunks])
            self.vectors.upsert([f"{doc_id}:{idx}" for idx, _, _ in chunks], vecs, doc_id)
            if title != doc.title:
                self.library.update_title(doc_id, title)
            # Chunks become searchable only here, atomically with the status flip to 'ready'
            self.library.replace_chunks(doc_id, chunks, extracted.num_pages)
            log.info("Indexed %s: %d chunks", doc.filename, len(chunks))
            if self.on_ready:
                self.on_ready(doc_id)
        except ExtractionError as e:
            self._fail(doc_id, str(e))
        except Exception as e:
            log.exception("Failed to index %s", doc.filename)
            self._fail(doc_id, f"Unexpected error while indexing: {e}")
        finally:
            with self._lock:
                self._processing.discard(doc_id)

    def _fail(self, doc_id: str, message: str) -> None:
        log.warning("Indexing failed for %s: %s", doc_id, message)
        try:
            self.vectors.delete_document(doc_id)
        except Exception:
            log.exception("Could not clean vectors for %s", doc_id)
        self.library.delete_chunks(doc_id)
        if self.library.get_document(doc_id):
            self.library.set_status(doc_id, "failed", message)
