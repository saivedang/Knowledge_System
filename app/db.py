"""SQLite metadata store: the source of truth for documents and chunk text.

Chunk text is also indexed with FTS5 (BM25) for keyword search, so keyword retrieval is persistent
and needs no in-memory rebuild. The vector index only holds embeddings keyed by chunk id.
"""

import json
import re
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,               -- sha256 of the file contents
    filename    TEXT NOT NULL,
    title       TEXT NOT NULL,
    file_path   TEXT NOT NULL,
    file_size   INTEGER NOT NULL,
    num_pages   INTEGER,
    num_chunks  INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id      TEXT PRIMARY KEY,                   -- "<doc_id>:<idx>"
    doc_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx     INTEGER NOT NULL,
    page    INTEGER,                            -- 1-based; NULL for formats without pages
    text    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
"""

# Columns added after the first release, applied in order to existing databases (PRAGMA user_version tracks progress)
MIGRATIONS = [
    [
        "ALTER TABLE documents ADD COLUMN summary TEXT",
        "ALTER TABLE documents ADD COLUMN summary_status TEXT NOT NULL DEFAULT 'pending'",
        "ALTER TABLE documents ADD COLUMN summary_error TEXT",
        "ALTER TABLE documents ADD COLUMN summary_sources TEXT",  # JSON list of cited passages
        "ALTER TABLE documents ADD COLUMN summary_flagged TEXT",  # JSON list of weakly supported sentences
        "ALTER TABLE documents ADD COLUMN summary_updated_at TEXT",
        "CREATE INDEX IF NOT EXISTS documents_created_at ON documents(created_at)",
    ],
]

_FTS_TERM = re.compile(r"\w+", re.UNICODE)


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    title: str
    file_path: str
    file_size: int
    num_pages: int | None
    num_chunks: int
    status: str
    error: str | None
    created_at: str
    updated_at: str
    summary: str | None = None
    summary_status: str = "pending"  # pending | running | ready | failed
    summary_error: str | None = None
    summary_sources: str | None = None
    summary_flagged: str | None = None
    summary_updated_at: str | None = None


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    idx: int
    page: int | None
    text: str
    # Joined from the parent document for display/citation
    title: str = ""
    filename: str = ""


class Library:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._write_lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            for i, statements in enumerate(MIGRATIONS[version:], start=version + 1):
                for sql in statements:
                    conn.execute(sql)
                conn.execute(f"PRAGMA user_version = {i}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # A short-lived connection per operation keeps this safe across FastAPI's threadpool and the ingest worker
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock, self._connect() as conn:
            yield conn

    # --- documents ---------------------------------------------------------

    def add_document(self, doc_id: str, filename: str, title: str, file_path: str, file_size: int) -> Document:
        now = utcnow()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO documents (id, filename, title, file_path, file_size, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)",
                (doc_id, filename, title, file_path, file_size, now, now),
            )
        return self.get_document(doc_id)

    def get_document(self, doc_id: str) -> Document | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return Document(**row) if row else None

    def list_documents(self) -> list[Document]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC, title").fetchall()
        return [Document(**r) for r in rows]

    def documents_added_between(self, start: str, end: str) -> list[Document]:
        """Ready documents whose upload time (UTC ISO) is in [start, end)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status = 'ready' AND created_at >= ? AND created_at < ?"
                " ORDER BY created_at",
                (start, end),
            ).fetchall()
        return [Document(**r) for r in rows]

    def documents_with_status(self, *statuses: str) -> list[Document]:
        marks = ",".join("?" * len(statuses))
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM documents WHERE status IN ({marks})", statuses).fetchall()
        return [Document(**r) for r in rows]

    def set_status(self, doc_id: str, status: str, error: str | None = None) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, utcnow(), doc_id),
            )

    def update_title(self, doc_id: str, title: str) -> None:
        with self._write() as conn:
            conn.execute("UPDATE documents SET title = ?, updated_at = ? WHERE id = ?", (title, utcnow(), doc_id))

    def delete_document(self, doc_id: str) -> None:
        with self._write() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # --- chunks ------------------------------------------------------------

    def replace_chunks(self, doc_id: str, chunks: Sequence[tuple[int, int | None, str]], num_pages: int | None) -> None:
        """Atomically store a document's chunks and mark it ready. ``chunks`` is (idx, page, text)."""
        with self._write() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO chunks (id, doc_id, idx, page, text) VALUES (?, ?, ?, ?, ?)",
                [(f"{doc_id}:{idx}", doc_id, idx, page, text) for idx, page, text in chunks],
            )
            conn.execute(
                "UPDATE documents SET status = 'ready', error = NULL, num_chunks = ?, num_pages = ?, updated_at = ?,"
                " summary = NULL, summary_status = 'pending', summary_error = NULL WHERE id = ?",
                (len(chunks), num_pages, utcnow(), doc_id),
            )

    # --- summaries ---------------------------------------------------------

    def set_summary_status(self, doc_id: str, status: str, error: str | None = None) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE documents SET summary_status = ?, summary_error = ? WHERE id = ?", (status, error, doc_id)
            )

    def save_summary(self, doc_id: str, summary: str, sources: list[dict], flagged: list[str]) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE documents SET summary = ?, summary_sources = ?, summary_flagged = ?, summary_status = 'ready',"
                " summary_error = NULL, summary_updated_at = ? WHERE id = ?",
                (summary, json.dumps(sources), json.dumps(flagged), utcnow(), doc_id),
            )

    def documents_needing_summary(self) -> list[Document]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status = 'ready' AND summary_status IN ('pending', 'running')"
                " ORDER BY created_at"
            ).fetchall()
        return [Document(**r) for r in rows]

    def first_chunks(self, doc_id: str, n: int) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.id, c.doc_id, c.idx, c.page, c.text, d.title, d.filename FROM chunks c"
                " JOIN documents d ON d.id = c.doc_id WHERE c.doc_id = ? ORDER BY c.idx LIMIT ?",
                (doc_id, n),
            ).fetchall()
        return [Chunk(**r) for r in rows]

    def delete_chunks(self, doc_id: str) -> None:
        with self._write() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Fetch chunks of *ready* documents by id. Unknown ids are silently omitted."""
        if not chunk_ids:
            return {}
        marks = ",".join("?" * len(chunk_ids))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT c.id, c.doc_id, c.idx, c.page, c.text, d.title, d.filename FROM chunks c"
                f" JOIN documents d ON d.id = c.doc_id WHERE d.status = 'ready' AND c.id IN ({marks})",
                list(chunk_ids),
            ).fetchall()
        return {r["id"]: Chunk(**r) for r in rows}

    def all_chunks(self, doc_id: str | None = None) -> list[Chunk]:
        sql = (
            "SELECT c.id, c.doc_id, c.idx, c.page, c.text, d.title, d.filename"
            " FROM chunks c JOIN documents d ON d.id = c.doc_id"
        )
        args: tuple = ()
        if doc_id:
            sql += " WHERE c.doc_id = ?"
            args = (doc_id,)
        with self._connect() as conn:
            rows = conn.execute(sql + " ORDER BY c.doc_id, c.idx", args).fetchall()
        return [Chunk(**r) for r in rows]

    def all_chunk_ids(self) -> set[str]:
        with self._connect() as conn:
            return {r[0] for r in conn.execute("SELECT id FROM chunks")}

    def keyword_search(self, query: str, limit: int, doc_ids: Sequence[str] | None = None) -> list[str]:
        """BM25 keyword search over chunk text. Returns chunk ids, best first."""
        terms = {t for t in _FTS_TERM.findall(query.lower()) if len(t) > 1}
        if not terms:
            return []
        # Quote every term so user input can never be interpreted as FTS5 query syntax
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in sorted(terms))
        sql = (
            "SELECT c.id FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid"
            " JOIN documents d ON d.id = c.doc_id WHERE chunks_fts MATCH ? AND d.status = 'ready'"
        )
        args: list = [match]
        if doc_ids:
            sql += f" AND c.doc_id IN ({','.join('?' * len(doc_ids))})"
            args.extend(doc_ids)
        sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
        args.append(limit)
        with self._connect() as conn:
            return [r[0] for r in conn.execute(sql, args)]

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents WHERE status = 'ready'").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": docs, "chunks": chunks}
