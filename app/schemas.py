import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.db import Document


class DocumentOut(BaseModel):
    id: str
    filename: str
    title: str
    file_size: int
    num_pages: int | None
    num_chunks: int
    status: Literal["queued", "processing", "ready", "failed"]
    error: str | None
    created_at: str
    updated_at: str
    summary_status: Literal["pending", "running", "ready", "failed"]
    summary_error: str | None

    @classmethod
    def of(cls, doc: Document) -> "DocumentOut":
        return cls(**{k: getattr(doc, k) for k in cls.model_fields})


class SummaryOut(BaseModel):
    doc_id: str
    title: str
    status: Literal["pending", "running", "ready", "failed"]
    error: str | None
    summary: str | None
    sources: list[dict[str, Any]]
    flagged_sentences: list[str]
    updated_at: str | None

    @classmethod
    def of(cls, doc: Document) -> "SummaryOut":
        return cls(
            doc_id=doc.id,
            title=doc.title,
            status=doc.summary_status,
            error=doc.summary_error,
            summary=doc.summary,
            sources=json.loads(doc.summary_sources or "[]"),
            flagged_sentences=json.loads(doc.summary_flagged or "[]"),
            updated_at=doc.summary_updated_at,
        )


class UploadOut(BaseModel):
    document: DocumentOut
    duplicate: bool


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=40)
    doc_ids: list[str] | None = Field(default=None, max_length=500)
    web_search: bool = False
