"""Test fixtures. Heavy models are replaced with small deterministic fakes so tests run in seconds, offline."""

import hashlib
import math
import re

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMError
from app.main import create_app
from app.services import build_services
from app.websearch import WebResult

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = {"the", "a", "an", "of", "is", "what", "how", "to", "in", "and", "did", "does", "was", "were", "it", "for"}


def words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in STOPWORDS}


class FakeEmbedder:
    dimension = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dimension
        for w in words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    """Relevance = fraction of query words present in the passage."""

    def score(self, query, texts):
        q = words(query)
        return [len(q & words(t)) / len(q) if q else 0.0 for t in texts]


class FakeVerifier:
    """Entailed iff every content word of the claim appears in the premise."""

    def entailment(self, pairs):
        return [1.0 if words(h) <= words(p) else 0.0 for p, h in pairs]


class FakeLLM:
    model = "fake-llm"

    def __init__(self):
        self.reply = "Nothing."
        self.error: str | None = None
        self.calls: list[list[dict]] = []

    def stream_chat(self, messages, cancel=None):
        from app.llm import LLMCancelled

        self.calls.append(messages)
        if self.error:
            raise LLMError(self.error)
        reply = self.reply(messages) if callable(self.reply) else self.reply
        for i, tok in enumerate(reply.split(" ")):
            if cancel and cancel.cancelled:
                raise LLMCancelled("cancelled")
            yield tok if i == 0 else " " + tok

    def status(self):
        return {"reachable": True, "model": self.model, "model_available": True}


class FakeWeb:
    def __init__(self):
        self.results = [WebResult("Web page", "https://example.com", "Zorblax is a planet in fiction.")]
        self.fail = False

    def __call__(self, query, n):
        from app.websearch import WebSearchError

        if self.fail:
            raise WebSearchError("offline")
        return self.results[:n]


@pytest.fixture
def settings(tmp_path):
    return Settings(
        storage_dir=tmp_path / "storage",
        allowed_hosts=["testserver"],
        min_relevance=0.3,
        chunk_size=300,
        chunk_overlap=50,
        max_upload_mb=1,
        auto_summarize=False,
        _env_file=None,
    )


@pytest.fixture
def fakes():
    return {
        "embedder": FakeEmbedder(),
        "reranker": FakeReranker(),
        "verifier": FakeVerifier(),
        "llm": FakeLLM(),
        "search_web": FakeWeb(),
    }


@pytest.fixture
def services(settings, fakes):
    svc = build_services(settings, **fakes)
    yield svc
    svc.close()


@pytest.fixture
def client(settings, fakes):
    app = create_app(settings, services_factory=lambda s: build_services(s, **fakes))
    with TestClient(app) as c:
        yield c


def make_pdf(path, pages: list[str]):
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def ingest_text(services, name: str, text: str):
    import io

    doc, _ = services.ingestor.add_file(io.BytesIO(text.encode()), name)
    services.ingestor.wait()
    return services.library.get_document(doc.id)
