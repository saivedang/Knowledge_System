"""Builds and holds the long-lived components. Created once at startup (or injected with fakes in tests)."""

import fcntl
import logging
from dataclasses import dataclass
from typing import IO

from app.answer import AnswerService
from app.config import Settings
from app.db import Library
from app.ingest import Ingestor
from app.llm import LLMGate, OllamaLLM
from app.retrieval import Retriever
from app.summarize import Summarizer
from app.vectors import VectorIndex

log = logging.getLogger(__name__)


class StorageLocked(RuntimeError):
    pass


def lock_storage(settings: Settings) -> IO:
    """Take an exclusive lock on the storage dir: the vector index must only be opened by one process at a time."""
    handle = (settings.storage_dir / ".lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise StorageLocked(
            f"{settings.storage_dir} is in use by another process (is the server running?). Stop it first."
        ) from None
    return handle


@dataclass
class Services:
    settings: Settings
    library: Library
    vectors: VectorIndex
    ingestor: Ingestor
    answers: AnswerService
    summarizer: Summarizer
    llm: OllamaLLM
    lock: IO

    def close(self) -> None:
        self.ingestor.shutdown()
        self.summarizer.shutdown()
        self.lock.close()  # releases the flock


def build_services(
    settings: Settings, embedder=None, reranker=None, verifier=None, llm=None, search_web=None
) -> Services:
    from app.ml import ClaimVerifier, Embedder, Reranker

    settings.ensure_dirs()
    lock = lock_storage(settings)
    library = Library(settings.db_path)
    vectors = VectorIndex(settings.vector_dir)
    if embedder is None:
        log.info("Loading embedding model %s", settings.embedding_model)
        embedder = Embedder(settings.embedding_model, settings.ml_device, settings.embedding_query_prefix)
    if reranker is None:
        log.info("Loading reranker %s", settings.reranker_model)
        reranker = Reranker(settings.reranker_model, settings.ml_device)
    if verifier is None and settings.verifier_model:
        log.info("Loading claim verifier %s", settings.verifier_model)
        verifier = ClaimVerifier(settings.verifier_model, settings.ml_device)
    if llm is None:
        llm = OllamaLLM(
            settings.ollama_url,
            settings.llm_model,
            settings.llm_num_ctx,
            settings.llm_max_answer_tokens,
            settings.llm_timeout_s,
        )

    gate = LLMGate()
    ingestor = Ingestor(settings, library, vectors, embedder)
    retriever = Retriever(settings, library, vectors, embedder, reranker)
    extra = {"search_web": search_web} if search_web else {}
    answers = AnswerService(settings, retriever, reranker, verifier, llm, library, gate, **extra)
    summarizer = Summarizer(settings, library, retriever, reranker, verifier, llm, gate)
    if settings.auto_summarize:
        ingestor.on_ready = summarizer.enqueue
    ingestor.reconcile()
    if settings.auto_summarize:
        summarizer.reconcile()
    return Services(settings, library, vectors, ingestor, answers, summarizer, llm, lock)
