"""Per-document summaries, generated once in the background after indexing and stored in the database.

A summary is built the same grounded way as an answer: the model only sees excerpts of the document (its opening plus
the passages most relevant to purpose / method / findings / limitations), must cite them, and every cited sentence goes
through the same claim verifier. Summaries yield the GPU to interactive questions (see ``LLMGate``).
"""

import logging
import re
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from app.answer import Source, attribute_citations, format_source, normalize_citations, verify_claims
from app.config import Settings
from app.db import Chunk, Document, Library
from app.llm import Cancellable, LLMCancelled, LLMError, LLMGate, LLMUnavailable, OllamaLLM
from app.ml import ClaimVerifier, Reranker
from app.retrieval import Retriever

log = logging.getLogger(__name__)

# What a reader reviewing a paper wants to recall; each pulls the most relevant passages into the summary's excerpts
ASPECTS = [
    "main purpose, research question, objective and contribution",
    "method, approach, data, participants and study design",
    "main results, key findings, numbers and conclusions",
    "limitations, caveats and future work",
]
OPENING_CHUNKS = 2  # title, authors, abstract
PER_ASPECT = 3
RETRY_WHEN_OLLAMA_DOWN_S = 60

SUMMARY_PROMPT = """You write faithful summaries of one document using ONLY the numbered excerpts provided. \
Never add outside knowledge and never guess.

Write Markdown with exactly these four sections:
### Overview
Two or three sentences: what the document is and its main purpose or contribution.
### Approach
How the work was done or how the content is organised (methods, data, structure).
### Key points
Three to six bullet points with the most important findings, results, rules or ideas. Copy numbers exactly.
### Limitations
Limitations, caveats or open questions the document itself states.

Rules:
- End every sentence and bullet with its citation in square brackets, like [2] or [1][4].
- If the excerpts don't cover a section, write "Not covered in the excerpts." under it.
- Do not write anything before the first section or after the last one."""


def drop_spurious_not_covered(text: str) -> str:
    """Remove "Not covered in the excerpts." from sections that do have content (small models add it anyway)."""
    sections = re.split(r"(?m)^(?=#+\s)", text)
    cleaned = []
    for section in sections:
        lines = section.split("\n")
        body = [ln for ln in lines[1:] if ln.strip()]
        if any("not covered" not in ln.lower() for ln in body):
            lines = [lines[0]] + [ln for ln in lines[1:] if "not covered in the excerpts" not in ln.lower()]
        cleaned.append("\n".join(lines).strip("\n"))
    return "\n\n".join(s for s in cleaned if s)


def build_summary_messages(title: str, sources: Sequence[Source]) -> list[dict[str, str]]:
    excerpts = "\n\n".join(format_source(s) for s in sources)
    return [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": f"Document: {title}\n\nExcerpts:\n\n{excerpts}\n\nWrite the summary."},
    ]


class Summarizer:
    def __init__(
        self,
        settings: Settings,
        library: Library,
        retriever: Retriever,
        reranker: Reranker,
        verifier: ClaimVerifier | None,
        llm: OllamaLLM,
        gate: LLMGate,
    ):
        self.settings = settings
        self.library = library
        self.retriever = retriever
        self.reranker = reranker
        self.verifier = verifier
        self.llm = llm
        self.gate = gate
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="summary")
        self._closed = threading.Event()
        self._current: Cancellable | None = None
        gate.on_foreground(self.interrupt)

    def interrupt(self) -> None:
        """Cancel the in-flight summary request (a question needs the model). It restarts once the question is done."""
        if current := self._current:
            current.cancel()

    def enqueue(self, doc_id: str) -> None:
        self.library.set_summary_status(doc_id, "pending")
        self._submit(doc_id)

    def reconcile(self) -> None:
        """Resume summaries that were pending or interrupted (e.g. documents indexed while the server was off)."""
        for doc in self.library.documents_needing_summary():
            if doc.summary_status == "running":  # interrupted by a shutdown
                self.library.set_summary_status(doc.id, "pending")
            self._submit(doc.id)

    def wait(self) -> None:
        self._executor.submit(lambda: None).result()

    def shutdown(self) -> None:
        self._closed.set()
        self.interrupt()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _submit(self, doc_id: str) -> None:
        if not self._closed.is_set():
            self._executor.submit(self._run, doc_id)

    def select_excerpts(self, doc: Document) -> list[Chunk]:
        chunks = {c.id: c for c in self.library.first_chunks(doc.id, OPENING_CHUNKS)}
        for aspect in ASPECTS:
            self.gate.wait_idle()
            # No relevance floor: a summary needs the best passages for each aspect even if they're a loose match
            for p in self.retriever.retrieve(aspect, [doc.id], min_relevance=0.0, top_k=PER_ASPECT):
                chunks.setdefault(p.chunk.id, p.chunk)
        # Present excerpts in reading order so the model sees the document's own structure
        return sorted(chunks.values(), key=lambda c: c.idx)[: self.settings.summary_excerpts]

    def summarize(self, doc: Document) -> tuple[str, list[Source], list[str]]:
        excerpts = self.select_excerpts(doc)
        sources = [
            Source(
                n=i, kind="document", title=doc.title, text=c.text, doc_id=doc.id, filename=doc.filename, page=c.page
            )
            for i, c in enumerate(excerpts, start=1)
        ]
        raw = self._generate(doc, build_summary_messages(doc.title, sources))
        text, _, _ = normalize_citations(drop_spurious_not_covered(raw), len(sources))
        if not text:
            raise LLMError("The model returned an empty summary.")
        flagged: list[str] = []
        if self.verifier:
            # The model often skips citations in summaries; cite each sentence from the excerpt that entails it
            pause = self.gate.wait_idle  # verification is CPU-heavy: step aside while a question is answered
            text, flagged = attribute_citations(text, sources, self.reranker, self.verifier, pause)
            flagged += verify_claims(text, sources, self.reranker, self.verifier, pause)
        return text, sources, flagged

    def _generate(self, doc: Document, messages: list[dict[str, str]]) -> str:
        """Run the model, abandoning and restarting the summary whenever a question needs the GPU."""
        while True:
            self.gate.wait_idle()
            self._current = cancel = Cancellable()
            if self.gate.busy:  # a question started between wait_idle() and registering the handle
                cancel.cancel()
            try:
                return "".join(self.llm.stream_chat(messages, cancel=cancel))
            except LLMCancelled:
                log.info("Paused summary of %s for a question; will restart it", doc.filename)
            finally:
                self._current = None

    def _run(self, doc_id: str) -> None:
        doc = self.library.get_document(doc_id)
        if not doc or doc.status != "ready" or self._closed.is_set():
            return
        self.library.set_summary_status(doc_id, "running")
        try:
            text, sources, flagged = self.summarize(doc)
        except LLMUnavailable as e:
            # Not the document's fault: keep it pending and try again shortly (and on the next startup)
            self.library.set_summary_status(doc_id, "pending", f"Waiting for the local model: {e}")
            timer = threading.Timer(RETRY_WHEN_OLLAMA_DOWN_S, self._submit, [doc_id])
            timer.daemon = True
            timer.start()
            return
        except LLMError as e:
            self.library.set_summary_status(doc_id, "failed", str(e))
            return
        except Exception as e:
            log.exception("Summary failed for %s", doc.filename)
            self.library.set_summary_status(doc_id, "failed", f"Unexpected error: {e}")
            return
        if self.library.get_document(doc_id):  # may have been deleted meanwhile
            self.library.save_summary(doc_id, text, [asdict(s) for s in sources], flagged)
            log.info("Summarized %s (%d flagged sentences)", doc.filename, len(flagged))
