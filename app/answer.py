"""Grounded question answering.

Safeguards against hallucination, in order:
1. Evidence gate — if retrieval finds no passage above the relevance threshold, reply "not found" without calling
   the LLM.
2. Constrained prompt — the model may only use the numbered sources and must cite them.
3. Citation validation — citations to sources that don't exist are stripped and reported.
4. Claim check — an NLI model tests whether each cited sentence is entailed by the passages it cites;
   sentences that aren't are flagged (this also catches claims that contradict the source). Factual sentences the
   model left uncited get the citation of the source that entails them, or are flagged if none does.
5. Grounding label — answers with no citations are marked unverified in the UI, with the sources always shown.
"""

import logging
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime

from app.chunking import SENTENCE_BREAK, sentences
from app.config import Settings
from app.db import Library
from app.library import build_catalog, is_library_question, is_listing_question, list_documents_answer, parse_time_scope
from app.llm import LLMError, LLMGate, OllamaLLM
from app.ml import ClaimVerifier, Reranker
from app.retrieval import Passage, Retriever
from app.websearch import WebResult, WebSearchError, web_search

log = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find this in your documents."
NO_EVIDENCE = "I couldn't find anything relevant to this in your documents, so I won't guess."

# A cited sentence is flagged when no window of its cited sources entails it with at least this probability
MIN_ENTAILMENT = 0.5
# Sources are split into windows of this many sentences (NLI is accurate on short premises, poor on long ones)
PREMISE_SENTENCES = 3
# Only the most relevant windows (by the fast reranker) go through the slower NLI model
PREMISES_PER_CLAIM = 4
# NLI can only judge propositions. Short bullet fragments ("Non-human studies excluded") are left unchecked
# rather than wrongly flagged; prose sentences are always checked.
MIN_LIST_ITEM_WORDS = 12
MIN_CLAIM_WORDS = 4
_LIST_MARKER = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
# Framing like "The review concluded that ..." isn't itself in the source and makes NLI reject true claims
_ATTRIBUTION = re.compile(
    r"^(?:(?:additionally|furthermore|moreover|however|also|in addition|in contrast|overall|specifically|finally),\s*)?"
    r"(?:(?:according to|based on|as (?:stated|noted|described|reported) in)\s+[^,]{1,80},\s*"
    r"|(?:the|this|these)\s+(?:\w+\s+){0,2}?(?:review|study|studies|paper|article|authors?|document|source|sources|text|"
    r"findings|results|report|ordinance|book|work|project|system|approach|method)\s+(?:\w+\s+)?"
    r"(?:concluded?|finds?|found|reports?|reported|states?|stated|shows?|showed|suggests?|suggested|notes?|noted|"
    r"indicates?|indicated|mentions?|mentioned|explains?|explained|describes?|described|argues?|argued|"
    r"highlights?|highlighted|says?|said|involves?|involved)\s+(?:that\s+)?)",
    re.I,
)
STRONG_EVIDENCE = 0.5
MODERATE_EVIDENCE = 0.2
# Rough chars-per-token for budgeting the prompt against the model's context window
CHARS_PER_TOKEN = 3.5

SYSTEM_PROMPT = """You are a careful research assistant. You answer questions using ONLY the numbered sources \
provided in the user's message. The sources are excerpts from the user's own documents{web_note}.

Rules:
1. Base every statement strictly on the sources. Never add facts from your own knowledge and never guess.
2. End each sentence that uses a source with its citation in square brackets, like [1] or [2][3]. \
Only cite numbers that appear in the sources. Never use a citation as a word (don't write "According to [1]").
3. If the sources do not contain the answer, reply with exactly: "{not_found}"
4. If the sources only partly answer the question, answer that part and say clearly what the sources don't cover.
5. Copy numbers, names, and results exactly as they appear in the sources.
6. Be clear and concise. Use short paragraphs or bullet points where helpful.

Example of the expected style:
Sources:
[1] Training details — page 4
We trained the network for 20 epochs with the Adam optimizer. The learning rate was 0.001.
[2] Results — page 6
The final model reached 91.2% accuracy on the test set.
Question: How was the model trained and how well did it do?
Answer: The network was trained for 20 epochs using the Adam optimizer with a learning rate of 0.001 [1]. \
It reached 91.2% accuracy on the test set [2]."""
# (The worked example measurably improves small models: without it qwen2.5:3b overlooked the top source,
# echoed the sources back, and wrote "According to [3]".)

WEB_NOTE = (
    ", plus sources marked (web) which come from an internet search. Web sources are less reliable: "
    "prefer the user's documents when they disagree"
)

_CITATION = re.compile(r"\[\s*(?:sources?\s*:?\s*)?(\d+(?:\s*(?:,|;|-|–|and)\s*\d+)*)\s*\]", re.I)
_SENTENCE = re.compile(rf"{SENTENCE_BREAK.pattern}|\n+")


@dataclass(frozen=True)
class Source:
    n: int
    kind: str  # "document" | "web" | "library" (the catalog of all documents)
    title: str
    text: str
    doc_id: str | None = None
    filename: str | None = None
    page: int | None = None
    relevance: float | None = None
    url: str | None = None


@dataclass(frozen=True)
class HistoryTurn:
    role: str
    content: str


# --- pure helpers (unit-tested) -------------------------------------------


def _expand(spec: str) -> list[int]:
    nums: list[int] = []
    for part in re.split(r"\s*(?:,|;|and)\s*", spec):
        bounds = re.split(r"\s*[-–]\s*", part)
        if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
            lo, hi = int(bounds[0]), int(bounds[1])
            if 0 < hi - lo <= 10:
                nums.extend(range(lo, hi + 1))
                continue
        nums.extend(int(b) for b in bounds if b.isdigit())
    return nums


def normalize_citations(text: str, num_sources: int) -> tuple[str, list[int], list[int]]:
    """Rewrite citations to the canonical ``[n]`` form, dropping numbers with no matching source.

    Returns (text, cited source numbers in first-use order, invalid numbers that were removed).
    """
    used: list[int] = []
    invalid: list[int] = []

    def repl(m: re.Match) -> str:
        valid = []
        for n in _expand(m.group(1)):
            if 1 <= n <= num_sources:
                valid.append(n)
                if n not in used:
                    used.append(n)
            elif n not in invalid:
                invalid.append(n)
        return "".join(f"[{n}]" for n in dict.fromkeys(valid))

    cleaned = _CITATION.sub(repl, text)
    cleaned = re.sub(r"\](?:[ \t]*,?[ \t]*)\[(?=\d+\])", "][", cleaned)  # "[1] [2]" / "[1], [2]" → "[1][2]"
    # Citations on a line of their own, or after the full stop, belong to the preceding sentence:
    # "x.\n[1][2]" → "x [1][2]."
    cleaned = re.sub(r"\s*\n[ \t]*((?:\[\d+\])+)[ \t]*(?=\n|$)", r" \1", cleaned)
    cleaned = re.sub(r"([.!?])[ \t]+((?:\[\d+\])+)[ \t]*(?=\n|$)", r" \2\1", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # tidy spaces left before punctuation
    return cleaned.strip(), used, invalid


def strip_citations(text: str) -> str:
    return re.sub(r"\s*\[\d+\]", "", text)


def is_not_found(answer: str) -> bool:
    a = answer.lower()
    return a.startswith(NOT_FOUND.lower()[:30]) or (
        len(a) < 200 and any(p in a for p in ("couldn't find", "could not find", "do not contain", "don't contain"))
    )


def evidence_level(passages: Sequence[Passage]) -> str:
    if not passages:
        return "none"
    top = passages[0].relevance
    return "strong" if top >= STRONG_EVIDENCE else "moderate" if top >= MODERATE_EVIDENCE else "weak"


def format_source(src: Source) -> str:
    if src.kind == "web":
        header = f"[{src.n}] (web) {src.title} — {src.url}"
    elif src.kind == "library":
        header = f"[{src.n}] {src.title}"
    else:
        header = f"[{src.n}] {src.title}" + (f" — page {src.page}" if src.page else "")
    return f"{header}\n{src.text}"


def build_messages(
    question: str, sources: Sequence[Source], history: Sequence[HistoryTurn], settings: Settings
) -> list[dict[str, str]]:
    has_web = any(s.kind == "web" for s in sources)
    system = SYSTEM_PROMPT.format(web_note=WEB_NOTE if has_web else "", not_found=NOT_FOUND)

    budget = (
        int((settings.llm_num_ctx - settings.llm_max_answer_tokens) * CHARS_PER_TOKEN)
        - len(system)
        - len(question)
        - 200
    )
    blocks: list[str] = []
    used = 0
    for src in sources:  # sources arrive best-first, so the least relevant are dropped if over budget
        block = format_source(src)
        if used + len(block) > min(budget, settings.max_context_chars) and blocks:
            break
        blocks.append(block)
        used += len(block) + 2

    turns: list[dict[str, str]] = []
    remaining = budget - used
    for turn in reversed(history[-settings.history_turns * 2 :] if settings.history_turns else []):
        # Old answers cite old source numbers; strip them so the model can't reuse stale citations
        content = strip_citations(turn.content)[:1500]
        if len(content) > remaining:
            break
        turns.insert(0, {"role": turn.role, "content": content})
        remaining -= len(content)

    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, *turns, {"role": "user", "content": user}]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def claim_for_verification(sentence: str) -> str:
    """The factual core of an answer sentence: no citations, list marker, or attribution framing."""
    claim = strip_citations(_LIST_MARKER.sub("", sentence)).strip()
    core = _ATTRIBUTION.sub("", claim, count=1)
    return core[:1].upper() + core[1:] if core else claim


def premise_windows(text: str, size: int = PREMISE_SENTENCES) -> list[str]:
    sents = sentences(text)
    return [" ".join(sents[i : i + size]) for i in range(max(len(sents) - size + 1, 1))]


_CITED = re.compile(r"\[(\d+)\]")
_LINE_PREFIX = re.compile(r"^(\s*(?:(?:[-*•]|\d+[.)])\s+)?)(.*)$", re.S)


def is_checkable(claim: str, is_list_item: bool) -> bool:
    n_words = len(claim.split())
    if n_words < MIN_CLAIM_WORDS or (is_list_item and n_words < MIN_LIST_ITEM_WORDS):
        return False
    return not claim.lower().startswith(("not covered", NOT_FOUND.lower()[:20]))


def best_support(
    claim: str, sources: Sequence[Source], reranker: Reranker, verifier: ClaimVerifier
) -> tuple[int | None, float]:
    """(source number, entailment probability) of the source window that best supports ``claim``."""
    windows = [(src.n, w) for src in sources for w in premise_windows(src.text)]
    if not windows:
        return None, 0.0
    relevance = reranker.score(claim, [w for _, w in windows])
    by_relevance = sorted(zip(relevance, windows, strict=True), key=lambda x: x[0], reverse=True)
    ranked = [win for _, win in by_relevance[:PREMISES_PER_CLAIM]]
    premises = [w for _, w in ranked]
    if len(ranked) > 1:
        # Synthesis sentences ("two judges screened ... leaving 204 articles") often combine two passages
        premises.append(f"{ranked[0][1]} {ranked[1][1]}")
    entail = verifier.entailment([(p, claim) for p in premises])
    best = max(range(len(entail)), key=lambda i: entail[i])
    n = ranked[best][0] if best < len(ranked) else ranked[0][0]  # the joined pair is attributed to the top window
    return n, entail[best]


def verify_claims(
    text: str,
    sources: Sequence[Source],
    reranker: Reranker,
    verifier: ClaimVerifier,
    pause: Callable[[], None] | None = None,
) -> list[str]:
    """Sentences whose cited sources don't entail them (see the module docstring, safeguard 4).

    ``pause`` is called before each check, letting background callers yield the CPU to interactive questions.
    """
    by_n = {s.n: s for s in sources}
    flagged = []
    for sentence in split_sentences(text):
        if pause:
            pause()
        cited = [int(n) for n in _CITED.findall(sentence)]
        is_list_item = bool(_LIST_MARKER.match(sentence))
        sentence = _LIST_MARKER.sub("", sentence)
        claim = claim_for_verification(sentence)
        if not cited or not is_checkable(claim, is_list_item):
            continue
        _, support = best_support(claim, [by_n[n] for n in dict.fromkeys(cited) if n in by_n], reranker, verifier)
        if support < MIN_ENTAILMENT:
            # Without the list marker, so the UI can find and highlight it inside a rendered list item
            flagged.append(sentence)
    return flagged


def _with_citation(sentence: str, n: int) -> str:
    m = re.match(r"^(.*?)([.!?:;]*)(\s*)$", sentence, re.S)
    return f"{m.group(1)} [{n}]{m.group(2)}{m.group(3)}"


def attribute_citations(
    text: str,
    sources: Sequence[Source],
    reranker: Reranker,
    verifier: ClaimVerifier,
    pause: Callable[[], None] | None = None,
) -> tuple[str, list[str]]:
    """Cite factual sentences the model left uncited, using the source that entails them.

    Returns the updated text and the uncited sentences that no source supports (to be flagged).
    """
    unsupported: list[str] = []
    lines = []
    for line in text.split("\n"):
        prefix, body = _LINE_PREFIX.match(line).groups()
        if not body.strip() or body.lstrip().startswith("#"):
            lines.append(line)
            continue
        parts = []
        for sentence in SENTENCE_BREAK.split(body):
            claim = claim_for_verification(sentence)
            checkable = is_checkable(claim, bool(prefix.strip()))
            # Short list items ("92.4% accuracy") can't be reliably flagged, but can be cited when a source entails them
            short_item = bool(prefix.strip()) and len(claim.split()) >= MIN_CLAIM_WORDS
            if _CITED.search(sentence) or not (checkable or short_item):
                parts.append(sentence)
                continue
            if pause:
                pause()
            n, support = best_support(claim, sources, reranker, verifier)
            if n is not None and support >= MIN_ENTAILMENT:
                sentence = _with_citation(sentence, n)
            elif checkable:
                unsupported.append(sentence)
            parts.append(sentence)
        lines.append(prefix + " ".join(parts))
    return "\n".join(lines), unsupported


def flagged_warning(flagged: Sequence[str]) -> str:
    n = len(flagged)
    return (
        f"{n} sentence{' is' if n == 1 else 's are'} not clearly stated in the cited source "
        f"(highlighted). Check {'it' if n == 1 else 'them'}."
    )


def passage_source(n: int, p: Passage) -> Source:
    return Source(
        n=n,
        kind="document",
        title=p.chunk.title,
        text=p.chunk.text,
        doc_id=p.chunk.doc_id,
        filename=p.chunk.filename,
        page=p.chunk.page,
        relevance=round(p.relevance, 3),
    )


# --- service ----------------------------------------------------------------


class AnswerService:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        reranker: Reranker,
        verifier: ClaimVerifier | None,
        llm: OllamaLLM,
        library: Library,
        gate: LLMGate,
        search_web=web_search,
        clock=lambda: datetime.now().astimezone(),
    ):
        self.settings = settings
        self.retriever = retriever
        self.reranker = reranker
        self.verifier = verifier
        self.llm = llm
        self.library = library
        self.gate = gate
        self.search_web = search_web
        self.clock = clock

    def retrieve(self, question: str, history: Sequence[HistoryTurn], doc_ids: Sequence[str] | None) -> list[Passage]:
        passages = self.retriever.retrieve(question, doc_ids)
        # Follow-ups ("what about its limitations?") only make sense with the previous question, so also search
        # with both combined and keep whichever passages score best.
        prev = next((t.content for t in reversed(history) if t.role == "user"), None)
        if prev:
            combined = f"{prev}\n{question}"
            best = {p.chunk.id: p for p in passages}
            for p in self.retriever.retrieve(combined, doc_ids, rerank_query=combined):
                if p.chunk.id not in best or p.relevance > best[p.chunk.id].relevance:
                    best[p.chunk.id] = p
            passages = sorted(best.values(), key=lambda p: p.relevance, reverse=True)[: self.settings.top_k]
        # Comparing a few documents: make sure each one is represented, not just the one that ranks best
        if doc_ids and 2 <= len(doc_ids) <= 5:
            present = {p.chunk.doc_id for p in passages}
            for doc_id in doc_ids:
                if doc_id not in present:
                    passages += self.retriever.retrieve(question, [doc_id], top_k=1)
        return passages

    def answer(
        self,
        question: str,
        history: Sequence[HistoryTurn] = (),
        doc_ids: Sequence[str] | None = None,
        use_web: bool = False,
    ) -> Iterator[dict]:
        """Yield answer events: ``sources``, then ``token``s, then ``done`` (or ``error``)."""
        warnings: list[str] = []
        now = self.clock()
        scope_note = None

        # "papers I uploaded yesterday" → only search documents added in that window
        scope = parse_time_scope(question, now)
        if scope:
            in_scope = [d.id for d in self.library.documents_added_between(*scope.utc_bounds())]
            if doc_ids:
                in_scope = [i for i in in_scope if i in doc_ids]
            if not in_scope:
                yield {"type": "sources", "sources": []}
                among = " among those selected" if doc_ids else ""
                answer = f"No documents{among} were added to your library {scope.label}."
                yield self._done(answer, "no_evidence", "none", [], [], warnings, f"Added {scope.label}: none")
                return
            doc_ids = in_scope
            scope_note = f"Added {scope.label}: {len(in_scope)} document{'s' if len(in_scope) > 1 else ''}"

        passages = self.retrieve(question, history, doc_ids)

        # Questions about the collection itself get the catalog (titles, upload dates, summaries) as a source
        catalog: list[Source] = []
        if scope or is_library_question(question):
            ready = self.library.documents_with_status("ready")
            listed = [d for d in ready if d.id in doc_ids] if doc_ids else ready
            text = build_catalog(listed, now, total=len(ready), scope=scope)
            catalog = [Source(n=1, kind="library", title="Your library catalog", text=text)]
            # "What did I upload today?" is a database lookup: answer it exactly, without the LLM
            if is_listing_question(question):
                yield {"type": "sources", "sources": [asdict(catalog[0])]}
                answer = list_documents_answer(listed, now, scope, selected=bool(doc_ids) and not scope)
                yield self._done(answer, "cited", "none", [1], [], warnings, scope_note)
                return

        web: list[WebResult] = []
        if use_web:
            try:
                web = self.search_web(question, self.settings.web_search_results)
            except WebSearchError as e:
                log.warning("Web search failed: %s", e)
                warnings.append("Web search failed, so only your documents were used.")

        sources = catalog + [passage_source(len(catalog) + i, p) for i, p in enumerate(passages, start=1)]
        sources += [
            Source(n=len(sources) + i, kind="web", title=w.title or w.url, text=w.snippet, url=w.url)
            for i, w in enumerate(web, start=1)
        ]
        yield {"type": "sources", "sources": [asdict(s) for s in sources]}

        evidence = evidence_level(passages)
        if not sources:
            yield self._done(NO_EVIDENCE, "no_evidence", evidence, [], [], warnings, scope_note)
            return

        messages = build_messages(question, sources, history, self.settings)
        parts: list[str] = []
        try:
            with self.gate.foreground():  # background summaries pause while you're waiting for an answer
                for token in self.llm.stream_chat(messages):
                    parts.append(token)
                    yield {"type": "token", "text": token}
        except LLMError as e:
            yield {"type": "error", "message": str(e)}
            return

        text, used, invalid = normalize_citations("".join(parts), len(sources))
        unsupported: list[str] = []
        if self.verifier and text and not is_not_found(text):
            text, unsupported = attribute_citations(text, sources, self.reranker, self.verifier)
            _, used, _ = normalize_citations(text, len(sources))
        if invalid:
            warnings.append(f"Removed citation(s) to non-existent source(s): {', '.join(map(str, invalid))}.")

        if not text:
            yield {"type": "error", "message": "The model returned an empty answer. Please try again."}
            return
        if is_not_found(text):
            grounding = "not_found"
            if evidence in ("strong", "moderate"):
                # Small models sometimes miss an answer that is in the passages; don't let "not found" hide that
                warnings.append(
                    "The model says this isn't in your documents, but closely matching passages were found. "
                    "Check the sources below."
                )
        elif used:
            grounding = "cited"
        else:
            grounding = "uncited"
            warnings.append(
                "This answer has no citations, so it can't be traced to your sources. Check it against them."
            )

        flagged = list(unsupported) if grounding == "cited" else []
        if grounding == "cited" and self.verifier:
            flagged += verify_claims(text, sources, self.reranker, self.verifier)
        if flagged:
            warnings.append(flagged_warning(flagged))
        yield self._done(text, grounding, evidence, used, flagged, warnings, scope_note)

    @staticmethod
    def _done(answer, grounding, evidence, used, flagged, warnings, scope=None) -> dict:
        return {
            "type": "done",
            "answer": answer,
            "grounding": grounding,
            "evidence": evidence,
            "cited_sources": used,
            "flagged_sentences": flagged,
            "warnings": warnings,
            "scope": scope,
        }
