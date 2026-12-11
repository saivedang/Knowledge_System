"""Awareness of the library as a whole: when documents were added, and questions about the collection itself.

Everything ever uploaded stays in the database and every question searches all of it. This module adds:
- time scoping: "the papers I uploaded yesterday" restricts the search to documents added in that window;
- a library catalog (titles, upload dates, summaries) given to the model as a citable source when a question is
  about the collection ("what did I add this week?") rather than about document contents.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.db import Document

MAX_CATALOG_DOCS = 40
CATALOG_OVERVIEW_CHARS = 300

_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fourteen": 14,
    "thirty": 30,
}
_NUM = r"(\d+|" + "|".join(_NUMBER_WORDS) + r")"

# A time phrase only scopes the search when the question is about uploads/documents, not e.g. events in a novel
_SCOPE_CONTEXT = re.compile(
    r"\b(upload\w*|add(?:ed)?|import\w*|documents?|papers?|files?|pdfs?|articles?|docs)\b", re.I
)

_LIBRARY_QUESTION = [
    re.compile(r"\b(my|the|this|whole|entire)\s+(library|collection)\b", re.I),
    re.compile(
        r"\b(what|which|how many|list|show|name|tell me)\b.{0,40}"
        r"\b(documents?|papers?|files?|pdfs?|books?|articles?|uploads?|docs)\b"
        r".{0,40}\b(do i have|have i|did i|i have|i've|i had|are (?:there|in|stored)|uploaded|added|stored|imported)\b",
        re.I,
    ),
    re.compile(r"\b(what|which)\b.{0,30}\b(did|have) i\s+(upload|add|import)", re.I),
]


@dataclass(frozen=True)
class TimeScope:
    label: str  # human phrase, e.g. "yesterday"
    start: datetime  # timezone-aware, inclusive
    end: datetime  # timezone-aware, exclusive

    def utc_bounds(self) -> tuple[str, str]:
        return tuple(t.astimezone(UTC).isoformat(timespec="seconds") for t in (self.start, self.end))


def _number(token: str) -> int:
    return int(token) if token.isdigit() else _NUMBER_WORDS[token]


def parse_time_scope(question: str, now: datetime) -> TimeScope | None:
    """Recognise upload-time phrases. ``now`` must be timezone-aware local time."""
    q = question.lower()
    if not _SCOPE_CONTEXT.search(q):
        return None
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    day = timedelta(days=1)

    if re.search(r"\b(today|this morning|this afternoon|this evening|tonight)\b", q):
        return TimeScope("today", today, today + day)
    if re.search(r"\byesterday\b", q):
        return TimeScope("yesterday", today - day, today)
    if m := re.search(rf"\b{_NUM} days? ago\b", q):
        n = _number(m.group(1))
        return TimeScope(f"{n} day{'s' if n > 1 else ''} ago", today - n * day, today - (n - 1) * day)
    if m := re.search(rf"\b(?:last|past|previous)\s+{_NUM}\s+days\b", q):
        n = _number(m.group(1))
        return TimeScope(f"in the last {n} days", today - (n - 1) * day, today + day)
    week_start = today - today.weekday() * day
    if re.search(r"\bthis week\b", q):
        return TimeScope("this week", week_start, today + day)
    if re.search(r"\blast week\b", q):
        return TimeScope("last week", week_start - 7 * day, week_start)
    if re.search(r"\bthis month\b", q):
        return TimeScope("this month", today.replace(day=1), today + day)
    if m := re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", q):
        try:
            start = today.replace(year=int(m.group(1)), month=int(m.group(2)), day=int(m.group(3)))
        except ValueError:
            return None
        return TimeScope(f"on {start:%d %B %Y}", start, start + day)
    return None


def is_library_question(question: str) -> bool:
    return any(p.search(question) for p in _LIBRARY_QUESTION)


# Words that make up "what did I upload today"-style questions; anything else means the question is about content
_LISTING_VOCAB = set(
    [
        "what",
        "which",
        "how",
        "many",
        "list",
        "show",
        "name",
        "tell",
        "me",
        "give",
        "all",
        "the",
        "a",
        "an",
        "my",
        "i",
        "me",
        "do",
        "did",
        "have",
        "has",
        "had",
        "are",
        "is",
        "was",
        "were",
        "there",
        "in",
        "of",
        "on",
        "from",
        "to",
        "that",
        "this",
        "these",
        "those",
        "any",
        "documents",
        "document",
        "papers",
        "paper",
        "files",
        "file",
        "pdfs",
        "pdf",
        "books",
        "book",
        "articles",
        "article",
        "uploads",
        "upload",
        "uploaded",
        "added",
        "add",
        "imported",
        "import",
        "stored",
        "library",
        "collection",
        "docs",
        "doc",
        "ve",
        "today",
        "yesterday",
        "ago",
        "days",
        "day",
        "last",
        "past",
        "previous",
        "week",
        "month",
        "so",
        "far",
        "currently",
        "right",
        "now",
        "ever",
        "recently",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "please",
    ]
)


def is_listing_question(question: str) -> bool:
    """A pure "which documents" question (answerable exactly from the database), as opposed to one about content."""
    words = re.findall(r"[a-z]+", question.lower().replace("'", ""))
    return bool(words) and all(w in _LISTING_VOCAB or w.isdigit() for w in words)


def list_documents_answer(docs: Sequence[Document], now: datetime, scope: TimeScope | None, selected: bool) -> str:
    """Exact, LLM-free answer listing documents, each line citing the catalog [1]."""
    where = f"added {scope.label}" if scope else "selected" if selected else "in your library"
    if not docs:
        return f"There are no documents {where}."
    head = f"There {'is' if len(docs) == 1 else 'are'} {len(docs)} document{'s' if len(docs) != 1 else ''} {where}:"
    lines = [head]
    for d in sorted(docs, key=lambda d: d.created_at, reverse=True):
        pages = f"{d.num_pages} pages, " if d.num_pages else ""
        lines.append(f"- **{d.title}** ({pages}added {describe_added(d.created_at, now)}) [1]")
    return "\n".join(lines)


def describe_added(created_at: str, now: datetime) -> str:
    added = datetime.fromisoformat(created_at).astimezone(now.tzinfo)
    days = (now.date() - added.date()).days
    if days == 0:
        return f"today at {added:%H:%M}"
    if days == 1:
        return f"yesterday at {added:%H:%M}"
    if 1 < days < 7:
        return f"{days} days ago, on {added:%A %d %B}"
    return f"on {added:%d %B %Y}"


def summary_overview(summary: str | None, flagged: Sequence[str] = ()) -> str | None:
    """The verified sentences of a summary's Overview section, without citations, trimmed for the catalog.

    Sentences the claim verifier flagged are left out, so an unsupported summary statement can't resurface later as
    "fact" in answers about the library.
    """
    if not summary:
        return None
    m = re.search(r"#+\s*Overview\s*\n(.*?)(?=\n#+\s|\Z)", summary, re.S | re.I)
    text = m.group(1) if m else summary
    for sentence in flagged:
        text = text.replace(sentence, "")
    text = re.sub(r"\s*\[\d+\]", "", text)
    text = " ".join(text.split())
    if len(text) > CATALOG_OVERVIEW_CHARS:
        text = text[:CATALOG_OVERVIEW_CHARS].rsplit(" ", 1)[0] + "…"
    return text or None


def build_catalog(docs: Sequence[Document], now: datetime, total: int, scope: TimeScope | None = None) -> str:
    """A plain-sentence description of the library (sentences, so the claim verifier can check citations to it)."""
    newest = sorted(docs, key=lambda d: d.created_at, reverse=True)[:MAX_CATALOG_DOCS]
    lines = [f"Today is {now:%A %d %B %Y}. The library contains {total} document{'s' if total != 1 else ''}."]
    if scope:
        lines.append(f"{len(docs)} of them were added {scope.label}.")
    if len(docs) > len(newest):
        lines.append(f"The {len(newest)} most recently added are listed below.")
    for d in newest:
        pages = f", {d.num_pages} pages" if d.num_pages else ""
        line = f'"{d.title}" (file {d.filename}{pages}) was added {describe_added(d.created_at, now)}.'
        if overview := summary_overview(d.summary, json.loads(d.summary_flagged or "[]")):
            line += f" Overview of {d.title}: {overview}"
        lines.append(line)
    return "\n".join(lines)
