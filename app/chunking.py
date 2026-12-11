"""Sentence-aware text chunking with overlap."""

import re

# Abbreviations common in papers that end with a period but don't end a sentence ("e.g.", "et al.", "Fig.", "B. Arch.")
_ABBREVIATIONS = [
    "e.g.",
    "i.e.",
    "et al.",
    "etc.",
    "vs.",
    "cf.",
    "Fig.",
    "Figs.",
    "Eq.",
    "Tab.",
    "No.",
    "Dr.",
    "Prof.",
    "Mr.",
    "Ms.",
    "Mrs.",
    "St.",
    "approx.",
    "resp.",
    "Vol.",
    "pp.",
    "Ch.",
    "Sec.",
]
_NOT_AFTER = "".join(f"(?<!{re.escape(a)})" for a in _ABBREVIATIONS) + r"(?<!\b[A-Z]\.)"
# Sentence boundary: terminal punctuation followed by whitespace and an uppercase/digit/quote/bracket start
_SENTENCE_END = re.compile(rf"(?<=[.!?]){_NOT_AFTER}\s+(?=[A-Z0-9\"'(\[])")
# Looser boundary for model-written text, which may start sentences with a lowercase word or a citation
SENTENCE_BREAK = re.compile(rf"(?<=[.!?]){_NOT_AFTER}\s+")


def sentences(text: str) -> list[str]:
    return [s for para in re.split(r"\n\s*\n", text) for s in _SENTENCE_END.split(" ".join(para.split())) if s]


def _units(text: str, size: int) -> list[str]:
    """Split text into sentences, hard-wrapping any sentence longer than ``size``."""
    units = []
    for sent in sentences(text):
        while len(sent) > size:
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            units.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            units.append(sent)
    return units


def split_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Pack sentences into chunks of at most ``size`` chars, carrying ~``overlap`` chars of trailing context forward."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in _units(text, size):
        if current and length + 1 + len(unit) > size:
            chunks.append(" ".join(current))
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            # Drop the carry if it would push the next chunk over the limit
            if carried + len(unit) > size:
                carry, carried = [], 0
            current, length = carry, max(carried - 1, 0)
        length += len(unit) + (1 if current else 0)
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks
