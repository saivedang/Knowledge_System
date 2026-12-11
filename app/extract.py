"""Text extraction from supported file types, preserving page numbers where the format has them."""

import re
from dataclasses import dataclass
from pathlib import Path


class ExtractionError(Exception):
    """The file can't be turned into usable text. The message is shown to the user."""


@dataclass(frozen=True)
class Page:
    number: int | None  # 1-based; None for formats without pages
    text: str


@dataclass(frozen=True)
class Extracted:
    pages: list[Page]
    num_pages: int | None
    title: str | None


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_JUNK_TITLES = re.compile(r"^(microsoft word|untitled|document\d*|slide \d+|\W*$)", re.I)


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # re-join words hyphenated across line breaks
    return text.strip()


def extract(path: Path) -> Extracted:
    ext = path.suffix.lower()
    if ext == ".pdf":
        result = _extract_pdf(path)
    elif ext in (".txt", ".md"):
        text = clean_text(_read_text(path))
        heading = re.search(r"^#\s+(.+)$", text, re.M) if ext == ".md" else None
        result = Extracted([Page(None, text)], None, heading.group(1).strip() if heading else None)
    elif ext == ".docx":
        result = _extract_docx(path)
    else:
        raise ExtractionError(f"Unsupported file type: {ext}")

    pages = [p for p in result.pages if p.text]
    # A PDF with only a few stray characters is almost certainly scanned images (page numbers, a stamp...)
    if sum(len(p.text) for p in pages) < (20 if ext == ".pdf" else 1):
        hint = " It may be a scanned PDF (OCR is not supported)." if ext == ".pdf" else ""
        raise ExtractionError("No extractable text found in this file." + hint)
    return Extracted(pages, result.num_pages, result.title)


def _extract_pdf(path: Path) -> Extracted:
    import pymupdf

    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise ExtractionError(f"Could not open PDF: {e}") from e
    with doc:
        if doc.needs_pass:
            raise ExtractionError("This PDF is password protected.")
        pages = []
        for i, page in enumerate(doc):
            # Text blocks ≈ paragraphs, in the PDF's reading order (keeps two-column papers in order)
            blocks = [b[4] for b in page.get_text("blocks") if b[6] == 0]
            pages.append(Page(i + 1, clean_text("\n\n".join(blocks))))
        title = (doc.metadata or {}).get("title") or ""
        title = " ".join(title.split())
        if len(title) < 6 or _JUNK_TITLES.match(title):
            title = None
        return Extracted(pages, doc.page_count, title)


def _extract_docx(path: Path) -> Extracted:
    import docx2txt

    try:
        text = docx2txt.process(str(path))
    except Exception as e:
        raise ExtractionError(f"Could not read DOCX file: {e}") from e
    return Extracted([Page(None, clean_text(text or ""))], None, None)


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")
