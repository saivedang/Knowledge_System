import pytest

from app.chunking import split_text
from app.extract import ExtractionError, clean_text, extract
from tests.conftest import make_pdf


def test_chunks_respect_size_and_keep_all_sentences():
    sentences = [f"Sentence number {i} talks about topic {i}." for i in range(60)]
    chunks = split_text(" ".join(sentences), size=200, overlap=50)
    assert all(len(c) <= 200 for c in chunks)
    joined = " ".join(chunks)
    assert all(s in joined for s in sentences)


def test_chunks_overlap_carries_context_forward():
    text = " ".join(f"Fact {i} is here." for i in range(40))
    chunks = split_text(text, size=100, overlap=40)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.split(". ")[-1].rstrip(".") in nxt


def test_overlong_sentence_is_hard_wrapped():
    chunks = split_text("word " * 500, size=100, overlap=10)
    assert all(len(c) <= 100 for c in chunks)


def test_empty_text_and_bad_overlap():
    assert split_text("   ") == []
    with pytest.raises(ValueError):
        split_text("x", size=100, overlap=100)


def test_clean_text_rejoins_hyphenated_words():
    assert clean_text("inter-\nnational\x00") == "international"


def test_pdf_pages_are_numbered(tmp_path):
    pdf = make_pdf(tmp_path / "p.pdf", ["First page about cats.", "", "Third page about dogs."])
    result = extract(pdf)
    assert result.num_pages == 3
    assert [(p.number, p.text) for p in result.pages] == [(1, "First page about cats."), (3, "Third page about dogs.")]


def test_pdf_without_text_is_rejected_as_scanned(tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", ["", ""])
    with pytest.raises(ExtractionError, match="scanned"):
        extract(pdf)


def test_corrupt_pdf_is_rejected(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ExtractionError):
        extract(bad)


@pytest.mark.parametrize(
    "raw",
    ["Café notes – résumé".encode("cp1252"), "Café notes – résumé".encode("utf-16"), "﻿Café notes – résumé".encode()],
)
def test_text_encodings(tmp_path, raw):
    f = tmp_path / "n.txt"
    f.write_bytes(raw)
    assert extract(f).pages[0].text == "Café notes – résumé"


def test_sentences_respect_abbreviations():
    from app.chunking import sentences

    text = "Results are shown in Fig. 3 and by Smith et al. in detail. Max duration for B. Arch. is 7 years. Next one."
    assert sentences(text) == [
        "Results are shown in Fig. 3 and by Smith et al. in detail.",
        "Max duration for B. Arch. is 7 years.",
        "Next one.",
    ]


def test_markdown_title_from_first_heading(tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("Intro line\n\n# Lab notes: starters\n\nBody text here.\n\n## Later section\n")
    assert extract(f).title == "Lab notes: starters"
