"""Library-wide memory: persistence across restarts, time-scoped questions, the catalog, and summaries."""

import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.library import build_catalog, is_library_question, parse_time_scope, summary_overview
from app.services import build_services
from tests.conftest import ingest_text

NOW = datetime(2026, 12, 11, 15, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
PAPER_A = "Graph neural networks aggregate neighbour features to classify molecules. Accuracy reached 88 percent."
PAPER_B = "Transformers use self-attention to model long range dependencies in protein sequences."


def backdate(services, doc_id, when: datetime):
    with sqlite3.connect(services.settings.db_path) as conn:
        conn.execute(
            "UPDATE documents SET created_at = ? WHERE id = ?",
            (when.astimezone(UTC).isoformat(timespec="seconds"), doc_id),
        )


def run(services, question, **kw):
    events = list(services.answers.answer(question, **kw))
    return events[0]["sources"], events[-1]


# --- pure helpers ---------------------------------------------------------


@pytest.mark.parametrize(
    "question,label,start,end",
    [
        ("What did the papers I uploaded today say?", "today", "2026-12-11", "2026-12-12"),
        ("summarise the documents I added yesterday", "yesterday", "2026-12-10", "2026-12-11"),
        ("papers uploaded 3 days ago", "3 days ago", "2026-12-08", "2026-12-09"),
        ("files from the last two days", "in the last 2 days", "2026-12-10", "2026-12-12"),
        ("which papers did I add this week", "this week", "2026-12-07", "2026-12-12"),
        ("documents I added last week", "last week", "2026-11-30", "2026-12-07"),
        ("papers uploaded on 2026-12-01", "on 01 December 2026", "2026-12-01", "2026-12-02"),
    ],
)
def test_parse_time_scope(question, label, start, end):
    scope = parse_time_scope(question, NOW)
    assert scope.label == label
    assert (scope.start.date().isoformat(), scope.end.date().isoformat()) == (start, end)


@pytest.mark.parametrize(
    "question", ["What happened yesterday in the story?", "What is attention?", "papers on 2026-13-45"]
)
def test_no_time_scope(question):
    assert parse_time_scope(question, NOW) is None


@pytest.mark.parametrize(
    "question,expected",
    [
        ("What documents do I have?", True),
        ("What did I upload yesterday?", True),
        ("Which papers did I add this week?", True),
        ("How many files are in my library?", True),
        ("Summarise my library", True),
        ("What documents mention dopamine?", False),
        ("What is self-attention?", False),
    ],
)
def test_is_library_question(question, expected):
    assert is_library_question(question) is expected


def test_summary_overview_and_catalog(services):
    doc = ingest_text(services, "gnn_paper.txt", PAPER_A)
    assert (
        summary_overview("### Overview\nA study of GNNs [1]. It works [2].\n### Approach\nx")
        == "A study of GNNs. It works."
    )
    text = build_catalog([services.library.get_document(doc.id)], datetime.now().astimezone(), total=1)
    assert "The library contains 1 document." in text
    assert '"gnn paper" (file gnn_paper.txt) was added today' in text


# --- persistence & time-scoped answers ------------------------------------


def test_documents_persist_across_restarts(settings, fakes):
    """Day 1: upload A, shut down. Day 2: upload B. Questions still reach A, and both are listed."""
    svc = build_services(settings, **fakes)
    a = ingest_text(svc, "a.txt", PAPER_A)
    svc.close()

    svc = build_services(settings, **fakes)
    b = ingest_text(svc, "b.txt", PAPER_B)
    sources, _ = run(svc, "How do graph neural networks classify molecules?")
    assert sources and sources[0]["doc_id"] == a.id
    sources, _ = run(svc, "What does self-attention model in protein sequences?")
    assert sources and sources[0]["doc_id"] == b.id
    assert {d.id for d in svc.library.list_documents()} == {a.id, b.id}
    svc.close()


def test_time_scope_restricts_search(services, fakes):
    old = ingest_text(services, "old.txt", PAPER_A)
    new = ingest_text(services, "new.txt", PAPER_B + " Graph neural networks are not used here.")
    backdate(services, old.id, datetime.now().astimezone() - timedelta(days=1))

    fakes["llm"].reply = "Graph neural networks aggregate neighbour features [2]."
    sources, done = run(services, "What did the papers I uploaded yesterday say about graph neural networks?")
    doc_sources = [s for s in sources if s["kind"] == "document"]
    assert doc_sources and {s["doc_id"] for s in doc_sources} == {old.id}
    assert sources[0]["kind"] == "library" and "1 of them were added yesterday" in sources[0]["text"]
    assert done["scope"] == "Added yesterday: 1 document"

    sources, _ = run(services, "graph neural networks in papers I added today")
    assert {s["doc_id"] for s in sources if s["kind"] == "document"} == {new.id}


def test_time_scope_with_no_documents_answers_without_llm(services, fakes):
    ingest_text(services, "a.txt", PAPER_A)
    sources, done = run(services, "What did I upload last week?")
    assert sources == [] and done["grounding"] == "no_evidence"
    assert done["answer"] == "No documents were added to your library last week."
    assert fakes["llm"].calls == []


def test_library_question_gets_catalog(services, fakes):
    ingest_text(services, "a.txt", PAPER_A)
    ingest_text(services, "b.txt", PAPER_B)
    fakes["llm"].reply = "Document a is about molecules [1]."
    sources, done = run(services, "Which documents in my library are about molecules?")
    assert sources[0]["kind"] == "library"
    assert "The library contains 2 documents." in sources[0]["text"]
    assert "Your library catalog" in fakes["llm"].calls[-1][-1]["content"]
    assert done["grounding"] == "cited"


def test_comparison_includes_every_selected_document(services, fakes):
    a = ingest_text(services, "a.txt", PAPER_A)
    b = ingest_text(services, "b.txt", PAPER_B + " Accuracy reached 91 percent on proteins.")
    fakes["reranker"].score = lambda q, texts: [0.9 if "88" in t else 0.35 for t in texts]
    sources, _ = run(services, "compare the accuracy reached", doc_ids=[a.id, b.id])
    assert {s["doc_id"] for s in sources} == {a.id, b.id}


# --- summaries ------------------------------------------------------------


SUMMARY = (
    "### Overview\nGraph neural networks aggregate neighbour features to classify molecules [1].\n"
    "### Approach\nNot covered in the excerpts.\n"
    "### Key points\n- Accuracy reached 88 percent [1]\n"
    "- Graph neural networks aggregate neighbour features to classify molecules and accuracy reached 88 percent\n"
    "### Limitations\nThe model was trained on a supercomputer in Antarctica by penguins [1]."
)


def summarizing(settings, fakes):
    settings.auto_summarize = True
    fakes["llm"].reply = lambda messages: SUMMARY if "Write the summary." in messages[-1]["content"] else "ok [1]."
    return build_services(settings, **fakes)


def test_summary_generated_after_upload_and_verified(settings, fakes):
    svc = summarizing(settings, fakes)
    doc = ingest_text(svc, "gnn.txt", PAPER_A)
    svc.summarizer.wait()
    doc = svc.library.get_document(doc.id)
    assert doc.summary_status == "ready" and doc.summary.startswith("### Overview")
    # The invented sentence is flagged; the supported ones are not
    assert doc.summary_flagged == '["The model was trained on a supercomputer in Antarctica by penguins [1]."]'
    # An uncited bullet the source supports was given its citation automatically
    assert (
        "- Graph neural networks aggregate neighbour features to classify molecules and accuracy reached 88 percent [1]"
        in doc.summary
    )
    svc.close()


def test_summary_feeds_catalog(settings, fakes):
    svc = summarizing(settings, fakes)
    ingest_text(svc, "gnn.txt", PAPER_A)
    svc.summarizer.wait()
    sources, _ = run(svc, "What documents do I have?")
    assert (
        "Overview of gnn: Graph neural networks aggregate neighbour features to classify molecules."
        in sources[0]["text"]
    )
    svc.close()


def test_pending_summaries_resume_after_restart(settings, fakes):
    svc = build_services(settings, **fakes)  # auto_summarize off: summary stays pending
    doc = ingest_text(svc, "gnn.txt", PAPER_A)
    assert svc.library.get_document(doc.id).summary_status == "pending"
    svc.close()

    svc = summarizing(settings, fakes)
    svc.summarizer.wait()
    assert svc.library.get_document(doc.id).summary_status == "ready"
    svc.close()


def test_summary_waits_when_ollama_is_down(settings, fakes):
    from app.llm import LLMUnavailable

    svc = summarizing(settings, fakes)
    fakes["llm"].reply = lambda m: (_ for _ in ()).throw(LLMUnavailable("Cannot reach Ollama"))
    doc = ingest_text(svc, "gnn.txt", PAPER_A)
    svc.summarizer.wait()
    doc = svc.library.get_document(doc.id)
    assert doc.summary_status == "pending" and "Cannot reach Ollama" in doc.summary_error
    svc.close()


def test_summary_api(client, fakes):
    services = client.app.state.services
    fakes["llm"].reply = lambda messages: SUMMARY
    doc_id = client.post("/api/documents", files={"file": ("gnn.txt", PAPER_A.encode())}).json()["document"]["id"]
    services.ingestor.wait()
    assert client.get(f"/api/documents/{doc_id}/summary").json()["status"] == "pending"

    r = client.post(f"/api/documents/{doc_id}/summary")
    assert r.status_code == 202
    services.summarizer.wait()
    body = client.get(f"/api/documents/{doc_id}/summary").json()
    assert body["status"] == "ready" and body["summary"].startswith("### Overview")
    assert "accuracy reached 88 percent [1]" in body["summary"]  # citation added by the system
    assert body["sources"][0]["doc_id"] == doc_id and body["sources"][0]["n"] == 1
    assert len(body["flagged_sentences"]) == 1
    assert client.get("/api/documents").json()[0]["summary_status"] == "ready"


def test_old_database_is_migrated(tmp_path, settings, fakes):
    """A library created before summaries existed upgrades in place without losing documents."""
    settings.ensure_dirs()
    from app.db import SCHEMA

    with sqlite3.connect(settings.db_path) as conn:
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO documents (id, filename, title, file_path, file_size, status, created_at, updated_at)"
            " VALUES ('x', 'old.pdf', 'Old', '/nope', 1, 'ready', '2026-01-01T00:00:00+00:00', '2026-01-01')"
        )
    svc = build_services(settings, **fakes)
    doc = svc.library.get_document("x")
    assert doc.title == "Old" and doc.summary_status == "pending"
    svc.close()


def test_listing_questions_answered_exactly_without_llm(services, fakes):
    a = ingest_text(services, "a.txt", PAPER_A)
    ingest_text(services, "b.txt", PAPER_B)
    backdate(services, a.id, datetime.now().astimezone() - timedelta(days=1))

    _, done = run(services, "What did I upload yesterday?")
    assert done["answer"].startswith("There is 1 document added yesterday:\n- **a** (added yesterday at ")
    _, done = run(services, "What documents do I have?")
    assert done["answer"].startswith("There are 2 documents in your library:")
    assert done["cited_sources"] == [1] and done["grounding"] == "cited"
    assert fakes["llm"].calls == []

    # A question about content goes to the model, with the catalog as context
    fakes["llm"].reply = "ok [1]."
    run(services, "What did I upload yesterday about graph neural networks?")
    assert len(fakes["llm"].calls) == 1


@pytest.mark.parametrize(
    "question,expected",
    [
        ("What did I upload today?", True),
        ("how many papers do I have", True),
        ("List all my documents", True),
        ("What did I upload yesterday about attention?", False),
        ("Which papers discuss dopamine?", False),
    ],
)
def test_is_listing_question(question, expected):
    from app.library import is_listing_question

    assert is_listing_question(question) is expected


def test_catalog_omits_unverified_summary_sentences():
    summary = "### Overview\nThe study covers 8 rooftops [1]. It was run in Antarctica [2].\n### Approach\nx"
    assert summary_overview(summary, ["It was run in Antarctica [2]."]) == "The study covers 8 rooftops."


def test_summary_yields_to_questions(settings, fakes):
    """A question arriving mid-summary interrupts it; the summary restarts afterwards and still completes."""
    svc = summarizing(settings, fakes)
    gate = svc.answers.gate
    calls = {"n": 0}

    def question_for(seconds):
        with gate.foreground():
            time.sleep(seconds)

    def reply(messages):
        calls["n"] += 1
        if calls["n"] == 1:  # first attempt: a question starts while the summary is being written
            threading.Thread(target=question_for, args=(0.3,)).start()
            time.sleep(0.05)
        return SUMMARY

    fakes["llm"].reply = reply
    doc = ingest_text(svc, "gnn.txt", PAPER_A)
    svc.summarizer.wait()
    assert calls["n"] == 2
    assert svc.library.get_document(doc.id).summary_status == "ready"
    svc.close()


def test_spurious_not_covered_lines_are_dropped():
    from app.summarize import drop_spurious_not_covered

    text = (
        "### Overview\nIt is a study [1].\nNot covered in the excerpts.\n\n"
        "### Limitations\nNot covered in the excerpts."
    )
    assert drop_spurious_not_covered(text) == (
        "### Overview\nIt is a study [1].\n\n### Limitations\nNot covered in the excerpts."
    )
