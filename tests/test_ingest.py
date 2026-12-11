import io

import pytest

from app.ingest import DocumentBusy, UploadRejected, safe_filename
from app.services import StorageLocked, build_services
from tests.conftest import ingest_text, make_pdf


def test_ingested_document_is_searchable(services):
    doc = ingest_text(services, "notes.txt", "Photosynthesis converts light into chemical energy. " * 10)
    assert doc.status == "ready" and doc.num_chunks > 1
    assert services.library.keyword_search("photosynthesis", 5)
    assert services.vectors.count() == doc.num_chunks


def test_pdf_title_and_pages(services, tmp_path):
    pdf = make_pdf(tmp_path / "my_paper.pdf", ["Intro about graphs.", "Method about nodes."])
    with pdf.open("rb") as f:
        doc, created = services.ingestor.add_file(f, "my_paper.pdf")
    services.ingestor.wait()
    doc = services.library.get_document(doc.id)
    assert created and doc.status == "ready" and doc.num_pages == 2
    assert doc.title == "my paper"
    assert {c.page for c in services.library.all_chunks(doc.id)} == {1, 2}


def test_duplicate_content_is_not_reindexed(services):
    first = ingest_text(services, "a.txt", "Same content here for testing.")
    again, created = services.ingestor.add_file(io.BytesIO(b"Same content here for testing."), "renamed.txt")
    assert not created and again.id == first.id
    assert len(services.library.list_documents()) == 1


@pytest.mark.parametrize(
    "name,data,msg",
    [
        ("x.exe", b"MZ", "Unsupported"),
        ("x.pdf", b"not a pdf at all", "valid .pdf"),
        ("x.docx", b"plain text", "valid .docx"),
        ("x.txt", b"", "empty"),
        ("x.txt", b"a" * (1024 * 1024 + 1), "limit"),
    ],
)
def test_invalid_uploads_rejected(services, name, data, msg):
    with pytest.raises(UploadRejected, match=msg):
        services.ingestor.add_file(io.BytesIO(data), name)
    assert services.library.list_documents() == []
    assert list(services.settings.tmp_dir.iterdir()) == []


def test_safe_filename_strips_paths():
    assert safe_filename("../../etc/passwd.txt") == "passwd.txt"
    assert safe_filename("..\\..\\win.txt") == "win.txt"
    assert safe_filename("a\x00b.txt") == "ab.txt"
    assert safe_filename(None) == "untitled"


def test_failed_extraction_is_recorded_and_retryable(services, tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    with pdf.open("rb") as f:
        doc, _ = services.ingestor.add_file(f, "scan.pdf")
    services.ingestor.wait()
    doc = services.library.get_document(doc.id)
    assert doc.status == "failed" and "scanned" in doc.error
    assert services.vectors.count() == 0 and services.library.all_chunks() == []


def test_delete_removes_everything(services):
    doc = ingest_text(services, "a.txt", "Mitochondria are the powerhouse of the cell.")
    assert services.ingestor.delete(doc.id)
    assert services.library.get_document(doc.id) is None
    assert services.vectors.count() == 0
    assert not services.library.keyword_search("mitochondria", 5)
    assert list(services.settings.files_dir.iterdir()) == []
    assert not services.ingestor.delete(doc.id)


def test_delete_refused_while_processing(services):
    doc = ingest_text(services, "a.txt", "Some text to index for this test.")
    services.ingestor._processing.add(doc.id)
    with pytest.raises(DocumentBusy):
        services.ingestor.delete(doc.id)


def test_reconcile_repairs_index(settings, fakes):
    svc = build_services(settings, **fakes)
    doc = ingest_text(svc, "a.txt", "Quantum entanglement links particles. " * 20)
    first_chunk = f"{doc.id}:0"
    svc.vectors.delete_ids([first_chunk])  # simulate a crash: chunk without vector...
    svc.vectors.upsert(["ghost:0"], [[0.1] * 64], "ghost")  # ...and a vector without chunk
    svc.library.set_status(doc.id, "processing")  # ...and a document interrupted mid-index
    svc.close()

    svc = build_services(settings, **fakes)
    svc.ingestor.wait()
    ids = svc.vectors.all_ids()
    assert first_chunk in ids and "ghost:0" not in ids
    assert svc.library.get_document(doc.id).status == "ready"
    svc.close()


def test_storage_is_single_process(services, settings, fakes):
    with pytest.raises(StorageLocked):
        build_services(settings, **fakes)
