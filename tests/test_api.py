import json

from tests.conftest import make_pdf


def upload(client, name, data, mime="application/octet-stream"):
    return client.post("/api/documents", files={"file": (name, data, mime)})


def wait_ready(client, doc_id):
    client.app.state.services.ingestor.wait()
    return client.get(f"/api/documents/{doc_id}").json()


def chat(client, **body):
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in r.text.splitlines()]


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["llm"]["model_available"]
    assert body["library"] == {"documents": 0, "chunks": 0}


def test_upload_list_open_delete_flow(client, tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf", ["Graph neural networks aggregate neighbour features."])
    r = upload(client, "paper.pdf", pdf.read_bytes(), "application/pdf")
    assert r.status_code == 202 and r.json()["duplicate"] is False
    doc_id = r.json()["document"]["id"]
    assert wait_ready(client, doc_id)["status"] == "ready"

    assert [d["id"] for d in client.get("/api/documents").json()] == [doc_id]

    r = upload(client, "copy.pdf", pdf.read_bytes(), "application/pdf")
    assert r.status_code == 200 and r.json()["duplicate"] is True

    r = client.get(f"/api/documents/{doc_id}/file")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404
    assert client.get("/api/documents").json() == []


def test_upload_errors(client):
    assert upload(client, "virus.exe", b"MZ").status_code == 400
    r = upload(client, "fake.pdf", b"hello")
    assert r.status_code == 400 and "valid .pdf" in r.json()["detail"]
    assert upload(client, "big.txt", b"a" * (1024 * 1024 + 1)).status_code == 413


def test_path_traversal_filename_is_neutralised(client, settings):
    r = upload(client, "../../evil.txt", b"Harmless text content for the test.")
    assert r.status_code == 202
    assert r.json()["document"]["filename"] == "evil.txt"
    assert not (settings.storage_dir.parent / "evil.txt").exists()


def test_invalid_document_id_rejected(client):
    assert client.get("/api/documents/../../etc/passwd").status_code == 404
    assert client.get("/api/documents/xyz").status_code == 422


def test_retry_only_for_failed(client):
    doc_id = upload(client, "a.txt", b"Some text content to index here.").json()["document"]["id"]
    wait_ready(client, doc_id)
    assert client.post(f"/api/documents/{doc_id}/retry").status_code == 409


def test_chat_streams_sources_tokens_done(client, fakes):
    doc_id = upload(client, "a.txt", b"The capital of Freedonia is Fredville.").json()["document"]["id"]
    wait_ready(client, doc_id)
    fakes["llm"].reply = "The capital of Freedonia is Fredville [1]."
    events = chat(client, message="What is the capital of Freedonia?")
    assert events[0]["type"] == "sources" and events[0]["sources"][0]["doc_id"] == doc_id
    assert {e["type"] for e in events[1:-1]} == {"token"}
    assert events[-1]["type"] == "done" and events[-1]["grounding"] == "cited"


def test_chat_validation(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert (
        client.post("/api/chat", json={"message": "hi", "history": [{"role": "system", "content": "x"}]}).status_code
        == 422
    )


def test_untrusted_host_rejected(client):
    assert client.get("/api/health", headers={"host": "evil.example.com"}).status_code == 400


def test_index_served_with_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert client.get("/styles.css").headers["cache-control"] == "no-cache"


def test_unexpected_error_in_stream_is_reported(client, fakes, monkeypatch):
    services = client.app.state.services

    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(services.answers, "retrieve", boom)
    events = chat(client, message="anything")
    assert events == [{"type": "error", "message": "Internal error while answering. See the server log."}]
