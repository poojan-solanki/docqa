"""API tests against the Docker Postgres. Ingestion and Q&A are replaced by fakes (no GPU, no LLM).

Run: `uv run pytest tests/test_api.py` (skips if Postgres is not reachable).
"""

import json
import sys
import types
import uuid

import psycopg
import pytest

from docqa.config import settings

try:
    psycopg.connect(settings.database_url, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("Postgres not reachable", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from docqa import db  # noqa: E402
from docqa.api import main  # noqa: E402

calls: dict[str, list] = {"register": [], "enqueue": [], "retry": []}


def fake_register(path, filename, source):
    calls["register"].append((path.exists(), filename, source))  # temp file must exist here
    row = db.fetch_one(
        "INSERT INTO documents (filename, sha256, mime, path, source) VALUES (%s, %s, %s, %s, %s)"
        " RETURNING id",
        (filename, uuid.uuid4().hex, "application/pdf", str(path), source),
    )
    return row["id"], False


def fake_answer(question, doc_ids, query_id, strategy=None, thread_id=None):
    if question == "boom":
        raise RuntimeError("graph exploded")
    yield {"event": "status", "data": {"stage": "retrieving"}}
    yield {"event": "token", "data": {"text": "Draft"}}
    # The real graph writes the final queries row itself (the API no longer does).
    db.execute("UPDATE queries SET status = 'done', total_ms = 20, prompt_tokens = 10 WHERE id = %s", (query_id,))
    yield {"event": "final", "data": {
        "answer": "Revenue was $5 [1].", "refused": False, "reason": None,
        "citations": [{"n": 1, "chunk_id": str(uuid.uuid4()), "page_no": 2}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "retrieval_ms": 7, "total_ms": 20,
                  "provider": "fake", "model": "fake-1"},
    }}


@pytest.fixture
def client(monkeypatch):
    # Fake modules: the handlers import these lazily, so sys.modules entries win.
    pipeline = types.ModuleType("docqa.ingest.pipeline")
    pipeline.register_document = fake_register
    pipeline.enqueue_pages = lambda doc_id: calls["enqueue"].append(doc_id)
    pipeline.retry_document = lambda doc_id: calls["retry"].append(doc_id) or 3
    tasks = types.ModuleType("docqa.ingest.tasks")
    tasks.app = types.SimpleNamespace(open=lambda: None, close=lambda: None)
    graph = types.ModuleType("docqa.qa.graph")
    graph.answer_question = fake_answer
    monkeypatch.setitem(sys.modules, "docqa.ingest.pipeline", pipeline)
    monkeypatch.setitem(sys.modules, "docqa.ingest.tasks", tasks)
    monkeypatch.setitem(sys.modules, "docqa.qa.graph", graph)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def doc(client, tmp_path):
    """One document with a page of each status, a table, a flag, an entity and an LLM call."""
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    doc_id = db.fetch_one(
        "INSERT INTO documents (filename, sha256, mime, path, source, page_count)"
        " VALUES ('a.pdf', %s, 'application/pdf', %s, 'test', 2) RETURNING id",
        (uuid.uuid4().hex, str(pdf)),
    )["id"]
    table_id = uuid.uuid4()
    db.execute("INSERT INTO pages (doc_id, page_no, status, ms) VALUES (%s, 1, 'done', 100), (%s, 2, 'failed', 50)",
               (doc_id, doc_id))
    db.execute("INSERT INTO extracted_tables (id, doc_id, page_no, caption, n_rows, n_cols, markdown)"
               " VALUES (%s, %s, 1, 'Revenue', 2, 3, '|a|')", (table_id, doc_id))
    db.execute("INSERT INTO flags (doc_id, page_no, kind) VALUES (%s, 2, 'parse_error')", (doc_id,))
    db.execute("INSERT INTO entities (doc_id, page_no, kind, value) VALUES (%s, 1, 'heading', 'Item 7')", (doc_id,))
    db.execute("INSERT INTO llm_calls (doc_id, purpose, provider, model, prompt_tokens, completion_tokens, status)"
               " VALUES (%s, 'vision_ocr', 'fake', 'm', 30, 12, 'ok')", (doc_id,))
    yield {"id": doc_id, "table_id": table_id}
    db.execute("DELETE FROM llm_calls WHERE doc_id = %s", (doc_id,))
    db.execute("DELETE FROM documents WHERE id = %s", (doc_id,))


def test_list_detail_table_file(client, doc):
    docs = client.get("/api/documents").json()
    row = next(d for d in docs if d["id"] == str(doc["id"]))
    assert (row["pages_done"], row["pages_failed"], row["tables"], row["flags"], row["entities"]) == (1, 1, 1, 1, 1)
    assert row["tokens"] == 42 and row["ms"] == 150

    detail = client.get(f"/api/documents/{doc['id']}").json()
    assert [p["status"] for p in detail["pages"]] == ["done", "failed"]
    assert detail["tables"][0]["caption"] == "Revenue"
    assert detail["flags"][0]["kind"] == "parse_error"
    assert detail["entities"][0]["value"] == "Item 7"

    assert client.get(f"/api/tables/{doc['table_id']}").json()["markdown"] == "|a|"

    r = client.get(f"/api/documents/{doc['id']}/file")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert r.headers["content-type"] == "application/pdf"

    assert client.post(f"/api/documents/{doc['id']}/retry").json() == {"requeued": 3}


def test_delete(client, doc):
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get(f"/api/documents/{doc['id']}").status_code == 404


def test_figure_preview_renders_pdf_region(client, doc, tmp_path):
    from io import BytesIO
    from PIL import Image

    path = tmp_path / "figure.pdf"
    Image.new("RGB", (120, 80), "blue").save(path, resolution=72)
    db.execute("UPDATE documents SET path = %s WHERE id = %s", (str(path), doc["id"]))
    chunk = uuid.uuid4()
    db.execute("""INSERT INTO chunks (id, doc_id, page_no, chunk_type, text, bboxes)
                  VALUES (%s, %s, 1, 'figure', 'Diagram', '[{"x0":0,"y0":0,"x1":0.5,"y1":0.25}]')""",
               (chunk, doc["id"]))
    response = client.get(f"/api/figures/{chunk}")
    assert response.headers["content-type"] == "image/png"
    assert Image.open(BytesIO(response.content)).size == (120, 40)
    db.execute("UPDATE chunks SET chunk_type = 'text' WHERE id = %s", (chunk,))
    assert client.get(f"/api/figures/{chunk}").status_code == 404


def test_not_found_and_bad_ids(client):
    missing = uuid.uuid4()
    for method, url in [("get", f"/api/documents/{missing}"), ("get", f"/api/documents/{missing}/file"),
                        ("post", f"/api/documents/{missing}/retry"), ("delete", f"/api/documents/{missing}"),
                        ("get", f"/api/tables/{missing}")]:
        assert getattr(client, method)(url).status_code == 404, url
    assert client.get("/api/documents/not-a-uuid").status_code == 422


def test_upload_validation(client, monkeypatch):
    r = client.post("/api/documents", files={"file": ("x.pdf", b"hello world", "application/pdf")})
    assert r.status_code == 415

    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 16)
    r = client.post("/api/documents", files={"file": ("big.pdf", b"%PDF-" + b"0" * 2_000_000, "application/pdf")})
    assert r.status_code == 413
    assert not any((settings.data_dir / "tmp").glob("*.pdf"))  # temp file cleaned up


def test_upload_registers_and_enqueues(client):
    r = client.post("/api/documents", files={"file": ("C:\\x\\scan.png", b"\x89PNG\r\n\x1a\n" + b"0" * 10, "image/png")},
                    data={"source": "test"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["duplicate"] is False
    assert calls["register"][-1] == (True, "scan.png", "test")
    assert str(calls["enqueue"][-1]) == body["id"]
    db.execute("DELETE FROM documents WHERE id = %s", (body["id"],))


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_ask_streams_and_records(client):
    r = client.post("/api/ask", json={"question": "What was revenue?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["status", "token", "final"]
    final = events[-1][1]
    row = db.fetch_one("SELECT status, refused, total_ms, prompt_tokens FROM queries WHERE id = %s", (final["query_id"],))
    assert row == {"status": "done", "refused": False, "total_ms": 20, "prompt_tokens": 10}

    assert any(q["id"] == final["query_id"] for q in client.get("/api/queries?limit=5").json())
    m = client.get("/api/metrics").json()
    assert set(m) == {"totals", "per_document", "per_query", "providers"}
    assert m["totals"]["queries"] >= 1
    db.execute("DELETE FROM queries WHERE id = %s", (final["query_id"],))


def test_ask_error_marks_failed(client):
    events = parse_sse(client.post("/api/ask", json={"question": "boom"}).text)
    assert events[-1][0] == "error"
    row = db.fetch_one("SELECT id, status, error FROM queries WHERE question = 'boom' ORDER BY created_at DESC LIMIT 1")
    assert row["status"] == "failed" and "exploded" in row["error"]
    db.execute("DELETE FROM queries WHERE id = %s", (row["id"],))
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}
