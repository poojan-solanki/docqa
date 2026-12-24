"""Ingestion checkpoints really resume: real procrastinate tasks, real Postgres tables, real Qdrant.

What is real: pipeline.register_document / retry_document, the ingest_page, describe_figure and
finalize_document tasks run by a real procrastinate worker (burst mode), the pages/chunks/flags rows in Postgres,
and Qdrant upserts/deletes (into a throwaway collection).
What is faked, for speed and determinism: Docling (`parse.parse_page`), the text chunker and the
embedding models and the vision LLM. The job queue uses procrastinate's InMemoryConnector so a live worker on the
same database can never pick up these test jobs (and these tests never touch its jobs).
The slow test at the end runs real Docling + embeddings (`--runslow`).
"""

import datetime
import uuid
from pathlib import Path
from types import SimpleNamespace

import procrastinate
import psycopg
import pypdfium2
import pytest
from PIL import Image
from procrastinate.testing import InMemoryConnector
from qdrant_client import models

from docqa import db
from docqa.config import settings
from docqa.ingest import chunk, embed, index, parse, pipeline, tasks
from docqa.ingest.parse import ParsedPage
from docqa.llm import client as llm_client
from docqa.worker import retry_stalled_jobs  # imported here so the fixture's periodic switch-off covers it

SOURCE_PDF = Path(__file__).parent.parent / "resources" / "research_papers" / "rag_2005.11401.pdf"


def _services_up() -> bool:
    try:
        psycopg.connect(settings.database_url, connect_timeout=2).close()
        index.client().get_collections()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not (_services_up() and SOURCE_PDF.exists()),
                                reason="Postgres / Qdrant / sample PDF not available")


def small_pdf(tmp_path: Path, n_pages: int) -> Path:
    """First n pages of the sample paper, plus random trailing bytes so the sha256 is unique."""
    src = pypdfium2.PdfDocument(str(SOURCE_PDF))
    out = pypdfium2.PdfDocument.new()
    out.import_pages(src, list(range(n_pages)))
    path = tmp_path / f"rag_first_{n_pages}.pdf"
    out.save(str(path))
    out.close()
    src.close()
    with path.open("ab") as f:
        f.write(f"\n% test {uuid.uuid4()}\n".encode())  # PDF readers ignore bytes after %%EOF
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    """In-memory job queue, throwaway Qdrant collection, data dir under tmp, fake models."""
    db.init_schema()
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "qdrant_collection", f"test_resilience_{uuid.uuid4().hex[:8]}")
    index.ensure_collection()
    # Periodic tasks (e.g. resume_paused_documents) would scan the REAL documents table: keep them off.
    monkeypatch.setattr(tasks.app.periodic_registry, "periodic_tasks", {})
    # Same 3 runs per page as production, without the 5 s / 25 s backoff waits.
    monkeypatch.setattr(tasks.ingest_page, "retry_strategy",
                        procrastinate.RetryStrategy(max_attempts=tasks.MAX_RETRIES))
    monkeypatch.setattr(tasks.describe_figure, "retry_strategy",
                        procrastinate.RetryStrategy(max_attempts=tasks.MAX_RETRIES))
    monkeypatch.setattr(tasks, "_llm", lambda: None)  # no vision provider unless a test sets one

    # Fake models: deterministic vectors, word-count tokenizer, one text chunk per page.
    monkeypatch.setattr(embed, "embed_docs", lambda texts: [[1.0] + [0.0] * (settings.embed_dim - 1) for _ in texts])
    monkeypatch.setattr(embed, "sparse_docs", lambda texts: [models.SparseVector(indices=[1], values=[1.0])
                                                            for _ in texts])
    monkeypatch.setattr(chunk, "chunker", lambda: SimpleNamespace(
        tokenizer=SimpleNamespace(count_tokens=lambda text: len(text.split()))))
    monkeypatch.setattr(chunk, "text_chunks", lambda page, doc_id, name, prev=None: [chunk._new_chunk(
        page, doc_id, name, "text", f"Body text of page {page.page_no}", page.headings[0], [box(page.page_no)])])

    state = SimpleNamespace(parsed={}, fail={}, doc_ids=[], doc_paths=set(), figures=None)

    def fake_parse(path, mime, page_no):
        assert Path(path) in state.doc_paths, f"unexpected document {path}"  # never touch real documents
        state.parsed[page_no] = state.parsed.get(page_no, 0) + 1
        if state.fail.get(page_no, 0) > 0:
            state.fail[page_no] -= 1
            raise RuntimeError(f"429 Too Many Requests (simulated) on page {page_no}")
        table = {"id": str(uuid.uuid4()), "heading": f"Section {page_no}", "caption": f"Table {page_no}",
                 "header": ["metric", "value"], "rows": [["pages", str(page_no)]], "n_rows": 1, "n_cols": 2,
                 "markdown": f"| metric | value |\n|---|---|\n| pages | {page_no} |", "bbox": box(page_no)}
        figures = state.figures(page_no) if state.figures else [
            {"heading": f"Section {page_no}", "caption": f"Figure {page_no}", "inner_text": "",
             "bbox": box(page_no), "image": None}]  # no image: no vision call
        return ParsedPage(page_no=page_no, width=612, height=792, ocr_used=False, char_count=900, doc=None,
                          tables=[table], figures=figures, headings=[f"Section {page_no}"])

    monkeypatch.setattr(parse, "parse_page", fake_parse)

    with tasks.app.replace_connector(InMemoryConnector()) as app:
        state.app, state.queue = app, app.connector
        yield state
    for doc_id in state.doc_ids:
        db.execute("DELETE FROM documents WHERE id = %s", (doc_id,))  # cascades pages, chunks, flags, ...
    index.client().delete_collection(settings.qdrant_collection)


def box(page_no: int) -> dict:
    return {"page_no": page_no, "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.5}


def register(state, tmp_path, n_pages: int) -> str:
    path = small_pdf(tmp_path, n_pages)
    doc_id, duplicate = pipeline.register_document(path, path.name, source="test")
    assert not duplicate
    state.doc_ids.append(doc_id)
    state.doc_paths.add(Path(db.fetch_one("SELECT path FROM documents WHERE id = %s", (doc_id,))["path"]))
    return doc_id


def run_worker(state, queue: str = "ingest") -> None:
    """Burst mode: process every job of the queue that is due, then return."""
    state.app.run_worker(queues=[queue], wait=False, concurrency=1, listen_notify=False)


def pages(doc_id) -> dict[int, dict]:
    rows = db.fetch_all("SELECT page_no, status, attempts, last_error FROM pages WHERE doc_id = %s", (doc_id,))
    return {r["page_no"]: r for r in rows}


def chunk_ids(doc_id) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for r in db.fetch_all("SELECT id::text, page_no FROM chunks WHERE doc_id = %s", (doc_id,)):
        out.setdefault(r["page_no"], set()).add(r["id"])
    return out


def qdrant_ids(doc_id) -> list[str]:
    points, _ = index.client().scroll(settings.qdrant_collection, scroll_filter=index._filter(doc_id), limit=1000)
    return [str(p.id) for p in points]


def test_failed_page_is_retried_alone_and_done_pages_are_kept(env, tmp_path):
    doc_id = register(env, tmp_path, 6)
    env.fail[4] = 3  # every one of page 4's 3 runs (1 + MAX_RETRIES) hits a "rate limit"

    assert pipeline.enqueue_pages(doc_id) == 6
    run_worker(env)

    p = pages(doc_id)
    assert {n: p[n]["status"] for n in p} == {1: "done", 2: "done", 3: "done", 4: "failed", 5: "done", 6: "done"}
    assert p[4]["attempts"] == 3 and "429 Too Many Requests (simulated)" in p[4]["last_error"]
    assert env.parsed == {1: 1, 2: 1, 3: 1, 4: 3, 5: 1, 6: 1}   # a failing page does not block the others
    doc = db.fetch_one("SELECT status, error FROM documents WHERE id = %s", (doc_id,))
    assert doc["status"] == "partial" and "1 of 6 pages failed" in doc["error"]
    flags = db.fetch_all("SELECT page_no, kind FROM flags WHERE doc_id = %s AND kind = 'parse_error'", (doc_id,))
    assert [(f["page_no"], f["kind"]) for f in flags] == [(4, "parse_error")]   # failure is visible
    page4_job = [j for j in env.queue.jobs.values() if j["args"].get("page_no") == 4]
    assert [j["status"] for j in page4_job] == ["failed"] and page4_job[0]["attempts"] == 3
    before = chunk_ids(doc_id)
    assert 4 not in before and all(len(ids) == 3 for ids in before.values())   # text + table + figure

    # Retry: only page 4 is re-queued and parsed; the done pages keep their exact chunks and points.
    assert pipeline.retry_document(doc_id) == 1
    run_worker(env)

    assert env.parsed == {1: 1, 2: 1, 3: 1, 4: 4, 5: 1, 6: 1}
    after = chunk_ids(doc_id)
    assert {n: after[n] for n in before} == before
    assert all(p["status"] == "done" for p in pages(doc_id).values()) and pages(doc_id)[4]["attempts"] == 4
    doc = db.fetch_one("SELECT status, error FROM documents WHERE id = %s", (doc_id,))
    assert doc["status"] == "done" and doc["error"] is None
    assert db.fetch_one("SELECT count(*) AS n FROM flags WHERE doc_id = %s AND kind = 'parse_error'",
                        (doc_id,))["n"] == 0                       # stale failure flag cleared
    # No duplicates: Qdrant holds exactly the Postgres chunk ids, 3 per page.
    all_ids = set().union(*after.values())
    points = qdrant_ids(doc_id)
    assert len(points) == len(set(points)) == len(all_ids) == 18 and set(points) == all_ids
    assert db.fetch_one("SELECT count(*) AS n FROM extracted_tables WHERE doc_id = %s", (doc_id,))["n"] == 6

    # A second retry on a finished document re-parses nothing.
    assert pipeline.retry_document(doc_id) == 0
    run_worker(env)
    assert env.parsed == {1: 1, 2: 1, 3: 1, 4: 4, 5: 1, 6: 1}
    assert db.fetch_one("SELECT status FROM documents WHERE id = %s", (doc_id,))["status"] == "done"


def test_job_of_killed_worker_is_requeued_by_stalled_job_recovery(env, tmp_path):
    doc_id = register(env, tmp_path, 2)
    pipeline.enqueue_pages(doc_id)

    # Simulate a worker that took page 2 and was hard-killed: job 'doing' under a dead worker,
    # page row stuck in 'parsing' (ingest_page sets it before parsing starts).
    dead_worker = 999
    env.queue.workers[dead_worker] = datetime.datetime(2000, 1, 1, tzinfo=datetime.UTC)  # last heartbeat
    job = next(j for j in env.queue.jobs.values() if j["args"]["page_no"] == 2)
    job.update(status="doing", worker_id=dead_worker)
    env.queue.events[job["id"]].append({"type": "started", "at": datetime.datetime.now(datetime.UTC)})
    db.execute("UPDATE pages SET status = 'parsing', attempts = 1 WHERE doc_id = %s AND page_no = 2", (doc_id,))

    # Without recovery the job is lost: a normal worker run does page 1 only.
    run_worker(env)
    assert {n: r["status"] for n, r in pages(doc_id).items()} == {1: "done", 2: "parsing"}
    assert env.parsed == {1: 1}
    assert db.fetch_one("SELECT status FROM documents WHERE id = %s", (doc_id,))["status"] != "done"

    # The worker's periodic recovery task (what cron runs every minute) re-queues it.
    retry_stalled_jobs.defer(timestamp=0)
    run_worker(env)

    assert job["status"] == "succeeded"
    assert env.parsed == {1: 1, 2: 1}
    p = pages(doc_id)
    assert p[2]["status"] == "done" and p[2]["attempts"] == 2
    assert db.fetch_one("SELECT status FROM documents WHERE id = %s", (doc_id,))["status"] == "done"
    assert len(qdrant_ids(doc_id)) == 6


def chart_and_photo(page_no: int) -> list[dict]:
    """A bar chart (gets a vision description) and a photograph (label only, no vision call)."""
    image = Image.new("RGB", (40, 30), "white")
    return [{"heading": "Traffic", "caption": "Cargo by port", "inner_text": "2024 2025", "label": "bar_chart",
             "bbox": box(page_no), "image": image},
            {"heading": "Traffic", "caption": "Port at night", "inner_text": "", "label": "photograph",
             "bbox": box(page_no), "image": image}]


def fake_llm(vision):
    return SimpleNamespace(vision=vision, QuotaExhausted=llm_client.QuotaExhausted, LLMError=llm_client.LLMError)


def figure_rows(doc_id) -> list[dict]:
    return db.fetch_all("SELECT id::text, text FROM chunks WHERE doc_id = %s AND chunk_type = 'figure' ORDER BY text",
                        (doc_id,))


def qdrant_text(chunk_id: str) -> str:
    return index.client().retrieve(settings.qdrant_collection, [chunk_id])[0].payload["text"]


def vision_flags(doc_id) -> list[str]:
    return [f["detail"] for f in db.fetch_all(
        "SELECT detail FROM flags WHERE doc_id = %s AND kind = 'vision_fallback'", (doc_id,))]


def test_figure_description_runs_after_the_page_and_enriches_the_chunk(env, tmp_path, monkeypatch):
    calls = []

    def vision(prompt, png, purpose, doc_id=None, max_tokens=None):
        calls.append(purpose)
        return llm_client.LLMResult("Bar chart: cargo rose from 10 to 12 MT.", "fake", "m", 100, 20, 5)

    monkeypatch.setattr(tasks, "_llm", lambda: fake_llm(vision))
    env.figures = chart_and_photo
    doc_id = register(env, tmp_path, 1)
    pipeline.enqueue_pages(doc_id)
    run_worker(env)  # page job only: no vision call yet, the page and document are already done

    assert calls == [] and pages(doc_id)[1]["status"] == "done"
    assert db.fetch_one("SELECT status FROM documents WHERE id = %s", (doc_id,))["status"] == "done"
    chart, photo = figure_rows(doc_id)
    assert chart["text"] == "[bar chart]\nFigure: Cargo by port\nText in figure: 2024 2025"  # caption-only, indexed
    assert photo["text"] == "[photograph]\nFigure: Port at night" and qdrant_text(chart["id"]) == chart["text"]
    crop = tasks.figure_crop_path(chart["id"])
    assert crop.exists() and not tasks.figure_crop_path(photo["id"]).exists()
    jobs = [j for j in env.queue.jobs.values() if j["task_name"] == "describe_figure"]
    assert [j["args"]["chunk_id"] for j in jobs] == [chart["id"]]  # the photo gets no vision job

    run_worker(env, "vision")

    assert calls == ["figure_caption"]
    described = figure_rows(doc_id)[0]
    assert described["id"] == chart["id"]
    assert described["text"] == chart["text"] + "\nDescription: Bar chart: cargo rose from 10 to 12 MT."
    assert qdrant_text(chart["id"]) == described["text"] and len(qdrant_ids(doc_id)) == 4  # replaced, no duplicate
    assert not crop.exists() and vision_flags(doc_id) == []
    assert db.fetch_one("SELECT tokens FROM pages WHERE doc_id = %s", (doc_id,))["tokens"] == 120


def test_figure_description_failure_keeps_caption_chunk_and_flags_it(env, tmp_path, monkeypatch):
    calls = []

    def vision(*args, **kwargs):
        calls.append(1)
        raise llm_client.LLMError("provider returned 500")

    monkeypatch.setattr(tasks, "_llm", lambda: fake_llm(vision))
    env.figures = chart_and_photo
    doc_id = register(env, tmp_path, 1)
    pipeline.enqueue_pages(doc_id)
    run_worker(env)
    chart = figure_rows(doc_id)[0]
    run_worker(env, "vision")

    assert len(calls) == 1 + tasks.MAX_RETRIES  # retried with backoff, then given up
    assert figure_rows(doc_id)[0] == chart and qdrant_text(chart["id"]) == chart["text"]  # chunk kept
    [flag] = vision_flags(doc_id)
    assert flag.startswith(f"figure {chart['id']}: description unavailable") and "provider returned 500" in flag
    assert db.fetch_one("SELECT status FROM documents WHERE id = %s", (doc_id,))["status"] == "done"


def test_figure_description_quota_exhausted_reschedules(env, tmp_path, monkeypatch):
    resume = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)

    def vision(*args, **kwargs):
        raise llm_client.QuotaExhausted(resume)

    monkeypatch.setattr(tasks, "_llm", lambda: fake_llm(vision))
    env.figures = chart_and_photo
    doc_id = register(env, tmp_path, 1)
    pipeline.enqueue_pages(doc_id)
    run_worker(env)
    chart = figure_rows(doc_id)[0]
    run_worker(env, "vision")

    jobs = [j for j in env.queue.jobs.values() if j["task_name"] == "describe_figure"]
    assert [j["status"] for j in jobs] == ["succeeded", "todo"] and jobs[1]["scheduled_at"] == resume
    assert figure_rows(doc_id)[0] == chart and tasks.figure_crop_path(chart["id"]).exists()  # kept for the retry
    assert len(vision_flags(doc_id)) == 1


@pytest.mark.slow
def test_real_docling_page_checkpoint(tmp_path, monkeypatch):
    """Real Docling + EmbeddingGemma on 2 pages (CPU, so it never fights a GPU worker for VRAM).

    Page 2 fails all 3 runs (parse_page raises before Docling), then retry_document runs real Docling.
    """
    db.init_schema()
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(tasks, "_llm", lambda: None)  # offline: no vision OCR / figure calls
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "qdrant_collection", f"test_resilience_{uuid.uuid4().hex[:8]}")
    monkeypatch.setattr(tasks.app.periodic_registry, "periodic_tasks", {})
    monkeypatch.setattr(tasks.ingest_page, "retry_strategy", procrastinate.RetryStrategy(max_attempts=tasks.MAX_RETRIES))
    index.ensure_collection()
    real_parse, parsed, failures = parse.parse_page, [], []

    def flaky_parse(path, mime, page_no):
        parsed.append(page_no)
        if page_no == 2 and len(failures) < 1 + tasks.MAX_RETRIES:
            failures.append(True)
            raise TimeoutError("simulated timeout")
        return real_parse(path, mime, page_no)

    monkeypatch.setattr(parse, "parse_page", flaky_parse)
    path = small_pdf(tmp_path, 2)
    doc_id, _ = pipeline.register_document(path, path.name, source="test")
    try:
        with tasks.app.replace_connector(InMemoryConnector()) as app:
            pipeline.enqueue_pages(doc_id)
            app.run_worker(queues=["ingest"], wait=False, concurrency=1, listen_notify=False)
            assert {n: r["status"] for n, r in pages(doc_id).items()} == {1: "done", 2: "failed"}
            page1 = chunk_ids(doc_id)[1]
            assert pipeline.retry_document(doc_id) == 1
            app.run_worker(queues=["ingest"], wait=False, concurrency=1, listen_notify=False)
        assert parsed == [1, 2, 2, 2, 2] and chunk_ids(doc_id)[1] == page1
        assert db.fetch_one("SELECT status FROM documents WHERE id = %s", (doc_id,))["status"] == "done"
        assert sorted(qdrant_ids(doc_id)) == sorted(set().union(*chunk_ids(doc_id).values()))
    finally:
        db.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        index.client().delete_collection(settings.qdrant_collection)
