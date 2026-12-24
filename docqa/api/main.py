"""HTTP API for the document library, Q&A streaming and metrics.

Run: `uv run uvicorn docqa.api.main:app --reload --port 8010`
All routes live under /api (see docs/PLAN.md "HTTP API"). Ingestion (docqa.ingest.pipeline)
and Q&A (docqa.qa.graph) are imported inside the handlers, so the API starts without them.
"""

import atexit
import logging
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from docqa import db
from docqa.config import settings

log = logging.getLogger("docqa.api")

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
# Accepted file types, recognised by their first bytes (never trust the filename or header).
MAGIC = {
    b"%PDF-": ".pdf",
    b"\x89PNG\r\n\x1a\n": ".png",
    b"\xff\xd8\xff": ".jpg",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_schema()  # opens the pool and applies schema.sql
    from docqa.qa.graph import answer_question  # noqa: F401 — load before serving the first request
    if settings.warm_models:
        # Load the query embedder and reranker in the background: the server accepts requests at once,
        # and the first question no longer pays ~30 s of model loading.
        def warm():
            from docqa.ingest.embed import embed_query
            from docqa.qa.rerank import rerank_scores

            embed_query("warm up")
            rerank_scores("warm up", ["warm up"])
            log.info("query models loaded")

        threading.Thread(target=warm, daemon=True).start()
    # Pipeline functions defer procrastinate jobs synchronously, which needs the app opened.
    queue_app = None
    try:
        from docqa.ingest.tasks import app as queue_app

        queue_app.open()
    except ImportError:
        log.warning("docqa.ingest.tasks not available yet: uploads cannot be queued")
    yield
    if queue_app is not None:
        queue_app.close()


# Close the shared pool at process exit, not at lifespan end: a closed psycopg pool cannot reopen,
# and tests start the app several times in one process.
atexit.register(db.pool.close)


app = FastAPI(title="docqa", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- SQL

# One row per document with every aggregate the library shows. Reused by list, detail, metrics.
DOCUMENT_SQL = """
SELECT d.id, d.filename, d.mime, d.source, d.status, d.stage, d.page_count, d.error, d.created_at,
  (SELECT count(*) FROM pages p WHERE p.doc_id = d.id AND p.status = 'done')   AS pages_done,
  (SELECT count(*) FROM pages p WHERE p.doc_id = d.id AND p.status = 'failed') AS pages_failed,
  (SELECT count(*) FROM extracted_tables t WHERE t.doc_id = d.id)              AS tables,
  (SELECT count(*) FROM entities e WHERE e.doc_id = d.id)                      AS entities,
  (SELECT count(*) FROM flags f WHERE f.doc_id = d.id)                         AS flags,
  (SELECT COALESCE(sum(COALESCE(c.prompt_tokens, 0) + COALESCE(c.completion_tokens, 0)), 0)::bigint
     FROM llm_calls c WHERE c.doc_id = d.id)                                   AS tokens,
  (SELECT COALESCE(sum(p.ms), 0)::bigint FROM pages p WHERE p.doc_id = d.id)   AS ms
FROM documents d
"""

# Recent queries; provider/model come from the last successful LLM call of that query.
QUERIES_SQL = """
SELECT q.id, q.question, q.doc_ids, q.strategy, q.answer, q.refused, q.refusal_reason,
       q.retrieval_ms, q.total_ms, q.prompt_tokens, q.completion_tokens, q.status, q.error,
       q.created_at, c.provider, c.model
FROM queries q
LEFT JOIN LATERAL (
  SELECT provider, model FROM llm_calls
  WHERE query_id = q.id AND status = 'ok' ORDER BY id DESC LIMIT 1
) c ON true
ORDER BY q.created_at DESC
LIMIT %s
"""


def get_document_or_404(doc_id: uuid.UUID) -> dict:
    doc = db.fetch_one(DOCUMENT_SQL + " WHERE d.id = %s", (doc_id,))
    if doc is None:
        raise HTTPException(404, "document not found")
    return doc


# ---------------------------------------------------------------- documents


@app.post("/api/documents")
def upload_document(file: UploadFile = File(...), source: str = Form("upload")):
    """Validate the upload, register it, and queue one job per page."""
    from docqa.ingest.pipeline import enqueue_pages, register_document

    head = file.file.read(8)
    suffix = next((ext for magic, ext in MAGIC.items() if head.startswith(magic)), None)
    if suffix is None:
        raise HTTPException(415, "only PDF, PNG and JPEG files are accepted")

    tmp_dir = settings.data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        size = len(head)
        tmp.write(head)
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                break
            tmp.write(chunk)
    try:
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file is larger than 100 MB")
        filename = Path(file.filename or f"upload{suffix}").name  # drop any client path
        doc_id, duplicate = register_document(tmp_path, filename, source)
        if not duplicate:  # a duplicate is already queued or processed
            enqueue_pages(doc_id)
    finally:
        tmp_path.unlink(missing_ok=True)  # register_document keeps its own copy
    return {"id": str(doc_id), "duplicate": duplicate}


@app.get("/api/documents")
def list_documents():
    # Active work first, then problems, then the queue, then finished documents.
    return db.fetch_all(DOCUMENT_SQL + " ORDER BY CASE d.status WHEN 'processing' THEN 0"
                        " WHEN 'failed' THEN 1 WHEN 'partial' THEN 1 WHEN 'paused' THEN 1"
                        " WHEN 'queued' THEN 2 ELSE 3 END, d.created_at DESC")


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: uuid.UUID):
    doc = get_document_or_404(doc_id)
    doc["pages"] = db.fetch_all(
        "SELECT page_no, status, attempts, last_error, width, height, ocr_used, char_count, ms,"
        " tokens, updated_at FROM pages WHERE doc_id = %s ORDER BY page_no",
        (doc_id,),
    )
    doc["flags"] = db.fetch_all(
        "SELECT id, page_no, kind, detail, created_at FROM flags WHERE doc_id = %s"
        " ORDER BY page_no NULLS FIRST, id",
        (doc_id,),
    )
    doc["tables"] = db.fetch_all(
        "SELECT id, page_no, caption, n_rows, n_cols FROM extracted_tables WHERE doc_id = %s"
        " ORDER BY page_no, id",
        (doc_id,),
    )
    doc["entities"] = db.fetch_all(
        "SELECT id, page_no, kind, value FROM entities WHERE doc_id = %s ORDER BY page_no, id",
        (doc_id,),
    )
    return doc


@app.post("/api/documents/{doc_id}/retry")
def retry(doc_id: uuid.UUID):
    """Re-queue only the pages that are not done (page rows are the checkpoint)."""
    from docqa.ingest.pipeline import retry_document

    get_document_or_404(doc_id)
    return {"requeued": retry_document(doc_id)}


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: uuid.UUID):
    row = db.fetch_one("DELETE FROM documents WHERE id = %s RETURNING path", (doc_id,))
    if row is None:
        raise HTTPException(404, "document not found")
    # Postgres rows cascade; vectors live in Qdrant and must be removed separately.
    try:
        from qdrant_client import QdrantClient, models

        QdrantClient(settings.qdrant_url).delete(
            settings.qdrant_collection,
            points_selector=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=str(doc_id)))]
            ),
        )
    except Exception as exc:  # collection may not exist yet; the DB delete already succeeded
        log.warning("qdrant delete for %s failed: %s", doc_id, exc)
    # Only remove files we own (seeded files may point at resources/).
    path = Path(row["path"]).resolve()
    if path.is_relative_to(settings.data_dir.resolve()):
        path.unlink(missing_ok=True)


@app.get("/api/documents/{doc_id}/file")
def get_document_file(doc_id: uuid.UUID):
    row = db.fetch_one("SELECT path, mime, filename FROM documents WHERE id = %s", (doc_id,))
    if row is None or not Path(row["path"]).is_file():
        raise HTTPException(404, "file not found")
    # inline so the browser / react-pdf can display it instead of downloading
    return FileResponse(
        row["path"], media_type=row["mime"], filename=row["filename"], content_disposition_type="inline"
    )


_pdf_lock = threading.Lock()  # PDFium cannot render concurrently in one process.


@app.get("/api/figures/{chunk_id}")
def get_figure(chunk_id: uuid.UUID):
    """Render from the document because the worker deletes temporary crops after captioning."""
    row = db.fetch_one(
        """SELECT d.path, d.mime, c.page_no, c.bboxes
           FROM chunks c JOIN documents d ON d.id = c.doc_id
           WHERE c.id = %s AND c.chunk_type = 'figure'""", (chunk_id,))
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(404, "figure not found")
    if row["mime"].startswith("image/"):
        return FileResponse(row["path"], media_type=row["mime"])
    if not row["bboxes"]:
        raise HTTPException(404, "figure has no page coordinates")
    from docqa.ingest.parse import render_crop_png

    with _pdf_lock:
        png = render_crop_png(Path(row["path"]), row["page_no"], row["bboxes"][0])
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/tables/{table_id}")
def get_table(table_id: uuid.UUID):
    table = db.fetch_one(
        "SELECT id, doc_id, page_no, caption, n_rows, n_cols, header, rows, markdown, bbox,"
        " continued_from FROM extracted_tables WHERE id = %s",
        (table_id,),
    )
    if table is None:
        raise HTTPException(404, "table not found")
    return table


# ---------------------------------------------------------------- Q&A


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    doc_ids: list[uuid.UUID] | None = None  # None or empty = all documents
    strategy: str | None = None
    thread_id: uuid.UUID | None = None  # conversation id from a previous final event; None = new conversation


@app.post("/api/ask", response_class=EventSourceResponse)
def ask(body: AskRequest):
    """Stream Q&A events as SSE.

    This is a sync generator: FastAPI runs it in a threadpool, sends keep-alive comments
    while it is idle, and stops pulling events when the client disconnects.
    """
    doc_ids = body.doc_ids or None
    # The row exists before the graph runs, so LLM calls can reference query_id.
    query_id = db.fetch_one(
        "INSERT INTO queries (question, doc_ids, strategy) VALUES (%s, %s, %s) RETURNING id",
        (body.question, doc_ids, body.strategy or settings.retrieval_strategy),
    )["id"]

    finished = False
    events = None
    try:
        from docqa.qa.graph import answer_question

        # The graph writes the final queries row itself (single writer); ids go in as strings.
        events = iter(answer_question(body.question, [str(d) for d in doc_ids] if doc_ids else None, query_id,
                                      strategy=body.strategy, thread_id=body.thread_id))
        for ev in events:
            data = ev["data"]
            if ev["event"] == "final":
                data.setdefault("query_id", str(query_id))
                finished = True
            elif ev["event"] == "error":
                mark_failed(query_id, data.get("message", "error"))
                finished = True
            yield ServerSentEvent(event=ev["event"], data=data)
    except Exception as exc:  # graph crashed: tell the client, keep the query row honest
        log.exception("ask %s failed", query_id)
        mark_failed(query_id, str(exc))
        finished = True
        yield ServerSentEvent(event="error", data={"message": str(exc)})
    finally:
        # Also runs on client disconnect (generator closed): stop the graph and record it.
        if events is not None and hasattr(events, "close"):
            events.close()
        if not finished:
            mark_failed(query_id, "client disconnected")


def mark_failed(query_id: uuid.UUID, message: str) -> None:
    db.execute(
        "UPDATE queries SET status = 'failed', error = %s WHERE id = %s AND status = 'running'",
        (message, query_id),
    )


@app.get("/api/queries")
def list_queries(limit: int = Query(50, ge=1, le=500)):
    return db.fetch_all(QUERIES_SQL, (limit,))


# ---------------------------------------------------------------- metrics + health


@app.get("/api/metrics")
def metrics():
    totals = db.fetch_one(
        """SELECT
             (SELECT count(*) FROM documents)                         AS documents,
             (SELECT count(*) FROM pages)                             AS pages,
             (SELECT count(*) FROM pages WHERE status = 'failed')     AS pages_failed,
             (SELECT count(*) FROM flags)                             AS flags,
             (SELECT COALESCE(sum(COALESCE(prompt_tokens, 0) + COALESCE(completion_tokens, 0)), 0)::bigint
                FROM llm_calls)                                       AS tokens,
             (SELECT count(*) FROM llm_calls WHERE status <> 'ok')    AS llm_failures,
             (SELECT count(*) FROM queries)                           AS queries,
             (SELECT count(*) FROM queries WHERE refused)             AS refusals,
             (SELECT COALESCE(avg(total_ms), 0)::int FROM queries WHERE status = 'done') AS avg_query_ms"""
    )
    # Today's usage from the shared limiter counters, joined with cooldown / exhaustion state.
    # The current day window always started less than 24 hours ago, whatever timezone it uses.
    providers = db.fetch_all(
        """WITH usage AS (
             SELECT provider, sum(requests)::bigint AS requests_today, sum(tokens)::bigint AS tokens_today
             FROM llm_usage
             WHERE window_kind = 'day' AND window_start > now() - interval '24 hours'
             GROUP BY provider),
           failures AS (
             SELECT provider, count(*) AS failures_today FROM llm_calls
             WHERE status <> 'ok' AND created_at > now() - interval '24 hours'
             GROUP BY provider)
           SELECT provider,
                  COALESCE(requests_today, 0) AS requests_today,
                  COALESCE(tokens_today, 0)   AS tokens_today,
                  COALESCE(failures_today, 0) AS failures_today,
                  cooldown_until, exhausted_until
           FROM usage FULL JOIN provider_state USING (provider)
           LEFT JOIN failures USING (provider)
           ORDER BY provider"""
    )
    return {
        "totals": totals,
        "per_document": db.fetch_all(DOCUMENT_SQL + " ORDER BY d.created_at DESC"),
        "per_query": db.fetch_all(QUERIES_SQL, (50,)),
        "providers": providers,
    }


@app.get("/api/health")
def health():
    db.fetch_one("SELECT 1")  # raises (500) if Postgres is down
    return {"status": "ok"}
