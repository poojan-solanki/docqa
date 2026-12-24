"""procrastinate app (Postgres queue) and the ingestion tasks.

ingest_page: one job per page. The pages row is the checkpoint: a page that is 'done' is
never processed again, so a retry resumes from the failed pages, not from page 1.
The task is idempotent: it removes that page's old chunks, tables, entities, flags and
Qdrant points before writing new ones.

describe_figure: one job per chart/diagram figure, on the "vision" queue so the GPU page job never
waits on the network. The page job already wrote a caption-only figure chunk; this job appends
the vision description and re-embeds that one chunk. Failure keeps the caption-only chunk (flagged).

finalize_document: runs once no page is pending. Stitches tables split across a page
break, writes split_table flags and sets the final status (done | partial | failed).
It does not wait for figure descriptions: they enrich chunks later.

Heavy imports (Docling, torch, sentence-transformers) stay inside functions: the API
imports this module at startup only to open the procrastinate app.
"""

import logging
import time

import procrastinate
from psycopg.types.json import Jsonb

from docqa import db
from docqa.config import settings

log = logging.getLogger(__name__)

app = procrastinate.App(connector=procrastinate.PsycopgConnector(conninfo=settings.database_url))

MAX_RETRIES = 2  # transient errors: 3 runs in total, waiting 5 s then 25 s (exponential backoff)
PAGE_FLAG_KINDS = ("low_ocr", "empty_page", "parse_error", "vision_fallback", "table_truncated")  # owned by ingest_page
FIGURE_MIN_AREA = 0.04  # figures under 4% of the page (logos, icons) get no vision description
# Docling figure classes worth a vision description (numbers, structure). Photos, logos, icons,
# signatures, screenshots and "other" keep only their label, caption and inner text.
DESCRIBE_LABELS = {"bar_chart", "line_chart", "pie_chart", "scatter_plot", "box_plot", "flow_chart",
                   "geographical_map", "topographical_map", "table", "engineering_drawing",
                   "chemistry_structure"}

VISION_OCR_PROMPT = (
    "Transcribe all text on this scanned page exactly as written, in reading order. "
    "Keep numbers, dates and table rows exact. Separate paragraphs with blank lines. "
    "Output only the transcription."
)
FIGURE_PROMPT = (
    "Describe this figure from a document so it can be searched and quoted. State: the chart or "
    "diagram type; the title; the axes with their units; the series or categories; every labelled "
    "value (keep numbers exactly as printed); and the main trends and comparisons, in plain sentences. "
    "For a diagram, name each component and how they connect. Output only the description."
)


class PausePage(Exception):
    """Every LLM provider is out of quota: stop this page and resume later."""

    def __init__(self, resume_after):
        self.resume_after = resume_after
        super().__init__(f"LLM quota exhausted until {resume_after}")


# ---------------------------------------------------------------- LLM helpers (optional)


def _llm():
    """The LLM client module if it exists and a vision provider has a key, else None."""
    try:
        from docqa.llm import client
    except ImportError:
        return None
    return client if client.is_configured("vision") else None


def _vision_ocr(path, mime, page_no, doc_id) -> tuple[str, int] | None:
    """(text, tokens) from a vision model for a low-text scanned page, or None if unavailable."""
    from docqa.ingest.parse import render_page_png

    client = _llm()
    if client is None:
        return None
    try:
        r = client.vision(VISION_OCR_PROMPT, render_page_png(path, mime, page_no),
                          purpose="vision_ocr", doc_id=doc_id, max_tokens=4000)
    except client.QuotaExhausted as e:
        raise PausePage(e.resume_after) from e  # page content depends on it: pause, do not fail
    except client.LLMError as e:
        log.warning("vision OCR failed for %s p%s: %s", doc_id, page_no, e)
        return None
    return r.text.strip(), r.prompt_tokens + r.completion_tokens


def wants_description(f: dict) -> bool:
    """A figure gets a vision description if it is a chart/diagram (or unclassified) and not tiny."""
    b = f["bbox"]
    if f.get("image") is None or not b or (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]) < FIGURE_MIN_AREA:
        return False
    return f.get("label") is None or f["label"] in DESCRIBE_LABELS  # None: classifier did not run


def figure_crop_path(chunk_id: str):
    """The figure image saved by the page job, so describe_figure does not re-run Docling."""
    return settings.data_dir / "figures" / f"{chunk_id}.png"


def _queue_descriptions(doc_id, chunks: list[dict], figures: list[dict],
                        path=None, mime: str | None = None, page_no: int | None = None) -> int:
    """Save crops of the figures worth describing and queue one describe_figure job each."""
    if _llm() is None:
        return 0
    from docqa.ingest.parse import render_crop_png

    queued = 0
    # figure_chunks() makes one chunk per figure, in order.
    for c, f in zip([c for c in chunks if c["chunk_type"] == "figure"], figures, strict=True):
        if not wants_description(f):
            continue
        crop_path = figure_crop_path(c["id"])
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        # Re-render described PDF figures at 2x so the vision model gets crisp 144 dpi text.
        if path is not None and mime == "application/pdf" and page_no is not None and f.get("bbox") and path.exists():
            crop_path.write_bytes(render_crop_png(path, page_no, f["bbox"], scale=2.0))
        else:
            f["image"].save(crop_path, format="PNG")
        describe_figure.configure(queueing_lock=f"figure:{c['id']}").defer(doc_id=str(doc_id), chunk_id=c["id"])
        queued += 1
    return queued


# ---------------------------------------------------------------- document status


def _refresh_document(doc_id, stage: str | None = None) -> None:
    """Recompute the document's status from its pages; defer finalize when none is pending."""
    c = db.fetch_one(
        """SELECT count(*) AS total,
                  count(*) FILTER (WHERE status = 'done') AS done,
                  count(*) FILTER (WHERE status IN ('queued', 'parsing', 'embedding')) AS pending,
                  count(*) FILTER (WHERE status = 'queued' AND last_error LIKE 'paused:%%') AS paused
           FROM pages WHERE doc_id = %s""",
        (doc_id,),
    )
    if c["total"] and c["pending"] == 0:
        try:  # the lock keeps two last pages finishing at once from queuing finalize twice
            finalize_document.configure(queueing_lock=f"finalize:{doc_id}").defer(doc_id=str(doc_id))
        except procrastinate.exceptions.AlreadyEnqueued:
            pass
        stage = "finalizing"
    status = "paused" if c["paused"] else "processing"
    db.execute(
        "UPDATE documents SET status = %s, stage = %s, updated_at = now() WHERE id = %s",
        (status, stage or f"{c['done']}/{c['total']} pages done", doc_id),
    )


def _page_failed(doc_id, page_no, error: str, started: float, final: bool) -> None:
    db.execute(
        """UPDATE pages SET status = %s, last_error = %s, ms = %s, updated_at = now()
           WHERE doc_id = %s AND page_no = %s""",
        ("failed" if final else "queued", error[:2000], int((time.monotonic() - started) * 1000), doc_id, page_no),
    )
    if final:
        db.execute("DELETE FROM flags WHERE doc_id = %s AND page_no = %s AND kind = 'parse_error'", (doc_id, page_no))
        db.execute(
            "INSERT INTO flags (doc_id, page_no, kind, detail) VALUES (%s, %s, 'parse_error', %s)",
            (doc_id, page_no, error[:2000]),
        )


# ---------------------------------------------------------------- tasks


@app.task(
    name="ingest_page",
    queue="ingest",
    pass_context=True,
    retry=procrastinate.RetryStrategy(max_attempts=MAX_RETRIES, exponential_wait=5),
)
def ingest_page(context: procrastinate.JobContext, doc_id: str, page_no: int) -> None:
    from pathlib import Path

    from docqa.ingest import parse
    from docqa.ingest.parse import PageParseError

    doc = db.fetch_one("SELECT filename, mime, path, page_count FROM documents WHERE id = %s", (doc_id,))
    page = db.fetch_one("SELECT status, attempts FROM pages WHERE doc_id = %s AND page_no = %s", (doc_id, page_no))
    if doc is None or page is None:
        log.info("document %s was deleted; skipping page %s", doc_id, page_no)
        return
    if page["status"] == "done":  # duplicate job for a finished page (or already processed in a batch)
        return

    can_batch = (
        doc["mime"] == "application/pdf"
        and settings.parse_batch_pages > 1
        and parse.parse_page is parse._DEFAULT_PARSE_PAGE  # tests monkeypatch parse.parse_page
    )
    batch = [{"page_no": page_no, "attempts": page["attempts"]}]
    need_ocr = None
    if can_batch:
        following = db.fetch_all(
            """SELECT page_no, attempts FROM pages
               WHERE doc_id = %s AND page_no > %s AND page_no < %s AND status = 'queued'
               ORDER BY page_no""",
            (doc_id, page_no, page_no + settings.parse_batch_pages),
        )
        expected = page_no + 1
        for row in following:
            if row["page_no"] != expected:
                break
            batch.append(row)
            expected += 1
        chars = parse.text_layer_chars_many(Path(doc["path"]), [r["page_no"] for r in batch])
        need_ocr = chars[page_no] < parse.SCANNED_TEXT_LAYER_CHARS
        # Keep only the leading contiguous pages sharing the same OCR mode.
        same_mode = [batch[0]]
        for row in batch[1:]:
            if (chars[row["page_no"]] < parse.SCANNED_TEXT_LAYER_CHARS) != need_ocr:
                break
            same_mode.append(row)
        batch = same_mode

    batch_nos = [r["page_no"] for r in batch]
    prior_attempts = {r["page_no"]: r["attempts"] for r in batch}
    started = time.monotonic()
    db.execute(
        """UPDATE pages SET status = 'parsing', attempts = attempts + 1, last_error = NULL, updated_at = now()
           WHERE doc_id = %s AND page_no = ANY(%s)""",
        (doc_id, batch_nos),
    )
    label = (
        f"parsing page {page_no}/{doc['page_count']}"
        if len(batch_nos) == 1
        else f"parsing pages {batch_nos[0]}-{batch_nos[-1]}/{doc['page_count']}"
    )
    _refresh_document(doc_id, label)
    final = context.job.attempts >= MAX_RETRIES  # job.attempts = earlier runs of this job
    try:
        if len(batch_nos) > 1:
            _process_page_batch(doc, doc_id, batch_nos, prior_attempts, need_ocr, started)
        else:
            _process_page(doc, doc_id, page_no, started, prior_attempts=prior_attempts[page_no])
    except PageParseError as e:  # deterministic: no retry
        _release_siblings(doc_id, batch_nos[1:])
        if _page_status(doc_id, page_no) != "done":
            _page_failed(doc_id, page_no, f"Docling could not parse the page: {e}", started, final=True)
    except PausePage as e:
        _release_siblings(doc_id, batch_nos[1:])
        if _page_status(doc_id, page_no) != "done":
            _page_failed(doc_id, page_no, f"paused: {e}", started, final=False)
            if e.resume_after:  # resume on its own once a provider has quota again
                try:
                    ingest_page.configure(queueing_lock=f"page:{doc_id}:{page_no}", schedule_at=e.resume_after).defer(
                        doc_id=doc_id, page_no=page_no
                    )
                except procrastinate.exceptions.AlreadyEnqueued:
                    pass
    except Exception as e:
        _release_siblings(doc_id, batch_nos[1:])
        _free_gpu_memory(force=True)
        if _page_status(doc_id, page_no) == "done":
            return  # batch finished page_no before a later sibling failed; siblings are back in queue
        _page_failed(doc_id, page_no, f"{type(e).__name__}: {e}", started, final=final)
        if db.fetch_one("SELECT 1 FROM documents WHERE id = %s", (doc_id,)) is None:
            return  # deleted mid-run: nothing to retry
        _refresh_document(doc_id)
        raise  # procrastinate retries with backoff unless this was the final attempt
    else:
        _free_gpu_memory(force=False)
    _refresh_document(doc_id)


def _page_status(doc_id: str, page_no: int) -> str | None:
    row = db.fetch_one("SELECT status FROM pages WHERE doc_id = %s AND page_no = %s", (doc_id, page_no))
    return row["status"] if row else None


def _release_siblings(doc_id: str, sibling_nos: list[int]) -> None:
    """Return un-finished batch siblings to 'queued' without charging them a retry attempt."""
    if not sibling_nos:
        return
    db.execute(
        """UPDATE pages SET status = 'queued', attempts = GREATEST(attempts - 1, 0), updated_at = now()
           WHERE doc_id = %s AND page_no = ANY(%s) AND status IN ('parsing', 'embedding')""",
        (doc_id, sibling_nos),
    )


def _free_gpu_memory(force: bool = False) -> None:
    """Return cached GPU blocks only on errors or when nearing the memory cap (avoids per-page stalls)."""
    import torch

    if not torch.cuda.is_available():
        return
    if not force:
        total = torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.memory_reserved() < total * 0.65:
            return
    torch.cuda.empty_cache()


def _store_page(doc_id: str, page_no: int, parsed, chunks: list[dict], flags: list[tuple[str, str]],
                dense: list[list[float]], sparse: list, tokens: int, started: float,
                prior_attempts: int, ms: dict, path, mime: str) -> None:
    """Persist one page's rows to Postgres and vectors to Qdrant, then mark it done."""
    from docqa.ingest import index

    idx_start = time.monotonic()
    # Postgres first, in one transaction: old rows for this page out, new rows in.
    with db.pool.connection() as conn, conn.transaction():
        key = (doc_id, page_no)
        # Unlink stitches pointing at this page's tables before deleting them (FK has no cascade).
        conn.execute(
            """UPDATE extracted_tables SET continued_from = NULL WHERE continued_from IN
               (SELECT id FROM extracted_tables WHERE doc_id = %s AND page_no = %s)""", key)
        for table in ("chunks", "extracted_tables", "entities"):
            conn.execute(f"DELETE FROM {table} WHERE doc_id = %s AND page_no = %s", key)
        conn.execute("DELETE FROM flags WHERE doc_id = %s AND page_no = %s AND kind = ANY(%s)",
                     (doc_id, page_no, list(PAGE_FLAG_KINDS)))
        for t in parsed.tables:
            conn.execute(
                """INSERT INTO extracted_tables (id, doc_id, page_no, caption, n_rows, n_cols, header, rows, markdown, bbox)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (t["id"], doc_id, page_no, t["caption"], t["n_rows"], t["n_cols"], Jsonb(t["header"]),
                 Jsonb(t["rows"]), t["markdown"], Jsonb(t["bbox"])),
            )
        for c in chunks:
            conn.execute(
                """INSERT INTO chunks (id, doc_id, page_no, chunk_type, text, heading_path, bboxes, table_id)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (c["id"], doc_id, page_no, c["chunk_type"], c["text"], c["heading_path"], Jsonb(c["bboxes"]),
                 c["table_id"]),
            )
        entities = [("heading", h) for h in parsed.headings] + [
            ("figure", f["caption"]) for f in parsed.figures if f["caption"]
        ]
        for kind, value in entities:
            conn.execute("INSERT INTO entities (doc_id, page_no, kind, value) VALUES (%s, %s, %s, %s)",
                         (doc_id, page_no, kind, value[:500]))
        for kind, detail in flags:
            conn.execute("INSERT INTO flags (doc_id, page_no, kind, detail) VALUES (%s, %s, %s, %s)",
                         (doc_id, page_no, kind, detail))

    # Then Qdrant. Skip delete_page on the very first run (no prior vectors exist).
    if prior_attempts > 0:
        index.delete_page(doc_id, page_no)
    index.upsert_chunks(chunks, dense, sparse)
    if db.fetch_one("SELECT 1 FROM documents WHERE id = %s", (doc_id,)) is None:
        index.delete_doc(doc_id)  # deleted while we were writing: do not leave orphan vectors
        return

    db.execute(
        """UPDATE pages SET status = 'done', width = %s, height = %s, ocr_used = %s, char_count = %s,
                  ms = %s, tokens = %s, last_error = NULL, updated_at = now()
           WHERE doc_id = %s AND page_no = %s""",
        (parsed.width, parsed.height, parsed.ocr_used, parsed.char_count,
         int((time.monotonic() - started) * 1000), tokens, doc_id, page_no),
    )
    ms["index"] = int((time.monotonic() - idx_start) * 1000)
    # Queued only once the page is done: a page re-run can no longer delete the chunk under the job.
    described = _queue_descriptions(doc_id, chunks, parsed.figures, path=path, mime=mime, page_no=page_no)
    import torch

    labels = ",".join(f.get("label") or "?" for f in parsed.figures)
    log.info("doc %s page %s done: %d chunks, %d tables, figures %d [%s] %d to describe, parse %d ms, "
             "chunk %d ms, embed %d ms, index %d ms, total %.1f s, GPU peak reserved %.0f MB",
             doc_id, page_no, len(chunks), len(parsed.tables), len(parsed.figures), labels, described,
             ms["parse"], ms["chunk"], ms["embed"], ms["index"], time.monotonic() - started,
             torch.cuda.max_memory_reserved() / 2**20)


def _prepare_page_chunks(doc_id: str, name: str, path, mime: str, page_no: int,
                         parsed, prev_heading: str | None) -> tuple[list[dict], list[tuple[str, str]], int]:
    from docqa.ingest import chunk
    from docqa.ingest.flags import page_flags

    flags = page_flags(parsed.char_count, parsed.ocr_used, len(parsed.tables), len(parsed.figures),
                       parsed.scores, parsed.errors)
    tokens, vision_text = 0, None
    if any(kind == "low_ocr" for kind, _ in flags):
        got = _vision_ocr(path, mime, page_no, doc_id)
        if got and got[0]:
            vision_text, tokens = got
            flags.append(("vision_fallback", f"text from vision OCR ({len(vision_text)} chars)"))
    chunks = chunk.build_chunks(parsed, doc_id, name, prev_heading)
    if vision_text:
        chunks += chunk.vision_text_chunks(parsed, doc_id, name, vision_text, prev_heading)
    flags += [("table_truncated", f"a row of table {c['table_id']} is longer than the embedding limit; "
               "its vector covers only the start (full table kept in extracted_tables)")
              for c in chunks if c.get("truncated")]
    return chunks, flags, tokens


def _process_page_batch(doc: dict, doc_id: str, page_nos: list[int], prior_attempts: dict[int, int],
                        need_ocr: bool, started: float) -> None:
    """Parse, chunk, batch-embed and store contiguous same-OCR-mode pages in one Docling call."""
    from pathlib import Path

    from docqa.ingest import embed, parse

    path, mime, name = Path(doc["path"]), doc["mime"], doc["filename"]
    t0 = time.monotonic()
    try:
        parsed_map = parse.parse_pages(path, mime, page_nos, ocr=need_ocr)
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            _free_gpu_memory(force=True)
        # Isolate a bad or VRAM-heavy page in the batch: release siblings and run just the first page alone.
        log.warning("batch parse failed for %s pages %s (%s); falling back to page %s",
                    doc_id, page_nos, exc, page_nos[0])
        _release_siblings(doc_id, page_nos[1:])
        _process_page(doc, doc_id, page_nos[0], started, prior_attempts=prior_attempts[page_nos[0]])
        return

    parse_ms_each = int((time.monotonic() - t0) * 1000 / len(page_nos))
    db.execute("UPDATE pages SET status = 'embedding', updated_at = now() WHERE doc_id = %s AND page_no = ANY(%s)",
               (doc_id, page_nos))

    prev = db.fetch_one(
        """SELECT value FROM entities WHERE doc_id = %s AND page_no < %s AND kind = 'heading'
           ORDER BY page_no DESC, id DESC LIMIT 1""",
        (doc_id, page_nos[0]),
    )
    prev_heading = prev["value"] if prev else None
    items = []
    for p in page_nos:
        c0 = time.monotonic()
        parsed = parsed_map[p]
        chunks, flags, tokens = _prepare_page_chunks(doc_id, name, path, mime, p, parsed, prev_heading)
        if parsed.headings:
            prev_heading = parsed.headings[-1]
        items.append({
            "page_no": p, "parsed": parsed, "chunks": chunks, "flags": flags,
            "tokens": tokens, "ms": {"parse": parse_ms_each, "chunk": int((time.monotonic() - c0) * 1000)},
        })

    # One batched GPU embed call across all pages in the batch instead of 3-7 chunks per call.
    e0 = time.monotonic()
    all_chunks = [c for it in items for c in it["chunks"]]
    all_dense = embed.embed_docs([c["embed_text"] for c in all_chunks])
    all_sparse = embed.sparse_docs([c["sparse_text"] for c in all_chunks])
    embed_ms_each = int((time.monotonic() - e0) * 1000 / len(page_nos))

    offset = 0
    for it in items:
        n = len(it["chunks"])
        it["ms"]["embed"] = embed_ms_each
        _store_page(doc_id, it["page_no"], it["parsed"], it["chunks"], it["flags"],
                    all_dense[offset:offset + n], all_sparse[offset:offset + n],
                    it["tokens"], started, prior_attempts[it["page_no"]], it["ms"], path, mime)
        offset += n


def _process_page(doc: dict, doc_id: str, page_no: int, started: float, prior_attempts: int = 1) -> None:
    """Parse, chunk, embed and store one page. Raises on any error (caller decides retry)."""
    from pathlib import Path

    from docqa.ingest import embed
    from docqa.ingest.parse import parse_page

    path, mime, name = Path(doc["path"]), doc["mime"], doc["filename"]
    ms, lap_start = {}, time.monotonic()  # per-stage timings for the "page done" log line

    def lap(stage: str) -> None:
        nonlocal lap_start
        now = time.monotonic()
        ms[stage], lap_start = int((now - lap_start) * 1000), now

    parsed = parse_page(path, mime, page_no)
    prev = db.fetch_one(
        """SELECT value FROM entities WHERE doc_id = %s AND page_no < %s AND kind = 'heading'
           ORDER BY page_no DESC, id DESC LIMIT 1""",
        (doc_id, page_no),
    )
    prev_heading = prev["value"] if prev else None
    lap("parse")  # Docling (layout, OCR, tables, figure classes)

    db.execute("UPDATE pages SET status = 'embedding', updated_at = now() WHERE doc_id = %s AND page_no = %s",
               (doc_id, page_no))
    chunks, flags, tokens = _prepare_page_chunks(doc_id, name, path, mime, page_no, parsed, prev_heading)
    lap("chunk")
    dense = embed.embed_docs([c["embed_text"] for c in chunks])
    sparse = embed.sparse_docs([c["sparse_text"] for c in chunks])
    lap("embed")
    _store_page(doc_id, page_no, parsed, chunks, flags, dense, sparse,
                tokens, started, prior_attempts, ms, path, mime)


def _figure_flag(doc_id, page_no: int, chunk_id: str, reason: str | None) -> None:
    """Replace this figure's vision_fallback flag (reason=None just clears it)."""
    db.execute("DELETE FROM flags WHERE doc_id = %s AND page_no = %s AND kind = 'vision_fallback' AND detail LIKE %s",
               (doc_id, page_no, f"figure {chunk_id}:%"))
    if reason:
        db.execute("INSERT INTO flags (doc_id, page_no, kind, detail) VALUES (%s, %s, 'vision_fallback', %s)",
                   (doc_id, page_no, f"figure {chunk_id}: description unavailable, caption and figure text "
                                     f"kept: {reason[:300]}"))


@app.task(
    name="describe_figure",
    queue="vision",
    pass_context=True,
    retry=procrastinate.RetryStrategy(max_attempts=MAX_RETRIES, exponential_wait=5),
)
def describe_figure(context: procrastinate.JobContext, doc_id: str, chunk_id: str) -> None:
    """Append a vision description to one figure chunk, then re-embed and re-index that chunk."""
    from docqa.ingest import chunk, embed, index

    crop = figure_crop_path(chunk_id)
    row = db.fetch_one(
        """SELECT c.page_no, c.text, c.heading_path, c.table_id, d.filename
           FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id = %s""",
        (chunk_id,),
    )
    if row is None:  # document deleted (chunks cascade)
        crop.unlink(missing_ok=True)
        return
    if "\nDescription: " in row["text"]:  # duplicate job: already described
        return
    client = _llm()
    if client is None or not crop.exists():
        _figure_flag(doc_id, row["page_no"], chunk_id, "no vision provider configured" if client is None
                     else "figure image missing")
        return
    try:
        r = client.vision(FIGURE_PROMPT, crop.read_bytes(), purpose="figure_caption", doc_id=doc_id, max_tokens=800)
    except client.QuotaExhausted as e:
        _figure_flag(doc_id, row["page_no"], chunk_id, str(e))  # visible while paused; cleared on success
        if e.resume_after:  # run again once a provider has quota (the crop is kept)
            try:
                describe_figure.configure(queueing_lock=f"figure:{chunk_id}", schedule_at=e.resume_after).defer(
                    doc_id=doc_id, chunk_id=chunk_id)
            except procrastinate.exceptions.AlreadyEnqueued:
                pass
        return
    except client.LLMError as e:
        log.warning("figure description failed for %s chunk %s: %s", doc_id, chunk_id, e)
        if context.job.attempts < MAX_RETRIES:
            raise  # procrastinate retries with backoff
        _figure_flag(doc_id, row["page_no"], chunk_id, str(e))
        return

    text = f"{row['text']}\nDescription: {r.text.strip()}"
    embed_text, sparse_text = chunk.embed_inputs(text, row["filename"], row["heading_path"])
    dense, sparse = embed.embed_docs([embed_text]), embed.sparse_docs([sparse_text])
    updated = db.fetch_one("UPDATE chunks SET text = %s WHERE id = %s RETURNING id", (text, chunk_id))
    if updated is None:  # deleted while the vision call ran
        crop.unlink(missing_ok=True)
        return
    db.execute("UPDATE pages SET tokens = tokens + %s WHERE doc_id = %s AND page_no = %s",
               (r.prompt_tokens + r.completion_tokens, doc_id, row["page_no"]))
    _figure_flag(doc_id, row["page_no"], chunk_id, None)
    point = {"id": chunk_id, "doc_id": doc_id, "doc_name": row["filename"], "page_no": row["page_no"],
             "chunk_type": "figure", "table_id": row["table_id"], "heading_path": row["heading_path"], "text": text}
    index.upsert_chunks([point], dense, sparse)  # same point id: replaces the caption-only vectors
    if db.fetch_one("SELECT 1 FROM documents WHERE id = %s", (doc_id,)) is None:
        index.delete_doc(doc_id)  # deleted while we were writing: do not leave an orphan vector
    crop.unlink(missing_ok=True)


# Higher priority than page jobs, so a finished document is finalized right away instead of
# waiting behind every queued page of the whole corpus (one worker runs jobs by priority, then FIFO).
@app.task(name="finalize_document", queue="ingest", priority=10)
def finalize_document(doc_id: str) -> None:
    from docqa.ingest.flags import find_split_tables

    if db.fetch_one("SELECT 1 FROM documents WHERE id = %s", (doc_id,)) is None:
        return
    tables = db.fetch_all(
        "SELECT id::text, page_no, n_cols, bbox, caption FROM extracted_tables WHERE doc_id = %s", (doc_id,)
    )
    text_rows = db.fetch_all(
        "SELECT page_no, bboxes FROM chunks WHERE doc_id = %s AND chunk_type = 'text'", (doc_id,)
    )
    text_boxes: dict[int, list[dict]] = {}
    for row in text_rows:
        for b in row["bboxes"] or []:
            text_boxes.setdefault(b.get("page_no", row["page_no"]), []).append(b)
    for t in tables:
        tb = t.get("bbox")
        if not tb:
            continue
        boxes = text_boxes.get(t["page_no"], [])
        # Ignore page headers (y1 <= 0.08) and footers (y0 >= 0.92).
        t["has_text_below"] = any(tb["y1"] - 0.005 <= b["y0"] < 0.92 for b in boxes)
        t["has_text_above"] = any(0.08 < b["y1"] <= tb["y0"] + 0.005 for b in boxes)
    pages = {t["id"]: t["page_no"] for t in tables}

    # Recompute stitching from scratch so finalize can run any number of times.
    with db.pool.connection() as conn, conn.transaction():
        conn.execute("UPDATE extracted_tables SET continued_from = NULL WHERE doc_id = %s", (doc_id,))
        conn.execute("DELETE FROM flags WHERE doc_id = %s AND kind = 'split_table'", (doc_id,))
        for first, cont in find_split_tables(tables):
            conn.execute("UPDATE extracted_tables SET continued_from = %s WHERE id = %s", (first, cont))
            conn.execute(
                "INSERT INTO flags (doc_id, page_no, kind, detail) VALUES (%s, %s, 'split_table', %s)",
                (doc_id, pages[cont], f"table continues from page {pages[first]} (stitched as one table)"),
            )

    c = db.fetch_one(
        """SELECT count(*) AS total, count(*) FILTER (WHERE status = 'done') AS done,
                  count(*) FILTER (WHERE status = 'failed') AS failed
           FROM pages WHERE doc_id = %s""",
        (doc_id,),
    )
    if c["done"] == c["total"]:
        status, error = "done", None
    else:
        status = "failed" if c["done"] == 0 else "partial"
        error = f"{c['failed']} of {c['total']} pages failed (see flags); use retry to re-run them"
    db.execute(
        "UPDATE documents SET status = %s, stage = 'done', error = %s, updated_at = now() WHERE id = %s",
        (status, error, doc_id),
    )
