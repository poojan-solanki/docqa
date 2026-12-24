"""Entry points used by the API and scripts: register a file, queue its pages, retry failures."""

import hashlib
import shutil
from pathlib import Path

import procrastinate

from docqa import db
from docqa.config import settings
from docqa.ingest.tasks import finalize_document, ingest_page

MIME_BY_SUFFIX = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def register_document(path: Path, filename: str, source: str = "upload") -> tuple[str, bool]:
    """Copy the file under data/uploads and create the documents + pages rows.

    Returns (doc_id, duplicate). Identical bytes (same sha256) return the existing document.
    A file that cannot be opened is still registered, as 'failed' with the error, so it is
    visible in the library instead of disappearing.
    """
    from docqa.ingest.parse import count_pages

    path = Path(path)
    digest = _sha256(path)
    existing = db.fetch_one("SELECT id::text FROM documents WHERE sha256 = %s", (digest,))
    if existing:
        return existing["id"], True

    suffix = path.suffix.lower() if path.suffix.lower() in MIME_BY_SUFFIX else Path(filename).suffix.lower()
    if suffix not in MIME_BY_SUFFIX:
        raise ValueError(f"unsupported file type: {filename}")
    mime = MIME_BY_SUFFIX[suffix]
    dest = settings.data_dir / "uploads" / f"{digest}{suffix}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copyfile(path, dest)  # the caller may delete its file right after this call

    try:
        page_count, status, error = count_pages(dest, mime), "queued", None
    except Exception as e:  # corrupt / encrypted PDF
        page_count, status, error = None, "failed", f"cannot open file: {e}"

    row = db.fetch_one(
        """INSERT INTO documents (filename, sha256, mime, path, source, page_count, status, stage, error)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (sha256) DO NOTHING RETURNING id::text""",
        (filename, digest, mime, str(dest), source, page_count, status, status, error),
    )
    if row is None:  # a concurrent upload of the same file won the insert
        return db.fetch_one("SELECT id::text FROM documents WHERE sha256 = %s", (digest,))["id"], True
    if page_count:
        db.execute(
            "INSERT INTO pages (doc_id, page_no) SELECT %s, n FROM generate_series(1, %s) AS n",
            (row["id"], page_count),
        )
    return row["id"], False


def enqueue_pages(doc_id) -> int:
    """Queue one ingest_page job per page that is not 'done'. Safe to call repeatedly."""
    pages = db.fetch_all("SELECT page_no FROM pages WHERE doc_id = %s AND status <> 'done' ORDER BY page_no",
                         (doc_id,))
    queued = 0
    for p in pages:
        try:  # the lock skips pages that already have a waiting job
            ingest_page.configure(queueing_lock=f"page:{doc_id}:{p['page_no']}").defer(
                doc_id=str(doc_id), page_no=p["page_no"]
            )
            queued += 1
        except procrastinate.exceptions.AlreadyEnqueued:
            pass
    if not pages and db.fetch_one("SELECT 1 FROM pages WHERE doc_id = %s LIMIT 1", (doc_id,)):
        try:  # every page is done already: make sure the final status gets written
            finalize_document.configure(queueing_lock=f"finalize:{doc_id}").defer(doc_id=str(doc_id))
        except procrastinate.exceptions.AlreadyEnqueued:
            pass
    return queued


def retry_document(doc_id) -> int:
    """Reset pages that are not done and queue them again. Done pages are kept (checkpoint)."""
    db.execute(
        "UPDATE pages SET status = 'queued', updated_at = now() WHERE doc_id = %s AND status <> 'done'",
        (doc_id,),
    )
    db.execute(
        "UPDATE documents SET status = 'queued', stage = 'retry queued', error = NULL, updated_at = now() "
        "WHERE id = %s AND page_count IS NOT NULL",
        (doc_id,),
    )
    return enqueue_pages(doc_id)
