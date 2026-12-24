"""Ingestion worker: `uv run python -m docqa.worker`.

Prepares Postgres (app schema + procrastinate schema) and the Qdrant collection, then runs two
procrastinate workers in this one process, sharing the loaded models:
- "ingest": page jobs one at a time (Docling and EmbeddingGemma share a 4 GB GPU)
- "vision": figure descriptions, 3 at a time (they mostly wait on the LLM API, then re-embed one chunk)

Periodic maintenance tasks (they run on the ingest worker, between pages; priority 20 so they do not
wait behind every queued page of the corpus):
- every minute: re-queue jobs left 'doing' by a crashed worker (procrastinate's stalled-jobs recipe)
- every 10 minutes: re-queue pages of 'paused' documents (LLM quota may have reset)
- daily: delete finished queue jobs older than 3 days, prune old LangGraph checkpoints
"""

import asyncio
import logging
import sys

import procrastinate
from procrastinate import builtin_tasks

from docqa import db
from docqa.ingest import index
from docqa.ingest.pipeline import enqueue_pages
from docqa.ingest.tasks import app

log = logging.getLogger("docqa.worker")

# Cap this process's share of the 4 GB GPU. Peak *allocated* memory is ~2.3 GB (Docling layout +
# TableFormer + EasyOCR + EmbeddingGemma), but without a cap the caching allocator fragments to
# ~4 GB on full-page scans. At the cap, PyTorch frees cached blocks and retries instead.
GPU_MEMORY_FRACTION = 0.7


@app.periodic(cron="* * * * *")
@app.task(name="retry_stalled_jobs", queue="ingest", queueing_lock="retry_stalled_jobs", pass_context=True,
          priority=20)
async def retry_stalled_jobs(context: procrastinate.JobContext, timestamp: int) -> None:
    """Every minute: jobs whose worker stopped sending heartbeats (crash, kill) go back to the queue."""
    for job in await context.app.job_manager.get_stalled_jobs():
        log.warning("re-queuing stalled job %s %s", job.id, job.task_kwargs)
        await context.app.job_manager.retry_job(job)


@app.periodic(cron="*/10 * * * *")
@app.task(name="resume_paused_documents", queue="ingest", queueing_lock="resume_paused_documents", priority=20)
def resume_paused_documents(timestamp: int) -> None:
    """Paused pages run again; if the quota is still gone they pause again (no work is lost)."""
    for doc in db.fetch_all("SELECT id::text FROM documents WHERE status = 'paused'"):
        enqueue_pages(doc["id"])  # queueing locks skip pages that already wait (e.g. scheduled resume)


@app.periodic(cron="30 3 * * *")
@app.task(name="daily_cleanup", queue="ingest", queueing_lock="daily_cleanup", pass_context=True, priority=20)
async def daily_cleanup(context: procrastinate.JobContext, timestamp: int) -> None:
    await builtin_tasks.remove_old_jobs(context, max_hours=72, remove_failed=True, remove_cancelled=True,
                                        remove_aborted=True)
    try:  # owned by the Q&A package; skip quietly until it exists
        from docqa.qa.graph import prune_checkpoints
    except ImportError:
        return
    await asyncio.to_thread(prune_checkpoints)


async def main() -> None:
    async with app.open_async():
        # procrastinate's schema is not idempotent, so apply it only when missing.
        if not db.fetch_one("SELECT to_regclass('procrastinate_jobs') IS NOT NULL AS ok")["ok"]:
            await app.schema_manager.apply_schema_async()
        await asyncio.gather(
            app.run_worker_async(queues=["ingest"], concurrency=1, name="ingest"),
            app.run_worker_async(queues=["vision"], concurrency=3, name="vision"),
        )


if __name__ == "__main__":
    # stdout (not the default stderr) and force=True, so the "page done" lines show in the worker output.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout, force=True)
    import torch

    from docqa.config import settings

    torch.set_num_threads(settings.cpu_threads)  # CPU ops between GPU bursts (default: physical cores)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    db.init_schema()
    index.ensure_collection()
    try:
        # psycopg's async mode does not work with Windows' default Proactor event loop.
        asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
    finally:
        db.pool.close()
