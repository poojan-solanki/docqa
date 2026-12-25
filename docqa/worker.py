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
import os
import signal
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

# Stop (Ctrl+C / SIGTERM): running jobs get this long to finish, then the process exits anyway.
# A second signal exits at once. Either way an interrupted page is not lost: its worker's heartbeat
# stops, so retry_stalled_jobs re-queues it when a worker runs again.
SHUTDOWN_GRACE_SECONDS = 30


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


def _exit_now(code: int) -> None:
    """Leave without waiting for job threads: a page job (Docling, OCR) cannot be interrupted and
    procrastinate would wait for it, and so would interpreter exit. Releases the GPU immediately."""
    logging.shutdown()
    os._exit(code)


async def main() -> None:
    async with app.open_async():
        # procrastinate's schema is not idempotent, so apply it only when missing.
        if not db.fetch_one("SELECT to_regclass('procrastinate_jobs') IS NOT NULL AS ok")["ok"]:
            await app.schema_manager.apply_schema_async()
        # One signal handler for both workers. With procrastinate's own (one per worker), the second
        # worker's handler replaced the first's: a stop only reached the "vision" worker, and on its
        # way out it restored asyncio's no-op handler, so every later Ctrl+C / SIGTERM was ignored.
        options = {"install_signal_handlers": False, "shutdown_graceful_timeout": SHUTDOWN_GRACE_SECONDS}
        workers = [
            asyncio.create_task(app.run_worker_async(queues=["ingest"], concurrency=1, name="ingest", **options)),
            asyncio.create_task(app.run_worker_async(queues=["vision"], concurrency=3, name="vision", **options)),
        ]
        loop = asyncio.get_running_loop()
        stopping = False

        def on_stop() -> None:
            nonlocal stopping
            if stopping:
                log.warning("second stop signal: exiting now")
                _exit_now(130)
            stopping = True
            log.info("stopping: running jobs get up to %d s to finish (stop again to quit now)",
                     SHUTDOWN_GRACE_SECONDS)
            for task in workers:
                task.cancel()  # procrastinate turns this into a graceful worker stop
            loop.call_later(SHUTDOWN_GRACE_SECONDS + 5, lambda: (
                log.warning("jobs still running after %d s: exiting anyway", SHUTDOWN_GRACE_SECONDS),
                _exit_now(1)))

        def on_worker_done(task: asyncio.Task) -> None:
            if not stopping and not task.cancelled() and task.exception():
                log.error("a worker failed; stopping the other", exc_info=task.exception())
                on_stop()  # as before: one worker dying ends the process instead of limping on

        for task in workers:
            task.add_done_callback(on_worker_done)
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, on_stop)
        await asyncio.gather(*workers, return_exceptions=True)  # failures were logged by on_worker_done
        if stopping:
            log.info("workers stopped")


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
    _exit_now(0)  # do not wait on idle job threads (asyncio.run already waited up to its own limit)
