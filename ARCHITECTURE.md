# Architecture & Trade-offs

```
 Browser (React)                    FastAPI :8010                      Worker process
 Library / Ask / Metrics  ──HTTP──▶ upload, ask (SSE), tables,  ──jobs──▶ ingest queue (GPU, 1 at a time)
 PDF viewer + highlights  ◀──SSE─── metrics, retry                       vision queue (network, 3 at a time)
                                     │  LangGraph Q&A graph                │  Docling → chunk → embed → index
                                     ▼                                     ▼
                         Postgres 17 (truth + queue + checkpoints)   Qdrant 1.21 (dense + BM25 vectors)
```

## What is used, where, and why

| Concern | Choice | Where | Why |
|---|---|---|---|
| Parsing | Docling 2.x: layout model, TableFormer tables, RapidOCR for scans, picture classifier | `ingest/parse.py` | One local library for multi-column layout, table structure with cell bboxes, OCR and figure detection. No per-page API cost. |
| Chunking | Docling `HybridChunker` (heading-aware, token-bounded) | `ingest/chunk.py` | Keeps headings with their text. Tables are one chunk each, so a table is never split mid-row. |
| Embeddings | `google/embeddinggemma-2` (768-d, bf16, local GPU) | `ingest/embed.py` | Strong small retrieval model that runs locally in about 200 ms per page. |
| Keyword search | fastembed `Qdrant/bm25` sparse vectors | `ingest/embed.py` | Exact terms ("EMEA", "Note 7", tickers) that dense vectors blur. |
| Vector store | Qdrant: named `dense` + sparse `bm25` vectors, server-side RRF fusion | `ingest/index.py`, `qa/retrieve.py` | Hybrid search in one query, with filtering by document. |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder (sigmoid 0..1) | `qa/rerank.py` | Precision on the top results, plus a calibrated 0..1 score that drives dynamic top-k. |
| System of record | Postgres: documents, pages, chunks, tables (markdown + bbox), entities, flags, LLM calls, queries | `schema.sql` | Relational truth, exact table text for the prompt, per-document and per-query accounting. |
| Job queue | procrastinate (Postgres-backed) | `ingest/tasks.py`, `worker.py` | Retries, locks, priorities and periodic jobs with no extra service (no Redis). |
| Q&A orchestration | LangGraph + `PostgresSaver` checkpoints | `qa/graph.py` | Explicit steps (contextualize → retrieve → gate → answer → verify → retry/refuse), resumable runs, conversation memory per `thread_id`. |
| LLMs | Free tiers (Gemini, Groq, OpenRouter, SambaNova) through the OpenAI SDK | `llm/` | One client for every provider, with a fallback chain and a shared rate limiter. |
| API | FastAPI with native SSE | `api/main.py` | Streams status and tokens to the UI. |
| Frontend | React 19 + Vite, shadcn/ui, TanStack Query, react-pdf, motion | `web/` | Split-screen Ask page: streaming answer beside a PDF viewer with citation highlights. |

## Storage and retrieval design: hybrid

Each page's content is stored twice. Postgres holds the exact content: table markdown, cell-level
bboxes, headings and page rows. Qdrant holds the searchable copy: one point per chunk, with a dense
vector, a BM25 vector, and a payload holding the document, page and bboxes.
At question time, Qdrant finds the candidates, the reranker orders them, and Postgres supplies the
full table text that goes into the prompt.

| Option | Failure mode | Decision |
|---|---|---|
| Chunks + vectors only | Tables lose their row and column meaning when split. Numbers get paraphrased. Exact terms (codes, tickers) are missed by dense search. | Kept for narrative questions, plus BM25 and whole-table chunks. |
| Relational tables + LLM-written SQL | OCR'd and merged headers make schemas unreliable. Each 10-K uses different row labels. Generated SQL fails or silently returns wrong rows. Narrative questions are not covered at all. | Rejected as the main path. Tables are still stored relationally for exact text and the table viewer. |
| **Hybrid (chosen)** | Two stores to keep consistent. | A page's rows in both stores are deleted and rewritten as one unit, so a retried page never leaves duplicates. Points whose Postgres row is gone are skipped. |

**Retrieval strategies** (`qa/retrieve.py`, compared by `eval/retrieval_bench.py`): dense, bm25,
hybrid_rrf, hybrid_rerank, **hybrid_rerank_dynamic** (the default), and multi_query.
- **Dynamic top-k:** scaled by how confident the reranker is. A strong top match (score near 1) sends
  15 hits; a weak one (near 0) sends up to 30, so the LLM gets more context when retrieval is unsure.
- **Evidence budget:** capped at 10k tokens.
- **Cross-document questions** ("compare A and B") are split into one sub-query per company, and every
  document is guaranteed at least one hit.
- **Shortcuts:** "Figure N" questions use an exact caption lookup. Whole-document questions
  ("summarize this PDF") return the opening pages.

## Ingestion, checkpointing and retry

1. **Upload:** the API stores the file (deduplicated by sha256), creates a `documents` row and one
   `pages` row per page, and queues the page jobs.
2. **`ingest_page` job:** converts a run of up to 8 consecutive pages in one Docling call.
   Each page is then chunked, embedded and indexed, and marked `done` on its own.
   **The page rows are the checkpoint.** A retry or a worker restart only processes pages that are
   not `done`, so a failure on page 37 of 50 resumes at page 37.
3. **Retries:**
   - Transient errors are retried automatically (procrastinate retries at 5 s and 25 s).
   - A page that keeps failing is marked `failed` and flagged. The rest of the document continues.
   - The Library's Retry button re-queues only the failed pages.
4. **Recovery jobs:**
   - Every minute: jobs left running by a crashed worker are re-queued.
   - Every 10 minutes: documents paused by an LLM quota are resumed.
   - Daily: old queue rows and old Q&A checkpoints are deleted.
5. **Figures:**
   - Docling's picture classifier keeps only charts, diagrams, maps and table images; logos and photos are skipped.
   - The figure chunk is indexed at once with its caption.
   - A separate `describe_figure` job on the `vision` queue adds an LLM description and re-embeds the chunk.
     The GPU worker never waits on the network.
6. **`finalize_document`:** detects tables that continue across a page break and links them with
   `continued_from`.

**Born-digital vs scanned pages:** pages with a usable text layer skip OCR. Pages with a broken or
missing text layer get RapidOCR. Pages where OCR still finds little text fall back to the vision
model (about 2.6% of pages).

## Citation verification and refusal

1. **Gate:** if retrieval finds nothing at all, the system refuses without calling the LLM.
   Otherwise the LLM decides whether the evidence answers the question. A fixed relevance-score
   threshold was removed, because it refused answerable questions whose wording differs from the source.
2. **Answer:**
   - The model sees evidence blocks labelled `[C1]..[Cn]`, each with document, page and section.
   - It returns JSON: an answer with `[Cn]` before every sentence's period, plus one short verbatim
     quote per cited block.
   - If nothing in the evidence addresses the question, it returns `refuse` with a reason.
3. **Verify** (`qa/verify.py`, pure functions):
   - Every cited label must exist.
   - Every quote must fuzzy-match its block (rapidfuzz ≥ 80).
   - Every number in the answer must appear in a cited block. Commas, %, currency, scale words,
     parenthesised negatives and rounding are normalised first.
   - Calculations are written as `{{a - b}}`. The server evaluates them with a safe AST + `Decimal`
     evaluator, but only if every operand appears in the cited source. The model never states a
     computed number itself.
4. **Retry once** with the list of failures, then refuse if it still fails. An unverified answer is
   never shown.
5. **Citations in the UI:** each `[n]` maps to its chunk's document, page and bboxes. Clicking it
   opens the PDF at that page and highlights the region or table.

## No silent data loss

Problems are written to the `flags` table and shown in the Library, per document and per page:

| Flag | Raised when |
|---|---|
| `empty_page` | Docling found no text, tables or figures on the page. |
| `low_ocr` | A scanned page has little OCR text or low OCR confidence. |
| `parse_error` | Partial conversion, poor Docling confidence, or a page that failed after all retries. |
| `split_table` | A table continues across a page break. |
| `vision_fallback` | A chart description or vision OCR failed. The caption-only chunk is kept. |

Docling's own warnings, such as table cells it could not place in the grid, go to the worker log.

## Rate limits, cost and tracking

- **Shared rate limiter:** a Postgres-backed window limiter is shared by every process. Each call
  first reserves its request and estimated tokens against per-minute and per-day limits, set to
  about 80% of each free tier, then the real usage is settled afterwards.
- **Fallback:**
  - A provider returning 429 is cooled down for its `Retry-After` time.
  - A daily cap marks it exhausted until its reset time.
  - The next provider in the chain is tried.
  - When every provider is out, ingestion pauses the document and Q&A returns a clear quota message.
- **Tracking:** every LLM call is logged in `llm_calls` (provider, model, tokens, latency, status).
  Pages store their processing time and tokens. Queries store retrieval time, total time and tokens.
  The Metrics page shows tokens, latency and failure rates per provider, per document and per query.
- **Cost:** local models handle parsing, OCR, embedding and reranking, so LLM tokens are spent only on
  answers and on the few figures worth describing.

## Scalability

- **More ingestion workers:** jobs are claimed with Postgres row locks, so more workers on more GPU
  machines process the same queue with no coordination code. Page-level jobs spread one large PDF
  across workers. Vision jobs scale separately, since they are network-bound.
- **More API servers:** the API is stateless. Conversation state is in Postgres checkpoints and rate
  limits are shared through Postgres, so API replicas can sit behind a load balancer.
- **Query latency stays predictable as the corpus grows:**
  - Qdrant search is approximate (HNSW), so it does not slow down linearly with corpus size.
  - Questions are filtered to the selected documents.
  - The reranker always scores a fixed 40 candidates.
  - The evidence budget caps prompt size.
  - Beyond one machine, Qdrant shards the collection, and Postgres gets read replicas for the hydrate
    and metrics queries.
- **Measured here** (RTX 3050 4 GB, one worker):
  - About 0.2–2 s per page, depending on tables and OCR.
  - About 1 s for retrieval plus reranking, warm.
  - About 2–4 s end to end with Gemini Flash-Lite.

## Known limitations

- The free-tier daily quotas limit how many eval questions run per day. 100 questions take about a
  day's Gemini quota.
- TableFormer runs in FAST mode to fit a 4 GB GPU. Set `TABLE_MODE=accurate` for harder tables, at
  about 2× the time.
- Docling's dropped-cell warnings are logged, not yet stored as flags.
- Local only. Background jobs need a long-running worker with a GPU, which serverless hosting
  (Vercel, Netlify) cannot provide.
