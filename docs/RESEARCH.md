# Technology research and audit checklist

Date: 2026-12-24. Scope: every technology in `docs/PLAN.md`. Versions were checked with `uv pip list`:
langgraph 1.3.6, langgraph-checkpoint-postgres 3.3.0, docling 2.159.2, docling-core 2.110.0,
sentence-transformers 6.3.0, transformers 5.27.1, qdrant-client 1.21.0, fastembed 0.10.0,
procrastinate 3.12.0, fastapi 0.168.4, psycopg 3.3.11, torch 2.14.1+cu130.
`SP` below means `.venv/Lib/site-packages`. Every claim cites an installed source file or a URL.

The installed skills (`~/.claude/skills/langgraph/SKILL.md`, `~/.claude/skills/langchain-build-agent/SKILL.md`)
have no reference folders. Their guidance is: use LangGraph for explicit sequencing, branching and
workflow control; use a direct model call when no agent loop is needed; check APIs against the installed
version. Our Q&A flow is a fixed workflow (retrieve, gate, answer, verify), so LangGraph `StateGraph` with
direct LLM calls is the correct layer. Deep Agents or `create_agent` would add a tool loop we do not need.

---

## 1. LangGraph (Q&A state, checkpointing, conversation memory)

**Recommended configuration**
- `StateGraph(TypedDict)` with `Annotated[list[AnyMessage], add_messages]` for the conversation. All
  other fields are per-turn and are reset in the input of each new turn (the current `graph.py` does this).
- `PostgresSaver(pool)` (sync). The pool must use `autocommit=True` and `row_factory=dict_row`.
  `from_conn_string` also sets `prepare_threshold=0` (SP `langgraph/checkpoint/postgres/__init__.py:82`).
  That setting matters only behind PgBouncer, so our direct Postgres is fine without it. Call `setup()` once
  per process. It is idempotent because it uses a migrations table.
- Durability: `Durability = Literal["sync","async","exit"]`. `async` is the default. It writes the
  checkpoint while the next step runs, so a crash can lose the last step (SP `langgraph/types.py:100`).
  Keep `async` for Q&A. Use `exit` only for runs that never need a mid-run resume.
  `ShallowPostgresSaver` is deprecated: use `durability="exit"` instead
  (SP `checkpoint/postgres/shallow.py:192`).
- `RetryPolicy(max_attempts, initial_interval=0.5, backoff_factor=2, jitter=True, retry_on=default_retry_on)`
  (SP `langgraph/types.py:497`). `default_retry_on` does NOT retry `ValueError`, `TypeError`, `RuntimeError`,
  `LookupError` or `OSError` (except `ConnectionError`). It retries httpx/requests 5xx and every other
  exception (SP `langgraph/_internal/_retry.py`). Our `LLMError(RuntimeError)` is therefore not retried by
  the node. This is correct, because `docqa.llm.client` already does fallback. psycopg and Qdrant
  exceptions are retried.
- Streaming: `stream_mode="custom"` with `get_stream_writer()` is right for us. The `"messages"` mode only
  captures LangChain chat-model tokens, and we call the `openai` SDK directly (SP `langgraph/types.py:133`).
  If you also need node updates, pass `stream_mode=["custom","updates"]`. `version="v2"` gives typed
  `StreamPart` dicts (SP `langgraph/types.py:329-421`).
- New input on a thread that has unfinished tasks is safe. The loop discards the unfinished tasks of the
  previous checkpoint before it applies the input (SP `langgraph/pregel/_loop.py`, comment "discard any
  unfinished tasks from previous checkpoint"). Resume a crashed run with `graph.invoke(None, same_config)`.

**Native features to use instead of custom code**
- `PostgresSaver.prune(thread_ids, strategy="keep_latest")` keeps only the latest checkpoint per thread, so
  the conversation still continues. `strategy="delete"` and `delete_thread(id)` remove a thread completely
  (SP `checkpoint/postgres/__init__.py:386-470`). Run `prune` from a procrastinate periodic task, and run
  `delete_thread` when a conversation is deleted.
- To cap stored history, return `RemoveMessage(id=...)` for old messages from `finish_node`. The
  `add_messages` reducer then deletes them. The current slice `[-HISTORY_MESSAGES:]` for the rewrite prompt
  is fine; `langchain_core.messages.trim_messages` is only needed for token-based trimming.
- `CachePolicy(key_func, ttl)` together with `compile(cache=InMemoryCache())`. Only memory and redis cache
  backends ship (SP `langgraph/cache/`). This is optional, for repeated eval questions on the `retrieve`
  node. Use a short TTL because new ingests change results.
- `TimeoutPolicy` / `add_node(timeout=...)` exists, but it raises for sync nodes
  (SP `langgraph/_internal/_timeout.py`, "Node ... is sync"). Keep timeouts in the openai client.
- `get_state_history(config)` gives a per-step trace of a query (for example, why it was refused). Use it
  for debugging and audits. No endpoint is needed.
- `DeltaChannel` (storage-efficient message history) is beta (SP `langgraph/channels/delta.py`). Do not use it.
- `PostgresStore` (cross-thread long-term memory) is not useful here: we have one local user and no
  per-user facts. Skip it.

**Ingestion as a LangGraph graph? Recommendation: no. Keep procrastinate and page rows.**
- A `Send` per page would give per-page tasks. LangGraph also saves the pending writes of finished sibling
  tasks, so a resume re-runs only the failed pages. That part fits.
- But OSS LangGraph runs a whole graph inside one process and does not spread tasks across workers.
  Distributed task queues exist only in LangSmith Agent Server. A per-document run is pinned to one
  process, and after a crash something must call `invoke(None)`. That "something" is a queue anyway.
- There is no scheduler. Our "pause until quota resets" uses procrastinate `schedule_at`. LangGraph has no
  equivalent.
- Page outputs (chunks, vectors) must not go into graph state, because they would bloat checkpoint blobs.
  Nodes would write to Postgres/Qdrant and return only a status. That is exactly our page-row design, with
  an extra layer on top.
- The UI reads progress from `pages`. Reading it from checkpoint blobs would be harder.
- Conclusion: LangGraph owns Q&A state, conversations and resume. procrastinate owns ingestion jobs. Say
  this in `ARCHITECTURE.md` with the reasons above.

**Audit checklist**
- [ ] `thread_id` passed to the checkpointer is a `str`. **Confirmed bug:** `graph.py` uses
  `thread_id or query_id`, and both are `uuid.UUID`. `PostgresSaver.get_tuple` passes the value raw
  (SP `checkpoint/postgres/__init__.py:232`), and Postgres fails with
  `operator does not exist: text = uuid` (reproduced against the local DB). Fix: `str(thread_id or query_id)`.
- [ ] A retry of the `answer` node re-streams tokens. The UI must clear the draft on `status: answering|retrying`.
- [ ] A periodic `prune(..., "keep_latest")` exists. Deleting a conversation calls `delete_thread`.
- [ ] The `final` event and the `queries` row are written once. Today both `answer_question` and the API's
  `save_final` update `queries`.

## 2. Docling (parse, OCR, tables, chunking)

**Recommended `PdfPipelineOptions`** (fields in SP `docling/datamodel/pipeline_options.py`):
- `do_ocr=True`, `ocr_options=EasyOcrOptions(lang=["en"], use_gpu=None)`. `use_gpu=None` follows the
  accelerator setting. Keep `OcrMode.DEFAULT` (= `PDF_AWARE_LAYOUT_REGIONS`): it OCRs only regions that
  have no PDF text cells. `force_full_page_ocr` is deprecated; use `mode=OcrMode.FULL_PAGE`, and only on a
  re-run of a page flagged as a scan (lines 116-131, 330-350). Keep EasyOCR explicit. The default is
  `OcrAutoOptions`, which would pick RapidOCR on CPU onnxruntime, because `rapidocr` and `onnxruntime`
  are installed.
- `replace_broken_text_layer=True` on `ocr_options`: pages with garbage font mappings get full-page OCR.
  This is a cheap guard against "bad text layer" silent loss (line ~282).
- `table_structure_options=TableStructureOptions(mode=ACCURATE, do_cell_matching=True)`. Both are the
  defaults (line 163). `TableStructureV2Options` exists, but its cell matching "can break table output if
  PDF cells are merged across columns". Benchmark V2 with `eval/table_eval.py` before switching.
- `images_scale=2.0` with `generate_picture_images=True`. The default 1.0 (72 dpi) is too small for vision
  descriptions of figures.
- `document_timeout=120` (seconds per `convert` call). When the timeout hits, Docling returns
  `PARTIAL_SUCCESS` with timeout entries in `result.errors` (line 1528).
- Batch sizes (`ocr/layout/table_batch_size=4`) do not matter with one page per call. Leave them.
- `do_picture_classification=True` (optional) labels pictures (logo, chart, ...). Use it to skip logos
  instead of the `FIGURE_MIN_AREA` heuristic.
- Docling's own `do_picture_description` with API options would bypass our rate limiter and usage log.
  Keep the custom `vision()` call.

**Quality signals instead of custom heuristics**
- `result.confidence.pages[page_no]` has `parse_score`, `layout_score`, `table_score`, `ocr_score`,
  `mean_grade` and `low_grade` (`POOR|FAIR|GOOD|EXCELLENT`) (SP `docling/datamodel/base_models.py:736-830`).
  Flag `low_ocr` / `bad_parse` from `low_grade == POOR`, and keep the char-count rule as a fallback.
- `PARTIAL_SUCCESS` must create a flag with `"; ".join(e.error_message for e in result.errors)`.
  Today `parse_page` accepts it silently, which violates "no silent data loss".

**Per-page conversion cost:** `DocumentConverter` caches the pipeline (models) per format and options,
so one converter per process is right. Each `convert(page_range=(n,n))` re-opens and hashes the file.
For 10-K sizes that cost is small compared with model inference.

**HybridChunker** (SP `docling_core/transforms/chunker/hybrid_chunker.py:74-80`): `tokenizer`,
`merge_peers=True`, `repeat_table_header=True`, `omit_header_on_overflow`, `serializer_provider`,
`always_emit_headings`. `contextualize(chunk)` = headings + text (SP `chunker/base.py:82`). The token
limit is enforced on the contextualized text.
- Oversized tables: today one chunk holds the whole table. A table over 2048 tokens is silently truncated
  by the embedder. Either split big tables into row groups with the header repeated (same `table_id`), or
  let HybridChunker serialize tables (it repeats headers natively). Keep the full table in `extracted_tables`.
- Per-page chunking loses a section heading that sits on the previous page. Put the document identity
  in the embed title anyway: `title: {company/doc title} > {heading}`. Today a chunk with a heading drops the
  company name from its dense vector.

**Provenance:** `prov.bbox.to_top_left_origin(page_height)` divided by `doc.pages[prov.page_no].size` is
correct. Keep every prov bbox per chunk.

**Audit checklist:** [ ] PARTIAL_SUCCESS flagged [ ] confidence grades used for flags [ ] images_scale 2
[ ] document_timeout set [ ] tables > embed limit split or flagged [ ] doc identity in embed title.

## 3. EmbeddingGemma 2 (`google/embeddinggemma-2`)

Source: the local model card `P:/hf_model_cache/models--google--embeddinggemma-2/snapshots/*/README.md`
and `config_sentence_transformers.json`.
- Text-only loading: `SentenceTransformer(name, config_kwargs={"vision_config": None, "audio_config": None})`
  gives 270M params. Matches `embed.py`.
- dtype: bf16 or fp32 only. "Do not use float16": it returns NaN or degraded vectors silently. The card
  suggests `torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32`.
- Prompts: queries use `prompt_name="SearchQuery"` (`task: search result | query: `). `QuestionAnswering`
  (`task: question answering | query: `) is the card's prompt for QA. Benchmark both in
  `retrieval_bench.py`. Documents: `prompt_name="Document"` gives `title: none`, so titled documents must
  be formatted by hand as `title: {title} | text: {content}`. `embed.py` does this correctly.
- Context: 8192 tokens. `max_seq_length=2048` is a sensible memory cap. sentence-transformers already sorts
  inputs by length inside `encode`. `batch_size` 16 is fine on 4 GB.
- Matryoshka: 768/512/256/128. Quality from the card's table: 768 = 61.36, 512 = 61.17, 256 = 60.41,
  128 = 57.89. The corpus is about 20k points, so storage is trivial. Keep 768. If you truncate, use
  `encode(..., truncate_dim=, normalize_embeddings=True)`, and queries and documents must use the same dim.
- [ ] `torch_dtype` vs `dtype` kwarg: transformers 5 prefers `dtype`. `rerank.py` already uses `dtype`.

## 4. Rerankers (fit about 1.5 GB VRAM)

| Model | Size | License | ST support | Notes |
|---|---|---|---|---|
| BAAI/bge-reranker-v2-m3 | 568M | Apache-2.0 | native, Sigmoid default | baseline, cached locally |
| Qwen/Qwen3-Reranker-0.6B | 0.6B | Apache-2.0 | native `CrossEncoder` (2026 config) | `activation_fn` is **Identity** (logits) |
| mixedbread-ai/mxbai-rerank-base-v2 | 0.5B | Apache-2.0 | native | |
| jinaai/jina-reranker-v3 | 0.6B | **CC-BY-NC-4.0** | custom code | exclude (license) |

Sources: the HF API (`https://huggingface.co/api/models/<id>`) and
`https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/resolve/main/config_sentence_transformers.json`.
One shared-pool comparison reports Qwen3-Reranker-0.6B at 67.32 average and bge-reranker-v2-m3 at 57.33
(arXiv 2611.10405, https://arxiv.org/pdf/2611.10405). Jina's own table puts jina-v3 at 61.94 BEIR nDCG@10
(https://jina.ai/news/jina-reranker-v3-0-6b-listwise-reranker-for-sota-multilingual-retrieval/). The
sources use different candidate pools, so treat these numbers as directional. Benchmark bge-v2-m3,
Qwen3-0.6B and mxbai-base-v2 on our golden set.

**CrossEncoder settings** (SP `sentence_transformers/cross_encoder/model.py:172`):
`CrossEncoder(name, max_length=512, model_kwargs={"dtype": torch.bfloat16}, activation_fn=torch.nn.Sigmoid())`.
**Always pass `activation_fn=Sigmoid()`.** Qwen3's saved activation is Identity. The current `rerank.py`
comment ("use the model's own activation") would feed raw logits into `ABS_FLOOR`, `REL_RATIO` and
`refuse_below`. Qwen3 also takes an instruction prompt (`prompts=`/`default_prompt_name`). Use something
like "Given a question about SEC filings, retrieve passages that answer it". Re-tune the dynamic-k
thresholds per model, because score distributions differ.

## 5. Qdrant 1.21 and client

Source: https://qdrant.tech/documentation/concepts/hybrid-queries/ and SP `qdrant_client/http/models/models.py`.
- Hybrid: `prefetch=[dense, bm25]` + `FusionQuery(RRF)` is right. `models.RrfQuery(rrf=models.Rrf(k=..., weights=[...]))`:
  `k` since 1.16 (default 2), weights since 1.17. Weighted DBSF since 1.21. Qdrant's advice: with an eval
  set, tune weighted RRF. Never add raw dense and BM25 scores.
- Prefetch limits must be at least the main `limit` (+offset). `candidate_k` 50-100 into the reranker is fine.
- Native server-side BM25: since 1.15.2, Qdrant can embed `models.Document(text=..., model="Qdrant/bm25")`
  itself (`Bm25Config` in models.py:142). This is optional. fastembed with `Modifier.IDF` is equivalent.
- `query_points_groups(group_by="doc_id", group_size=g, limit=n_docs, prefetch=..., query=Fusion)` (since
  1.11) returns the top chunks of each document in one call. Use it for corpus-wide "which company ..."
  questions where no company is named. `doc_id` already has a keyword index.
- `query_batch_points` runs every multi-query sub-search in one round trip, instead of a Python loop.
- Payload indexes on `doc_id`, `page_no` and `chunk_type` are right. `upsert(wait=True)` per page is right.
- [ ] **Confirmed bug:** `MatchAny(any=[uuid.UUID])` fails pydantic validation (`Input should be a valid
  string`). The API passes `list[uuid.UUID]` doc_ids into `retrieve`, so filtered questions crash.
  `plan_sub_queries` also compares `str` ids with UUIDs (`d["id"] in doc_ids` is always False). Fix: convert
  doc_ids to `str` once, at the API boundary.

## 6. procrastinate 3.12

- `RetryStrategy(max_attempts, wait, linear_wait, exponential_wait, retry_exceptions)`.
  Wait = `wait + linear_wait*attempts + exponential_wait**(attempts+1)`, and the job stops retrying when
  `job.attempts >= max_attempts` (SP `procrastinate/retry.py:160-208`). `attempts` increments on each retry
  (SP `procrastinate/sql/schema.sql:308-432`). So `max_attempts=2, exponential_wait=2` gives 3 runs, with
  waits of 2 s and 4 s. The `tasks.py` comment says 4 s and 8 s. `final = job.attempts >= MAX_RETRIES` is correct.
- `queueing_lock` blocks a second *todo* job. `lock` serialises running jobs. Per-page and finalize locks
  are used correctly.
- Sync tasks run in a worker thread (`utils.sync_to_async`, SP `procrastinate/worker.py:313`), so the
  heartbeat keeps running. `concurrency=1` per GPU process is right. Horizontal scaling = more worker
  processes (CPU or other GPU hosts) on the same Postgres.
- Stalled jobs: the worker only prunes stalled *workers* (`stalled_worker_timeout=30`, SP `worker.py:49`).
  Re-queueing stalled *jobs* is left to us. Today this happens only at startup, and
  `get_stalled_jobs(seconds_since_heartbeat=30)` can miss a job right after a crash. Add the documented
  periodic task: `@app.periodic(cron="*/5 * * * *")` with `queueing_lock`, calling
  `get_stalled_jobs()` + `retry_job()`. Also schedule `builtin_tasks.remove_old_jobs` periodically.
- Cancellation: `job_manager.cancel_job_by_id(id, abort=True)` plus `context.should_abort()`
  (SP `job_context.py:71`). Our "document deleted, task returns early" check is simpler and enough.
- Other worker options: `shutdown_graceful_timeout`, `listen_notify=True` (default), `delete_jobs`
  (SP `procrastinate/app.py:290-340`). Windows: run the worker with `asyncio.run(..., loop_factory=SelectorEventLoop)`.
  `worker.py` does this.

## 7. FastAPI native SSE and react-pdf

- `response_class=EventSourceResponse` with a generator yielding `ServerSentEvent(event=, data=)`. A sync
  generator runs via `iterate_in_threadpool`. A keep-alive `: ping` is sent after 15 s idle
  (SP `fastapi/routing.py:579-700`, `fastapi/sse.py:236-241`). When the client disconnects, the producer
  task is cancelled. A sync generator blocked in `next()` finishes its current step first, and its
  `finally` runs when the generator is closed or garbage-collected. So "client disconnected" can be
  recorded late. That is acceptable locally.
- react-pdf 11.x needs React 19. Set `pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdfjs-dist/build/pdf.worker.min.mjs', import.meta.url).toString()`
  in the module that renders `<Document>`. Import `TextLayer.css` and `AnnotationLayer.css`
  (https://github.com/wojtekmaj/react-pdf). For highlights, wrap `<Page width={w}>` in a
  `position:relative` box and draw absolutely positioned divs at `x0*w, y0*h`. Our fractional
  top-left bboxes need no PDF-unit math. Scroll to the page via a ref map, and virtualise long documents.

## 8. Retrieval methods: dynamic k, multi-query, citation checks

- Dynamic k: the current cut (absolute floor, ratio to the top score, largest gap, clamped to [min_k, max_k])
  is close to published drop-point methods: cluster/score-gap cut-offs (arXiv 2511.14769) and cumulative-score
  pools (arXiv 2606.30093). DynamicRAG (arXiv 2505.07233) needs training. Skip it. Add a **token budget** cap
  (for example 10k evidence tokens), because table chunks can hold 6000 characters and free tiers have TPM
  limits. Use `candidate_k` 50-100 and `max_k` 16-20, tuned with `retrieval_bench.py` (recall@k, MRR).
- Multi-query: the rules (named companies, years) plus an LLM decomposition fallback are sound. Use
  `query_batch_points` and `query_points_groups` (section 5) to cut round trips and guarantee each document
  is covered.
- Citation verification: rapidfuzz `partial_ratio >= 90` quote match plus number normalisation is a strong,
  cheap check. Citations come from payloads, never from LLM text, which is correct. An NLI model would add
  VRAM for a small gain. Skip it.
