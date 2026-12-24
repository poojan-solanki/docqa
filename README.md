# docqa: Multi-Modal Document ETL & Citation-Verified Q&A

Upload PDFs or scanned images, ingest them page by page with resumable checkpoints, then ask questions.
Every sentence in an answer cites a document, page and highlighted region. When the documents do not
contain the answer, the system says so instead of guessing.

How it works and why each piece was chosen: [ARCHITECTURE.md](ARCHITECTURE.md).

## Prerequisites

- Docker (Postgres 17 + Qdrant 1.21)
- [uv](https://docs.astral.sh/uv/) (installs Python 3.13 and all Python dependencies)
- Node 20+ and pnpm (frontend)
- Optional: an NVIDIA GPU with CUDA. Tested on an RTX 3050 with 4 GB. Without one, set `DEVICE=cpu`.
- A Hugging Face account that has accepted the [EmbeddingGemma 2 licence](https://huggingface.co/google/embeddinggemma-2) (`google/embeddinggemma-2`)
  (the embedding model is gated), logged in with `uv run hf auth login` or `HF_TOKEN` in `.env`.

## Setup

```powershell
copy .env.example .env        # then fill in the API keys below
docker compose up -d          # Postgres (schema applied on first start) + Qdrant
uv sync                       # Python dependencies
cd web; pnpm install; cd ..   # frontend dependencies
```

## Environment variables (`.env`)

Only the API keys are required. Every other value has a working default in `docqa/config.py`.

| Variable | Needed | What it does |
|---|---|---|
| `GEMINI_API_KEY` | at least one key | Google AI Studio key. First in the chat and vision chains. |
| `GROQ_API_KEY` | recommended | Groq key. Second in the chain. |
| `OPENROUTER_API_KEY` | optional | OpenRouter key (`:free` models). |
| `SAMBANOVA_API_KEY` | optional | SambaNova key. Last resort. |
| `HF_TOKEN` | if not logged in | Downloads the gated `google/embeddinggemma-2` model. |
| `DEVICE` | optional | `cuda` (default) or `cpu`. |
| `DATABASE_URL`, `QDRANT_URL` | optional | Defaults match `docker-compose.yml`. |
| `LLM_CHAT_CHAIN`, `LLM_VISION_CHAIN` | optional | Fallback order, `provider:model,provider:model`. Empty `LLM_VISION_CHAIN` disables chart descriptions. |
| `<PROVIDER>_RPM / _TPM / _RPD / _TPD` | optional | Per-provider request and token limits per minute and per day, set to about 80% of each free tier. `0` means no limit. |

A provider with an empty key is skipped by the fallback chain. All free-tier keys need no card
except Cerebras, which is why it is not in the default chain.

## Run (3 terminals, from the project root)

```powershell
uv run python -m docqa.worker                             # ingestion worker (GPU)
```
```powershell
uv run uvicorn docqa.api.main:app --host 127.0.0.1 --port 8010   # API
```
```powershell
cd web; pnpm dev                                          # UI on http://localhost:5173
```

Load the sample corpus (95 files from `resources/`: SEC 10-Ks, research papers, Indian port reports,
PubTabNet tables, DocVQA scans):

```powershell
uv run python scripts/seed_corpus.py --api http://127.0.0.1:8010
```

Or drag PDFs/images onto the Library page. Stopping the worker at any time is safe: on restart it
continues from the last finished page.

`VITE_MOCK=1 pnpm dev` runs the UI on sample data, without the backend.

## Tests and evaluation

```powershell
uv run pytest -q                        # 109 unit, API and resilience tests (add --runslow for real Docling)
uv run python -m eval.run_eval          # 100 golden questions against the live API, pass/fail per type
uv run python -m eval.retrieval_bench   # retrieval strategies: hit@k, MRR, latency (no LLM tokens)
uv run python -m eval.table_eval        # table extraction vs PubTabNet ground-truth HTML
uv run python -m eval.docvqa_eval       # scanned-document answers vs DocVQA answers
```

The golden set (`eval/questions.yaml`) has 26 table lookups, 20 cross-document comparisons,
13 traps (must refuse), 12 scanned pages, 12 follow-ups, 10 narrative and 8 chart questions.
The 100 questions use roughly 300–500k LLM tokens, so a full run needs a fresh daily free-tier quota.

## Project layout

```
docqa/
  config.py       all settings (env / .env)
  schema.sql      Postgres schema
  db.py           connection pool + helpers
  worker.py       procrastinate worker: ingest + vision queues, periodic recovery jobs
  ingest/         parse (Docling) -> chunk -> embed -> index, flags, queue tasks
  llm/            OpenAI-compatible client, provider fallback chain, shared rate limiter
  qa/             retrieval strategies, reranker, prompts, citation verifier, LangGraph Q&A graph
  api/main.py     FastAPI routes + SSE streaming
web/              React + Vite UI (Library, Ask, Metrics)
eval/             golden questions, eval runners, retrieval benchmark
tests/            pytest suite (stub LLM server for resilience tests)
scripts/          corpus download and seeding
resources/        public datasets used for the demo (see resources/MANIFEST.md)
```
