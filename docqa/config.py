"""All settings come from environment variables / .env (see .env.example)."""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Infrastructure
    database_url: str = "postgresql://docqa:docqa@localhost:5432/docqa"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "chunks"
    data_dir: Path = Path("data")  # uploaded files live in data/uploads

    # Local models
    device: str = "cuda"  # set "cpu" if the GPU is busy or missing
    embed_model: str = "google/embeddinggemma-2"
    embed_dim: int = 768
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    warm_models: bool = True  # API loads the embedder + reranker at startup, so the first question is not ~30 s
    cpu_threads: int = os.cpu_count() or 4  # torch / Docling CPU threads (page rendering, pre/post-processing)
    table_mode: str = "fast"  # Docling TableFormer mode: "fast" | "accurate"
    ocr_engine: str = "rapidocr"  # OCR engine for scanned/broken pages: "rapidocr" (PyTorch) | "easyocr"
    parse_batch_pages: int = 8  # consecutive same-mode pages converted per Docling call

    # Retrieval (compare strategies with eval/retrieval_bench.py)
    retrieval_strategy: str = "hybrid_rerank_dynamic"
    candidate_k: int = 40   # candidates pulled from Qdrant before reranking (must be >= max_k)
    min_k: int = 15         # dynamic top-k: hits kept when the top match is strong
    max_k: int = 30         # dynamic top-k: hits kept when the top match is weak
    rrf_weights: list[float] = [1.0, 1.0]  # weighted RRF of [dense, bm25] in hybrid search
    evidence_token_budget: int = 10000     # cap on evidence sent to the LLM (~4 chars per token)
    embed_query_prompt: str = "SearchQuery"  # EmbeddingGemma prompt for queries ("QuestionAnswering" also fits)

    # LLM provider chains: "provider:model,provider:model" in fallback order
    llm_chat_chain: str = "gemini:gemini-3.5-flash-lite,groq:openai/gpt-oss-120b,openrouter:google/gemma-4-31b-it:free"
    llm_vision_chain: str = "gemini:gemini-3.5-flash-lite,groq:qwen/qwen3.8-27b"
    llm_request_timeout_seconds: int = 60
    llm_max_short_retry_seconds: int = 60
    llm_daily_exhausted_threshold_seconds: int = 300


settings = Settings()
