"""Dense (EmbeddingGemma 2) and sparse (BM25) embeddings. Shared by ingestion and retrieval.

EmbeddingGemma 2 runs text-only (vision/audio towers not loaded, ~270M params, ~0.6 GB VRAM)
in bf16 on CUDA. Never fp16: the model card warns fp16 returns NaN or degraded vectors.
Documents are formatted by hand as "title: ... | text: ..."; queries use the model's
"SearchQuery" prompt ("task: search result | query: ...").
"""

import threading
from functools import cache

from qdrant_client import models

from docqa.config import settings

MAX_SEQ_TOKENS = 2048  # the model allows 8192; chunks are ~512 tokens, so cap memory use
BATCH_SIZE = 4  # keep activation spike small (~200 MB vs ~812 MB at 16) on 4 GB VRAM alongside Docling
# The worker embeds from two job threads (page job + figure-description jobs) that share one model.
_dense_lock = threading.Lock()


@cache
def dense_model():
    import torch
    from sentence_transformers import SentenceTransformer

    on_gpu = settings.device == "cuda" and torch.cuda.is_available()
    model = SentenceTransformer(
        settings.embed_model,
        device="cuda" if on_gpu else "cpu",
        # bf16 where the GPU supports it, else fp32 (model card: never fp16).
        model_kwargs={"dtype": torch.bfloat16 if on_gpu and torch.cuda.is_bf16_supported() else torch.float32},
        config_kwargs={"vision_config": None, "audio_config": None},  # text-only mode
    )
    model.max_seq_length = MAX_SEQ_TOKENS
    return model


@cache
def sparse_model():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding("Qdrant/bm25")


def doc_input(text: str, title: str | None) -> str:
    """Contract format for document embeddings."""
    return f"title: {title or 'none'} | text: {text}"


def embed_docs(texts: list[str]) -> list[list[float]]:
    """Texts must already be in doc_input() format."""
    if not texts:
        return []
    with _dense_lock:
        vectors = dense_model().encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    with _dense_lock:  # the API serves requests on several threads; one GPU model, one caller at a time
        return dense_model().encode([text], prompt_name=settings.embed_query_prompt,
                                    normalize_embeddings=True)[0].tolist()


def _sparse(e) -> models.SparseVector:
    return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())


def sparse_docs(texts: list[str]) -> list[models.SparseVector]:
    return [_sparse(e) for e in sparse_model().embed(texts)]


def sparse_query(text: str) -> models.SparseVector:
    # query_embed gives each term weight 1; Qdrant's IDF modifier does the weighting.
    return _sparse(next(iter(sparse_model().query_embed(text))))
