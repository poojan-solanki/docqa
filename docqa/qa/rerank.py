"""Cross-encoder reranker: scores (question, passage) pairs from 0 (irrelevant) to 1 (relevant).

The model name is `settings.rerank_model` (default BAAI/bge-reranker-v2-m3, ~1.1 GB in bf16;
Qwen/Qwen3-Reranker-0.6B and mixedbread-ai/mxbai-rerank-base-v2 also load natively for the
benchmark). It loads once per process, on first use.
"""

import threading
from functools import cache

import torch

from docqa.config import settings

MAX_LENGTH = 512  # tokens per (question, passage) pair; longer passages are truncated for scoring only


_lock = threading.Lock()


@cache
def _model():
    from sentence_transformers import CrossEncoder  # heavy import, only when reranking is used

    on_gpu = settings.device.startswith("cuda") and torch.cuda.is_available()
    if on_gpu:
        # bf16 keeps fp32 range (no overflow); fall back to fp16 on GPUs without bf16 support.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    return CrossEncoder(
        settings.rerank_model,
        device="cuda" if on_gpu else "cpu",
        max_length=MAX_LENGTH,
        model_kwargs={"dtype": dtype},
        # Sigmoid for every model, so scores are 0..1 and the dynamic-k / refusal thresholds apply
        # (Qwen3-Reranker's saved activation is Identity, i.e. raw logits).
        activation_fn=torch.nn.Sigmoid(),
    )


def rerank_scores(question: str, passages: list[str], batch_size: int = 16) -> list[float]:
    """Return one relevance score in 0..1 per passage, in input order."""
    if not passages:
        return []
    with _lock:  # concurrent /api/ask requests share one GPU model
        scores = _model().predict([(question, p) for p in passages], batch_size=batch_size, show_progress_bar=False)
    return [float(s) for s in scores]
