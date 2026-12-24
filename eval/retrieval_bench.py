"""Compare retrieval strategies on the golden questions (no LLM answer step).

For every strategy in docqa.qa.retrieve.STRATEGIES and every answerable golden question:
  hit@k     a gold (file, page) is in the top k
  recall@k  share of gold FILES that have a hit on one of their gold pages in the top k
            (cross-document questions need every file)
  MRR       1 / rank of the first gold hit
  k used    hits returned (shows what dynamic top-k chose)
  latency   wall time of retrieve()
For reranking strategies it also prints the mean top rerank score on answerable vs trap questions,
which shows how well the score separates answerable questions from traps.
Follow-up turns of a conversation are skipped: without the earlier turn they are not real queries.

Run (DB + Qdrant + ingested corpus needed):
  uv run python -m eval.retrieval_bench [--strategies dense,hybrid_rerank] [--rerank-model A,B]
--rerank-model runs the benchmark once per model in a child process (RERANK_MODEL env var), so each
model loads fresh.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from eval.run_eval import load_questions

EVAL_DIR = Path(__file__).parent
KS = (1, 3, 5, 10)


def hit_pages(hit) -> set[int]:
    """Pages a hit covers: its start page plus every bbox page (chunks can span pages)."""
    return {hit.page_no} | {b["page_no"] for b in (hit.bboxes or [])}


def score_hits(hits, gold: list[dict]) -> dict:
    """Ranking metrics for one question. `hits` is best-first; gold is [{filename, page_no}]."""
    gold_pages: dict[str, set[int]] = {}
    for g in gold:
        gold_pages.setdefault(g["filename"], set()).add(g["page_no"])
    # For each rank, which gold file (if any) this hit satisfies.
    matched = [
        h.doc_name if hit_pages(h) & gold_pages.get(h.doc_name, set()) else None for h in hits
    ]
    first = next((i for i, m in enumerate(matched) if m), None)
    row = {"mrr": 1 / (first + 1) if first is not None else 0.0, "k_used": len(hits)}
    for label, k in [*((k, k) for k in KS), ("all", len(hits))]:
        found = {m for m in matched[:k] if m}
        row[f"hit@{label}"] = float(bool(found))
        row[f"recall@{label}"] = len(found) / len(gold_pages)
    return row


def first_turns(questions: list[dict]) -> list[dict]:
    """Standalone questions plus the first turn of each conversation, in file order."""
    seen: set[str] = set()
    kept = []
    for q in questions:
        conv = q.get("conversation")
        if conv is None or conv not in seen:
            kept.append(q)
        if conv is not None:
            seen.add(conv)
    return kept


def run(strategies: list[str]) -> dict:
    from docqa import db
    from docqa.config import settings
    from docqa.qa.retrieve import retrieve

    db.pool.open()
    names = {r["filename"]: r["id"] for r in db.fetch_all("SELECT id::text AS id, filename FROM documents")}
    # Keep standalone questions and the first turn of each conversation only.
    questions = first_turns(load_questions())
    retrieve(questions[0]["question"], strategy=strategies[0])  # warm-up: load models once

    results = {}
    for strategy in strategies:
        rows, trap_top, answer_top = [], [], []
        for q in questions:
            doc_ids = [names[f] for f in q.get("docs", []) if f in names] or None
            start = time.perf_counter()
            hits = retrieve(q["question"], doc_ids=doc_ids, strategy=strategy)
            ms = (time.perf_counter() - start) * 1000
            top = hits[0].rerank_score if hits and hits[0].rerank_score is not None else None
            if q["expected"].get("refuse"):
                if top is not None:
                    trap_top.append(top)
                continue
            if top is not None:
                answer_top.append(top)
            rows.append({"id": q["id"], "type": q["type"], "ms": ms, **score_hits(hits, q["gold_sources"])})
        metrics = [k for k in rows[0] if k not in ("id", "type")]
        summary = {m: statistics.mean(r[m] for r in rows) for m in metrics}
        summary["p50_ms"] = statistics.median(r["ms"] for r in rows)
        if answer_top and trap_top:
            summary["top_score_answerable"] = statistics.mean(answer_top)
            summary["top_score_trap"] = statistics.mean(trap_top)
        results[strategy] = {"summary": summary, "per_question": rows}
    return {"rerank_model": settings.rerank_model, "results": results}


def print_table(report: dict) -> None:
    cols = ["hit@1", "hit@5", "recall@5", "recall@10", "recall@all", "mrr", "k_used", "ms", "p50_ms"]
    print(f"\nreranker: {report['rerank_model']}")
    print(f"{'strategy':<24}" + "".join(f"{c:>11}" for c in cols) + f"{'top ans/trap':>16}")
    for name, res in report["results"].items():
        s = res["summary"]
        gate = (f"{s['top_score_answerable']:.2f}/{s['top_score_trap']:.2f}"
                if "top_score_trap" in s else "-")
        print(f"{name:<24}" + "".join(f"{s[c]:>11.2f}" for c in cols) + f"{gate:>16}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval strategy benchmark")
    parser.add_argument("--strategies", help="comma-separated (default: all registered)")
    parser.add_argument("--rerank-model", help="comma-separated cross-encoder names to compare")
    args = parser.parse_args()

    if args.rerank_model:
        # One child process per model: the reranker is cached per process, and settings read
        # RERANK_MODEL from the environment.
        child_args = ["--strategies", args.strategies] if args.strategies else []
        for model in args.rerank_model.split(","):
            env = {**os.environ, "RERANK_MODEL": model}
            subprocess.run([sys.executable, "-m", "eval.retrieval_bench", *child_args], env=env, check=True)
        return

    from docqa.qa.retrieve import STRATEGIES

    strategies = args.strategies.split(",") if args.strategies else list(STRATEGIES)
    report = run(strategies)
    print_table(report)
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    model_tag = report["rerank_model"].split("/")[-1]
    out = out_dir / f"retrieval_{model_tag}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
