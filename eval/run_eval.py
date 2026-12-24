"""Run the golden questions against the live API and score pass/fail.

For each question in eval/questions.yaml: POST /api/ask, read the SSE stream until `final`, then check
  - answerable: not refused, every expected value is in the answer, and every gold file is cited
    on one of its gold pages;
  - trap: the system refused.
Turns that share a `conversation` id are sent in file order with one thread_id, so a follow-up
("And in 2020?") is answered with the earlier turn as context. Run whole conversations: --only with
just the second turn loses that context.
Prints a table and writes eval/results/run_<timestamp>.json with tokens and latency.

Run: uv run python -m eval.run_eval [--api http://127.0.0.1:8010] [--only q01,t02] [--strategy NAME]
"""

import argparse
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import httpx
import yaml

from eval.metrics import check_values, parse_sse

EVAL_DIR = Path(__file__).parent


def load_questions(only: str | None = None) -> list[dict]:
    questions = yaml.safe_load((EVAL_DIR / "questions.yaml").read_text(encoding="utf-8"))
    if only:
        wanted = set(only.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    return questions


def doc_ids_by_name(api: str) -> dict[str, str]:
    """filename -> document id, from GET /api/documents."""
    return {d["filename"]: d["id"] for d in httpx.get(f"{api}/api/documents", timeout=30).json()}


def ask(api: str, question: str, doc_ids: list[str] | None, strategy: str | None,
        thread_id: str | None = None) -> dict:
    """POST /api/ask and return the `final` event data (or {'error': ...}).
    thread_id (optional) continues an earlier conversation."""
    body = {"question": question, "doc_ids": doc_ids, "strategy": strategy, "thread_id": thread_id}
    with httpx.stream("POST", f"{api}/api/ask", json=body, timeout=300) as response:
        response.raise_for_status()
        for event, data in parse_sse(response.iter_lines()):
            if event == "final":
                return data
            if event == "error":
                return {"error": data.get("message", "unknown error")}
    return {"error": "stream ended without a final event"}


def citation_check(citations: list[dict], gold: list[dict]) -> tuple[bool, list[str]]:
    """Every gold filename must be cited on at least one of its gold pages.
    Returns (ok, list of gold filenames not properly cited)."""
    gold_pages: dict[str, set[int]] = {}
    for g in gold:
        gold_pages.setdefault(g["filename"], set()).add(g["page_no"])
    cited = {(c["doc_name"], c["page_no"]) for c in citations}
    missing = [f for f, pages in gold_pages.items() if not any((f, p) in cited for p in pages)]
    return not missing, missing


def score(q: dict, final: dict) -> dict:
    """Pass/fail plus the reasons, for one question and its final API event."""
    if "error" in final:
        return {"passed": False, "reasons": [f"error: {final['error']}"]}
    refused = bool(final.get("refused"))
    if q["expected"].get("refuse"):
        return {"passed": refused, "reasons": [] if refused else ["expected a refusal"]}

    reasons = []
    if refused:
        reasons.append(f"refused: {final.get('reason')}")
    missing = check_values(final.get("answer", ""), q["expected"].get("must_contain", []))
    reasons += [f"missing value: {m}" for m in missing]
    ok, uncited = citation_check(final.get("citations", []), q.get("gold_sources", []))
    reasons += [f"no gold-page citation for {f}" for f in uncited]
    return {"passed": not reasons, "reasons": reasons, "citations_ok": ok}


def pass_rates(rows: list[dict], key: str) -> dict[str, str]:
    """{group: "passed/total"} for rows grouped by rows[key], in first-seen order."""
    groups: dict[str, list[bool]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r["passed"])
    return {name: f"{sum(v)}/{len(v)}" for name, v in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden-question eval over the live API")
    parser.add_argument("--api", default="http://127.0.0.1:8010")
    parser.add_argument("--only", help="comma-separated question ids")
    parser.add_argument("--strategy", help="retrieval strategy to request (default: server default)")
    args = parser.parse_args()

    names = doc_ids_by_name(args.api)
    threads: dict[str, str] = {}  # conversation id -> thread_id shared by its turns
    rows = []
    for q in load_questions(args.only):
        thread_id = threads.setdefault(q["conversation"], str(uuid.uuid4())) if "conversation" in q else None
        missing_docs = [f for f in q.get("docs", []) if f not in names]
        if missing_docs:  # a scoped question whose document was never ingested
            final = {"error": f"documents not ingested: {missing_docs}"}
            wall_ms = 0
        else:
            doc_ids = [names[f] for f in q.get("docs", [])] or None
            start = time.perf_counter()
            try:
                final = ask(args.api, q["question"], doc_ids, args.strategy, thread_id)
            except httpx.HTTPError as exc:
                final = {"error": str(exc)}
            wall_ms = int((time.perf_counter() - start) * 1000)
        result = score(q, final)
        usage = final.get("usage") or {}
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "modality": q["modality"],
            "conversation": q.get("conversation"),
            "question": q["question"],
            **result,
            "refused": final.get("refused"),
            "answer": final.get("answer"),
            "citations": [
                {"doc_name": c["doc_name"], "page_no": c["page_no"], "kind": c.get("kind")}
                for c in final.get("citations", [])
            ],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "provider": usage.get("provider"),
            "total_ms": usage.get("total_ms", wall_ms),
        })
        r = rows[-1]
        print(f"{r['id']:<5} {r['type']:<13} {'PASS' if r['passed'] else 'FAIL'}  "
              f"{r['total_ms']:>6} ms  {r['prompt_tokens'] + r['completion_tokens']:>6} tok  "
              f"{'; '.join(r['reasons'])[:90]}")

    passed = sum(r["passed"] for r in rows)
    by_type, by_modality = pass_rates(rows, "type"), pass_rates(rows, "modality")
    print(f"\nPassed {passed}/{len(rows)}")
    for title, rates in (("by type", by_type), ("by modality", by_modality)):
        print(title)
        for name, rate in rates.items():
            print(f"  {name:<13} {rate}")

    summary = {
        "passed": passed,
        "total": len(rows),
        "by_type": by_type,
        "by_modality": by_modality,
        "tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "avg_ms": int(sum(r["total_ms"] for r in rows) / max(len(rows), 1)),
        "strategy": args.strategy,
    }
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
