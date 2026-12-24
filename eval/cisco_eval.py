"""Run the 13-question Cisco FY2022 10-K evaluation against the live API and measure performance.

Reuses eval.run_eval.ask / doc_ids_by_name and eval.metrics.check_values.
Accepts an optional --ground-truth JSON file (same schema as the SEC Cisco 10-K test set).
The built-in key uses printed filing pages. The scanned PDF has two additional front pages.

Run: uv run python -m eval.cisco_eval [--api http://127.0.0.1:8010] [--only 1,2] [--pace]
"""

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from eval.metrics import check_values
from eval.run_eval import EVAL_DIR, ask, doc_ids_by_name

CISCO_FILENAME = "cisco_systems_inc_2022-09-08_10k.pdf"

QUESTIONS = [
    {"id": 1, "question": "For FY2021 Acacia, subtract net tangible assets, goodwill and all finite-lived intangible classes from consideration. What remains, and what percentage of consideration is it?"},
    {"id": 2, "question": "Which FY2022 region has product plus service revenue above its separately reported segment revenue? Give the excess and the sum of all three reported regional revenues relative to consolidated revenue."},
    {"id": 3, "question": "How much FY2022 End-to-End Security product revenue came from EMEA, and what share of EMEA product sales was it?"},
    {"id": 4, "question": "How much of the FY2022 decline in unrestricted cash and equivalents was offset by combined changes in both restricted cash lines? Reconcile to the cash flow statement."},
    {"id": 5, "question": "For FY2022, reconstruct inventory growth excluding raw materials from the individual components. How much larger was the magnitude of the operating cash flow inventory adjustment than total inventory growth?"},
    {"id": 6, "question": "Starting with FY2022 operating cash flow, deduct gross property and equipment purchases, dividends paid and program buybacks. What is the signed balance before and after also deducting RSU tax withholding repurchases?"},
    {"id": 7, "question": "What exact post-close revenue and net income did Acacia contribute to Cisco in FY2021?"},
    {"id": 8, "question": "For FY2022, how much of acquisition goodwill was offset by the goodwill rollforward\u2019s Other column, in dollars and percent? Which segment had the largest net goodwill decline?"},
    {"id": 9, "question": "Rebuild the July 2022 operating lease liability from all undiscounted maturity buckets and interest. After removing the current portion, how far below the right-of-use asset is the remainder?"},
    {"id": 10, "question": "How much FY2022 consolidated revenue growth remains after removing growth from Secure, Agile Networks and Internet for the Future? Rebuild the signed residual from every remaining category including services."},
    {"id": 11, "question": "Of FY2022 inventory deposits and prepayments, how many dollars went to Cisco\u2019s single largest supplier and what percentage of the total was that?"},
    {"id": 12, "question": "Reconcile the FY2022 restructuring liability by plan vintage. What ending amount came from pre-FY2021 plans, and how much of the FY2021 plan balance was employee severance versus other?"},
    {"id": 13, "question": "Using reported segment subtotals, reconcile FY2022 gross margin dollar growth to consolidated growth. How much would summing the three individual regional changes overstate consolidated growth after the same corporate adjustment?"},
]

# Values are in millions. The three absent breakdowns require abstention.
EMBEDDED_GT = {
    1: {
        "answer": "IPR&D of $345 million, or 6.92%.",
        "must_contain": ["345", "6.92", "IPR&D"],
        "printed_pages": [72, 73],
    },
    2: {
        "answer": "EMEA by $1 million. The three regions sum to $51,556 million, $1 million below consolidated revenue.",
        "must_contain": ["EMEA", "51,556", "1"],
        "printed_pages": [39, 41, 101],
    },
    3: {"answerable": False},
    4: {"answer": "Offset 733 of the 2,096 decline, leaving a 1,363 decrease.",
        "must_contain": ["733", "1363"], "printed_pages": [62, 75]},
    5: {"answer": "209 excluding raw materials. The cash flow adjustment exceeds growth by 21.",
        "must_contain": ["209", "21"], "printed_pages": [62, 75]},
    6: {"answer": "-1,164 before and -1,856 after withholding.",
        "must_contain": ["-1164", "-1856"], "printed_pages": [62]},
    7: {"answerable": False},
    8: {"answer": "196 offsets 59.04%. APJC fell 41.",
        "must_contain": ["196", "59.04", "APJC", "41"], "printed_pages": [73]},
    9: {"answer": "1,046 total, 724 noncurrent, 279 below the asset.",
        "must_contain": ["1046", "724", "279"], "printed_pages": [77]},
    10: {"answer": "-132", "must_contain": ["-132"], "printed_pages": [70], "alternate_pages": [102]},
    11: {"answerable": False},
    12: {"answer": "3 from prior plans, 2 severance and 4 other.",
         "must_contain": ["3", "2", "4"], "printed_pages": [75]},
    13: {"answer": "354 consolidated growth. Regional sum overstates growth by 1.",
         "must_contain": ["354", "1"], "printed_pages": [101], "alternate_pages": [43]},
}


def load_ground_truth(path: str | None) -> dict[int, dict]:
    if not path:
        return EMBEDDED_GT
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for c in data.get("cases", []):
        out[int(c["id"])] = {
            "answer": c.get("answer"),
            "answerable": c.get("answerable", True),
            "must_contain": c.get("must_contain", []),
            "printed_pages": [x["printed_page"] for x in c.get("citations", []) if "printed_page" in x],
        }
    return out


def check_answer(answer, citations, entry):
    """Match exact filing values, excluding citation indices, and check every required source."""
    text = re.sub(r"\[\d+\]", "", answer).replace("−", "-").replace("$", "")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\((\d+(?:\.\d+)?)\)", r"-\1", text)
    missing = []
    for item in entry["must_contain"]:
        num = str(item).replace(",", "")
        if re.fullmatch(r"-?\d+(?:\.\d+)?", num):
            if not re.search(r"(?<![\d.])" + re.escape(num) + r"(?!\d|\.\d)", text):
                missing.append(str(item))
        else:
            missing.extend(check_values(text, [item]))
    pages = {c["page_no"] - 2 for c in citations if c["doc_name"] == CISCO_FILENAME}
    if not pages or (not pages.issuperset(entry["printed_pages"])
                     and not pages.intersection(entry.get("alternate_pages", []))):
        missing.append("source pages")
    return missing


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((len(s) - 1) * pct)))
    return s[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cisco FY2022 10-K eval and performance benchmark")
    parser.add_argument("--api", default="http://127.0.0.1:8010")
    parser.add_argument("--only", help="comma-separated question IDs (e.g. 1,2,3)")
    parser.add_argument("--strategy", help="optional retrieval strategy override")
    parser.add_argument("--ground-truth", help="path to full ground-truth JSON file")
    parser.add_argument("--pace", action="store_true", help="Start each question in a fresh minute for free-tier limits")
    args = parser.parse_args()

    docs = doc_ids_by_name(args.api)
    if CISCO_FILENAME not in docs:
        raise SystemExit(f"Document not found in API: {CISCO_FILENAME}")
    doc_ids = [docs[CISCO_FILENAME]]

    gt = load_ground_truth(args.ground_truth)
    wanted = {int(x) for x in args.only.split(",")} if args.only else None
    cases = [q for q in QUESTIONS if wanted is None or q["id"] in wanted]

    rows = []
    run_start = time.perf_counter()
    for q in cases:
        if args.pace and rows:
            time.sleep(60.2 - time.time() % 60)
        t0 = time.perf_counter()
        try:
            final = ask(args.api, q["question"], doc_ids, args.strategy)
        except Exception as exc:
            final = {"error": str(exc)}
        wall_ms = int((time.perf_counter() - t0) * 1000)

        usage = final.get("usage") or {}
        total_ms = usage.get("total_ms", wall_ms)
        retrieval_ms = usage.get("retrieval_ms")
        gen_ms = (total_ms - retrieval_ms) if retrieval_ms is not None else None
        prompt_tok = usage.get("prompt_tokens", 0)
        comp_tok = usage.get("completion_tokens", 0)
        refused = bool(final.get("refused"))
        answer = final.get("answer", "")
        reason = final.get("reason")
        error = final.get("error")
        citations = [
            {"doc_name": c["doc_name"], "page_no": c["page_no"], "kind": c.get("kind")}
            for c in final.get("citations", [])
        ]

        gt_entry = gt.get(q["id"])
        status = "NO_GT"
        missing: list[str] = []
        if error:
            status = "ERROR"
        elif gt_entry:
            if gt_entry.get("answerable") is False:
                status = "PASS" if refused and usage.get("model") and not usage.get("retries") else "FAIL"
            elif refused:
                status = "FAIL"
            elif gt_entry.get("must_contain"):
                missing = check_answer(answer, citations, gt_entry)
                status = "PASS" if not missing else "FAIL"
            else:
                status = "REVIEW"
        elif refused:
            status = "REFUSED"

        row = {
            "id": q["id"],
            "question": q["question"],
            "status": status,
            "refused": refused,
            "reason": reason,
            "error": error,
            "answer": answer,
            "missing_values": missing,
            "gt_answer": gt_entry.get("answer") if gt_entry else None,
            "gt_printed_pages": gt_entry.get("printed_pages") if gt_entry else None,
            "citations": citations,
            "wall_ms": wall_ms,
            "total_ms": total_ms,
            "retrieval_ms": retrieval_ms,
            "non_retrieval_ms": gen_ms,
            "within_4s": wall_ms <= 4000,
            "query_id": final.get("query_id"),
            "model_ms": usage.get("model_ms"),
            "retries": usage.get("retries"),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "provider": usage.get("provider"),
            "model": usage.get("model"),
        }
        rows.append(row)
        print(
            f"Q{q['id']:02d}  {status:<7}  wall={wall_ms:>6}ms  ret={str(retrieval_ms):>6}ms  "
            f"model={str(usage.get('model_ms')):>6}ms  tok={prompt_tok + comp_tok:>5}  "
            f"pages={[c['page_no'] for c in citations]}  "
            f"{('ERR: ' + error[:50]) if error else ('REFUSED: ' + (reason or '')[:50]) if refused else answer[:70]}"
        )

    walls = [r["wall_ms"] for r in rows]
    rets = [r["retrieval_ms"] for r in rows if r["retrieval_ms"] is not None]
    gens = [r["model_ms"] for r in rows if r["model_ms"] is not None]
    scored = [r for r in rows if r["status"] in ("PASS", "FAIL")]
    passed = sum(r["status"] == "PASS" for r in scored)
    summary = {
        "document": CISCO_FILENAME,
        "strategy": args.strategy,
        "questions_run": len(rows),
        "paced": args.pace,
        "elapsed_including_pacing_ms": int((time.perf_counter() - run_start) * 1000),
        "gt_scored": len(scored),
        "gt_passed": passed,
        "refused": sum(r["refused"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "total_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "avg_wall_ms": int(statistics.mean(walls)) if walls else 0,
        "p50_wall_ms": percentile(walls, 0.50),
        "p90_wall_ms": percentile(walls, 0.90),
        "max_wall_ms": max(walls) if walls else 0,
        "avg_retrieval_ms": int(statistics.mean(rets)) if rets else 0,
        "p50_retrieval_ms": percentile(rets, 0.50),
        "avg_model_ms": int(statistics.mean(gens)) if gens else None,
        "within_4s": sum(t <= 4000 for t in walls),
        "total_wall_ms": sum(walls),
    }

    print("\n--- SUMMARY ---")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"cisco_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
