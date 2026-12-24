"""DocVQA: ask each English question through the API, scoped to its image, and score vs gold answers.

Metrics per question:
  ANLS      DocVQA's official metric on the answer text (citation markers removed). Our answers are
            full sentences, so ANLS is a strict lower bound.
  contains  a gold answer appears in the answer (normalised) - the fairer number for sentence answers.

Run (API up, docvqa images ingested): uv run python -m eval.docvqa_eval [--api URL] [--limit N]
"""

import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

from eval.metrics import anls, contains_value
from eval.run_eval import ask, doc_ids_by_name

DOCVQA = Path(__file__).resolve().parents[1] / "resources" / "docvqa"


def main() -> None:
    parser = argparse.ArgumentParser(description="DocVQA ANLS over the live API")
    parser.add_argument("--api", default="http://localhost:8010")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    names = doc_ids_by_name(args.api)
    records = json.loads((DOCVQA / "metadata.json").read_text(encoding="utf-8"))["records"]
    rows = []
    for rec in records[: args.limit]:
        image = Path(rec["image_file"]).name
        if image not in names:
            print(f"skip {image}: not ingested")
            continue
        final = ask(args.api, rec["query"]["en"], [names[image]], None)
        answer = re.sub(r"\s*\[\d+\]", "", final.get("answer") or "").strip()  # drop [n] markers
        if final.get("refused") or "error" in final:
            answer = ""
        row = {
            "id": rec["id"],
            "question": rec["query"]["en"],
            "gold": rec["answers"],
            "answer": answer,
            "anls": anls(answer, rec["answers"]),
            "contains": any(contains_value(answer, g) for g in rec["answers"]),
            "error": final.get("error"),
        }
        rows.append(row)
        print(f"{row['id']:<8} ANLS {row['anls']:.2f}  {'Y' if row['contains'] else 'N'}  {answer[:70]}")

    if not rows:
        print("nothing scored")
        return
    summary = {
        "questions": len(rows),
        "anls": statistics.mean(r["anls"] for r in rows),
        "contains": sum(r["contains"] for r in rows) / len(rows),
    }
    print(f"\nANLS {summary['anls']:.3f}   contains {summary['contains']:.3f}   n={len(rows)}")
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"docvqa_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
