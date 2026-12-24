"""PubTabNet table extraction quality: Docling (same converter as ingestion) vs ground-truth HTML.

For each of the 50 table PNGs in resources/pubtabnet/images:
  cell F1      multiset F1 of normalised non-empty cell texts (spanning cells counted once)
  rows / cols  exact match of the grid shape (cols count colspans)
  detected     Docling found at least one table
Runs locally (GPU if available), no API needed.

Run: uv run python -m eval.table_eval [--limit N]
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from eval.metrics import cell_f1, html_table_cells, table_shape

ROOT = Path(__file__).resolve().parents[1]
PUBTABNET = ROOT / "resources" / "pubtabnet"


def docling_table(converter, image: Path) -> tuple[list[str], tuple[int, int]] | None:
    """(cell texts, (rows, cols)) of the largest table Docling finds in the image, or None."""
    doc = converter.convert(image).document
    if not doc.tables:
        return None
    table = max(doc.tables, key=lambda t: len(t.data.table_cells))
    return [c.text for c in table.data.table_cells], (table.data.num_rows, table.data.num_cols)


def main() -> None:
    parser = argparse.ArgumentParser(description="Docling vs PubTabNet ground truth")
    parser.add_argument("--limit", type=int, help="only the first N tables")
    args = parser.parse_args()

    from docqa.ingest.parse import get_converter  # heavy: loads Docling models

    converter = get_converter()
    records = json.loads((PUBTABNET / "metadata.json").read_text(encoding="utf-8"))["records"]
    rows = []
    for rec in records[: args.limit]:
        gold_rows = html_table_cells((PUBTABNET / rec["html_file"]).read_text(encoding="utf-8"))
        gold_cells = [text for row in gold_rows for text, _ in row]
        gold_shape = table_shape(gold_rows)
        pred = docling_table(converter, PUBTABNET / rec["image_file"])
        pred_cells, pred_shape = pred if pred else ([], (0, 0))
        row = {
            "image": Path(rec["image_file"]).name,
            "detected": pred is not None,
            "cell_f1": cell_f1(pred_cells, gold_cells),
            "rows_match": pred_shape[0] == gold_shape[0],
            "cols_match": pred_shape[1] == gold_shape[1],
            "gold_shape": gold_shape,
            "pred_shape": pred_shape,
        }
        rows.append(row)
        print(f"{row['image']:<32} F1 {row['cell_f1']:.2f}  gold {gold_shape}  pred {pred_shape}")

    summary = {
        "tables": len(rows),
        "detected": sum(r["detected"] for r in rows) / len(rows),
        "mean_cell_f1": statistics.mean(r["cell_f1"] for r in rows),
        "rows_match": sum(r["rows_match"] for r in rows) / len(rows),
        "cols_match": sum(r["cols_match"] for r in rows) / len(rows),
        "shape_match": sum(r["rows_match"] and r["cols_match"] for r in rows) / len(rows),
    }
    print("\n" + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items()))
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"tables_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
