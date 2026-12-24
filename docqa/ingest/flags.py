"""Data-quality checks. Pure functions: no DB, no models, easy to unit test.

Flags make problems visible instead of losing content silently:
- empty_page: no text, tables or figures at all
- low_ocr: scanned page whose OCR produced little text or Docling graded the OCR poor
  (sent to vision OCR when possible)
- parse_error: Docling converted the page only partly (e.g. timeout) or graded its parse / layout
  poor; the task also writes it when a page cannot be converted at all
- split_table: a table that continues across a page break (stitched via continued_from)
"""

LOW_OCR_CHARS = 200  # a scanned page with fewer OCR'd characters than this is suspicious
POOR_SCORE = 0.5     # Docling's QualityGrade.POOR threshold
BOTTOM_EDGE = 0.75   # a table ending below this fraction of the page height is "near the bottom"
TOP_EDGE = 0.30      # a table starting above this fraction is "near the top" (room for page headers)


def page_flags(char_count: int, ocr_used: bool, n_tables: int, n_figures: int,
               scores: dict[str, float] | None = None, errors: list[str] | None = None) -> list[tuple[str, str]]:
    """(kind, detail) flags for one parsed page.

    scores: Docling confidence per stage (parse_score, layout_score, ocr_score), missing = not run.
    errors: messages of a partial conversion.
    """
    scores, flags = scores or {}, []
    if char_count == 0 and n_tables == 0 and n_figures == 0:
        flags.append(("empty_page", "no text, tables or figures found"))
    ocr = scores.get("ocr_score")
    if ocr_used and char_count < LOW_OCR_CHARS:
        flags.append(("low_ocr", f"scanned page, OCR found only {char_count} characters"))
    elif ocr_used and ocr is not None and ocr < POOR_SCORE:  # digital pages: OCR only touched images
        flags.append(("low_ocr", f"poor OCR confidence ({ocr:.2f})"))
    poor = [f"{k} {v:.2f}" for k in ("parse_score", "layout_score") if (v := scores.get(k)) is not None
            and v < POOR_SCORE and not (k == "parse_score" and ocr_used)]  # OCR'd pages have no text layer
    if poor:
        flags.append(("parse_error", "poor Docling confidence: " + ", ".join(poor) + " (content kept, check it)"))
    if errors:
        flags.append(("parse_error", "partial conversion: " + "; ".join(errors)[:1000]))
    return flags


def find_split_tables(tables: list[dict]) -> list[tuple[str, str]]:
    """Pairs (first_part_id, continuation_id) of tables split across consecutive pages.

    tables: dicts with id, page_no, n_cols and bbox ({"y0", "y1"} fractions, top-left origin),
    plus optional caption, has_text_below and has_text_above.
    Rule: the lowest table on page n ends near the bottom, the highest table on page n+1 starts
    near the top, both have the same column count, no body text interrupts them, and they do
    not carry different captions.
    """
    by_page: dict[int, list[dict]] = {}
    for t in tables:
        if t.get("bbox"):
            by_page.setdefault(t["page_no"], []).append(t)

    pairs = []
    for page_no, on_page in by_page.items():
        on_next = by_page.get(page_no + 1)
        if not on_next:
            continue
        last = max(on_page, key=lambda t: t["bbox"]["y1"])
        first = min(on_next, key=lambda t: t["bbox"]["y0"])
        last_cap = (last.get("caption") or "").strip().lower()
        first_cap = (first.get("caption") or "").strip().lower()
        if (
            last["bbox"]["y1"] >= BOTTOM_EDGE
            and first["bbox"]["y0"] <= TOP_EDGE
            and last["n_cols"] == first["n_cols"]
            and not last.get("has_text_below")
            and not first.get("has_text_above")
            and not (last_cap and first_cap and last_cap != first_cap)
        ):
            pairs.append((last["id"], first["id"]))
    return sorted(pairs)
