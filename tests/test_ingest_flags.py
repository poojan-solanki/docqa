"""Split-table and page-quality flags (pure functions, no DB or models)."""

from docqa.ingest.flags import find_split_tables, page_flags


def table(id, page_no, y0, y1, n_cols=3):
    return {"id": id, "page_no": page_no, "n_cols": n_cols, "bbox": {"y0": y0, "y1": y1}}


def test_split_table_detected_across_page_break():
    tables = [table("a", 1, 0.5, 0.95), table("b", 2, 0.08, 0.4)]
    assert find_split_tables(tables) == [("a", "b")]


def test_split_table_uses_lowest_and_highest_tables():
    tables = [table("top1", 1, 0.1, 0.3), table("low1", 1, 0.6, 0.9),
              table("high2", 2, 0.1, 0.5), table("low2", 2, 0.6, 0.8)]
    assert find_split_tables(tables) == [("low1", "high2")]


def test_no_split_when_columns_differ_or_far_from_edges_or_pages_not_consecutive():
    assert find_split_tables([table("a", 1, 0.5, 0.95, 3), table("b", 2, 0.1, 0.4, 4)]) == []
    assert find_split_tables([table("a", 1, 0.2, 0.5), table("b", 2, 0.1, 0.4)]) == []
    assert find_split_tables([table("a", 1, 0.5, 0.95), table("b", 2, 0.6, 0.9)]) == []
    assert find_split_tables([table("a", 1, 0.5, 0.95), table("b", 3, 0.1, 0.4)]) == []


def test_chained_split_over_three_pages():
    tables = [table("a", 1, 0.5, 0.95), table("b", 2, 0.05, 0.97), table("c", 3, 0.05, 0.3)]
    assert find_split_tables(tables) == [("a", "b"), ("b", "c")]


def test_no_split_when_interrupted_by_text_or_different_captions():
    a = {**table("a", 44, 0.4, 0.85, 4), "has_text_below": True}
    b = table("b", 45, 0.1, 0.5, 4)
    assert find_split_tables([a, b]) == []
    a2 = table("a", 44, 0.4, 0.85, 4)
    b2 = {**table("b", 45, 0.1, 0.5, 4), "has_text_above": True}
    assert find_split_tables([a2, b2]) == []
    a3 = {**table("a", 44, 0.4, 0.85, 4), "caption": "Provision for Income Taxes"}
    b3 = {**table("b", 45, 0.1, 0.5, 4), "caption": "Effective Tax Rate Reconciliation"}
    assert find_split_tables([a3, b3]) == []
    # Same caption continues normally.
    assert find_split_tables([a3, {**b3, "caption": "Provision for Income Taxes"}]) == [("a", "b")]


def test_page_flags():
    assert page_flags(0, False, 0, 0) == [("empty_page", "no text, tables or figures found")]
    assert [k for k, _ in page_flags(0, True, 0, 0)] == ["empty_page", "low_ocr"]
    assert [k for k, _ in page_flags(50, True, 0, 1)] == ["low_ocr"]
    assert page_flags(50, False, 0, 0) == []  # digital page with little text is fine
    assert page_flags(5000, True, 2, 0) == []  # good scan


def test_page_flags_use_docling_confidence_and_partial_errors():
    kinds = lambda *a, **k: [kind for kind, _ in page_flags(*a, **k)]  # noqa: E731
    assert kinds(5000, True, 0, 0, {"ocr_score": 0.3}) == ["low_ocr"]  # long but poorly read scan
    assert kinds(5000, False, 0, 0, {"ocr_score": 0.3}) == []  # digital page: OCR only saw images
    assert kinds(5000, False, 0, 0, {"parse_score": 0.2}) == ["parse_error"]
    assert kinds(5000, True, 0, 0, {"parse_score": 0.0}) == []  # replaced text layer, OCR is fine
    assert kinds(5000, False, 0, 0, {"layout_score": 0.9, "parse_score": 0.95}) == []
    out = page_flags(5000, False, 1, 0, errors=["Time limit exceeded"])
    assert out == [("parse_error", "partial conversion: Time limit exceeded")]


def test_only_charts_and_diagrams_get_a_vision_description():
    from docqa.ingest.tasks import wants_description

    big = {"x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.5}
    tiny = {"x0": 0.1, "y0": 0.1, "x1": 0.2, "y1": 0.2}  # 1% of the page
    fig = lambda label, bbox=big, image=object(): {"label": label, "bbox": bbox, "image": image}  # noqa: E731
    assert wants_description(fig("bar_chart")) and wants_description(fig("flow_chart"))
    assert wants_description(fig(None))  # classifier did not run: area rule only
    assert not wants_description(fig("photograph")) and not wants_description(fig("logo"))
    assert not wants_description(fig("bar_chart", bbox=tiny))
    assert not wants_description(fig("bar_chart", image=None)) and not wants_description(fig("bar_chart", bbox=None))
