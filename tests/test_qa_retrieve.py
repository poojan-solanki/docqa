"""Pure retrieval logic: dynamic-k cut, multi-query planning, coverage merge, table truncation."""

from docqa.qa.retrieve import (
    CROSS_DOC_RE, OVERVIEW_RE, Hit, budget_cut, company_names, dynamic_cut, ensure_coverage, focus_query,
    match_documents, plan_sub_queries, truncate_table,
)


def hit(cid: str, score: float) -> Hit:
    return Hit(chunk_id=cid, doc_id="d", doc_name="x.pdf", page_no=1, chunk_type="text",
               table_id=None, text=cid, bboxes=[], score=score)


def test_dynamic_cut_scales_with_confidence():
    many = [0.5] * 40
    assert dynamic_cut([1.0] + many, min_k=15, max_k=30) == 15     # strong match: minimum context
    assert dynamic_cut([0.0] + many, min_k=15, max_k=30) == 30     # weak match: maximum context
    assert dynamic_cut([0.5] + many, min_k=15, max_k=30) == 23     # in between: 15 + round(7.5)
    assert dynamic_cut([0.2, 0.1], min_k=15, max_k=30) == 2        # never more than available
    assert dynamic_cut([], min_k=15, max_k=30) == 0


DOCS = [{"id": "a", "filename": "apple_inc_2022-10-28_10k.pdf"},
        {"id": "m", "filename": "microsoft_corp_2022-07-28_10k.pdf"},
        {"id": "d", "filename": "advanced_micro_devices_inc_2022-02-03_10k.pdf"}]


def no_llm(question):
    raise AssertionError("LLM decomposition should not be called")


def test_company_names_and_matching():
    assert company_names("advanced_micro_devices_inc_2022-02-03_10k.pdf") == {
        "advanced micro devices", "advanced", "amd"}
    assert match_documents("Compare Apple and AMD R&D spending", DOCS) == ["a", "d"]
    assert match_documents("What is pineapple revenue?", DOCS) == []  # whole words only


def test_plan_sub_queries():
    q = "Compare Apple and Microsoft revenue"   # each side searched alone, comparison wording removed
    assert plan_sub_queries(q, None, DOCS, no_llm) == [("Apple revenue", ["a"]), ("Microsoft revenue", ["m"])]
    q = "What was Apple's revenue?"
    assert plan_sub_queries(q, None, DOCS, no_llm) == [(q, None)]          # not a multi-part question
    q = "How did net income change from 2021 to 2022?"
    assert plan_sub_queries(q, ["a"], DOCS, no_llm) == [
        ("How did net income 2021 to", ["a"]), ("How did net income to 2022", ["a"])]
    q = "Compare their R&D spending"         # selected docs: the company name is added to each side
    assert plan_sub_queries(q, ["a", "m"], DOCS, no_llm) == [
        ("apple their R&D spending", ["a"]), ("microsoft their R&D spending", ["m"])]
    q = "Which segment grew faster, cloud or devices?"
    assert plan_sub_queries(q, None, DOCS, lambda _: ["cloud growth", "devices growth"]) == [
        ("cloud growth", None), ("devices growth", None)]


def test_focus_query_drops_other_sides():
    names = {"advanced micro devices", "advanced", "amd"}
    assert focus_query("How does AMD's margin compare with Apple's?", names) == "How does margin Apple's"
    assert focus_query("Compare and contrast", set()) == "contrast"
    assert focus_query("vs", set()) == "vs"                       # never returns an empty query


def test_ensure_coverage_keeps_each_sub_query_best_hits():
    ranked = [hit(c, s) for c, s in [("a1", .9), ("a2", .8), ("a3", .7), ("a4", .6), ("b1", .2), ("b2", .1)]]
    groups = [["a1", "a2", "a3"], ["b1", "b2"]]
    out = ensure_coverage(ranked, keep=4, groups=groups, per_group=1, max_k=4)
    assert [h.chunk_id for h in out] == ["a1", "a2", "a3", "b1"]  # b1 replaces the global tail a4


def test_truncate_table_cuts_at_row_boundary():
    table = "\n".join(["| h1 | h2 |", "|---|---|"] + [f"| r{i} | {i} |" for i in range(100)])
    text, truncated = truncate_table(table, max_chars=60)
    assert truncated and text.endswith("of 102 lines]")
    assert all(line.startswith("|") for line in text.splitlines()[:-1])
    assert truncate_table("| a |", max_chars=60) == ("| a |", False)
    padded = "| payment" + " " * 6000 + "| 12 |\n| reconciliation | 4 |"
    assert truncate_table(padded) == ("| payment | 12 |\n| reconciliation | 4 |", False)


def test_budget_cut_skips_big_tables_and_keeps_first():
    small, big = hit("s", .9), hit("t", .8)
    big.table_markdown = "x" * 4000                                # ~1000 tokens
    assert [h.chunk_id for h in budget_cut([small, big, hit("u", .7)], 500)] == ["s", "u"]
    assert [h.chunk_id for h in budget_cut([big, small], 10)] == ["t"]   # first hit always kept


def test_figure_number_lookup(monkeypatch):
    from docqa import db
    from docqa.qa.retrieve import _figure_hits

    rows = [dict(chunk_id="f", doc_id="d", doc_name="x.pdf", page_no=9, chunk_type="figure",
                 table_id=None, text="Figure: Fig. 8: Example chart", bboxes=[], heading_path=None)]
    monkeypatch.setattr(db, "fetch_all", lambda *args: rows)
    [figure] = _figure_hits("Show me Figure 8", "d")
    assert figure.chunk_id == "f"
    assert _figure_hits("Show me Figure 3", "d") == []   # missing number falls back to normal search


def test_retry_keeps_original_labels():
    from docqa.qa.prompts import build_messages

    hits = [hit("first", 1), hit("second", .9)]
    prompt = build_messages("question", hits, ["C2"])[1]["content"]
    assert "first" not in prompt and "[C2]" in prompt and "second" in prompt
    assert "first" in build_messages("question", hits, ["C8"])[1]["content"]


def test_cross_document_detection():
    assert CROSS_DOC_RE.search("Which company had the highest R&D spending?")
    assert CROSS_DOC_RE.search("Compare revenue across all filings")
    assert not CROSS_DOC_RE.search("What was Apple's revenue?")


def test_overview_question_detection():
    assert OVERVIEW_RE.search("what is here in this entire pdf?")
    assert OVERVIEW_RE.search("Summarize this document")
    assert OVERVIEW_RE.search("Give me an overview of this report")
    assert not OVERVIEW_RE.search("What was Cisco's R&D in 2022?")
