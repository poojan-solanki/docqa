"""Pure eval helpers: SSE parsing, tolerant number matching, ANLS, table cell F1, scoring.

Run: uv run python -m pytest tests/test_eval_metrics.py
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.metrics import (
    anls,
    cell_f1,
    check_values,
    contains_value,
    html_table_cells,
    parse_sse,
    table_shape,
)
from eval.retrieval_bench import first_turns, score_hits
from eval.run_eval import load_questions, pass_rates, score

ROOT = Path(__file__).resolve().parents[1]


def test_cisco_eval_requires_signed_values_and_source_pages():
    from eval.cisco_eval import CISCO_FILENAME, check_answer

    entry = {"must_contain": ["-143", "1"], "printed_pages": [8]}
    citations = [{"doc_name": CISCO_FILENAME, "page_no": 10}]
    assert check_answer("$143 million [1]", citations, entry) == ["-143", "1"]
    assert not check_answer("-$143 million and $1 million [1]", citations, entry)
    assert check_answer("-$143 million and $1 million [1]", [], entry) == ["source pages"]


def test_parse_sse_events_comments_and_multiline():
    lines = [
        ": ping",
        "event: status",
        'data: {"stage": "retrieving"}',
        "",
        "event: final",
        'data: {"answer": "x",',
        'data:  "refused": false}',
    ]  # last event has no trailing blank line
    assert list(parse_sse(lines)) == [
        ("status", {"stage": "retrieving"}),
        ("final", {"answer": "x", "refused": False}),
    ]


@pytest.mark.parametrize(
    "answer, expected, ok",
    [
        ("R&D was $26,251 million [1]", "26,251", True),
        ("R&D was $26.3 billion", "26,251", True),        # unit shift + rounding
        ("R&D was $26.9 billion", "26,251", False),
        ("Total 93,642,924 tonnes", "93.64", True),        # tonnes vs MMT
        ("He attended 2 meetings", "2", True),
        ("about 2,000 people", "2", False),                 # small counts never unit-shift
        ("24,26,435 shares", "2,426,435", True),            # Indian digit grouping
        ("82.85% imported", "82.85%", True),
        ("Downtime starts 11.12.2026 at 08:30 PM", "11.12.2026", True),
        ("Use Tarpaulin covers only", "tarpaulin", True),
        ("Use plastic covers", "tarpaulin", False),
        ("range Rs 20,000-30,000", "30000", True),         # hyphen in a range is not a minus
    ],
)
def test_contains_value(answer, expected, ok):
    assert contains_value(answer, expected) is ok


def test_check_values_alternatives():
    assert check_values("from December 11, 2026", [["11.12.2026", "december 11 2026"]]) == []
    assert check_values("44.1", ["44.5"]) == ["44.5"]


def test_anls():
    assert anls("ITC Limited", ["ITC Limited"]) == 1.0
    assert anls("itc limted", ["ITC Limited"]) == pytest.approx(1 - 1 / 11)
    assert anls("something else", ["ITC Limited"]) == 0.0      # NL >= 0.5 -> 0
    assert anls("$975.00", ["$975.00", "975.00"]) == 1.0


def test_html_cells_shape_and_f1():
    html = "<table><tr><td></td><td colspan='2'><b>Age</b></td></tr>" \
           "<tr><td>With OA</td><td>17 (9/8)</td><td>64.77 ± 9.02</td></tr></table>"
    rows = html_table_cells(html)
    assert table_shape(rows) == (2, 3)
    gold = [t for r in rows for t, _ in r]
    assert cell_f1(["Age", "With OA", "17 (9/8)", "64.77 ± 9.02"], gold) == 1.0
    assert cell_f1(["Age", "With OA"], gold) == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert cell_f1([], gold) == 0.0


def test_score_answerable_and_trap():
    q = {"expected": {"must_contain": ["26,251"]},
         "gold_sources": [{"filename": "a.pdf", "page_no": 39}, {"filename": "a.pdf", "page_no": 32}]}
    good = {"refused": False, "answer": "It was $26,251M [1]", "citations": [{"doc_name": "a.pdf", "page_no": 32}]}
    assert score(q, good)["passed"]
    wrong_page = {**good, "citations": [{"doc_name": "a.pdf", "page_no": 5}]}
    assert not score(q, wrong_page)["passed"]
    trap = {"expected": {"refuse": True}, "gold_sources": []}
    assert score(trap, {"refused": True})["passed"]
    assert not score(trap, {"refused": False, "answer": "42"})["passed"]


def test_score_hits():
    hit = lambda name, page: SimpleNamespace(doc_name=name, page_no=page, bboxes=[])
    gold = [{"filename": "a.pdf", "page_no": 9}, {"filename": "b.pdf", "page_no": 2}]
    row = score_hits([hit("x.pdf", 1), hit("a.pdf", 9), hit("b.pdf", 2)], gold)
    assert row["mrr"] == 0.5 and row["hit@1"] == 0.0 and row["hit@3"] == 1.0
    assert row["recall@1"] == 0.0 and row["recall@3"] == 1.0 and row["k_used"] == 3


def test_golden_questions_are_well_formed():
    questions = load_questions()
    assert len(questions) == 100
    assert sum(q["expected"].get("refuse", False) for q in questions) >= 11
    files = {p.name for p in (ROOT / "resources").rglob("*") if p.suffix in (".pdf", ".png")}
    for q in questions:
        assert q["question"] and q["type"]
        assert q["modality"] in {"text", "table", "chart", "figure", "scanned"}, q["id"]
        assert q["expected"].get("refuse") or q["expected"]["must_contain"]
        for g in q["gold_sources"] + [{"filename": f} for f in q.get("docs", [])]:
            assert g["filename"] in files, g
    assert len({q["id"] for q in questions}) == len(questions)  # ids are unique
    turns: dict[str, int] = {}
    for q in questions:
        if "conversation" in q:
            turns[q["conversation"]] = turns.get(q["conversation"], 0) + 1
    assert turns and all(n >= 2 for n in turns.values())  # a conversation has a follow-up


def test_first_turns_skips_follow_ups_only():
    qs = [{"id": "a"}, {"id": "b1", "conversation": "c"}, {"id": "b2", "conversation": "c"}, {"id": "d"}]
    assert [q["id"] for q in first_turns(qs)] == ["a", "b1", "d"]


def test_pass_rates_groups_in_order():
    rows = [{"modality": "chart", "passed": True}, {"modality": "table", "passed": False},
            {"modality": "chart", "passed": False}]
    assert pass_rates(rows, "modality") == {"chart": "1/2", "table": "0/1"}
