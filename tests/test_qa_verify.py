"""Citation verification: labels, quotes, and number normalisation."""

from docqa.qa.verify import cited_labels, normalize_label, number_supported, parse_numbers, render_answer, verify

TABLE = """apple_inc_2022-10-28_10k.pdf page 37 Item 8
| (in millions) | 2022 | 2021 |
|---|---|---|
| Research and development | 26,251 | 21,914 |
| Net income (loss) | (1,234) | 94,680 |
| Gross margin percentage | 43.3 % | 41.8 % |"""
TEXT = "apple_inc_2022-10-28_10k.pdf page 20 Item 7\nTotal net sales were $394.3 billion in fiscal 2022."
EVIDENCE = {"C1": TABLE, "C2": TEXT}


def num(text: str) -> tuple[float, float]:
    [(_, value, tol)] = parse_numbers(text)
    return value, tol


def test_labels():
    assert normalize_label("[C3]") == normalize_label("c3") == normalize_label("3") == "C3"
    assert normalize_label("chunk") is None
    assert cited_labels("A [C2] b [C1, C2] c [C3][C1]") == ["C2", "C1", "C3"]


def test_parse_numbers_normalisation():
    assert num("$26.3 billion") == (26.3e9, 0.05e9)
    assert num("26,251") == (26251, 0.5)
    assert num("(1,234)") == (1234, 0.5)          # parentheses negative: sign ignored
    assert num("43.3%") == (43.3, 0.05)
    assert num("USD 5bn") == (5e9, 0.5e9)
    assert parse_numbers("Q4 has 3 segments") == []  # bare single digits skipped


def test_number_supported_across_units_and_rounding():
    assert number_supported(*num("$26.3 billion"), [TABLE])     # 26,251 (in millions), rounded
    assert number_supported(*num("$26,251 million"), [TABLE])
    assert number_supported(*num("1,234"), [TABLE])
    assert number_supported(*num("43%"), [TABLE])               # 43.3 % rounded to 43%
    assert number_supported(*num("2022"), [TEXT])               # years
    assert not number_supported(*num("$27.1 billion"), [TABLE])
    assert not number_supported(*num("26,252"), [TABLE])


def good_draft() -> dict:
    return {
        "refuse": False,
        "answer": "Apple spent $26,251 million on R&D in 2022 [C1], and net sales were $394.3 billion [C2].",
        "claims": [
            {"text": "R&D was $26,251 million in 2022", "chunk_ids": ["C1"],
             "quote": "Research and development | 26,251"},
            {"text": "Net sales were $394.3 billion", "chunk_ids": ["[C2]"],
             "quote": "total net sales were  $394.3 billion"},
        ],
    }


def test_verify_passes_good_answer():
    assert verify(good_draft(), EVIDENCE) == []


def test_verify_refusal_needs_no_checks():
    assert verify({"refuse": True, "reason": "missing"}, EVIDENCE) == []


def test_verify_catches_each_failure():
    draft = good_draft()
    draft["answer"] = "R&D was $30 billion [C1] [C9]."
    draft["claims"][0]["quote"] = "Marketing expenses rose sharply"
    draft["claims"][1]["chunk_ids"] = ["C7"]
    failures = verify(draft, EVIDENCE)
    assert "answer cites C9, which is not in the evidence" in failures
    assert "claim 1: quote not found in C1" in failures
    assert "claim 2 cites C7, which is not in the evidence" in failures
    assert "answer: number '$30 billion' not found in any cited evidence" in failures


def test_verify_requires_citations_and_claims():
    assert verify({"refuse": False, "answer": "Revenue grew.", "claims": []}, EVIDENCE) == [
        "answer has no [C<n>] citations", "no claims listed"]


def test_calculations_and_small_table_values():
    evidence = {"C1": "| Sales | $ 49 | 52 |\n| Loss | (3) |", "C2": "| Fees | $ 4 |"}
    draft = {"answer": "Net ${{49-52-4}} million [C1][C2]. Change {{(49-52)/52*100}}% [C1].",
             "quotes": {"C1": "Sales", "C2": "Fees"}}
    assert verify(draft, evidence) == []
    assert render_answer(draft["answer"]) == "Net -$7 million [C1][C2]. Change -5.77% [C1]."
    assert number_supported(*num("$4 million"), [evidence["C2"]])
    assert render_answer("{{49-52}} or -{{3}}", ["49 and 52"]) == "-3 or -3"
    for expr in ("49-55", "49/0", "49**52", "sum([49])", "49-4", "49+999", "4", "49//52"):
        assert verify({"answer": "{{" + expr + "}} [C1]", "quotes": {"C1": "Sales"}}, evidence)
    assert verify({"answer": "Net $49 million [C2]", "quotes": {"C2": "Fees"}}, evidence)
    assert verify({"answer": "Sales $49 [C1]", "quotes": {"C1": "Invented"}}, evidence)


def test_cross_sentence_verified_formula_reuse_and_abbreviations():
    evidence = {"C1": "| Asset | $ 100 |", "C2": "| Total | $ 120 | Less | (10) | Current | $ 30 |"}
    draft = {
        "answer": "Liability is ${{120-10}} million, i.e. ${{120-10-30}} million noncurrent [C2]. "
                  "Gap is ${{100-(120-10-30)}} million [C1].",
        "quotes": {"C1": "Asset", "C2": "Total"},
    }
    assert verify(draft, evidence) == []
    assert render_answer(draft["answer"]) == "Liability is $110 million, i.e. $80 million noncurrent [C2]. Gap is $20 million [C1]."
    # Truly uncited operands across the whole answer still fail.
    bad = {
        "answer": "Gap is ${{100-999}} million [C1][C2].",
        "quotes": {"C1": "Asset", "C2": "Total"},
    }
    assert any("999" in f for f in verify(bad, evidence))
