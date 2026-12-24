"""Table chunking: long tables split into row groups that fit the embedder, header repeated."""

from types import SimpleNamespace

from docqa.ingest import chunk
from docqa.ingest.parse import ParsedPage


def fake_chunker(monkeypatch):
    # One token per whitespace-separated word: no model download needed.
    tokenizer = SimpleNamespace(count_tokens=lambda text: len(text.split()))
    monkeypatch.setattr(chunk, "chunker", lambda: SimpleNamespace(tokenizer=tokenizer))


def page_with_table(n_rows: int, cell: str = "x") -> ParsedPage:
    rows = [[f"r{i}", cell] for i in range(n_rows)]
    table = {"id": "t1", "heading": None, "caption": "Revenue", "header": ["year", "value"], "rows": rows,
             "markdown": chunk._md_table(["year", "value"], rows), "bbox": {"page_no": 1, "x0": 0, "y0": 0,
                                                                            "x1": 1, "y1": 1}}
    return ParsedPage(page_no=1, width=1, height=1, ocr_used=False, char_count=0, doc=None, tables=[table])


def test_small_table_is_one_chunk(monkeypatch):
    fake_chunker(monkeypatch)
    out = chunk.table_chunks(page_with_table(3), "d", "apple_inc_10k.pdf", prev_heading="Item 8")
    assert len(out) == 1 and not out[0]["truncated"]
    assert out[0]["heading_path"] == "Item 8"  # heading carried over from an earlier page
    assert out[0]["embed_text"].startswith("title: apple inc 10k > Item 8 | text: Table: Revenue")


def test_long_table_split_with_header_and_no_row_lost(monkeypatch):
    fake_chunker(monkeypatch)
    out = chunk.table_chunks(page_with_table(2000), "d", "doc.pdf")
    assert len(out) > 1 and {c["table_id"] for c in out} == {"t1"}
    assert all("| year | value |" in c["text"] and not c["truncated"] for c in out)
    body = [line for c in out for line in c["text"].splitlines() if line.startswith("| r")]
    assert body == [f"| r{i} | x |" for i in range(2000)]
    assert out[0]["text"].splitlines()[1] == f"(rows 1-{out[0]['text'].count('| r')} of 2000)"


def test_single_huge_row_is_marked_truncated(monkeypatch):
    fake_chunker(monkeypatch)
    out = chunk.table_chunks(page_with_table(2, cell="word " * 3000), "d", "doc.pdf")
    assert [c["truncated"] for c in out] == [True, True]


def test_every_figure_becomes_a_chunk_with_its_bbox():
    box = {"page_no": 2, "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.5}
    figures = [{"heading": "Cargo", "caption": "Fig 1: Traffic", "inner_text": "2024 2025", "bbox": box,
                "label": "line_chart"},
               {"heading": None, "caption": "", "inner_text": "", "bbox": box}]
    page = ParsedPage(page_no=2, width=1, height=1, ocr_used=False, char_count=0, doc=None, figures=figures)
    out = chunk.figure_chunks(page, "d", "doc.pdf", prev_heading="Overview")
    assert [c["chunk_type"] for c in out] == ["figure", "figure"]
    assert out[0]["text"] == "[line chart]\nFigure: Fig 1: Traffic\nText in figure: 2024 2025"  # class is searchable
    assert out[1]["text"] == "Figure on page 2 (no caption or text found)" and out[1]["heading_path"] == "Overview"
    assert all(c["bboxes"] == [box] for c in out)
