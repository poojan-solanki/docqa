"""Turn one parsed page into retrievable chunks.

- text: Docling HybridChunker (structure-aware, token-limited with the embedding tokenizer).
  Every merged Docling item keeps its bbox, so a citation can highlight all of them.
- table: one chunk per table (caption + heading context + markdown). A table too long for the
  embedder is split into row groups with the header repeated (same table_id). The full
  structured table lives in extracted_tables for exact lookups.
- figure: one chunk per figure: classifier label + caption + text Docling found inside the
  figure. The vision description of a chart or diagram is appended later by the describe_figure job.

Pages are chunked one at a time, so the section heading in force at the top of a page comes
from the previous page (`prev_heading`). The dense embedding title is "{doc title} > {heading}"
so the document (company) name stays in every vector.
"""

import uuid
from functools import cache
from pathlib import Path

from docling_core.types.doc import PictureItem, TableItem

from docqa.config import settings
from docqa.ingest.embed import MAX_SEQ_TOKENS, doc_input
from docqa.ingest.parse import ParsedPage, item_bboxes

MAX_CHUNK_TOKENS = 512
# Token budget for one table chunk: the embedder limit minus slack for special tokens and for
# small differences between per-row counts and the joined text.
TABLE_TOKEN_BUDGET = MAX_SEQ_TOKENS - 32


@cache
def chunker():
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(settings.embed_model), max_tokens=MAX_CHUNK_TOKENS
    )
    return HybridChunker(tokenizer=tokenizer, merge_peers=True)


def doc_title(doc_name: str) -> str:
    """'apple_inc_2022-10-28_10k.pdf' -> 'apple inc 2022-10-28 10k'."""
    return Path(doc_name).stem.replace("_", " ")


def _title(doc_name: str, heading: str | None) -> str:
    return f"{doc_title(doc_name)} > {heading}" if heading else doc_title(doc_name)


def embed_inputs(text: str, doc_name: str, heading: str | None) -> tuple[str, str]:
    """(dense input in contract format, BM25 input: names and headings are good keywords)."""
    title = _title(doc_name, heading)
    return doc_input(text, title), f"{title}\n{text}"


def _new_chunk(page: ParsedPage, doc_id, doc_name, chunk_type, text, heading, bboxes, table_id=None) -> dict:
    embed_text, sparse_text = embed_inputs(text, doc_name, heading)
    return {
        "id": str(uuid.uuid4()),
        "doc_id": str(doc_id),
        "doc_name": doc_name,
        "page_no": page.page_no,
        "chunk_type": chunk_type,
        "text": text,
        "heading_path": heading,
        "bboxes": bboxes,
        "table_id": table_id,
        "embed_text": embed_text,
        "sparse_text": sparse_text,
    }


def text_chunks(page: ParsedPage, doc_id, doc_name: str, prev_heading: str | None = None) -> list[dict]:
    # Tables and figures get their own chunks, so remove them before running the text chunker
    # (otherwise merge_peers could glue a table onto a paragraph).
    doc = page.doc.model_copy(deep=True)
    doc.delete_items(node_items=[i for i, _ in doc.iterate_items() if isinstance(i, TableItem | PictureItem)])

    out = []
    for c in chunker().chunk(doc):
        if not c.text.strip():
            continue
        heading = " > ".join(c.meta.headings) if c.meta.headings else prev_heading
        bboxes = [b for item in c.meta.doc_items for b in item_bboxes(item, doc, page.page_no)]
        out.append(_new_chunk(page, doc_id, doc_name, "text", c.text, heading, bboxes))
    return out


def _md_row(cells: list) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join([_md_row(header), _md_row(["---"] * len(header))] + [_md_row(r) for r in rows])


def _row_groups(t: dict, prefix: str, title: str) -> list[tuple[str, bool]]:
    """Split a long table into (text, truncated) groups that each fit the embedder, header repeated.

    Token counts are summed per row (one tokenizer call per row, not per candidate group).
    """
    tok = chunker().tokenizer
    base = tok.count_tokens(doc_input(prefix + "\n(rows 0000-0000 of 0000)\n" + _md_table(t["header"], []), title))
    groups, current, used = [], [], base
    for row in t["rows"]:
        cost = tok.count_tokens(_md_row(row)) + 1  # +1 for the newline
        if current and used + cost > TABLE_TOKEN_BUDGET:
            groups.append(current)
            current, used = [], base
        current.append(row)
        used += cost
    if current:
        groups.append(current)

    out, start, n = [], 0, len(t["rows"])
    for rows in groups:
        label = f"(rows {start + 1}-{start + len(rows)} of {n})"
        text = "\n".join([prefix, label, _md_table(t["header"], rows)]).strip()
        # Only a single row longer than the whole budget can still be cut by the embedder.
        out.append((text, tok.count_tokens(doc_input(text, title)) > MAX_SEQ_TOKENS - 2))
        start += len(rows)
    return out


def table_chunks(page: ParsedPage, doc_id, doc_name: str, prev_heading: str | None = None) -> list[dict]:
    out = []
    for t in page.tables:
        heading = t["heading"] or prev_heading
        prefix = "\n".join(p for p in [f"Table: {t['caption']}" if t["caption"] else None,
                                        f"Section: {heading}" if heading else None] if p)
        whole = "\n".join(p for p in [prefix, t["markdown"]] if p)
        title = _title(doc_name, heading)
        if chunker().tokenizer.count_tokens(doc_input(whole, title)) <= TABLE_TOKEN_BUDGET:
            parts = [(whole, False)]
        else:
            parts = _row_groups(t, prefix, title)
        bboxes = [t["bbox"]] if t["bbox"] else []
        for text, truncated in parts:
            c = _new_chunk(page, doc_id, doc_name, "table", text, heading, bboxes, t["id"])
            c["truncated"] = truncated  # the task writes a table_truncated flag for these
            out.append(c)
    return out


def figure_chunks(page: ParsedPage, doc_id, doc_name: str, prev_heading: str | None = None) -> list[dict]:
    out = []
    for f in page.figures:
        # "[bar chart]": the classifier label is searchable even when no description is made.
        parts = [f"[{f['label'].replace('_', ' ')}]" if f.get("label") else None,
                 f"Figure: {f['caption']}" if f["caption"] else None,
                 f"Text in figure: {f['inner_text']}" if f["inner_text"] else None]
        # A figure with no text at all still gets a chunk, so it can be cited and is never dropped.
        text = "\n".join(p for p in parts if p) or f"Figure on page {page.page_no} (no caption or text found)"
        bboxes = [f["bbox"]] if f["bbox"] else []
        out.append(_new_chunk(page, doc_id, doc_name, "figure", text, f["heading"] or prev_heading, bboxes))
    return out


def build_chunks(page: ParsedPage, doc_id, doc_name: str, prev_heading: str | None = None) -> list[dict]:
    """prev_heading: last section heading of earlier pages, for content above this page's first heading."""
    args = (page, doc_id, doc_name, prev_heading)
    return text_chunks(*args) + table_chunks(*args) + figure_chunks(*args)


def vision_text_chunks(page: ParsedPage, doc_id, doc_name: str, text: str,
                       prev_heading: str | None = None) -> list[dict]:
    """Chunks from vision-OCR text (low-text scanned pages). No item boxes: cite the whole page."""
    whole_page = [{"page_no": page.page_no, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]
    tok = chunker().tokenizer
    out, current = [], []
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        # Greedy pack paragraphs up to the token limit.
        if current and tok.count_tokens("\n\n".join(current + [para])) > MAX_CHUNK_TOKENS:
            out.append("\n\n".join(current))
            current = []
        current.append(para)
    if current:
        out.append("\n\n".join(current))
    heading = page.headings[0] if page.headings else prev_heading
    return [_new_chunk(page, doc_id, doc_name, "text", t, heading, whole_page) for t in out]
