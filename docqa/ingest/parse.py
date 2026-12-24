"""Docling per-page conversion: one page in, text/table/figure items with bboxes out.

Pages are the ingestion checkpoint, so each call converts exactly one page
(`page_range=(n, n)`). PNG/JPG files are a single page. Bboxes follow the
contract: fractions of the page, top-left origin.
"""

import math
import uuid
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pypdfium2
from docling_core.types.doc import (
    BoundingBox,
    DoclingDocument,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
    TitleItem,
)

from docqa.config import settings

# A PDF page whose embedded text layer has fewer characters than this is treated as scanned,
# so its text came from OCR.
SCANNED_TEXT_LAYER_CHARS = 20


class PageParseError(Exception):
    """Docling could not convert the page. Deterministic: retrying will not help."""


@dataclass
class ParsedPage:
    page_no: int
    width: float
    height: float
    ocr_used: bool
    char_count: int
    doc: DoclingDocument  # the one-page Docling document, used by the chunker
    tables: list[dict] = field(default_factory=list)
    figures: list[dict] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    # Docling's per-page quality scores (0..1, NaN when that stage did not run) and the errors of a
    # partial conversion (e.g. timeout). Both become flags: nothing is accepted silently.
    scores: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def to_fraction_bbox(bbox: BoundingBox, page_no: int, width: float, height: float) -> dict:
    """Docling bbox (any origin, page units) -> contract bbox (fractions, top-left origin)."""
    b = bbox.to_top_left_origin(page_height=height)
    clamp = lambda v: round(min(max(v, 0.0), 1.0), 4)  # noqa: E731
    return {
        "page_no": page_no,
        "x0": clamp(b.l / width),
        "y0": clamp(b.t / height),
        "x1": clamp(b.r / width),
        "y1": clamp(b.b / height),
    }


@cache
def get_converter(ocr: bool = True):
    """One DocumentConverter per OCR mode per process (models load on first use)."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        RapidOcrOptions,
        TableFormerMode,
        TableStructureOptions,
        ThreadedPdfPipelineOptions,
    )
    from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
    from docling.pipeline.threaded_standard_pdf_pipeline import ThreadedStandardPdfPipeline

    use_gpu = settings.device == "cuda"
    table_mode = TableFormerMode.FAST if settings.table_mode.lower() == "fast" else TableFormerMode.ACCURATE
    # RapidOCR on PyTorch CUDA is much lighter and faster than EasyOCR's ResNet/CRNN models.
    if settings.ocr_engine.lower() == "easyocr":
        ocr_options = EasyOcrOptions(lang=["en"], use_gpu=None, replace_broken_text_layer=True, scale=2.0)
    else:
        ocr_options = RapidOcrOptions(backend="torch", lang=["en"], scale=2.0, replace_broken_text_layer=True)

    options = ThreadedPdfPipelineOptions(
        do_ocr=ocr,  # False skips OCR entirely for born-digital PDFs; True OCRs scans/images
        ocr_options=ocr_options,
        do_table_structure=True,
        table_structure_options=TableStructureOptions(mode=table_mode),
        generate_picture_images=True,  # kept for picture classification; crops rendered lazily at 2x
        images_scale=1.0,  # 4x fewer pixels per page; vision crops are re-rendered at 2.0x on demand
        # Label each picture (bar_chart, photograph, logo, ...) with Docling's figure classifier
        # (EfficientNet, 4M params, a few MB of VRAM) so only charts and diagrams get a vision call.
        do_picture_classification=True,
        layout_batch_size=2,
        table_batch_size=2,
        ocr_batch_size=2,
        document_timeout=120,  # a stuck page returns PARTIAL_SUCCESS (flagged) instead of hanging
        # num_threads: CPU work between GPU bursts (page rendering, pre/post-processing). Default is 4.
        accelerator_options=AcceleratorOptions(device="cuda" if use_gpu else "cpu", num_threads=settings.cpu_threads),
    )
    pdf_opt = PdfFormatOption(pipeline_cls=ThreadedStandardPdfPipeline, pipeline_options=options)
    if ocr:
        return DocumentConverter(
            format_options={
                InputFormat.PDF: pdf_opt,
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
            }
        )
    return DocumentConverter(format_options={InputFormat.PDF: pdf_opt})


def count_pages(path: Path, mime: str) -> int:
    if mime != "application/pdf":
        return 1
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def text_layer_chars_many(path: Path, page_nos: list[int]) -> dict[int, int]:
    """Embedded text-layer character count for multiple pages in one PDF open."""
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        return {n: len(pdf[n - 1].get_textpage().get_text_range().strip()) for n in page_nos}
    finally:
        pdf.close()


def text_layer_chars(path: Path, page_no: int) -> int:
    """Characters in the PDF's embedded text layer for one page (0 for a scan)."""
    return text_layer_chars_many(path, [page_no])[page_no]


def render_page_png(path: Path, mime: str, page_no: int, scale: float = 2.0) -> bytes:
    """PNG bytes of one page, for the vision OCR fallback."""
    if mime != "application/pdf":
        return path.read_bytes() if mime == "image/png" else _to_png(path)
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        image = pdf[page_no - 1].render(scale=scale).to_pil()
    finally:
        pdf.close()
    return _pil_png(image)


def render_crop_png(path: Path, page_no: int, bbox: dict, scale: float = 2.0) -> bytes:
    """High-res PNG crop for a single figure bbox (fractions, top-left origin)."""
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        image = pdf[page_no - 1].render(scale=scale).to_pil()
    finally:
        pdf.close()
    w, h = image.size
    box = (
        max(0, int(bbox["x0"] * w)),
        max(0, int(bbox["y0"] * h)),
        min(w, max(1, int(bbox["x1"] * w))),
        min(h, max(1, int(bbox["y1"] * h))),
    )
    return _pil_png(image.crop(box))


def _to_png(path: Path) -> bytes:
    from PIL import Image

    with Image.open(path) as image:
        return _pil_png(image.convert("RGB"))


def _pil_png(image) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def item_bboxes(item, doc: DoclingDocument, page_no: int) -> list[dict]:
    """Every provenance bbox of a Docling item on this page, in contract format."""
    out = []
    for prov in item.prov:
        page = doc.pages.get(prov.page_no)
        if page is None:
            continue
        size = page.size
        out.append(to_fraction_bbox(prov.bbox, page_no, size.width, size.height))
    return out


def _slice_doc_page(doc: DoclingDocument, docling_page_no: int) -> DoclingDocument:
    """Keep only items with provenance on docling_page_no without renumbering doc.pages."""
    page_doc = doc.model_copy(deep=True)
    drop = [
        item for item, _ in page_doc.iterate_items()
        if isinstance(item, (TextItem, TableItem, PictureItem))
        and item.prov
        and not any(pr.page_no == docling_page_no for pr in item.prov)
    ]
    if drop:
        page_doc.delete_items(node_items=drop)
    for item, _ in page_doc.iterate_items():
        if getattr(item, "prov", None):
            item.prov = [pr for pr in item.prov if pr.page_no == docling_page_no]
    return page_doc


def _table(item: TableItem, doc: DoclingDocument, page_no: int, heading: str | None) -> dict:
    df = item.export_to_dataframe(doc=doc)
    header = [str(c) for c in df.columns]
    rows = df.astype(str).values.tolist()
    bboxes = item_bboxes(item, doc, page_no)
    return {
        "id": str(uuid.uuid4()),
        "heading": heading,  # nearest heading above the table on this page
        "header": header,
        "rows": rows,
        "n_rows": len(rows),
        "n_cols": len(header),
        "markdown": item.export_to_markdown(doc=doc),
        "caption": item.caption_text(doc) or None,
        "bbox": bboxes[0] if bboxes else None,
    }


def _picture_label(item: PictureItem) -> str | None:
    """Top class from Docling's figure classifier ("bar_chart", "photograph", ...), None if not run."""
    cls = item.meta.classification if item.meta else None
    if not cls or not cls.predictions:
        return None
    return max(cls.predictions, key=lambda p: p.confidence).class_name


def _figure(item: PictureItem, doc: DoclingDocument, page_no: int, heading: str | None) -> dict:
    # Text Docling found inside the figure (chart labels, OCR'd words) helps retrieval.
    inner = [
        child.text
        for child, _ in doc.iterate_items(root=item, traverse_pictures=True)
        if isinstance(child, TextItem) and child.text
    ]
    bboxes = item_bboxes(item, doc, page_no)
    return {
        "heading": heading,
        "caption": item.caption_text(doc) or "",
        "inner_text": " ".join(inner),
        "label": _picture_label(item),
        "bbox": bboxes[0] if bboxes else None,
        "image": item.get_image(doc),  # PIL image or None
    }


def _build_parsed_page(doc: DoclingDocument, result, page_no: int, docling_page_no: int,
                       ocr_used: bool) -> ParsedPage:
    from docling.datamodel.base_models import ConversionStatus

    page = doc.pages.get(docling_page_no)
    if page is None:
        raise PageParseError(f"Docling returned no page {docling_page_no}")
    width, height = page.size.width, page.size.height

    conf = result.confidence.pages.get(docling_page_no)
    if conf is None and len(result.confidence.pages) == 1:
        conf = next(iter(result.confidence.pages.values()), None)
    scores = {k: float(getattr(conf, k)) for k in ("parse_score", "layout_score", "ocr_score")} if conf else {}
    # Slice strictly by provenance without DoclingDocument.filter(), which renumbers pages incorrectly.
    page_doc = _slice_doc_page(doc, docling_page_no) if len(doc.pages) > 1 else doc
    parsed = ParsedPage(
        page_no=page_no,
        width=width,
        height=height,
        ocr_used=ocr_used,
        char_count=0,
        doc=page_doc,
        scores={k: v for k, v in scores.items() if not math.isnan(v)},
        errors=(
            [e.error_message for e in result.errors] or ["Docling reported a partial conversion"]
            if result.status == ConversionStatus.PARTIAL_SUCCESS
            else []
        ),
    )
    heading = None  # last heading seen, gives tables/figures context
    for item, _ in page_doc.iterate_items():
        if isinstance(item, TableItem):
            parsed.tables.append(_table(item, page_doc, page_no, heading))
            # Cell text counts too: an image that is only a table is not a low-text page.
            parsed.char_count += sum(len(cell.text) for cell in item.data.table_cells)
        elif isinstance(item, PictureItem):
            parsed.figures.append(_figure(item, page_doc, page_no, heading))
        elif isinstance(item, TextItem):
            parsed.char_count += len(item.text)
            if isinstance(item, SectionHeaderItem | TitleItem) and item.text.strip():
                heading = item.text.strip()
                parsed.headings.append(heading)
    return parsed


def parse_pages(path: Path, mime: str, page_nos: list[int], ocr: bool | None = None) -> dict[int, ParsedPage]:
    """Convert contiguous pages in one Docling call; route digital PDFs to do_ocr=False.

    If a page converted without OCR reports parse_score == 0 (broken text layer), that single
    page is automatically re-converted with OCR enabled.
    """
    from docling.datamodel.base_models import ConversionStatus

    if not page_nos:
        return {}
    is_pdf = mime == "application/pdf"
    if not is_pdf:
        chars = {page_nos[0]: 0}
        need_ocr = True
        kwargs = {}
    else:
        chars = text_layer_chars_many(path, page_nos)
        need_ocr = any(c < SCANNED_TEXT_LAYER_CHARS for c in chars.values()) if ocr is None else ocr
        kwargs = {"page_range": (page_nos[0], page_nos[-1])}

    result = get_converter(ocr=need_ocr).convert(path, raises_on_error=False, **kwargs)
    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        errors = "; ".join(e.error_message for e in result.errors) or str(result.status)
        if "out of memory" in errors:  # GPU busy (e.g. the API's models): worth a retry, not deterministic
            raise RuntimeError(errors)
        raise PageParseError(errors)

    doc = result.document
    out: dict[int, ParsedPage] = {}
    for p in page_nos:
        docling_page_no = p if is_pdf else 1
        conf = result.confidence.pages.get(docling_page_no)
        parse_score = float(conf.parse_score) if conf is not None else float("nan")
        is_broken_text = not math.isnan(parse_score) and parse_score == 0.0
        # Broken font map on a digital page: fall back to the OCR converter for this page only.
        if is_pdf and not need_ocr and is_broken_text:
            out[p] = parse_pages(path, mime, [p], ocr=True)[p]
            continue
        ocr_used = not is_pdf or chars[p] < SCANNED_TEXT_LAYER_CHARS or (need_ocr and is_broken_text)
        out[p] = _build_parsed_page(doc, result, p, docling_page_no, ocr_used)
    return out


def parse_page(path: Path, mime: str, page_no: int) -> ParsedPage:
    """Convert one page with Docling and pull out tables, figures and headings."""
    return parse_pages(path, mime, [page_no])[page_no]


_DEFAULT_PARSE_PAGE = parse_page  # tasks.py uses this to preserve per-page monkeypatches in tests
