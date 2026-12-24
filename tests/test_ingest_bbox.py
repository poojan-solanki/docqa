"""Docling bbox -> contract bbox (fractions of the page, top-left origin)."""

from docling_core.types.doc import BoundingBox, CoordOrigin

from docqa.ingest.parse import to_fraction_bbox


def test_bottom_left_origin_is_flipped_and_scaled():
    # A4-ish page 600 x 800 points; box from x 60..540, 160..640 points above the bottom edge.
    b = BoundingBox(l=60, t=640, r=540, b=160, coord_origin=CoordOrigin.BOTTOMLEFT)
    assert to_fraction_bbox(b, 3, 600, 800) == {"page_no": 3, "x0": 0.1, "y0": 0.2, "x1": 0.9, "y1": 0.8}


def test_top_left_origin_is_only_scaled():
    b = BoundingBox(l=0, t=200, r=300, b=400, coord_origin=CoordOrigin.TOPLEFT)
    assert to_fraction_bbox(b, 1, 600, 800) == {"page_no": 1, "x0": 0.0, "y0": 0.25, "x1": 0.5, "y1": 0.5}


def test_values_are_clamped_to_the_page():
    b = BoundingBox(l=-5, t=0, r=610, b=820, coord_origin=CoordOrigin.TOPLEFT)
    out = to_fraction_bbox(b, 1, 600, 800)
    assert (out["x0"], out["x1"], out["y1"]) == (0.0, 1.0, 1.0)
