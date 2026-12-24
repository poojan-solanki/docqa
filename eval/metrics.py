"""Pure helpers shared by the eval runners: SSE parsing, tolerant answer matching, ANLS, table F1.

No network, no models: everything here is unit-tested in tests/test_eval_metrics.py.
"""

import json
import re
from collections import Counter
from html.parser import HTMLParser

# ---------------------------------------------------------------- SSE


def parse_sse(lines):
    """Yield (event, data_dict) from text/event-stream lines (as given by httpx.iter_lines)."""
    event, data = "message", []
    for line in lines:
        line = line.rstrip("\r\n")
        if not line:  # blank line ends one event
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith(":"):  # comment / keep-alive ping
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:  # stream closed without a trailing blank line
        yield event, json.loads("\n".join(data))


# ---------------------------------------------------------------- answer matching

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# "26.3 billion" may answer an expected "26,251" (millions): accept these unit shifts, but only
# for large or decimal targets so a small count like "2" never matches "2,000".
SCALES = (1, 1e3, 1e-3, 1e6, 1e-6)
REL_TOL = 0.005  # 0.5%: allows rounding like 26,251 -> 26.3 billion


def normalize_text(text: str) -> str:
    """Lowercase, drop quotes/commas/currency, collapse whitespace."""
    text = text.lower().replace("\u00a0", " ")
    text = re.sub(r"[,\"'\u2018\u2019\u201c\u201d$\u20b9]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def as_number(text: str) -> float | None:
    """'$26,251' / '82.85%' / '24,26,435' -> float; None if the string is not a single number."""
    cleaned = re.sub(r"[\s$%\u20b9,]", "", text)
    return float(cleaned) if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned) else None


def numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in NUMBER_RE.findall(text) if n.replace(",", "").strip("-")]


def contains_value(answer: str, expected: str) -> bool:
    """True if `answer` states `expected`: numbers compare numerically (with unit shifts), text
    compares as a normalised substring."""
    target = as_number(expected)
    if target is None:
        return normalize_text(expected) in normalize_text(answer)
    scales = SCALES if abs(target) >= 1000 or not target.is_integer() else (1,)
    # Signs are ignored: a range "20,000-30,000" parses its second number as -30000.
    for n in numbers_in(answer):
        for scale in scales:
            if abs(abs(n) * scale - abs(target)) <= REL_TOL * abs(target) + 1e-9:
                return True
    return False


def check_values(answer: str, must_contain: list) -> list[str]:
    """Return the expected items NOT found. An item may be a list of alternatives (any one)."""
    missing = []
    for item in must_contain:
        options = item if isinstance(item, list) else [item]
        if not any(contains_value(answer, str(o)) for o in options):
            missing.append(" | ".join(map(str, options)))
    return missing


# ---------------------------------------------------------------- ANLS (DocVQA)


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(prediction: str, golds: list[str], threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity for one question (DocVQA metric):
    best 1 - NL over gold answers, set to 0 when NL >= threshold."""
    pred = " ".join(prediction.lower().split())
    best = 0.0
    for gold in golds:
        g = " ".join(gold.lower().split())
        if not g and not pred:
            return 1.0
        nl = levenshtein(pred, g) / max(len(pred), len(g))
        best = max(best, 1 - nl if nl < threshold else 0.0)
    return best


# ---------------------------------------------------------------- table F1 (PubTabNet)


class _TableHTML(HTMLParser):
    """Collect cell texts row by row from the first <table> in an HTML string."""

    def __init__(self):
        super().__init__()
        self.rows, self._cell, self._in_cell, self._span = [], [], False, 1

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self._in_cell, self._cell = True, []
            # A spanning cell occupies several grid columns: count them for the shape.
            self._span = int(dict(attrs).get("colspan") or 1)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell:
            self._in_cell = False
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(("".join(self._cell), self._span))

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)


def html_table_cells(html: str) -> list[list[tuple[str, int]]]:
    """[[(cell_text, colspan), ...], ...] per row."""
    parser = _TableHTML()
    parser.feed(html)
    return [r for r in parser.rows if r]


def norm_cell(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def cell_f1(pred_cells: list[str], gold_cells: list[str]) -> float:
    """F1 between two multisets of normalised non-empty cell texts."""
    pred = Counter(c for c in map(norm_cell, pred_cells) if c)
    gold = Counter(c for c in map(norm_cell, gold_cells) if c)
    if not pred and not gold:
        return 1.0
    overlap = sum((pred & gold).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / sum(pred.values()), overlap / sum(gold.values())
    return 2 * precision * recall / (precision + recall)


def table_shape(rows: list[list[tuple[str, int]]]) -> tuple[int, int]:
    """(n_rows, n_cols) where n_cols counts colspans on the widest row."""
    return len(rows), max((sum(span for _, span in r) for r in rows), default=0)
