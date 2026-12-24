"""Citation checks on the model's JSON answer. Pure functions, no I/O.

    verify(draft, evidence) -> list of human-readable failures (empty = passed)

`evidence` maps labels ("C1") to the text the model saw for that block (plus doc name, page
and section, so years and page numbers in the answer can be matched too).

Checks:
1. every cited label exists in the evidence;
2. every claim quote fuzzy-matches one of its cited blocks (rapidfuzz partial_ratio >= 80);
3. every number in the answer and in each claim appears in the cited blocks, after
   normalising commas, %, currency, scale words (million/billion/...), parentheses negatives
   and rounding ("$26.3 billion" matches a table cell "26,251" in millions).
"""

import ast
import operator
import re
from decimal import Decimal, DecimalException, ROUND_HALF_UP

from rapidfuzz import fuzz

QUOTE_MIN_SCORE = 80  # tolerant of OCR noise and small paraphrases; numbers are still checked exactly

LABEL_RE = re.compile(r"\[\s*(C\d+(?:\s*[,;]\s*C\d+)*)\s*\]", re.IGNORECASE)  # [C1] or [C1, C3]
NUM_RE = re.compile(
    r"(?<![\d.])"                                   # not the middle of another number
    r"(?:[$€£₹]|usd|eur|inr|rs\.?)?\s*"             # optional currency
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<pct>%|percent\b)?"
    r"\s*(?P<scale>thousand|million|billion|trillion|bn|mn|[kmb](?![a-z]))?",
    re.IGNORECASE,
)
SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6,
          "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12}
UNIT_VARIANTS = (1, 1e3, 1e6, 1e9)  # table cells often omit "(in thousands/millions)"


def normalize_label(value) -> str | None:
    """'C3', '[C3]', 'c3' or '3' -> 'C3'."""
    m = re.fullmatch(r"\[?\s*[Cc]?(\d+)\s*\]?", str(value).strip())
    return f"C{m.group(1)}" if m else None


def cited_labels(answer: str) -> list[str]:
    """Labels cited inline in the answer, in order of first appearance, without duplicates."""
    seen: list[str] = []
    for group in LABEL_RE.findall(answer):
        for part in re.split(r"[,;]", group):
            label = normalize_label(part)
            if label and label not in seen:
                seen.append(label)
    return seen


def normalize_text(text: str) -> str:
    """Lowercase, unify quotes/dashes, drop markdown table pipes and bold, collapse whitespace."""
    text = text.lower().translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                                                 "\u2013": "-", "\u2014": "-", "\u00a0": " ", "|": " "}))
    text = text.replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def quote_matches(quote: str, text: str) -> bool:
    return fuzz.partial_ratio(normalize_text(quote), normalize_text(text)) >= QUOTE_MIN_SCORE


def parse_numbers(text: str) -> list[tuple[str, float, float]]:
    """(original span, absolute value, rounding tolerance) for each number in the text.

    Signs are ignored: "(1,234)" in a table and "a loss of 1,234" are the same figure.
    Skip bare single-digit list counts in prose but keep currencies and small table cells.
    """
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        scale_word = (m.group("scale") or "").lower()
        scale = SCALES.get(scale_word, 1.0)
        if (not m.group("pct") and not scale_word and "." not in raw and len(raw) == 1
                and "|" not in text and not m.group().strip().startswith(("$", "€", "£", "₹"))):
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tolerance = 0.5 * 10 ** -decimals * scale  # "26.3 billion" covers 26.25..26.35 billion
        out.append((m.group(0).strip(), float(raw) * scale, tolerance))
    return out


def number_supported(value: float, tolerance: float, texts: list[str]) -> bool:
    for text in texts:
        if value == 0 and re.search(r"\|\s*\$?\s*[-–—]\s*\|", text):
            return True
        for _, v, _ in parse_numbers(text):
            for unit in UNIT_VARIANTS:
                if abs(value - v * unit) <= tolerance + 1e-9 * value:
                    return True
    return False


def _strip_markers(text: str) -> str:
    return LABEL_RE.sub(" ", text)


FORMULA = re.compile(r"([$€£₹]?)\{\{([^{}]+)\}\}")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _calculate(expr: str, sources: set[Decimal] | None) -> Decimal:
    """Evaluate bounded decimal arithmetic only. Never execute model-generated code."""
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr.strip().replace("−", "-"))
    if not re.fullmatch(r"[0-9.+*/() -]{1,240}", expr):
        raise ValueError("invalid formula")
    root = ast.parse(expr, mode="eval").body

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            n = Decimal(ast.get_source_segment(expr, node))
            if sources is not None and n not in sources:
                raise ValueError(f"uncited operand {n}")
            return n
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("unsupported formula")

    return visit(root)


def _source_numbers(texts: list[str]) -> set[Decimal]:
    sources = {Decimal(m["num"].replace(",", "")) for t in texts for m in NUM_RE.finditer(t)}
    if any(re.search(r"\|\s*\$?\s*[-–—]\s*\|", t) for t in texts):
        sources.add(Decimal(0))
    return sources


def render_answer(answer: str, texts: list[str] | None = None, sources: set[Decimal] | None = None) -> str:
    """Replace formulas with results. When verifying, check inputs against cited sources."""
    if sources is None and texts is not None:
        sources = _source_numbers(texts)

    def result(m):
        currency, expr = m.groups()
        percentage = answer[m.end():].startswith("%")
        if percentage:
            currency = ""
        allowed = sources
        if percentage and sources is not None and "/" in expr and re.search(r"\*\s*100\s*$", expr):
            allowed = sources | {Decimal(100)}
        value = _calculate(expr, allowed).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        if sources is not None and not percentage:
            # A later formula may reuse a result already checked against verified sources.
            sources.add(abs(value))
        return ("-" if value < 0 else "") + currency + f"{abs(value):,f}".rstrip("0").rstrip(".")

    rendered = FORMULA.sub(result, answer)
    if "{{" in rendered or "}}" in rendered:
        raise ValueError("incomplete formula")
    return rendered


def verify(draft: dict, evidence: dict[str, str]) -> list[str]:
    """Return failures for a parsed answer JSON. A refusal has nothing to verify."""
    if draft.get("refuse"):
        return []
    failures: list[str] = []
    answer = str(draft.get("answer") or "")
    if not answer.strip():
        return ["answer is empty"]

    answer_labels = cited_labels(answer)
    if not answer_labels:
        failures.append("answer has no [C<n>] citations")
    for label in answer_labels:
        if label not in evidence:
            failures.append(f"answer cites {label}, which is not in the evidence")

    # Compact replies supply one supporting span per inline source instead of repeating the answer.
    quotes = draft.get("quotes")
    if isinstance(quotes, dict) and answer_labels:
        for label in answer_labels:
            quote = quotes.get(label)
            if label in evidence and (not isinstance(quote, str) or not quote.strip()
                                      or not quote_matches(quote, evidence[label])):
                failures.append(f"quote not found in {label}")
        # Track verified formula operands across all verified blocks cited in the answer so
        # abbreviations ("i.e.") and multi-sentence follow-ups can reuse checked inputs/results.
        all_texts = [evidence[l] for l in answer_labels if l in evidence]
        formula_sources = _source_numbers(all_texts)
        for sentence in re.split(r"(?<!\bi\.e\.)(?<!\be\.g\.)(?<!\bvs\.)(?<=[.!?])\s+|\n+", answer):
            texts = [evidence[l] for l in cited_labels(sentence) if l in evidence]
            if not sentence.strip():
                continue
            if not texts:
                failures.append("each sentence needs a citation")
                continue
            try:
                render_answer(sentence, sources=formula_sources)
            except (SyntaxError, ValueError, DecimalException) as exc:
                failures.append(f"invalid calculation: {exc}")
            for span, value, tol in parse_numbers(_strip_markers(FORMULA.sub(" ", sentence))):
                if not number_supported(value, tol, texts):
                    failures.append(f"uncited number {span}: use a formula for derived values")
        return failures

    claims = draft.get("claims") or []
    if "{{" in answer or "}}" in answer:
        failures.append("formulas require quotes for each source")
    if not claims:
        failures.append("no claims listed")
    all_cited = set(answer_labels)
    for i, claim in enumerate(claims, 1):
        claim_labels = [lbl for lbl in (normalize_label(c) for c in claim.get("chunk_ids") or []) if lbl]
        known = [lbl for lbl in claim_labels if lbl in evidence]
        all_cited.update(known)
        if not claim_labels:
            failures.append(f"claim {i} has no citations")
            continue
        for label in claim_labels:
            if label not in evidence:
                failures.append(f"claim {i} cites {label}, which is not in the evidence")
        if not known:
            continue
        texts = [evidence[lbl] for lbl in known]
        quote = str(claim.get("quote") or "")
        if not quote.strip():
            failures.append(f"claim {i} has no quote")
        elif not any(quote_matches(quote, t) for t in texts):
            failures.append(f"claim {i}: quote not found in {', '.join(known)}")
        for span, value, tol in parse_numbers(_strip_markers(str(claim.get("text") or ""))):
            if not number_supported(value, tol, texts):
                failures.append(f"claim {i}: number '{span}' not found in {', '.join(known)}")

    cited_texts = [evidence[lbl] for lbl in all_cited if lbl in evidence]
    for span, value, tol in parse_numbers(_strip_markers(answer)):
        if not number_supported(value, tol, cited_texts):
            failures.append(f"answer: number '{span}' not found in any cited evidence")
    return failures
