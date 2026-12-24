"""Retrieval strategies over the Qdrant `chunks` collection.

    retrieve(question, doc_ids=None, strategy=None) -> list[Hit]

Strategies (see STRATEGIES; eval/retrieval_bench.py loops over its keys):
- dense                  EmbeddingGemma cosine search
- bm25                   Qdrant BM25 sparse search
- hybrid_rrf             dense + bm25 prefetch, fused server-side with Reciprocal Rank Fusion
- hybrid_rerank          hybrid candidates -> cross-encoder -> fixed top max_k
- hybrid_rerank_dynamic  hybrid candidates -> cross-encoder -> dynamic top-k cut
- multi_query            comparison / cross-document questions: one sub-query per company,
                         year or LLM sub-question (batched in one Qdrant call), or the top chunks
                         of each document for "which company ..." questions (Qdrant groups);
                         merged and reranked against the original question. Other questions
                         fall through to hybrid_rerank_dynamic.

Hybrid search is weighted RRF of dense + BM25 inside Qdrant (settings.rrf_weights). Every
strategy's result is capped by settings.evidence_token_budget (big tables, free-tier TPM).

Every Hit is hydrated from Postgres: bboxes (for highlights) and, for table chunks, the full
table markdown from extracted_tables (the answer prompt needs whole tables for exact numbers).
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from qdrant_client import QdrantClient, models

from docqa import db
from docqa.config import settings

# Dynamic top-k cut (applied to sigmoid rerank scores, sorted high to low).
ABS_FLOOR = 0.10   # cross-document sub-query hits under this are never forced into the evidence

MAX_TABLE_CHARS = 6000  # longer tables are cut at a row boundary and marked truncated
PER_SUB_MIN = 2         # multi_query: each sub-query keeps up to this many of its own hits
MAX_GROUPS = 12         # multi_query, "which company ..." questions: documents searched one by one
GROUP_SIZE = 3          # ... and candidates per document


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    doc_name: str
    page_no: int
    chunk_type: str              # text | table | figure
    table_id: str | None
    text: str
    bboxes: list[dict]
    score: float                 # score of the last stage that ranked this hit
    heading_path: str | None = None
    rerank_score: float | None = None   # set by reranking strategies; the refusal gate uses it
    table_markdown: str | None = None   # full table (possibly truncated) for table chunks


@cache
def _client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def _doc_filter(doc_ids: list[str] | None) -> models.Filter | None:
    if not doc_ids:
        return None
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))])


def _to_hits(points) -> list[Hit]:
    hits = []
    for p in points:
        pl = p.payload or {}
        hits.append(Hit(
            chunk_id=str(p.id), doc_id=pl["doc_id"], doc_name=pl.get("doc_name", ""),
            page_no=pl["page_no"], chunk_type=pl.get("chunk_type", "text"),
            table_id=pl.get("table_id"), text=pl.get("text", ""), bboxes=[],
            score=float(p.score), heading_path=pl.get("heading_path"),
        ))
    return hits


# ---------- first-stage search (Qdrant) ----------

def _dense(question: str, flt, limit: int) -> list[Hit]:
    from docqa.ingest.embed import embed_query  # imported lazily: loads a GPU model on first use
    res = _client().query_points(settings.qdrant_collection, query=embed_query(question), using="dense",
                                 query_filter=flt, limit=limit, with_payload=True)
    return _to_hits(res.points)


def _bm25(question: str, flt, limit: int) -> list[Hit]:
    from docqa.ingest.embed import sparse_query
    res = _client().query_points(settings.qdrant_collection, query=sparse_query(question), using="bm25",
                                 query_filter=flt, limit=limit, with_payload=True)
    return _to_hits(res.points)


def _prefetch(question: str, flt, limit: int) -> list[models.Prefetch]:
    from docqa.ingest.embed import embed_query, sparse_query
    return [models.Prefetch(query=embed_query(question), using="dense", filter=flt, limit=limit),
            models.Prefetch(query=sparse_query(question), using="bm25", filter=flt, limit=limit)]


# Weighted Reciprocal Rank Fusion of [dense, bm25], done by Qdrant (weights tuned with the benchmark).
def _fusion() -> models.RrfQuery:
    return models.RrfQuery(rrf=models.Rrf(weights=settings.rrf_weights))


def _hybrid_batch(searches: list[tuple[str, models.Filter | None]], limit: int) -> list[list[Hit]]:
    """Hybrid search for several (query, filter) pairs in one Qdrant round trip."""
    requests = [models.QueryRequest(prefetch=_prefetch(q, flt, limit), query=_fusion(), filter=flt,
                                    limit=limit, with_payload=True) for q, flt in searches]
    return [_to_hits(r.points) for r in _client().query_batch_points(settings.qdrant_collection, requests)]


def _hybrid(question: str, flt, limit: int) -> list[Hit]:
    """Dense + BM25 candidates fused server-side (weighted RRF)."""
    return _hybrid_batch([(question, flt)], limit)[0]


def _hybrid_groups(question: str, flt) -> list[list[Hit]]:
    """Best GROUP_SIZE hybrid hits of each of the MAX_GROUPS best-matching documents (one call)."""
    res = _client().query_points_groups(
        settings.qdrant_collection, group_by="doc_id", prefetch=_prefetch(question, flt, 2 * settings.candidate_k),
        query=_fusion(), query_filter=flt, limit=MAX_GROUPS, group_size=GROUP_SIZE, with_payload=True)
    return [_to_hits(g.hits) for g in res.groups]


# ---------- reranking + dynamic k ----------

def _rerank_text(h: Hit) -> str:
    """Passage as the cross-encoder sees it: doc name and section give context the chunk lacks
    (a table row rarely says which company or section it belongs to)."""
    return f"{h.doc_name} | {h.heading_path or ''}\n{h.text}"


def _rerank(question: str, hits: list[Hit]) -> list[Hit]:
    """Score hits with the cross-encoder and return them best first."""
    from docqa.qa.rerank import rerank_scores
    for h, s in zip(hits, rerank_scores(question, [_rerank_text(h) for h in hits])):
        h.rerank_score = h.score = s
    return sorted(hits, key=lambda h: h.score, reverse=True)


def dynamic_cut(scores: list[float], min_k: int, max_k: int) -> int:
    """How many of `scores` (rerank scores 0..1, sorted high to low) to keep.

    Confidence-scaled: a strong top match (score near 1) keeps about min_k hits; a weak one (near 0)
    keeps up to max_k, so the LLM gets more context exactly when retrieval is unsure.
    """
    if not scores:
        return 0
    top = min(max(scores[0], 0.0), 1.0)
    k = min_k + round((max_k - min_k) * (1 - top))
    return min(k, len(scores))


# ---------- multi-query (comparisons / cross-document) ----------

COMPARE_RE = re.compile(
    r"\b(compare|comparison|compared|versus|vs\.?|differ\w*|between|both|each|which (?:company|one|of)"
    r"|higher|lower|larger|smaller|faster|slower|better|worse|more than|less than|increase\w*|decrease\w*|change\w* from)\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NAME_SUFFIXES = {"inc", "corp", "co", "plc", "com", "ltd", "llc", "group", "holdings", "10k"}


# Questions about the whole corpus that name no company: "which company ...", "across all filings".
CROSS_DOC_RE = re.compile(
    r"\b(?:which|what)\s+(?:company|companies|firm|filer|issuer)\b"
    r"|\b(?:all|each|every|across)\s+(?:the\s+)?(?:companies|documents|filings|firms)\b",
    re.IGNORECASE,
)


def is_comparison(question: str) -> bool:
    return bool(COMPARE_RE.search(question))


def company_names(filename: str) -> set[str]:
    """Names a question may use for a document: 'advanced_micro_devices_inc_2022-02-03_10k.pdf'
    -> {'advanced micro devices', 'advanced', 'amd'}."""
    stem = re.sub(r"\.\w+$", "", filename.lower())
    stem = re.split(r"[_\-\s]\d{4}", stem)[0]  # drop the filing date and anything after it
    words = [w for w in re.split(r"[_\-\s]+", stem) if w and w not in _NAME_SUFFIXES]
    if not words:
        return set()
    names = {" ".join(words)}
    if len(words[0]) >= 4:
        names.add(words[0])                      # "apple", "microsoft", "meta"
    if len(words) >= 2:
        names.add("".join(w[0] for w in words))  # acronym: "amd"
    return names


def match_documents(question: str, docs: list[dict]) -> list[str]:
    """Ids of documents whose company name appears as whole words in the question."""
    q = question.lower()
    return [d["id"] for d in docs
            if any(re.search(rf"\b{re.escape(n)}\b", q) for n in company_names(d["filename"]))]


CONNECTOR_RE = re.compile(r"\b(?:and|or|with|against)\b|[,?]", re.IGNORECASE)


def focus_query(question: str, drop: set[str], prefix: str = "") -> str:
    """One side of a comparison as search text: remove the other sides (`drop`: names or years)
    and the comparison wording. The cross-encoder scores "Compare Apple and Microsoft R&D" at
    0.17 against Apple's R&D paragraph but "Apple R&D spending" at 0.99."""
    q = question
    for term in sorted(drop, key=len, reverse=True):  # longest first: "advanced micro devices" before "advanced"
        q = re.sub(rf"\b{re.escape(term)}(?:'s)?\b", " ", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+", " ", CONNECTOR_RE.sub(" ", COMPARE_RE.sub(" ", q))).strip()
    if prefix and prefix.lower() not in q.lower():
        q = f"{prefix} {q}"
    return q or question


def _decompose_llm(question: str) -> list[str]:
    """One cheap LLM call that splits a comparison into self-contained sub-questions."""
    from docqa.llm.client import LLMError, chat
    messages = [
        {"role": "system", "content": (
            "Split the user's comparison question into 2-4 self-contained search queries, one per "
            "entity, period or metric being compared. Return JSON: {\"queries\": [\"...\"]}")},
        {"role": "user", "content": question},
    ]
    try:
        result = chat(messages, purpose="decompose", json_mode=True, max_tokens=200)
        queries = json.loads(result.text).get("queries", [])
    except (LLMError, ValueError, AttributeError):  # LLMError includes QuotaExhausted
        return [question]  # no decomposition is still a valid (single) query
    queries = [q for q in queries if isinstance(q, str) and q.strip()][:4]
    return queries or [question]


def plan_sub_queries(question: str, doc_ids: list[str] | None, docs: list[dict],
                     decompose: Callable[[str], list[str]]) -> list[tuple[str, list[str] | None]]:
    """(query, doc filter) pairs. A single pair means 'not a multi-part question'."""
    in_scope = [d for d in docs if not doc_ids or d["id"] in doc_ids]
    names = {d["id"]: company_names(d["filename"]) for d in in_scope}
    named = match_documents(question, in_scope)
    if len(named) >= 2:                                    # "Apple vs Microsoft ...": one search per company
        return [(focus_query(question, set().union(*(names[o] for o in named if o != d))), [d])
                for d in named]
    if not is_comparison(question):
        return [(question, doc_ids)]
    if doc_ids and 2 <= len(doc_ids) <= 6 and not named:   # "compare their R&D" over selected docs
        return [(focus_query(question, set(), max(names.get(d, {""}), key=len)), [d]) for d in doc_ids]
    years = sorted(set(YEAR_RE.findall(question)))
    if len(years) >= 2:                                    # "2021 vs 2022": one search per year
        return [(focus_query(question, set(years) - {y}, y), doc_ids) for y in years]
    return [(q, doc_ids) for q in decompose(question)]


def ensure_coverage(ranked: list[Hit], keep: int, groups: list[list[str]], per_group: int, max_k: int) -> list[Hit]:
    """Top `keep` of `ranked`, plus the best `per_group` chunk ids of every sub-query group.
    Guaranteed group hits always stay; the global top fills the rest up to max_k. So no
    sub-query is left without evidence. Result stays in `ranked` order."""
    must = {cid for g in groups for cid in g[:per_group]}
    chosen = [h for h in ranked if h.chunk_id in must]
    for h in ranked[:keep]:
        if len(chosen) >= max_k:
            break
        if h.chunk_id not in must:
            chosen.append(h)
    order = {h.chunk_id: i for i, h in enumerate(ranked)}
    return sorted(chosen, key=lambda h: order[h.chunk_id])


def _merge(question: str, sub_queries: list[str], cand_lists: list[list[Hit]]) -> list[Hit]:
    """Rerank each candidate list against its own sub-query, then the union against the whole question.

    A comparison scores low against any one-sided chunk (0.17 vs 0.99 for "Apple R&D spending"),
    so each hit keeps the better of its two scores; the refusal gate reads it. Each sub-query's
    best hits are guaranteed a place, so no side of the comparison is left without evidence.
    """
    by_id: dict[str, Hit] = {}
    sub_best: dict[str, float] = {}  # chunk id -> best score against any sub-query
    groups: list[list[str]] = []
    for sub_q, cands in zip(sub_queries, cand_lists):
        cands = _rerank(sub_q, cands)
        groups.append([h.chunk_id for h in cands if h.score >= ABS_FLOOR])  # junk is never forced in
        for h in cands:
            sub_best[h.chunk_id] = max(sub_best.get(h.chunk_id, 0.0), h.score)
            by_id.setdefault(h.chunk_id, h)
    ranked = _rerank(question, list(by_id.values()))
    for h in ranked:
        h.score = h.rerank_score = max(h.score, sub_best[h.chunk_id])
    ranked.sort(key=lambda h: h.score, reverse=True)
    keep = dynamic_cut([h.score for h in ranked], settings.min_k, settings.max_k)
    per_group = max(1, min(PER_SUB_MIN, settings.max_k // max(len(groups), 1)))
    return ensure_coverage(ranked, keep, groups, per_group, settings.max_k)


def _multi_query(question: str, doc_ids: list[str] | None) -> list[Hit]:
    docs = db.fetch_all("SELECT id::text AS id, filename FROM documents")
    in_scope = [d for d in docs if not doc_ids or d["id"] in doc_ids]
    if CROSS_DOC_RE.search(question) and not match_documents(question, in_scope) and not (
            doc_ids and len(doc_ids) <= 6):
        # "Which company had the highest R&D?": top chunks of each matching document in one call,
        # each document's chunks reranked against a question about that company.
        groups = _hybrid_groups(question, _doc_filter(doc_ids))
        subs = [focus_query(question, set(), max(company_names(g[0].doc_name) or {""}, key=len)) for g in groups]
        return _merge(question, subs, groups)

    subs = plan_sub_queries(question, doc_ids, docs, _decompose_llm)
    if len(subs) == 1:
        return _hybrid_rerank_dynamic(question, doc_ids)
    per_sub_k = max(15, settings.candidate_k // len(subs))
    cand_lists = _hybrid_batch([(q, _doc_filter(d)) for q, d in subs], per_sub_k)
    return _merge(question, [q for q, _ in subs], cand_lists)


# ---------- strategies ----------

def _hybrid_rerank(question: str, doc_ids: list[str] | None) -> list[Hit]:
    return _rerank(question, _hybrid(question, _doc_filter(doc_ids), settings.candidate_k))[:settings.max_k]


def _hybrid_rerank_dynamic(question: str, doc_ids: list[str] | None) -> list[Hit]:
    ranked = _rerank(question, _hybrid(question, _doc_filter(doc_ids), settings.candidate_k))
    return ranked[:dynamic_cut([h.score for h in ranked], settings.min_k, settings.max_k)]


STRATEGIES: dict[str, Callable[[str, list[str] | None], list[Hit]]] = {
    "dense": lambda q, d: _dense(q, _doc_filter(d), settings.max_k),
    "bm25": lambda q, d: _bm25(q, _doc_filter(d), settings.max_k),
    "hybrid_rrf": lambda q, d: _hybrid(q, _doc_filter(d), settings.max_k),
    "hybrid_rerank": _hybrid_rerank,
    "hybrid_rerank_dynamic": _hybrid_rerank_dynamic,
    "multi_query": _multi_query,
}


def truncate_table(markdown: str, max_chars: int = MAX_TABLE_CHARS) -> tuple[str, bool]:
    """Cut a markdown table at a row boundary; returns (text, truncated)."""
    markdown = re.sub(r" {2,}", " ", markdown)
    markdown = re.sub(r"(?<=\|)-{4,}(?=\|)", "---", markdown)
    if len(markdown) <= max_chars:
        return markdown, False
    lines = markdown.splitlines()
    kept, size = [], 0
    for line in lines:
        if size + len(line) + 1 > max_chars:
            break
        kept.append(line)
        size += len(line) + 1
    note = f"[table_truncated: showing {len(kept)} of {len(lines)} lines]"
    return "\n".join(kept + [note]), True


def _hydrate(hits: list[Hit]) -> list[Hit]:
    """Attach bboxes and full table markdown from Postgres (the source of truth)."""
    if not hits:
        return hits
    rows = db.fetch_all(
        """SELECT c.id::text AS id, c.bboxes, t.markdown
           FROM chunks c LEFT JOIN extracted_tables t ON t.id = c.table_id
           WHERE c.id = ANY(%s::uuid[])""",
        ([h.chunk_id for h in hits],),
    )
    by_id = {r["id"]: r for r in rows}
    out = []
    for h in hits:
        row = by_id.get(h.chunk_id)
        if row is None:
            continue  # stale Qdrant point: its document was deleted from Postgres
        h.bboxes = row["bboxes"] or []
        if h.chunk_type == "table" and row["markdown"]:
            h.table_markdown, cut = truncate_table(row["markdown"])
            if cut and "(rows " in h.text:
                h.table_markdown = truncate_table(h.text)[0]
        out.append(h)
    return out


def budget_cut(hits: list[Hit], budget_tokens: int) -> list[Hit]:
    """Keep hits in order while their evidence fits the token budget (~4 chars per token).
    A hit that does not fit (usually a big table) is skipped; smaller later hits may still fit.
    The first hit is always kept."""
    out, used = [], 0
    for h in hits:
        cost = len(h.table_markdown or h.text) // 4
        if out and used + cost > budget_tokens:
            continue
        out.append(h)
        used += cost
    return out


# Broad whole-document overview questions ("what is in this entire pdf?"): a cross-encoder checking
# single chunks scores ~0.00 against these, so return the opening pages / TOC directly.
OVERVIEW_RE = re.compile(
    r"\b(?:summari[sz]e|summary|overview|table\s+of\s+contents|toc|about\s+(?:this|the)\s+(?:entire\s+|whole\s+)?(?:pdf|doc(?:ument)?|file|report|paper|filing))"
    r"|\bwhat(?:'s|\s+is|\s+are)\s+(?:here\s+)?(?:in|inside|covered\s+in)\s+(?:this|the)\s+(?:entire\s+|whole\s+)?(?:pdf|doc(?:ument)?|file|report|paper|filing)\b",
    re.IGNORECASE,
)


def _overview_hits(doc_ids: list[str]) -> list[Hit]:
    rows = db.fetch_all(
        """SELECT c.id::text AS chunk_id, c.doc_id::text AS doc_id, d.filename AS doc_name,
                  c.page_no, c.chunk_type, c.table_id::text AS table_id, c.text,
                  c.heading_path, c.bboxes
           FROM chunks c JOIN documents d ON d.id = c.doc_id
           WHERE c.doc_id = ANY(%s::uuid[]) AND c.chunk_type IN ('text', 'table')
           ORDER BY c.page_no ASC, c.id ASC
           LIMIT %s""",
        (doc_ids, settings.max_k),
    )
    return [
        Hit(
            chunk_id=r["chunk_id"], doc_id=r["doc_id"], doc_name=r["doc_name"],
            page_no=r["page_no"], chunk_type=r["chunk_type"], table_id=r["table_id"],
            text=r["text"], bboxes=r["bboxes"] or [], score=1.0, rerank_score=1.0,
            heading_path=r["heading_path"],
        )
        for r in rows
    ]


FIGURE_NUMBER = re.compile(r"\bfig(?:ure)?\.?\s*(\d+)\b", re.I)


def _figure_hits(question: str, doc_id: str) -> list[Hit]:
    """Exact lookup for "Figure N" questions on one document: semantic search ranks figure numbers poorly.
    Returns [] unless every requested figure number is found in a figure caption."""
    numbers = set(FIGURE_NUMBER.findall(question))
    rows = db.fetch_all(
        """SELECT c.id::text AS chunk_id, c.doc_id::text AS doc_id, d.filename AS doc_name,
                  c.page_no, c.chunk_type, c.table_id::text AS table_id, c.text,
                  c.heading_path, c.bboxes
           FROM chunks c JOIN documents d ON d.id = c.doc_id
           WHERE c.doc_id = %s AND c.chunk_type = 'figure'
           ORDER BY c.page_no, c.id""", (doc_id,))
    figures, found = [], set()
    for row in rows:
        refs = numbers.intersection(FIGURE_NUMBER.findall(row["text"].partition("Description:")[0]))
        if refs:
            figures.append(Hit(**row, score=1.0))
            found.update(refs)
    return figures if found == numbers else []


def retrieve(question: str, doc_ids: list[str] | None = None, strategy: str | None = None) -> list[Hit]:
    """Run one strategy (default settings.retrieval_strategy) and return hydrated hits, best first."""
    name = strategy or settings.retrieval_strategy
    if name not in STRATEGIES:
        raise ValueError(f"unknown retrieval strategy {name!r}; choose from {sorted(STRATEGIES)}")
    doc_ids = [str(d) for d in doc_ids] if doc_ids else None  # callers may pass UUIDs; payloads hold strings
    db.pool.open()  # no-op when already open; lets scripts (benchmark) call retrieve() directly
    if doc_ids and OVERVIEW_RE.search(question):
        hits = _overview_hits(doc_ids)
        if hits:
            return budget_cut(hits, settings.evidence_token_budget)
    if doc_ids and len(doc_ids) == 1 and FIGURE_NUMBER.search(question):
        hits = _figure_hits(question, doc_ids[0])
        if hits:
            return budget_cut(_hydrate(hits), settings.evidence_token_budget)
    return budget_cut(_hydrate(STRATEGIES[name](question, doc_ids)), settings.evidence_token_budget)
