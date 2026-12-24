"""Qdrant collection setup, upsert and delete for chunks (see PLAN.md "Qdrant collection")."""

from functools import cache

from qdrant_client import QdrantClient, models

from docqa.config import settings


@cache
def client() -> QdrantClient:
    return QdrantClient(settings.qdrant_url, timeout=60)


def ensure_collection() -> None:
    """Create the collection and payload indexes if missing (safe on every start)."""
    name = settings.qdrant_collection
    if client().collection_exists(name):
        return
    client().create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=settings.embed_dim, distance=models.Distance.COSINE)},
        # BM25 term weights come from fastembed; Qdrant applies IDF at query time.
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for key, schema in [
        ("doc_id", models.PayloadSchemaType.KEYWORD),
        ("page_no", models.PayloadSchemaType.INTEGER),
        ("chunk_type", models.PayloadSchemaType.KEYWORD),
    ]:
        client().create_payload_index(name, field_name=key, field_schema=schema)


def upsert_chunks(chunks: list[dict], dense: list[list[float]], sparse: list[models.SparseVector]) -> None:
    """chunks: dicts with id, doc_id, doc_name, page_no, chunk_type, table_id, heading_path, text."""
    payload_keys = ("doc_id", "doc_name", "page_no", "chunk_type", "table_id", "heading_path", "text")
    points = [
        models.PointStruct(
            id=str(c["id"]),
            vector={"dense": d, "bm25": s},
            payload={k: (str(c[k]) if k in ("doc_id", "table_id") and c[k] else c[k]) for k in payload_keys},
        )
        for c, d, s in zip(chunks, dense, sparse, strict=True)
    ]
    if points:
        client().upsert(settings.qdrant_collection, points=points, wait=True)


def _filter(doc_id, page_no: int | None = None) -> models.Filter:
    must = [models.FieldCondition(key="doc_id", match=models.MatchValue(value=str(doc_id)))]
    if page_no is not None:
        must.append(models.FieldCondition(key="page_no", match=models.MatchValue(value=page_no)))
    return models.Filter(must=must)


def delete_doc(doc_id) -> None:
    client().delete(settings.qdrant_collection, points_selector=_filter(doc_id), wait=True)


def delete_page(doc_id, page_no: int) -> None:
    """Remove one page's points so a re-run of that page cannot leave duplicates."""
    client().delete(settings.qdrant_collection, points_selector=_filter(doc_id, page_no), wait=True)
