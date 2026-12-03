"""FastAPI search backend supporting BM25, Dense (E5-small), and Hybrid (RRF) retrieval."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, AsyncIterator, Literal

from elasticsearch import Elasticsearch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from search.hybrid import DenseRetriever, reciprocal_rank_fusion

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "news")
BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
GOLD_PATH = BASE_DIR / "eval" / "gold.jsonl"
CLEAN_PATH = BASE_DIR / "data" / "clean.jsonl"

PHRASE_RE = re.compile(r'"([^"]+)"')
_DENSE_RETRIEVER: DenseRetriever | None = None
_HYBRID_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_GOLD_ARTICLES_CACHE: tuple[tuple[str, frozenset[str]], dict[str, dict[str, Any]]] | None = None


def get_es_client() -> Elasticsearch:
    """Return an Elasticsearch client using ES_URL."""
    return Elasticsearch(ES_URL)


def get_dense_retriever() -> DenseRetriever:
    """Return a lazy-initialized singleton DenseRetriever."""
    global _DENSE_RETRIEVER
    if _DENSE_RETRIEVER is None:
        _DENSE_RETRIEVER = DenseRetriever()
    return _DENSE_RETRIEVER


def build_search_query(
    q: str,
    category: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    title_boost: float = 1.0,
    fuzziness: str | None = None,
) -> dict[str, Any]:
    """Build an Elasticsearch query supporting quoted phrases, multi_match, and filters."""
    cleaned_q = (q or "").strip()
    phrases = [p.strip() for p in PHRASE_RE.findall(cleaned_q) if p.strip()]
    remainder = PHRASE_RE.sub(" ", cleaned_q).strip()

    must_clauses: list[dict[str, Any]] = []
    for phrase in phrases:
        must_clauses.append(
            {
                "multi_match": {
                    "query": phrase,
                    "fields": [f"title^{title_boost:g}", "body"],
                    "type": "phrase",
                }
            }
        )

    if remainder:
        mm: dict[str, Any] = {
            "query": remainder,
            "fields": [f"title^{title_boost:g}", "body"],
        }
        if fuzziness:
            mm["fuzziness"] = fuzziness
        must_clauses.append({"multi_match": mm})

    filters = _build_filters(category=category, date_from=date_from, date_to=date_to)

    if not must_clauses and not filters:
        return {"match_none": {}}

    if len(must_clauses) == 1 and not filters and not phrases:
        return must_clauses[0]

    bool_query: dict[str, Any] = {}
    if must_clauses:
        bool_query["must"] = must_clauses
    else:
        bool_query["must"] = [{"match_all": {}}]
    if filters:
        bool_query["filter"] = filters

    return {"bool": bool_query}


def _build_filters(
    category: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    filters: list[dict[str, Any]] = []
    if category:
        filters.append({"term": {"categories": category}})
    date_range: dict[str, str] = {}
    if date_from:
        date_range["gte"] = date_from
    if date_to:
        date_range["lte"] = date_to
    if date_range:
        filters.append({"range": {"date": date_range}})
    return filters


class SearchHit(BaseModel):
    id: str
    score: float
    title: str
    snippet: str
    date: str | None = None
    categories: list[str] = []
    url: str = ""


class SearchResponse(BaseModel):
    query: str
    mode: Literal["bm25", "dense", "hybrid"] = "bm25"
    total: int
    page: int
    page_size: int
    took_ms: int
    latency_ms: float = 0.0
    es_ms: float | None = None
    dense_ms: float | None = None
    results: list[SearchHit]


class GoldUpdateRequest(BaseModel):
    query_index: int | None = None
    query: str | None = None
    doc_id: str
    relevance: Literal[0, 1, 2]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Warm up DenseRetriever at startup when embeddings exist and warmup is enabled."""
    if os.getenv("DISABLE_WARMUP") != "1":
        retriever = get_dense_retriever()
        if retriever.is_available():
            retriever.search("test", top_k=1)
    yield


app = FastAPI(
    title="it.wikinews Search API",
    description="Motore di ricerca sulle notizie italiane di it.wikinews.org (BM25, Dense E5-small, Hybrid RRF)",
    version="0.2.0",
    lifespan=lifespan,
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _validate_iso_date(value: str | None, param_name: str) -> str | None:
    if value is None or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid date for '{param_name}': expected YYYY-MM-DD",
        ) from exc


def _hit_to_model(hit: dict[str, Any], override_score: float | None = None) -> SearchHit:
    src = hit.get("_source", {})
    hl = hit.get("highlight", {})
    title_hl = hl.get("title", [])
    body_hl = hl.get("body", [])

    title_text = title_hl[0] if title_hl else src.get("title", "")
    if body_hl:
        snippet = " ... ".join(body_hl)
    else:
        raw_body = src.get("body", "")
        snippet = raw_body[:240] + ("..." if len(raw_body) > 240 else "")

    return SearchHit(
        id=str(hit.get("_id", "")),
        score=float(override_score if override_score is not None else (hit.get("_score") or 0.0)),
        title=title_text,
        snippet=snippet,
        date=src.get("date"),
        categories=src.get("categories") or [],
        url=src.get("url") or "",
    )


def _highlight_spec(cleaned_q: str) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "pre_tags": ["<mark>"],
        "post_tags": ["</mark>"],
        "fields": {
            "body": {"fragment_size": 180, "number_of_fragments": 2},
            "title": {"number_of_fragments": 0},
        },
    }
    if cleaned_q:
        spec["highlight_query"] = build_search_query(q=cleaned_q)
    return spec


def _get_filtered_doc_ids(
    es: Elasticsearch,
    category: str | None,
    date_from: str | None,
    date_to: str | None,
) -> set[str] | None:
    filters = _build_filters(category=category, date_from=date_from, date_to=date_to)
    if not filters:
        return None
    resp = es.search(
        index=ES_INDEX,
        body={
            "query": {"bool": {"must": [{"match_all": {}}], "filter": filters}},
            "size": 15000,
            "_source": False,
        },
    )
    return {str(h["_id"]) for h in resp.get("hits", {}).get("hits", [])}


def _fetch_docs_by_ids(
    es: Elasticsearch,
    doc_ids: list[str],
    cleaned_q: str,
) -> dict[str, dict[str, Any]]:
    if not doc_ids:
        return {}
    resp = es.search(
        index=ES_INDEX,
        body={
            "query": {"ids": {"values": doc_ids}},
            "size": len(doc_ids),
            "highlight": _highlight_spec(cleaned_q),
        },
    )
    return {str(h["_id"]): h for h in resp.get("hits", {}).get("hits", [])}


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_file)


def _resolve_clean_articles_path() -> Path:
    default_clean = BASE_DIR / "data" / "clean.jsonl"
    if CLEAN_PATH != default_clean:
        return CLEAN_PATH
    alt_clean = BASE_DIR / "data" / "articles_clean.jsonl"
    return alt_clean if alt_clean.exists() else CLEAN_PATH


def _load_gold_rows() -> list[dict[str, Any]]:
    if not GOLD_PATH.exists():
        raise HTTPException(status_code=404, detail="Gold set file not found")
    rows: list[dict[str, Any]] = []
    with GOLD_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _load_gold_articles_metadata(needed_ids: set[str]) -> dict[str, dict[str, Any]]:
    global _GOLD_ARTICLES_CACHE
    clean_path = _resolve_clean_articles_path()
    cache_key = (str(clean_path), frozenset(needed_ids))
    if _GOLD_ARTICLES_CACHE is not None and _GOLD_ARTICLES_CACHE[0] == cache_key:
        return _GOLD_ARTICLES_CACHE[1]

    meta: dict[str, dict[str, Any]] = {}
    if clean_path.exists() and needed_ids:
        with clean_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                doc = json.loads(stripped)
                doc_id = str(doc.get("id", ""))
                if doc_id not in needed_ids:
                    continue
                body = " ".join(str(doc.get("body") or "").split())
                snippet = body[:280] + ("..." if len(body) > 280 else "")
                meta[doc_id] = {
                    "title": str(doc.get("title") or ""),
                    "date": doc.get("date"),
                    "snippet": snippet,
                    "url": str(doc.get("url") or ""),
                }
                if len(meta) == len(needed_ids):
                    break

    _GOLD_ARTICLES_CACHE = (cache_key, meta)
    return meta


@app.get("/admin/eval", include_in_schema=False)
def serve_eval_admin() -> FileResponse:
    admin_file = WEB_DIR / "eval_admin.html"
    if not admin_file.exists():
        raise HTTPException(status_code=404, detail="Eval admin page not found")
    return FileResponse(admin_file)


@app.get("/api/eval/gold")
def get_eval_gold() -> dict[str, Any]:
    rows = _load_gold_rows()
    needed_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get("relevant", {}).keys()
    }
    articles_meta = _load_gold_articles_metadata(needed_ids)

    enriched_queries: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        docs: list[dict[str, Any]] = []
        for doc_id, rel in row.get("relevant", {}).items():
            doc_key = str(doc_id)
            info = articles_meta.get(doc_key, {})
            docs.append(
                {
                    "doc_id": doc_key,
                    "title": info.get("title") or f"Articolo {doc_key}",
                    "date": info.get("date"),
                    "snippet": info.get("snippet") or "",
                    "url": info.get("url") or "",
                    "relevance": int(rel),
                }
            )
        enriched_queries.append(
            {
                "query_index": idx,
                "query_id": str(row.get("query_id") or f"q{idx + 1:02d}"),
                "type": str(row.get("type") or ""),
                "query": str(row.get("query") or ""),
                "documents": docs,
            }
        )
    return {"queries": enriched_queries}


@app.post("/api/eval/gold")
def update_eval_gold(payload: GoldUpdateRequest) -> dict[str, Any]:
    rows = _load_gold_rows()

    target_row: dict[str, Any] | None = None
    if payload.query_index is not None:
        if payload.query_index < 0 or payload.query_index >= len(rows):
            raise HTTPException(status_code=404, detail="Query index out of range")
        target_row = rows[payload.query_index]
    elif payload.query is not None:
        for row in rows:
            if row.get("query") == payload.query:
                target_row = row
                break
        if target_row is None:
            raise HTTPException(status_code=404, detail="Query not found")
    else:
        raise HTTPException(status_code=422, detail="Either 'query_index' or 'query' is required")

    relevant = target_row.setdefault("relevant", {})
    relevant[str(payload.doc_id)] = int(payload.relevance)

    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(GOLD_PATH.parent),
            prefix=".gold_",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = tmp_fh.name
            for row in rows:
                tmp_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_path, GOLD_PATH)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    return {"status": "ok", "updated": True}


@app.get("/health")
def health() -> dict[str, Any]:
    es = get_es_client()
    try:
        info = es.cluster.health()
        return {
            "status": "ok",
            "es_status": info.get("status", "unknown"),
            "dense_available": get_dense_retriever().is_available(),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Elasticsearch unavailable: {exc}") from exc


@app.get("/categories")
def list_categories(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    es = get_es_client()
    resp = es.search(
        index=ES_INDEX,
        size=0,
        aggs={"top_categories": {"terms": {"field": "categories", "size": limit}}},
    )
    buckets = resp.get("aggregations", {}).get("top_categories", {}).get("buckets", [])
    return {
        "categories": [{"name": b["key"], "count": b["doc_count"]} for b in buckets]
    }


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query("", description="Query di ricerca (supporta frasi tra virgolette)"),
    mode: Literal["bm25", "dense", "hybrid"] = Query("bm25", description="Modalità di retrieval"),
    page: int = Query(1, ge=1, description="Numero pagina (1-indexed)"),
    page_size: int = Query(10, ge=1, le=50, description="Risultati per pagina"),
    category: str | None = Query(None, description="Filtra per categoria esatta"),
    date_from: str | None = Query(None, alias="from", description="Data inizio (YYYY-MM-DD)"),
    date_to: str | None = Query(None, alias="to", description="Data fine (YYYY-MM-DD)"),
    fuzziness: str | None = Query(None, description="Opzionale: AUTO per tolleranza errori di battitura"),
) -> SearchResponse:
    t0 = time.perf_counter()
    norm_from = _validate_iso_date(date_from, "from")
    norm_to = _validate_iso_date(date_to, "to")
    if norm_from and norm_to and norm_from > norm_to:
        raise HTTPException(status_code=422, detail="'from' must be <= 'to'")

    cleaned_q = q.strip()
    clean_cat = category.strip() if category else None
    if not cleaned_q and not clean_cat and not norm_from and not norm_to:
        return SearchResponse(
            query=q,
            mode=mode,
            total=0,
            page=page,
            page_size=page_size,
            took_ms=0,
            latency_ms=0.0,
            results=[],
        )

    es = get_es_client()
    offset = (page - 1) * page_size

    # If no text query is provided (browsing filters only), fall back to ES match_all + filters
    effective_mode = "bm25" if not cleaned_q else mode

    if effective_mode == "bm25":
        query_dsl = build_search_query(
            q=cleaned_q,
            category=clean_cat,
            date_from=norm_from,
            date_to=norm_to,
            fuzziness=fuzziness,
        )
        body: dict[str, Any] = {
            "query": query_dsl,
            "from": offset,
            "size": page_size,
            "highlight": _highlight_spec(""),
        }
        t_es0 = time.perf_counter()
        resp = es.search(index=ES_INDEX, body=body)
        es_ms = round((time.perf_counter() - t_es0) * 1000.0, 2)
        hits_meta = resp.get("hits", {})
        total_raw = hits_meta.get("total", 0)
        total = total_raw.get("value", 0) if isinstance(total_raw, dict) else int(total_raw)
        results = [_hit_to_model(hit) for hit in hits_meta.get("hits", [])]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SearchResponse(
            query=q,
            mode=mode,
            total=total,
            page=page,
            page_size=page_size,
            took_ms=int(resp.get("took", round(elapsed_ms))),
            latency_ms=elapsed_ms,
            es_ms=es_ms,
            dense_ms=None,
            results=results,
        )

    retriever = get_dense_retriever()
    if not retriever.is_available():
        raise HTTPException(
            status_code=503,
            detail="Dense embeddings not available. Run `python -m index.build_embeddings` first.",
        )

    allowed_ids = _get_filtered_doc_ids(es, clean_cat, norm_from, norm_to)

    if effective_mode == "dense":
        top_k = max(50, offset + page_size)
        t_dense0 = time.perf_counter()
        dense_hits = retriever.search(cleaned_q, top_k=top_k, allowed_ids=allowed_ids)
        dense_ms = round((time.perf_counter() - t_dense0) * 1000.0, 2)
        page_hits = dense_hits[offset : offset + page_size]
        t_es0 = time.perf_counter()
        doc_map = _fetch_docs_by_ids(es, [doc_id for doc_id, _ in page_hits], cleaned_q)
        es_ms = round((time.perf_counter() - t_es0) * 1000.0, 2)
        results = [
            _hit_to_model(doc_map[doc_id], override_score=score)
            for doc_id, score in page_hits
            if doc_id in doc_map
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SearchResponse(
            query=q,
            mode=mode,
            total=len(dense_hits),
            page=page,
            page_size=page_size,
            took_ms=int(round(elapsed_ms)),
            latency_ms=elapsed_ms,
            es_ms=es_ms,
            dense_ms=dense_ms,
            results=results,
        )

    # Hybrid mode: execute Top-50 BM25 and Top-50 Dense in parallel, then fuse via RRF (k=60)
    query_dsl = build_search_query(
        q=cleaned_q,
        category=clean_cat,
        date_from=norm_from,
        date_to=norm_to,
        fuzziness=fuzziness,
    )

    def _run_bm25() -> tuple[dict[str, Any], float]:
        t_start = time.perf_counter()
        resp = es.search(
            index=ES_INDEX,
            body={
                "query": query_dsl,
                "size": 50,
                "highlight": _highlight_spec(""),
            },
        )
        return resp, round((time.perf_counter() - t_start) * 1000.0, 2)

    def _run_dense() -> tuple[list[tuple[str, float]], float]:
        t_start = time.perf_counter()
        hits = retriever.search(cleaned_q, top_k=50, allowed_ids=allowed_ids)
        return hits, round((time.perf_counter() - t_start) * 1000.0, 2)

    bm25_future = _HYBRID_EXECUTOR.submit(_run_bm25)
    dense_future = _HYBRID_EXECUTOR.submit(_run_dense)
    bm25_resp, es_ms = bm25_future.result()
    dense_hits, dense_ms = dense_future.result()

    bm25_hits_list = bm25_resp.get("hits", {}).get("hits", [])
    bm25_doc_map = {str(h["_id"]): h for h in bm25_hits_list}
    bm25_ids = list(bm25_doc_map.keys())
    dense_ids = [doc_id for doc_id, _ in dense_hits]

    fused = reciprocal_rank_fusion(bm25_ids, dense_ids, k=60)
    page_fused = fused[offset : offset + page_size]

    missing_ids = [doc_id for doc_id, _ in page_fused if doc_id not in bm25_doc_map]
    extra_docs = _fetch_docs_by_ids(es, missing_ids, cleaned_q)
    combined_docs = {**bm25_doc_map, **extra_docs}

    results = [
        _hit_to_model(combined_docs[doc_id], override_score=rrf_score)
        for doc_id, rrf_score in page_fused
        if doc_id in combined_docs
    ]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SearchResponse(
        query=q,
        mode=mode,
        total=len(fused),
        page=page,
        page_size=page_size,
        took_ms=int(round(elapsed_ms)),
        latency_ms=elapsed_ms,
        es_ms=es_ms,
        dense_ms=dense_ms,
        results=results,
    )
