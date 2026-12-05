import os

# One thread keeps memory low on a 512 MB server. Must be set before faiss loads.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import logging
import secrets
import time
from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import config, data_check
from src.semantic_cache import SemanticCache
from src.embedding_model import EmbeddingModel
from src.metrics import Metrics
from src.rate_limit import RateLimiter
from src.vector_store import VectorStore
from src.clustering import ClusterPredictor

log = logging.getLogger("uvicorn.error")

app = FastAPI()

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://semantic-cache-search.vercel.app",
]
env_origins = os.environ.get("ALLOWED_ORIGINS")
if env_origins:
    origins.extend([o.strip() for o in env_origins.split(",") if o.strip()])

# Enable CORS so the frontend can reach this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cache = SemanticCache()

metrics = Metrics()

limiter = RateLimiter(
    per_visitor=int(os.environ.get("RATE_LIMIT_PER_MINUTE", "30")),
    total=int(os.environ.get("RATE_LIMIT_TOTAL_PER_MINUTE", "600")),
)

embedding_model = EmbeddingModel()

vector_store = VectorStore()

cluster_model = ClusterPredictor()

# Stop at startup, with a clear message, if the data files do not belong together
data_check.verify(
    documents=vector_store.indexed_count,
    chunks=vector_store.chunk_count,
    index_size=vector_store.index.ntotal,
    index_dim=vector_store.index.d,
    gmm_dim=cluster_model.dimension,
)

# The same text asked with other options does not need the model again
embed = lru_cache(maxsize=512)(embedding_model.embed)


class QueryRequest(BaseModel):

    query: str = Field(..., min_length=1, max_length=500)
    similarity_threshold: Optional[float] = Field(
        default=None,
        ge=0.70,
        le=0.98,
        description="Override the default 0.85 cache similarity threshold for this query"
    )
    top_k: int = Field(default=config.TOP_K, ge=1, le=20, description="Number of results")
    category: Optional[str] = Field(default=None, description="Only return posts from this topic folder")
    use_cache: bool = Field(default=True, description="False searches afresh and replaces any saved answer")
    rejected_match: Optional[str] = Field(
        default=None, max_length=500,
        description="The cached query the user said did not match; sent with use_cache=false"
    )


def reply(request, query, found, cluster_id, query_clusters, started, timings, exact=False):
    """Builds the response and records it. `found` is a cache hit, or a fresh search."""

    hit = found["cache_hit"]
    total = (time.perf_counter() - started) * 1000
    metrics.record("hit" if hit else "miss", total, exact=exact)

    return {
        "query": query,
        "cache_hit": hit,
        "exact_match": exact,
        "matched_query": found.get("matched_query"),
        "similarity_score": found.get("similarity_score"),
        "result": found["result"],
        "results": found["results"],
        "dominant_cluster": cluster_id,
        "query_clusters": query_clusters,
        "timings_ms": {**{k: round(v, 2) for k, v in timings.items()}, "total": round(total, 2)}
    }


def visitor_of(http: Request):
    """Behind a host's proxy the visitor's address is in X-Forwarded-For.

    A visitor can fake that header, which is why there is also a total limit.
    """
    forwarded = http.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (http.client.host if http.client else "unknown")


@app.post("/query")
def query_api(request: QueryRequest, http: Request):

    if not limiter.allow(visitor_of(http)):
        raise HTTPException(
            status_code=429, detail="Too many searches. Please wait a minute and try again.",
            headers={"Retry-After": "60"})

    started = time.perf_counter()
    timings = {}

    def timed(step, function, *args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        timings[step] = (time.perf_counter() - start) * 1000
        return result

    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=422, detail="Query must not be empty")

    if request.category and request.category not in vector_store.categories:
        raise HTTPException(status_code=422, detail=f"Unknown category: {request.category}")

    options = {"top_k": request.top_k, "category": request.category}

    if request.use_cache:

        # 1. Same text as before: answer without running the model
        saved = cache.exact_lookup(query, **options)

        if saved:
            found = {"cache_hit": True, "matched_query": saved["query"], "similarity_score": 1.0,
                     "result": saved["result"], "results": saved["results"]}
            return reply(request, query, found, saved["cluster"], saved["query_clusters"],
                         started, timings, exact=True)

    elif request.rejected_match:
        metrics.report_wrong_hit()
        log.info("Wrong cache hit reported: %r was matched to %r", query, request.rejected_match)

    query_embedding = timed("embed", embed, query)

    top = timed("cluster", cluster_model.top_clusters, query_embedding, config.CACHE_CLUSTERS)
    cluster_id = top[0][0]
    query_clusters = [
        {"cluster": c, "probability": round(p, 4), "label": vector_store.label(c)} for c, p in top
    ]

    if request.use_cache:

        # 2. Same meaning as an earlier query in one of the leading clusters
        found = timed(
            "cache", cache.lookup, query_embedding, [c for c, _ in top],
            threshold=request.similarity_threshold, **options)

        if found["cache_hit"]:
            return reply(request, query, found, cluster_id, query_clusters, started, timings)

    # 3. Search every piece of every post, and remember the answer
    results = timed("search", vector_store.search, query_embedding, **options)

    result_text = results[0]["text"] if results else ""

    cache.add_to_cache(
        query, query_embedding, result_text, results, cluster_id,
        query_clusters=query_clusters, **options)

    found = {"cache_hit": False, "result": result_text, "results": results}

    return reply(request, query, found, cluster_id, query_clusters, started, timings)


@app.get("/clusters")
def clusters():
    """Every cluster with its distinctive words, main topic folders and size."""
    return list(vector_store.clusters.values())


@app.get("/health")
def health():
    # Startup fails if anything is missing, so a reply means everything loaded
    return {
        "status": "ok",
        "model": config.MODEL_NAME,
        "documents": vector_store.indexed_count,
        "pieces": vector_store.index.ntotal,
        "clusters": cluster_model.n_clusters,
    }


@app.get("/cache/stats")
def cache_stats():

    return {**cache.stats(), **metrics.snapshot()}


@app.delete("/cache")
def clear_cache(x_admin_token: Optional[str] = Header(default=None)):
    """Admin only: send the ADMIN_TOKEN environment value in the X-Admin-Token header."""

    expected = os.environ.get("ADMIN_TOKEN")

    if not expected:
        raise HTTPException(status_code=403, detail="Cache clearing is disabled on this server")

    if not x_admin_token or not secrets.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Wrong or missing admin token")

    cache.clear()
    metrics.reset()

    return {"message": "cache cleared"}


@app.get("/document/{doc_id}")
def get_document(doc_id: int):
    """The full readable article, with its subject, groups and cluster probabilities."""

    doc = vector_store.get(doc_id)

    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    return doc
