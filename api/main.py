import os
import torch
# Disable PyTorch multithreading to drastically reduce RAM on Render 512MB tier
torch.set_num_threads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import secrets
import threading
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import config, data_check
from src.semantic_cache import SemanticCache
from src.embedding_model import EmbeddingModel
from src.vector_store import VectorStore
from src.clustering import ClusterPredictor, covering_clusters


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


hit_count = 0
miss_count = 0
counter_lock = threading.Lock()


@app.post("/query")
def query_api(request: QueryRequest):

    global hit_count, miss_count

    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=422, detail="Query must not be empty")

    if request.category and request.category not in vector_store.categories:
        raise HTTPException(status_code=422, detail=f"Unknown category: {request.category}")

    query_embedding = embedding_model.embed(query)

    top = cluster_model.top_clusters(query_embedding)
    cluster_id = top[0][0]
    query_clusters = [
        {"cluster": c, "probability": round(p, 4), "label": vector_store.label(c)} for c, p in top
    ]

    cache_result = cache.lookup(
        query_embedding, covering_clusters(top), threshold=request.similarity_threshold,
        top_k=request.top_k, category=request.category)

    if cache_result["cache_hit"]:

        with counter_lock:
            hit_count += 1

        return {
            "query": query,
            "cache_hit": True,
            "matched_query": cache_result.get("matched_query"),
            "similarity_score": cache_result.get("similarity_score"),
            "result": cache_result.get("result"),
            "results": cache_result.get("results"),
            "dominant_cluster": cluster_id,
            "query_clusters": query_clusters
        }

    search_results = vector_store.search(query_embedding, request.top_k, request.category)

    result_text = search_results[0]["text"] if search_results else ""

    results_list = search_results

    cache.add_to_cache(
        query, query_embedding, result_text, results_list, cluster_id, request.top_k, request.category)

    with counter_lock:
        miss_count += 1

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result_text,
        "results": results_list,
        "dominant_cluster": cluster_id,
        "query_clusters": query_clusters
    }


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

    with counter_lock:
        hits, misses = hit_count, miss_count

    total = hits + misses

    hit_rate = hits / total if total > 0 else 0

    return {
        "total_entries": cache.stats()["total_entries"],
        "hit_count": hits,
        "miss_count": misses,
        "hit_rate": hit_rate
    }


@app.delete("/cache")
def clear_cache(x_admin_token: Optional[str] = Header(default=None)):
    """Admin only: send the ADMIN_TOKEN environment value in the X-Admin-Token header."""

    global hit_count, miss_count

    expected = os.environ.get("ADMIN_TOKEN")

    if not expected:
        raise HTTPException(status_code=403, detail="Cache clearing is disabled on this server")

    if not x_admin_token or not secrets.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Wrong or missing admin token")

    cache.clear()

    with counter_lock:
        hit_count = 0
        miss_count = 0

    return {"message": "cache cleared"}


@app.get("/document/{doc_id}")
def get_document(doc_id: int):
    """The full readable article, with its subject, groups and cluster probabilities."""

    doc = vector_store.get(doc_id)

    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    return doc