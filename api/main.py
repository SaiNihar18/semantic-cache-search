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
from src.clustering import ClusterPredictor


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
    documents=len(vector_store.df),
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


hit_count = 0
miss_count = 0
counter_lock = threading.Lock()


@app.post("/query")
def query_api(request: QueryRequest):

    global hit_count, miss_count

    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=422, detail="Query must not be empty")

    query_embedding = embedding_model.embed(query)

    cluster_id = int(cluster_model.predict_cluster(query_embedding))

    cache_result = cache.lookup(query_embedding, cluster_id, threshold=request.similarity_threshold)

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
            "dominant_cluster": cluster_id
        }

    search_results = vector_store.search(query_embedding)

    result_text = str(search_results[0]["text"][:500])

    results_list = []
    for doc in search_results:
        results_list.append({
            "doc_id": int(doc["doc_id"]),
            "category": str(doc["category"]),
            "text": str(doc["text"][:500]),
            "similarity_score": float(doc["similarity_score"]),
            "dominant_cluster": int(doc["dominant_cluster"])
        })

    cache.add_to_cache(query, query_embedding, result_text, results_list, cluster_id)

    with counter_lock:
        miss_count += 1

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result_text,
        "results": results_list,
        "dominant_cluster": cluster_id
    }


@app.get("/health")
def health():
    # Startup fails if anything is missing, so a reply means everything loaded
    return {
        "status": "ok",
        "model": config.MODEL_NAME,
        "documents": vector_store.index.ntotal,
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
    """Retrieve the full text of a single document by its doc_id."""

    doc = vector_store.get(doc_id)

    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    return {
        "doc_id": doc["doc_id"],
        "category": doc["category"],
        "clean_text": doc["text"],
        "dominant_cluster": doc["dominant_cluster"]
    }