"""Settings shared by the API, the pipeline scripts and the evaluation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "20_newsgroups"

MODEL_NAME = "all-MiniLM-L6-v2"
# Text some models expect in front of a search query (not in front of documents)
QUERY_PREFIXES = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}
# FAISS storage: "flat", "fp16" (2x smaller) or "sq8" (4x smaller)
INDEX_KIND = "sq8"

# Files the running API needs (committed to git)
APP = DATA / "app"
FAISS_INDEX = APP / "index.faiss"
DOCUMENTS_DB = APP / "docs.db"
GMM_PARAMS = APP / "gmm_params.npz"
MANIFEST = APP / "manifest.json"

# Intermediate files made while building (not committed)
BUILD = DATA / "build"
POSTS = BUILD / "posts.jsonl"
CHUNKS = BUILD / "chunks.jsonl"
EMBEDDINGS = BUILD / "embeddings.npy"
PROBABILITIES = BUILD / "probabilities.npz"

SIMILARITY_THRESHOLD = 0.85
CACHE_MAX_ENTRIES = 2000
# A cache lookup checks this many of the query's most likely clusters. With 3 it
# finds as much as comparing with every entry (eval/cache_report.py).
CACHE_CLUSTERS = 3
TOP_K = 5
