"""Settings shared by the API, the pipeline scripts and the evaluation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "20_newsgroups"

MODEL_NAME = "all-MiniLM-L6-v2"

# Files the running API needs (committed to git)
APP = DATA / "app"
FAISS_INDEX = APP / "index.faiss"
DOCUMENTS_DB = APP / "docs.db"
GMM_PARAMS = APP / "gmm_params.npz"
MANIFEST = APP / "manifest.json"

# Intermediate files made while building (not committed)
BUILD = DATA / "build"
POSTS = BUILD / "posts.jsonl"
EMBEDDINGS = BUILD / "embeddings.npy"
PROBABILITIES = BUILD / "probabilities.npy"

SIMILARITY_THRESHOLD = 0.85
CACHE_MAX_ENTRIES = 2000
TOP_K = 5
SNIPPET_CHARS = 500
