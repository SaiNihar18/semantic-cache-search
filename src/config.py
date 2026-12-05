"""Settings shared by the API, the pipeline scripts and the evaluation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "20_newsgroups"

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_MAX_TOKENS = 256
# The ONNX copy the API runs (python -m pipeline.download_model)
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_DIR = ROOT / "models" / MODEL_NAME
MODEL_FILES = {  # remote path -> (local name, sha256)
    "onnx/model.onnx": ("model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}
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
