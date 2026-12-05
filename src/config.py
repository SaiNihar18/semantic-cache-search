"""Settings shared by the API, the pipeline scripts and the evaluation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MODEL_NAME = "all-MiniLM-L6-v2"

FAISS_INDEX = DATA / "embeddings" / "faiss_index.bin"
DOCUMENTS_CSV = DATA / "processed" / "newsgroups_clustered.csv"
GMM_PARAMS = DATA / "embeddings" / "gmm_params.npz"
MANIFEST = DATA / "manifest.json"

SIMILARITY_THRESHOLD = 0.85
CACHE_MAX_ENTRIES = 2000
TOP_K = 5
