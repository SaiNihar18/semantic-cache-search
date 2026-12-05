"""Step 2: posts -> embeddings and data/app/index.faiss."""
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.prepare import load_posts, search_text
from src import config


def main():
    posts = [p for p in load_posts() if p["indexed"]]
    model = SentenceTransformer(config.MODEL_NAME)
    embeddings = model.encode([search_text(p) for p in posts], batch_size=128,
                              convert_to_numpy=True, show_progress_bar=True)
    faiss.normalize_L2(embeddings)
    ids = np.array([p["doc_id"] for p in posts], dtype="int64")

    np.save(config.EMBEDDINGS, embeddings)

    # IndexIDMap2 returns doc_id values, so results never depend on row order
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(embeddings.shape[1]))
    index.add_with_ids(embeddings, ids)
    config.APP.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_INDEX))
    print(f"Indexed {index.ntotal} posts")


if __name__ == "__main__":
    main()
