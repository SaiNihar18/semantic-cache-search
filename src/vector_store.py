import faiss
import pandas as pd

from src import config
from src.data_check import require_files


class VectorStore:

    def __init__(self):

        require_files([config.FAISS_INDEX, config.DOCUMENTS_CSV])

        # We use FAISS (IndexFlatIP) because inner product on L2-normalized vectors
        # calculates exact cosine similarity efficiently.
        # Even though our dataset is ~20k docs, FAISS scales perfectly if the corpus
        # grows to millions of posts without needing a heavyweight vector database.
        self.index = faiss.read_index(str(config.FAISS_INDEX))

        # Read only required columns to save RAM (critical for 512MB free tier limit)
        self.df = pd.read_csv(
            config.DOCUMENTS_CSV,
            usecols=["doc_id", "category", "clean_text", "dominant_cluster"]
        )

        # doc_id -> row number, so one document is found without scanning the table
        self.row_by_id = {int(doc_id): row for row, doc_id in enumerate(self.df["doc_id"])}

    def _record(self, row):

        doc = self.df.iloc[row]

        return {
            "doc_id": int(doc["doc_id"]),
            "category": str(doc["category"]),
            "text": str(doc["clean_text"]),
            "dominant_cluster": int(doc["dominant_cluster"])
        }

    def get(self, doc_id):

        row = self.row_by_id.get(doc_id)

        return None if row is None else self._record(row)

    def search(self, query_embedding, top_k=config.TOP_K):

        scores, indices = self.index.search(query_embedding, top_k)

        return [
            {**self._record(idx), "similarity_score": float(score)}
            for score, idx in zip(scores[0], indices[0])
        ]
