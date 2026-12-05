import json
import sqlite3
from contextlib import closing

import faiss

from src import config
from src.data_check import require_files

SUMMARY = "doc_id, category, categories, subject, snippet, dominant_cluster"


class VectorStore:

    def __init__(self):

        require_files([config.FAISS_INDEX, config.DOCUMENTS_DB])

        # IndexFlatIP on L2-normalized vectors gives exact cosine similarity.
        # The IDMap wrapper makes searches return doc_id values.
        self.index = faiss.read_index(str(config.FAISS_INDEX))

        # Text stays on disk in SQLite and is read only for the posts returned,
        # which keeps memory low on small hosts.
        self.uri = config.DOCUMENTS_DB.as_uri() + "?mode=ro"

        self.indexed_count = self._query("SELECT COUNT(*) AS n FROM documents WHERE indexed = 1")[0]["n"]

    def _query(self, sql, parameters=()):

        # One short-lived read-only connection per call is safe across threads
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(sql, parameters).fetchall()

    @staticmethod
    def _summary(row):

        return {
            "doc_id": row["doc_id"],
            "category": row["category"],
            "categories": json.loads(row["categories"]),
            "subject": row["subject"],
            "text": row["snippet"],
            "dominant_cluster": row["dominant_cluster"]
        }

    def get(self, doc_id):
        """One full article, or None."""

        rows = self._query(
            f"SELECT {SUMMARY}, display_text, top_clusters FROM documents WHERE doc_id = ?", (doc_id,))

        if not rows:
            return None

        return {
            **self._summary(rows[0]),
            "text": rows[0]["display_text"],
            "cluster_probabilities": [
                {"cluster": c, "probability": p} for c, p in json.loads(rows[0]["top_clusters"])
            ]
        }

    def search(self, query_embedding, top_k=config.TOP_K):

        scores, ids = self.index.search(query_embedding, top_k)

        found = [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i != -1]
        marks = ",".join("?" * len(found))
        rows = {
            row["doc_id"]: row
            for row in self._query(
                f"SELECT {SUMMARY} FROM documents WHERE doc_id IN ({marks})", [i for _, i in found])
        }

        return [{**self._summary(rows[i]), "similarity_score": s} for s, i in found]
