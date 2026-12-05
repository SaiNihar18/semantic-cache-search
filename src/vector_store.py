import json
import sqlite3
import zlib
from contextlib import closing

import faiss

from src import config
from src.data_check import require_files

COLUMNS = "doc_id, category, categories, subject, dominant_cluster"
PIECES_PER_SEARCH = 50


def unpack(blob):
    return zlib.decompress(blob).decode("utf-8")


class VectorStore:

    def __init__(self):

        require_files([config.FAISS_INDEX, config.DOCUMENTS_DB])

        # The index holds one vector per piece of a post. Inner product on
        # L2-normalized vectors is cosine similarity. Searches return chunk_id.
        self.index = faiss.read_index(str(config.FAISS_INDEX))

        # Text stays on disk in SQLite and is read only for the posts returned,
        # which keeps memory low on small hosts.
        self.uri = config.DOCUMENTS_DB.as_uri() + "?mode=ro"

        self.indexed_count = self._query("SELECT COUNT(*) AS n FROM documents WHERE indexed = 1")[0]["n"]
        self.chunk_count = self._query("SELECT COUNT(*) AS n FROM chunks")[0]["n"]

        self.clusters = {
            row["cluster_id"]: {
                "cluster": row["cluster_id"],
                "label": ", ".join(json.loads(row["words"])[:3]),
                "words": json.loads(row["words"]),
                "categories": [{"category": c, "share": s} for c, s in json.loads(row["categories"])],
                "size": row["size"]
            }
            for row in self._query("SELECT * FROM clusters ORDER BY cluster_id")
        }

        self.categories = sorted({
            category
            for row in self._query("SELECT DISTINCT categories FROM documents WHERE indexed = 1")
            for category in json.loads(row["categories"])
        })

    def _query(self, sql, parameters=()):

        # One short-lived read-only connection per call is safe across threads
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(sql, parameters).fetchall()

    def _by_id(self, select, key, ids):

        marks = ",".join("?" * len(ids))

        return {row[key]: row for row in self._query(f"{select} WHERE {key} IN ({marks})", ids)}

    def label(self, cluster):

        return self.clusters[cluster]["label"] if cluster in self.clusters else ""

    def _summary(self, row):

        return {
            "doc_id": row["doc_id"],
            "category": row["category"],
            "categories": json.loads(row["categories"]),
            "subject": row["subject"],
            "dominant_cluster": row["dominant_cluster"],
            "cluster_label": self.label(row["dominant_cluster"])
        }

    def get(self, doc_id):
        """One full article, or None."""

        rows = self._query(
            f"SELECT {COLUMNS}, display_text, top_clusters FROM documents WHERE doc_id = ?", (doc_id,))

        if not rows:
            return None

        return {
            **self._summary(rows[0]),
            "text": unpack(rows[0]["display_text"]),
            "cluster_probabilities": [
                {"cluster": c, "probability": p, "label": self.label(c)}
                for c, p in json.loads(rows[0]["top_clusters"])
            ]
        }

    def search(self, query_embedding, top_k=config.TOP_K, category=None):
        """The top_k posts, each scored and illustrated by its best matching piece.

        With a category, only posts from that topic folder are returned.
        """

        wanted = PIECES_PER_SEARCH

        while True:
            scores, ids = self.index.search(query_embedding, min(wanted, self.index.ntotal))
            found = [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i != -1]
            pieces = self._by_id("SELECT chunk_id, doc_id, text FROM chunks", "chunk_id", [i for _, i in found])

            best = {}  # doc_id -> (score, chunk_id), in ranking order
            for score, chunk_id in found:
                best.setdefault(pieces[chunk_id]["doc_id"], (score, chunk_id))

            posts = self._by_id(f"SELECT {COLUMNS} FROM documents", "doc_id", list(best))

            if category:
                best = {d: v for d, v in best.items() if category in json.loads(posts[d]["categories"])}

            # One long post can fill the list with its own pieces; look further
            if len(best) >= top_k or wanted >= self.index.ntotal:
                break
            wanted *= 4

        top = list(best.items())[:top_k]

        return [
            {
                **self._summary(posts[doc_id]),
                "text": unpack(pieces[chunk_id]["text"]),
                "similarity_score": score
            }
            for doc_id, (score, chunk_id) in top
        ]
