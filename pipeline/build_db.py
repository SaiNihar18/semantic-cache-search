"""Step 5: posts, pieces and cluster results -> data/app/docs.db (SQLite).

Article and piece text is zlib-compressed to keep the file small enough for git.
"""
import json
import sqlite3
import zlib

import numpy as np

from pipeline import labels
from pipeline.chunk import load_chunks
from pipeline.prepare import load_posts
from src import config

SCHEMA = """
CREATE TABLE documents (
    doc_id           INTEGER PRIMARY KEY,
    category         TEXT NOT NULL,
    categories       TEXT NOT NULL,   -- JSON list
    source_files     TEXT NOT NULL,   -- JSON list of original files
    subject          TEXT NOT NULL,
    display_text     BLOB NOT NULL,   -- zlib
    indexed          INTEGER NOT NULL,
    dominant_cluster INTEGER NOT NULL,  -- -1 when not indexed
    top_clusters     TEXT NOT NULL      -- JSON list of [cluster, probability]
);
CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY,     -- the id FAISS returns
    doc_id   INTEGER NOT NULL,
    position INTEGER NOT NULL,
    text     BLOB NOT NULL            -- zlib
);
CREATE TABLE clusters (
    cluster_id INTEGER PRIMARY KEY,
    words      TEXT NOT NULL,   -- JSON list of distinctive words
    categories TEXT NOT NULL,   -- JSON list of [topic folder, share]
    size       INTEGER NOT NULL
);
"""


def pack(text):
    return zlib.compress(text.encode("utf-8", "replace"), 9)


def main():
    posts, chunks = load_posts(), load_chunks()
    with np.load(config.PROBABILITIES) as saved:
        doc_ids, probabilities = saved["doc_ids"], saved["probabilities"]
    row_of = {int(doc_id): row for row, doc_id in enumerate(doc_ids)}
    if set(row_of) != {p["doc_id"] for p in posts if p["indexed"]}:
        raise SystemExit("Cluster results are from different posts. Run: python -m pipeline.build")

    def clusters_of(post):
        if not post["indexed"]:
            return -1, []
        p = probabilities[row_of[post["doc_id"]]]
        top = np.argsort(p)[::-1][:3]
        return int(top[0]), [[int(c), round(float(p[c]), 4)] for c in top]

    config.APP.mkdir(parents=True, exist_ok=True)
    config.DOCUMENTS_DB.unlink(missing_ok=True)
    db = sqlite3.connect(config.DOCUMENTS_DB)
    with db:
        db.executescript(SCHEMA)
        for post in posts:
            dominant, top = clusters_of(post)
            db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)", (
                post["doc_id"], post["category"], json.dumps(post["categories"]),
                json.dumps(post["source_files"]), post["subject"], pack(post["display_text"]),
                int(post["indexed"]), dominant, json.dumps(top)))
        db.executemany("INSERT INTO chunks VALUES (?,?,?,?)",
                       [(c["chunk_id"], c["doc_id"], c["position"], pack(c["text"])) for c in chunks])
        indexed = [p for p in posts if p["indexed"]]
        described = labels.describe(indexed, [clusters_of(p)[0] for p in indexed], probabilities.shape[1])
        db.executemany("INSERT INTO clusters VALUES (?,?,?,?)",
                       [(i, json.dumps(w), json.dumps(c), n) for i, (w, c, n) in enumerate(described)])
    db.close()
    print(f"Saved {len(posts)} posts and {len(chunks)} pieces to {config.DOCUMENTS_DB} "
          f"({config.DOCUMENTS_DB.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
