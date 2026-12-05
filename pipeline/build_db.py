"""Step 4: posts and cluster results -> data/app/docs.db (SQLite)."""
import json
import sqlite3

import numpy as np

from pipeline.prepare import load_posts
from src import config

SCHEMA = """
CREATE TABLE documents (
    doc_id           INTEGER PRIMARY KEY,
    category         TEXT NOT NULL,
    categories       TEXT NOT NULL,   -- JSON list
    source_files     TEXT NOT NULL,   -- JSON list of original files
    subject          TEXT NOT NULL,
    snippet          TEXT NOT NULL,
    display_text     TEXT NOT NULL,
    indexed          INTEGER NOT NULL,
    dominant_cluster INTEGER NOT NULL,  -- -1 when not indexed
    top_clusters     TEXT NOT NULL      -- JSON list of [cluster, probability]
)
"""


def main():
    posts = load_posts()
    probabilities = np.load(config.PROBABILITIES)
    indexed_ids = [p["doc_id"] for p in posts if p["indexed"]]
    if len(indexed_ids) != len(probabilities):
        raise SystemExit("Cluster results are from different posts. Run pipeline.embed and pipeline.cluster again.")
    row_of = {doc_id: row for row, doc_id in enumerate(indexed_ids)}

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
        db.execute(SCHEMA)
        for post in posts:
            dominant, top = clusters_of(post)
            db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)", (
                post["doc_id"], post["category"], json.dumps(post["categories"]),
                json.dumps(post["source_files"]), post["subject"], post["body"][:config.SNIPPET_CHARS],
                post["display_text"], int(post["indexed"]), dominant, json.dumps(top)))
    db.close()
    print(f"Saved {len(posts)} posts to {config.DOCUMENTS_DB} "
          f"({config.DOCUMENTS_DB.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
