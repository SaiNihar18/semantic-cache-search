"""Compares embedding models and index compression on the same pieces.

    python eval/compare_models.py all-MiniLM-L6-v2
    python eval/compare_models.py BAAI/bge-small-en-v1.5
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer

from pipeline.chunk import load_chunks
from pipeline.embed import build_index, embed_chunks
from pipeline.prepare import load_posts
from src import config

EVAL = ROOT / "eval"


def load(name):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def top_docs(index, query, doc_of_chunk, k=5):
    """The k best posts, each scored by its best piece."""
    _, ids = index.search(query[None], 200)
    docs = []
    for i in ids[0]:
        if i >= 0 and doc_of_chunk[i] not in docs:
            docs.append(doc_of_chunk[i])
    return docs[:k]


def main():
    name = sys.argv[1]
    chunks, posts = load_chunks(), load_posts()
    embeddings = embed_chunks(name, chunks)
    doc_of_chunk = [c["doc_id"] for c in chunks]
    categories = {p["doc_id"]: p["categories"] for p in posts}
    post_of = {f: p["doc_id"] for p in posts for f in p["source_files"]}

    model = SentenceTransformer(name)
    prefix = config.QUERY_PREFIXES.get(name, "")

    def encode(texts):
        return model.encode([prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True)

    deep, search, pairs = load("deep_text.json"), load("search_queries.json"), load("cache_pairs.json")
    deep_q, search_q = encode([d["query"] for d in deep]), encode([s["query"] for s in search])

    report = {"model": name, "pieces": len(chunks)}
    for kind in ("flat", "fp16", "sq8"):
        index = build_index(embeddings, range(len(chunks)), kind)
        recall = np.mean([post_of[d["source_file"]] in top_docs(index, q, doc_of_chunk)
                          for d, q in zip(deep, deep_q)])
        precision, mrr = [], []
        for item, q in zip(search, search_q):
            found = [item["category"] in categories[d] for d in top_docs(index, q, doc_of_chunk)]
            precision.append(np.mean(found))
            mrr.append(next((1 / (i + 1) for i, ok in enumerate(found) if ok), 0.0))
        report[kind] = {"deep_text_recall_at_5": round(float(recall), 4),
                        "category_precision_at_5": round(float(np.mean(precision)), 4),
                        "category_mrr": round(float(np.mean(mrr)), 4)}

    # Cache: how well does similarity separate same-meaning from different questions?
    a, b = encode([p["a"] for p in pairs]), encode([p["b"] for p in pairs])
    similarity = (a * b).sum(axis=1)
    same = np.array([p["same"] for p in pairs])
    auc = np.mean([(s > d) + 0.5 * (s == d) for s in similarity[same] for d in similarity[~same]])
    allowed = np.sort(similarity[~same])[::-1]
    threshold = float(allowed[int(0.05 * len(allowed))]) + 1e-4
    report["cache"] = {"separation_auc": round(float(auc), 4),
                       "threshold_for_5pct_wrong_hits": round(threshold, 3),
                       "correct_hit_rate_there": round(float(np.mean(similarity[same] >= threshold)), 3)}

    times = []
    for item in search[:50]:
        start = time.perf_counter()
        encode([item["query"]])
        times.append(time.perf_counter() - start)
    report["query_embed_p50_ms"] = round(float(np.median(times)) * 1000, 1)

    out = EVAL / "results" / f"model_{name.split('/')[-1]}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
