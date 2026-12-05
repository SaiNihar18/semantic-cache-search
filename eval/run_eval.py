"""Measures search quality, cache behaviour, clustering and speed.

Run from the project root:  python eval/run_eval.py --name baseline
Results are saved to eval/results/<name>.json
"""
import argparse
import ctypes
import json
import sqlite3
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from sklearn.metrics import normalized_mutual_info_score

from pipeline.chunk import embed_text, load_chunks
from pipeline.prepare import load_posts
from src import config
from src.clustering import ClusterPredictor
from src.embedding_model import EmbeddingModel
from src.vector_store import VectorStore

torch.set_num_threads(1)  # same one-thread limit as the API
faiss.omp_set_num_threads(1)
EVAL = ROOT / "eval"


def load(name):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def memory_mb():
    """Working-set size of this process (Windows or Linux)."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak", "working", "a", "b", "c", "d", "e", "f")]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.working / 1024 / 1024)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def percentiles(values):
    return {"p50_ms": round(float(np.percentile(values, 50)) * 1000, 2),
            "p95_ms": round(float(np.percentile(values, 95)) * 1000, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    name = parser.parse_args().name

    model, store, clusters = EmbeddingModel(), VectorStore(), ClusterPredictor()
    report = {"memory_after_load_mb": memory_mb()}
    timings = {"embed": [], "cluster": [], "faiss_and_text": []}

    def timed(key, fn, *args):
        start = time.perf_counter()
        out = fn(*args)
        timings[key].append(time.perf_counter() - start)
        return out

    # 1. Category precision@5 and MRR on natural questions
    precision, mrr = [], []
    for item in load("search_queries.json"):
        emb = timed("embed", model.embed, item["query"])
        timed("cluster", clusters.predict_cluster, emb)
        found = [item["category"] in r["categories"] for r in timed("faiss_and_text", store.search, emb)]
        precision.append(sum(found) / len(found))
        mrr.append(next((1 / (i + 1) for i, ok in enumerate(found) if ok), 0.0))
    report["search"] = {"queries": len(precision), "category_precision_at_5": round(float(np.mean(precision)), 4),
                        "category_mrr": round(float(np.mean(mrr)), 4)}

    # 2. Deep-text recall@5: is the post a sentence came from in the top 5?
    posts = load_posts()
    post_of = {name: p["doc_id"] for p in posts for name in p["source_files"]}
    hits = []
    for item in load("deep_text.json"):
        target = post_of[item["source_file"]]
        hits.append(any(r["doc_id"] == target for r in store.search(model.embed(item["query"]))))
    report["deep_text"] = {"queries": len(hits), "recall_at_5": round(float(np.mean(hits)), 4)}

    # 3. Cache pairs: hit rates per threshold, with and without the same-cluster rule
    rows = []
    for pair in load("cache_pairs.json"):
        a, b = model.embed(pair["a"]), model.embed(pair["b"])
        # a is cached first; b can find it if a's cluster is one that b checks
        rows.append((pair["same"], float(a[0] @ b[0]),
                     clusters.predict_cluster(a) in [c for c, _ in clusters.top_clusters(b, config.CACHE_CLUSTERS)]))
    same = [r for r in rows if r[0]]
    diff = [r for r in rows if not r[0]]
    table = []
    for t in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98):
        table.append({
            "threshold": t,
            "correct_hit_rate": round(float(np.mean([s >= t and c for _, s, c in same])), 3),
            "wrong_hit_rate": round(float(np.mean([s >= t and c for _, s, c in diff])), 3),
            "correct_hit_rate_ignoring_clusters": round(float(np.mean([s >= t for _, s, _ in same])), 3),
            "wrong_hit_rate_ignoring_clusters": round(float(np.mean([s >= t for _, s, _ in diff])), 3),
        })
    report["cache"] = {"same_pairs": len(same), "different_pairs": len(diff),
                       "same_pairs_in_different_clusters": round(float(np.mean([not c for _, _, c in same])), 3),
                       "thresholds": table}

    # 4. Clustering
    probs = np.load(config.PROBABILITIES)["probabilities"]
    ordered = np.sort(probs, axis=1)
    db = sqlite3.connect(config.DOCUMENTS_DB)
    rows = db.execute("SELECT category, dominant_cluster FROM documents WHERE indexed = 1").fetchall()
    db.close()
    report["clustering"] = {
        "mean_top_probability": round(float(ordered[:, -1].mean()), 4),
        "share_top_above_0_99": round(float((ordered[:, -1] > 0.99).mean()), 4),
        "share_second_cluster_0_20_or_more": round(float((ordered[:, -2] >= 0.20).mean()), 4),
        "nmi_vs_topic_folders": round(float(normalized_mutual_info_score(*zip(*rows))), 4),
    }

    # Would searching only the query's clusters lose results that full search finds?
    queries = [q["query"] for q in load("search_queries.json")]
    found = {1: [], 2: [], 3: []}
    for query in queries:
        emb = model.embed(query)
        top = [c for c, _ in clusters.top_clusters(emb)]
        for r in store.search(emb):
            for n in found:
                found[n].append(r["dominant_cluster"] in top[:n])
    report["cluster_routed_search"] = {
        f"share_of_full_results_kept_with_{n}_clusters": round(float(np.mean(v)), 4) for n, v in found.items()}

    second = [clusters.top_clusters(model.embed(q))[1][1] >= 0.20 for q in queries]
    report["clustering"]["share_queries_second_cluster_0_20_or_more"] = round(float(np.mean(second)), 4)

    # 5. Is anything longer than the model reads?
    tokenizer, limit = model.model.tokenizer, model.model.max_seq_length
    texts = [embed_text(c["subject"], c["text"]) for c in load_chunks()]
    lengths = [len(ids) for i in range(0, len(texts), 1000)
               for ids in tokenizer(texts[i:i + 1000], verbose=False)["input_ids"]]
    report["truncation"] = {"model_token_limit": limit, "pieces": len(lengths),
                            "share_pieces_cut": round(float(np.mean([n > limit for n in lengths])), 5),
                            "share_all_tokens_ignored": round(
                                sum(max(0, n - limit) for n in lengths) / sum(lengths), 5)}

    report["speed"] = {k: percentiles(v) for k, v in timings.items()}

    out = EVAL / "results" / f"{name}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
