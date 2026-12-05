"""Tries dimension counts, blob shapes and cluster counts for the GMM.

    python eval/choose_clusters.py

Needs data/build/ (run  python -m pipeline.build  first). Results are saved after
every fit to eval/results/clusters.json, so an interrupted run continues.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.chunk import load_chunks
from pipeline.cluster import post_vectors
from pipeline.prepare import load_posts
from src import config

OUT = ROOT / "eval" / "results" / "clusters.json"
DIMENSIONS = (10, 20, 50)
SHAPES = ("diag", "full")
COUNTS = (5, 10, 15, 20, 25, 30, 40, 50, 60)


def measure(x, labels, k, shape, seed):
    gmm = GaussianMixture(n_components=k, covariance_type=shape, random_state=seed, max_iter=200)
    gmm.fit(x)
    p = gmm.predict_proba(x)
    ordered = np.sort(p, axis=1)
    sizes = np.bincount(p.argmax(axis=1), minlength=k)
    return {
        "bic": round(float(gmm.bic(x))),
        "nmi": round(float(normalized_mutual_info_score(labels, p.argmax(axis=1))), 4),
        "mean_top_probability": round(float(ordered[:, -1].mean()), 4),
        "share_second_0_20": round(float((ordered[:, -2] >= 0.20).mean()), 4),
        "smallest": int(sizes.min()), "largest": int(sizes.max()),
        "converged": bool(gmm.converged_),
    }


def main():
    doc_ids, vectors = post_vectors(np.load(config.EMBEDDINGS), [c["doc_id"] for c in load_chunks()])
    category = {p["doc_id"]: p["category"] for p in load_posts()}
    labels = [category[int(d)] for d in doc_ids]
    results = json.loads(OUT.read_text()) if OUT.exists() else {}

    for dims in DIMENSIONS:
        x = PCA(n_components=dims, random_state=42).fit_transform(vectors).astype(np.float64)
        for shape in SHAPES:
            for k in COUNTS:
                key = f"pca{dims}-{shape}-k{k}"
                if key in results:
                    continue
                start = time.time()
                results[key] = measure(x, labels, k, shape, seed=42)
                OUT.write_text(json.dumps(results, indent=1))
                print(key, results[key], f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()


def stability(seeds=(42, 0, 1, 2, 3), counts=(10, 15, 20, 25, 30)):
    """Repeats the best settings with different random starts.

        python -c "from eval.choose_clusters import stability; stability()"
    """
    _, vectors = post_vectors(np.load(config.EMBEDDINGS), [c["doc_id"] for c in load_chunks()])
    report = {}
    for dims in (10, 20):
        pca = PCA(n_components=dims, random_state=42)
        x = pca.fit_transform(vectors).astype(np.float64)
        best_counts, labels_at_20 = [], []
        bic = {k: [] for k in counts}
        for seed in seeds:
            for k in counts:
                gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=seed, max_iter=200).fit(x)
                bic[k].append(gmm.bic(x))
                if k == 20:
                    labels_at_20.append(gmm.predict(x))
            best_counts.append(min(counts, key=lambda k: bic[k][-1]))
        agreement = [normalized_mutual_info_score(a, b)
                     for i, a in enumerate(labels_at_20) for b in labels_at_20[i + 1:]]
        report[f"pca{dims}-full"] = {
            "variance_kept": round(float(pca.explained_variance_ratio_.sum()), 3),
            "best_count_per_seed": best_counts,
            "mean_bic": {k: round(float(np.mean(v))) for k, v in bic.items()},
            "agreement_between_seeds_k20": round(float(np.mean(agreement)), 3),
        }
        print(f"pca{dims}-full", report[f"pca{dims}-full"], flush=True)
    (ROOT / "eval" / "results" / "cluster_stability.json").write_text(json.dumps(report, indent=1))
