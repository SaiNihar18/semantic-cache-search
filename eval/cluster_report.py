"""Draws the BIC chart and the cluster-by-topic heatmap.

    python eval/cluster_report.py
"""
import json
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config

RESULTS = ROOT / "eval" / "results"


def bic_chart():
    results = json.loads((RESULTS / "clusters.json").read_text())
    counts = sorted({int(k.rsplit("k", 1)[1]) for k in results})
    plt.figure(figsize=(8, 4.5))
    for shape, label in (("full", "full covariance (used)"), ("diag", "diagonal covariance")):
        plt.plot(counts, [results[f"pca20-{shape}-k{k}"]["bic"] for k in counts], marker="o", label=label)
    plt.axvline(20, color="grey", linestyle="--", linewidth=1)
    plt.xlabel("Number of clusters")
    plt.ylabel("BIC (lower is better)")
    plt.title("Choosing the number of clusters (PCA to 20 dimensions)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "bic.png", dpi=120)
    plt.close()


def heatmap():
    db = sqlite3.connect(config.DOCUMENTS_DB)
    rows = db.execute("SELECT dominant_cluster, category FROM documents WHERE indexed = 1").fetchall()
    names = {c: ", ".join(json.loads(w)[:3]) for c, w in db.execute("SELECT cluster_id, words FROM clusters")}
    db.close()
    categories = sorted({c for _, c in rows})
    table = np.zeros((len(names), len(categories)))
    for cluster, category in rows:
        table[cluster, categories.index(category)] += 1
    table /= table.sum(axis=1, keepdims=True)

    plt.figure(figsize=(11, 8))
    plt.imshow(table, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(categories)), categories, rotation=60, ha="right", fontsize=8)
    plt.yticks(range(len(names)), [f"{c}: {names[c]}" for c in range(len(names))], fontsize=8)
    plt.colorbar(label="Share of the cluster's posts")
    plt.title("What each cluster contains")
    plt.tight_layout()
    plt.savefig(RESULTS / "clusters_by_topic.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    bic_chart()
    heatmap()
    print("Saved eval/results/bic.png and clusters_by_topic.png")
