"""Compares cache lookup rules and thresholds on the test pairs, and draws a chart.

    python eval/cache_report.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config
from src.clustering import ClusterPredictor
from src.embedding_model import EmbeddingModel

RESULTS = ROOT / "eval" / "results"
def covering(top, mass=0.9):
    """Leading clusters until `mass` probability is covered (the rule tried earlier)."""
    chosen, total = [], 0.0
    for cluster, probability in top:
        chosen.append(cluster)
        total += probability
        if total >= mass:
            break
    return chosen


RULES = {
    "top cluster only": lambda top: [top[0][0]],
    "clusters covering 90%": covering,
    "top 3 clusters": lambda top: [c for c, _ in top[:3]],
    "all clusters": lambda top: None,
}


def main():
    pairs = json.loads((ROOT / "eval" / "cache_pairs.json").read_text(encoding="utf-8"))
    model, clusters = EmbeddingModel(), ClusterPredictor()
    rows = []
    for pair in pairs:
        a, b = model.embed(pair["a"]), model.embed(pair["b"])
        # a is cached under its top cluster; b searches according to the rule
        rows.append((pair["same"], float(a[0] @ b[0]), clusters.predict_cluster(a), clusters.top_clusters(b)))

    def rates(rule, threshold):
        out = []
        for same in (True, False):
            found = [score >= threshold and (rule(top) is None or home in rule(top))
                     for s, score, home, top in rows if s == same]
            out.append(round(float(np.mean(found)), 3))
        return out

    thresholds = [round(float(t), 2) for t in np.arange(0.70, 0.981, 0.01)]
    report = {name: {str(t): rates(rule, t) for t in thresholds} for name, rule in RULES.items()}
    (RESULTS / "cache_rules.json").write_text(json.dumps(report), encoding="utf-8")

    print("threshold | [reworded hit, different wrongly hit]")
    for t in (0.80, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.90):
        print(t, {name: report[name][str(t)] for name in RULES})

    used = report["top 3 clusters"]
    plt.figure(figsize=(8, 4.5))
    plt.plot(thresholds, [used[str(t)][0] * 100 for t in thresholds], label="Reworded question found (good)")
    plt.plot(thresholds, [used[str(t)][1] * 100 for t in thresholds], label="Different question wrongly matched (bad)")
    plt.axvline(config.SIMILARITY_THRESHOLD, color="grey", linestyle="--", linewidth=1)
    plt.xlabel("Similarity threshold")
    plt.ylabel("Out of 100 pairs")
    plt.title("Choosing the cache threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "cache_threshold.png", dpi=120)


if __name__ == "__main__":
    main()
