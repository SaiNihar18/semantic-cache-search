"""Hit, miss and timing counts for /cache/stats."""
import threading
from collections import deque

import numpy as np


class Metrics:

    def __init__(self, keep=500):
        self.lock = threading.Lock()
        self.keep = keep
        self.reset()

    def reset(self):
        with self.lock:
            self.counts = {"hit": 0, "exact_hit": 0, "miss": 0, "reported_wrong_hit": 0}
            self.times = {kind: deque(maxlen=self.keep) for kind in ("hit", "miss")}

    def record(self, kind, total_ms, exact=False):
        with self.lock:
            self.counts[kind] += 1
            self.counts["exact_hit"] += exact
            self.times[kind].append(total_ms)

    def report_wrong_hit(self):
        with self.lock:
            self.counts["reported_wrong_hit"] += 1

    def snapshot(self):
        with self.lock:
            counts = dict(self.counts)
            times = {kind: list(values) for kind, values in self.times.items()}

        total = counts["hit"] + counts["miss"]

        return {
            "hit_count": counts["hit"],
            "miss_count": counts["miss"],
            "hit_rate": counts["hit"] / total if total else 0,
            "exact_hit_count": counts["exact_hit"],
            "reported_wrong_hits": counts["reported_wrong_hit"],
            "server_ms": {
                kind: {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2)}
                if v else None
                for kind, v in times.items()
            }
        }
