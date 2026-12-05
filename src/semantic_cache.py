import threading
from collections import defaultdict

import numpy as np

from src import config


class SemanticCache:

    def __init__(self, similarity_threshold=config.SIMILARITY_THRESHOLD,
                 max_entries=config.CACHE_MAX_ENTRIES):

        # We structure the cache as a dictionary of lists grouped by cluster_id.
        # This "cluster-aware caching" restricts the search domain. Instead of 
        # doing an O(N) scan across all cached queries, we only search within the 
        # predicted semantic zone. This keeps lookup latency scaling flat.
        self.cache = defaultdict(list)

        # FastAPI serves requests on several threads, so every read or change of
        # the dictionary happens while holding this lock.
        self.lock = threading.Lock()

        # The core tunable parameter. This threshold determines the boundary between 
        # different concepts. We use 0.85 as a balanced sweet spot (as values too low
        # like 0.70 trigger false positives, while 0.95 acts almost like an exact string match).
        self.similarity_threshold = similarity_threshold

        # Cap total entries so memory stays bounded on small hosts (oldest evicted first).
        self.max_entries = max_entries


    def lookup(self, query_embedding, cluster_ids, threshold=None, top_k=config.TOP_K, category=None):
        """cluster_ids: the clusters to search, most likely first (or a single id)."""

        if isinstance(cluster_ids, int):
            cluster_ids = [cluster_ids]

        # Allow per-query threshold override from the API; fall back to the default
        effective_threshold = threshold if threshold is not None else self.similarity_threshold

        # Copy the list under the lock, then compare without blocking others
        with self.lock:
            # A saved answer only fits a request with the same options
            candidates = [
                e for cluster_id in cluster_ids for e in self.cache.get(cluster_id, [])
                if e["top_k"] == top_k and e["category"] == category
            ]

        best_match = None
        best_score = -1

        for entry in candidates:

            score = float(np.dot(query_embedding, entry["embedding"].T)[0][0])

            if score > best_score:
                best_score = score
                best_match = entry

        if best_score >= effective_threshold:

            return {
                "cache_hit": True,
                "matched_query": best_match["query"],
                "similarity_score": float(best_score),
                "result": best_match.get("result"),
                "results": best_match.get("results", []),
                "dominant_cluster": int(cluster_ids[0])
            }

        return {"cache_hit": False}


    def add_to_cache(self, query, query_embedding, result, results, cluster_id, top_k=config.TOP_K,
                     category=None):

        with self.lock:

            for entry in self.cache.get(cluster_id, []):
                if entry["query"] == query and entry["top_k"] == top_k and entry["category"] == category:
                    return

            entry = {
                "query": query,
                "embedding": query_embedding,
                "result": result,
                "results": results,
                "top_k": top_k,
                "category": category
            }

            self.cache[cluster_id].append(entry)

            self._evict_if_needed()


    def _evict_if_needed(self):

        total = sum(len(v) for v in self.cache.values())

        while total > self.max_entries:
            # Drop the first entry of the largest bucket (approximate FIFO)
            biggest = max(self.cache, key=lambda k: len(self.cache[k]))
            self.cache[biggest].pop(0)
            total -= 1


    def stats(self):

        with self.lock:
            total_entries = sum(len(v) for v in self.cache.values())

        return {
            "total_entries": total_entries
        }


    def clear(self):

        with self.lock:
            self.cache.clear()