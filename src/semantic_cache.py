import threading
from collections import OrderedDict, defaultdict

import numpy as np

from src import config


def normalise(query):
    """'How do rockets work?' and '  how do rockets   work ' are the same text."""
    return " ".join(query.lower().split()).rstrip("?.! ")


class SemanticCache:

    def __init__(self, similarity_threshold=config.SIMILARITY_THRESHOLD,
                 max_entries=config.CACHE_MAX_ENTRIES):

        # (normalised query, top_k, category) -> entry, least recently used first.
        # This gives an instant answer for repeated text, without the model.
        self.entries = OrderedDict()

        # Cluster-aware lookup: cluster id -> keys of the entries filed there.
        # A new query is compared only with entries in its leading clusters.
        self.by_cluster = defaultdict(set)

        # FastAPI serves requests on several threads, so every read or change
        # happens while holding this lock.
        self.lock = threading.Lock()

        # The boundary between "same question" and "different question".
        # Chosen with eval/cache_report.py: the lowest value that keeps wrong
        # matches at about 5 in 100 on the test pairs.
        self.similarity_threshold = similarity_threshold

        # Cap total entries so memory stays bounded on small hosts
        self.max_entries = max_entries


    def exact_lookup(self, query, top_k=config.TOP_K, category=None):
        """The entry saved for the same text and options, or None."""

        key = (normalise(query), top_k, category)

        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)

        return entry


    def lookup(self, query_embedding, cluster_ids, threshold=None, top_k=config.TOP_K, category=None):
        """cluster_ids: the clusters to search, most likely first (or a single id)."""

        if isinstance(cluster_ids, int):
            cluster_ids = [cluster_ids]

        effective_threshold = threshold if threshold is not None else self.similarity_threshold

        # Copy the candidates under the lock, then compare without blocking others.
        # A saved answer only fits a request with the same options.
        with self.lock:
            candidates = [
                (key, self.entries[key])
                for cluster_id in cluster_ids for key in self.by_cluster.get(cluster_id, ())
                if key[1] == top_k and key[2] == category
            ]

        if candidates:

            scores = np.vstack([entry["embedding"] for _, entry in candidates]) @ query_embedding[0]
            best = int(scores.argmax())

            if scores[best] >= effective_threshold:

                key, entry = candidates[best]

                with self.lock:
                    if key in self.entries:
                        self.entries.move_to_end(key)

                return {
                    "cache_hit": True,
                    "matched_query": entry["query"],
                    "similarity_score": float(scores[best]),
                    "result": entry["result"],
                    "results": entry["results"]
                }

        return {"cache_hit": False}


    def add_to_cache(self, query, query_embedding, result, results, cluster_id, top_k=config.TOP_K,
                     category=None, query_clusters=None):
        """Saves an answer, replacing any saved for the same text and options."""

        key = (normalise(query), top_k, category)

        with self.lock:

            self._remove(key)

            self.entries[key] = {
                "query": query,
                "embedding": query_embedding,
                "result": result,
                "results": results,
                "cluster": cluster_id,
                "query_clusters": query_clusters or []
            }
            self.by_cluster[cluster_id].add(key)

            # Drop the entries that have gone unused the longest
            while len(self.entries) > self.max_entries:
                self._remove(next(iter(self.entries)))


    def _remove(self, key):

        entry = self.entries.pop(key, None)

        if entry is not None:
            self.by_cluster[entry["cluster"]].discard(key)


    def stats(self):

        with self.lock:
            return {"total_entries": len(self.entries)}


    def clear(self):

        with self.lock:
            self.entries.clear()
            self.by_cluster.clear()
