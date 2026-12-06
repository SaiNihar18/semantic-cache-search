from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.semantic_cache import SemanticCache


def vec(*values):
    v = np.array([values], dtype="float32")
    return v / np.linalg.norm(v)


def add(cache, query, embedding, cluster=0):
    cache.add_to_cache(query, embedding, "text", [], cluster)


def test_hit_miss_and_threshold():
    cache = SemanticCache(similarity_threshold=0.85)
    add(cache, "a", vec(1, 0))
    close, far = vec(1, 0.3), vec(0, 1)
    assert cache.lookup(close, 0)["matched_query"] == "a"
    assert not cache.lookup(far, 0)["cache_hit"]
    assert not cache.lookup(close, 0, threshold=0.98)["cache_hit"]
    assert not cache.lookup(close, 1)["cache_hit"]  # other cluster


def test_no_duplicates_and_size_limit():
    cache = SemanticCache(max_entries=3)
    add(cache, "a", vec(1, 0))
    add(cache, "a", vec(1, 0))
    assert cache.stats()["total_entries"] == 1
    for i in range(10):
        add(cache, f"q{i}", vec(1, i))
    assert cache.stats()["total_entries"] == 3


def test_many_threads_at_once():
    cache = SemanticCache(max_entries=100)

    def work(i):
        add(cache, f"q{i}", vec(1, i), cluster=i % 4)
        cache.lookup(vec(1, i), i % 4)
        cache.stats()

    with ThreadPoolExecutor(max_workers=50) as pool:
        list(pool.map(work, range(2000)))
    assert cache.stats()["total_entries"] == 100


def test_a_saved_answer_only_serves_the_same_number_of_results():
    cache = SemanticCache()
    cache.add_to_cache("a", vec(1, 0), "text", [1], 0, top_k=5)
    assert cache.lookup(vec(1, 0), 0, top_k=5)["cache_hit"]
    assert not cache.lookup(vec(1, 0), 0, top_k=10)["cache_hit"]
    cache.add_to_cache("a", vec(1, 0), "text", [1], 0, top_k=10)
    assert cache.stats()["total_entries"] == 2


def test_lookup_checks_every_given_cluster():
    cache = SemanticCache()
    add(cache, "a", vec(1, 0), cluster=3)
    assert not cache.lookup(vec(1, 0), [1])["cache_hit"]
    assert cache.lookup(vec(1, 0), [1, 3])["matched_query"] == "a"


def test_least_recently_used_is_dropped_first():
    cache = SemanticCache(max_entries=2)
    add(cache, "popular", vec(1, 0), cluster=1)
    add(cache, "other", vec(0, 1), cluster=2)
    assert cache.lookup(vec(1, 0), 1)["cache_hit"]  # using it keeps it
    add(cache, "newest", vec(1, 1), cluster=3)
    assert cache.exact_lookup("popular") and cache.exact_lookup("newest")
    assert cache.exact_lookup("other") is None
    assert not cache.lookup(vec(0, 1), 2)["cache_hit"]


def test_exact_lookup_ignores_case_spaces_and_end_punctuation():
    cache = SemanticCache()
    add(cache, "How do rockets work?", vec(1, 0))
    assert cache.exact_lookup(" how do  ROCKETS work ")["query"] == "How do rockets work?"
    assert cache.exact_lookup("how do rockets land") is None
    assert cache.exact_lookup("how do rockets work", top_k=10) is None

