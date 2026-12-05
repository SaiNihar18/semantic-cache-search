"""API behaviour with small fake components (no model or data needed)."""
import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.rate_limit import RateLimiter

DOC = {"doc_id": 7, "category": "sci.space", "categories": ["sci.space"], "subject": "Rockets",
       "text": "rocket text", "dominant_cluster": 2}


class FakeModel:
    def embed(self, text):
        return np.array([[1.0, 0.0]], dtype="float32")


class FakeStore:
    indexed_count = 1
    chunk_count = 1
    index = SimpleNamespace(ntotal=1, d=2)

    categories = ["sci.space", "rec.autos"]
    clusters = {2: {"cluster": 2, "label": "space"}}

    def label(self, cluster):
        return "space"

    def search(self, embedding, top_k, category=None):
        return [{**DOC, "similarity_score": 0.9}] * top_k

    def get(self, doc_id):
        return DOC if doc_id == 7 else None


class FakeClusters:
    dimension = 2
    n_clusters = 3

    def top_clusters(self, embedding, limit=3):
        return [(2, 0.7), (1, 0.3)]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("src.embedding_model.EmbeddingModel", FakeModel)
    monkeypatch.setattr("src.vector_store.VectorStore", FakeStore)
    monkeypatch.setattr("src.clustering.ClusterPredictor", FakeClusters)
    monkeypatch.setattr("src.data_check.verify", lambda **kwargs: None)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("RATE_LIMIT_TOTAL_PER_MINUTE", "0")
    sys.modules.pop("api.main", None)
    yield TestClient(importlib.import_module("api.main").app)
    sys.modules.pop("api.main", None)


def test_miss_then_hit(client):
    assert client.post("/query", json={"query": "rockets"}).json()["cache_hit"] is False
    assert client.post("/query", json={"query": "rockets"}).json()["cache_hit"] is True
    stats = client.get("/cache/stats").json()
    assert (stats["hit_count"], stats["miss_count"]) == (1, 1)


def test_number_of_results_is_part_of_the_cache_match(client):
    def ask(k):
        return client.post("/query", json={"query": "rockets", "top_k": k}).json()

    assert len(ask(5)["results"]) == 5
    more = ask(10)
    assert more["cache_hit"] is False and len(more["results"]) == 10
    assert ask(5)["cache_hit"] is True and len(ask(5)["results"]) == 5
    assert client.post("/query", json={"query": "rockets", "top_k": 21}).status_code == 422


def test_too_many_searches_are_refused(client, monkeypatch):
    import api.main

    monkeypatch.setattr(api.main, "limiter", RateLimiter(per_visitor=2, total=0))

    def ask(address):
        return client.post("/query", json={"query": "rockets"}, headers={"X-Forwarded-For": address}).status_code

    assert [ask("1.1.1.1") for _ in range(3)] == [200, 200, 429]
    assert ask("2.2.2.2") == 200


def test_rate_limit_resets_and_has_a_total():
    now = [0.0]
    limiter = RateLimiter(per_visitor=5, total=2, clock=lambda: now[0])
    assert [limiter.allow(v) for v in "abc"] == [True, True, False]
    now[0] = 61
    assert limiter.allow("c")


def test_repeated_text_skips_the_model(client):
    first = client.post("/query", json={"query": "How do rockets work?"}).json()
    again = client.post("/query", json={"query": "  how do rockets   work "}).json()
    assert (first["cache_hit"], first["exact_match"]) == (False, False)
    assert (again["cache_hit"], again["exact_match"]) == (True, True)
    assert "embed" in first["timings_ms"] and "embed" not in again["timings_ms"]
    assert again["query_clusters"] == first["query_clusters"]


def test_rejecting_a_cached_answer_searches_afresh(client):
    client.post("/query", json={"query": "rockets"})
    fresh = client.post("/query", json={"query": "rockets", "use_cache": False, "rejected_match": "x"}).json()
    assert fresh["cache_hit"] is False and "search" in fresh["timings_ms"]
    stats = client.get("/cache/stats").json()
    assert (stats["total_entries"], stats["reported_wrong_hits"]) == (1, 1)


def test_stats_include_server_timings(client):
    assert client.get("/cache/stats").json()["server_ms"] == {"hit": None, "miss": None}
    client.post("/query", json={"query": "rockets"})
    client.post("/query", json={"query": "rockets"})
    stats = client.get("/cache/stats").json()
    assert stats["exact_hit_count"] == 1
    assert stats["server_ms"]["hit"]["p50"] >= 0 and stats["server_ms"]["miss"]["p95"] >= 0


def test_topic_filter_and_query_clusters(client):
    def ask(**extra):
        return client.post("/query", json={"query": "rockets", **extra})

    assert ask().json()["query_clusters"][0] == {"cluster": 2, "probability": 0.7, "label": "space"}
    assert ask(category="rec.autos").json()["cache_hit"] is False  # not answered by the unfiltered entry
    assert ask(category="rec.autos").json()["cache_hit"] is True
    assert ask(category="no.such.group").status_code == 422
    assert client.get("/clusters").json() == [{"cluster": 2, "label": "space"}]


def test_bad_input_and_unknown_document(client):
    assert client.post("/query", json={"query": "   "}).status_code == 422
    assert client.get("/document/7").json()["text"] == "rocket text"
    assert client.get("/document/999").status_code == 404


def test_health(client):
    assert client.get("/health").json()["documents"] == 1


def test_clearing_is_disabled_without_a_server_token(client):
    assert client.delete("/cache").status_code == 403


def test_clearing_needs_the_right_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    client.post("/query", json={"query": "rockets"})
    assert client.delete("/cache").status_code == 401
    assert client.delete("/cache", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.get("/cache/stats").json()["total_entries"] == 1
    assert client.delete("/cache", headers={"X-Admin-Token": "secret"}).status_code == 200
    assert client.get("/cache/stats").json()["total_entries"] == 0


def test_counts_stay_correct_with_simultaneous_requests(client):
    with ThreadPoolExecutor(max_workers=50) as pool:
        codes = list(pool.map(lambda i: client.post("/query", json={"query": "rockets"}).status_code, range(300)))
    stats = client.get("/cache/stats").json()
    assert set(codes) == {200}
    assert stats["hit_count"] + stats["miss_count"] == 300
