"""Checks the real data files and the GMM calculation."""
import json

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from src import config, data_check
from src.clustering import ClusterPredictor, covering_clusters
from src.vector_store import VectorStore


def test_gmm_matches_scikit_learn(tmp_path):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(c, 1.0, size=(200, 8)) for c in (-1, 0, 1)])
    pca = PCA(n_components=4, random_state=0).fit(x)
    reduced = pca.transform(x)
    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=0).fit(reduced)
    path = tmp_path / "gmm.npz"
    np.savez(path, pca_mean=pca.mean_, pca_components=pca.components_,
             weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_)
    predictor = ClusterPredictor(path)
    assert predictor.dimension == 8
    assert np.allclose(predictor.predict_proba(x), gmm.predict_proba(reduced))


def test_covering_clusters_stops_when_enough_probability():
    assert covering_clusters([(4, 0.95), (1, 0.04)]) == [4]
    assert covering_clusters([(4, 0.6), (1, 0.35), (2, 0.05)]) == [4, 1]


def test_missing_gmm_file_is_reported(tmp_path):
    with pytest.raises(data_check.DataMismatchError, match="Missing"):
        ClusterPredictor(tmp_path / "nothing.npz")


MANIFEST = json.loads(config.MANIFEST.read_text(encoding="utf-8"))


def verify_real(documents=MANIFEST["documents"]):
    data_check.verify(documents=documents, chunks=MANIFEST["chunks"], index_size=MANIFEST["chunks"],
                      index_dim=384, gmm_dim=384)


def test_committed_data_matches_manifest():
    verify_real()


def test_wrong_count_is_rejected():
    with pytest.raises(data_check.DataMismatchError, match="counts differ"):
        verify_real(documents=10)


def test_changed_file_is_rejected(tmp_path, monkeypatch):
    changed = tmp_path / config.DOCUMENTS_DB.name
    changed.write_bytes(b"something else")
    monkeypatch.setattr(config, "DOCUMENTS_DB", changed)
    with pytest.raises(data_check.DataMismatchError, match="changed since"):
        verify_real()


def test_every_search_result_has_a_readable_article():
    store = VectorStore()
    query = np.ones((1, 384), dtype="float32") / np.sqrt(384)
    results = store.search(query)
    assert len(results) == 5
    assert len({r["doc_id"] for r in store.search(query, 20)}) == 20  # posts, not repeated pieces
    for r in results:
        article = store.get(r["doc_id"])
        assert article["text"] and article["subject"] == r["subject"]
        assert article["cluster_probabilities"][0]["cluster"] == r["dominant_cluster"]
    assert store.get(-5) is None


def test_topic_filter_and_cluster_names():
    store = VectorStore()
    query = np.ones((1, 384), dtype="float32") / np.sqrt(384)
    results = store.search(query, 5, "sci.space")
    assert len(results) == 5 and all("sci.space" in r["categories"] for r in results)
    assert len(store.categories) == 20
    assert all(len(c["words"]) == 5 and c["size"] > 0 for c in store.clusters.values())
