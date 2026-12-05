"""Checks the real data files and the GMM calculation."""
import json

import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

from src import config, data_check
from src.clustering import ClusterPredictor
from src.vector_store import VectorStore


def test_gmm_matches_scikit_learn(tmp_path):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(c, 1.0, size=(200, 5)) for c in (-2, 0, 2)])
    gmm = GaussianMixture(n_components=3, covariance_type="diag", random_state=0).fit(x)
    path = tmp_path / "gmm.npz"
    np.savez(path, weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_)
    assert np.allclose(ClusterPredictor(path).predict_proba(x), gmm.predict_proba(x))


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
