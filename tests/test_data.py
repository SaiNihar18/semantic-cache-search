"""Checks the real data files and the GMM calculation."""
import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

from src import config, data_check
from src.clustering import ClusterPredictor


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


def verify_real(documents=19955):
    data_check.verify(documents=documents, index_size=19955, index_dim=384, gmm_dim=384)


def test_committed_data_matches_manifest():
    verify_real()


def test_wrong_count_is_rejected():
    with pytest.raises(data_check.DataMismatchError, match="counts differ"):
        verify_real(documents=10)


def test_changed_file_is_rejected(tmp_path, monkeypatch):
    changed = tmp_path / config.DOCUMENTS_CSV.name
    changed.write_bytes(b"doc_id\n1\n")
    monkeypatch.setattr(config, "DOCUMENTS_CSV", changed)
    with pytest.raises(data_check.DataMismatchError, match="changed since"):
        verify_real()


def test_line_endings_do_not_matter(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x\ny\n")
    b.write_bytes(b"x\r\ny\r\n")
    assert data_check.checksum(a) == data_check.checksum(b)
