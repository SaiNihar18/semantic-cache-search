import numpy as np

from src import config
from src.data_check import require_files


class ClusterPredictor:
    """Applies a pre-trained PCA + Gaussian Mixture Model.

    GMM is used instead of KMeans because a document can span several topics,
    so each cluster gets a probability rather than a hard yes or no. PCA first
    reduces the embedding to a few dimensions, which keeps those probabilities
    from collapsing to 0 or 1.

    The model is stored as plain arrays (not a pickle), so it does not depend on
    the scikit-learn version that trained it. It is never trained at startup:
    free hosting does not have the memory for that.
    """

    def __init__(self, path=config.GMM_PARAMS):

        require_files([path])

        with np.load(path) as params:
            self.pca_mean = params["pca_mean"].astype(np.float64)
            self.components = params["pca_components"].astype(np.float64)
            self.means = params["means"].astype(np.float64)
            covariances = params["covariances"].astype(np.float64)
            weights = params["weights"].astype(np.float64)

        # covariance = L L^T, so the distance to a cluster is |L^-1 (x - mean)|^2
        lower = np.linalg.cholesky(covariances)
        self.whiteners = np.linalg.inv(lower)
        log_det = 2 * np.log(np.diagonal(lower, axis1=1, axis2=2)).sum(axis=1)
        # The part of each cluster's log-probability that does not depend on the input
        self.log_constant = np.log(weights) - 0.5 * (self.means.shape[1] * np.log(2 * np.pi) + log_det)

    @property
    def dimension(self):
        """Size of the embeddings this model accepts."""
        return self.components.shape[1]

    @property
    def n_clusters(self):
        return self.means.shape[0]

    def predict_proba(self, embeddings):

        x = (np.asarray(embeddings, dtype=np.float64) - self.pca_mean) @ self.components.T
        distance = np.stack(
            [(((x - mean) @ whitener.T) ** 2).sum(axis=1)
             for mean, whitener in zip(self.means, self.whiteners)],
            axis=1,
        )
        log_prob = self.log_constant - 0.5 * distance
        # Subtract the row maximum before exp() to avoid overflow
        log_prob -= log_prob.max(axis=1, keepdims=True)
        probs = np.exp(log_prob)

        return probs / probs.sum(axis=1, keepdims=True)

    def predict_cluster(self, query_embedding):

        return self.top_clusters(query_embedding)[0][0]

    def top_clusters(self, query_embedding, limit=3):
        """[(cluster, probability)] for the most likely clusters, best first."""

        probs = self.predict_proba(query_embedding)[0]

        return [(int(c), float(probs[c])) for c in probs.argsort()[::-1][:limit]]


def covering_clusters(top, mass=config.CACHE_CLUSTER_MASS):
    """The leading clusters that together hold most of the probability."""

    chosen, total = [], 0.0

    for cluster, probability in top:
        chosen.append(cluster)
        total += probability
        if total >= mass:
            break

    return chosen
