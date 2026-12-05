import numpy as np

from src import config
from src.data_check import require_files


class ClusterPredictor:
    """Applies a pre-trained diagonal-covariance Gaussian Mixture Model.

    GMM is used instead of KMeans because a document can span several topics,
    so each cluster gets a probability rather than a hard yes or no.

    The model is stored as plain arrays (not a pickle), so it does not depend on
    the scikit-learn version that trained it. It is never trained at startup:
    free hosting does not have the memory for that.
    """

    def __init__(self, path=config.GMM_PARAMS):

        require_files([path])

        with np.load(path) as params:
            self.means = params["means"].astype(np.float64)
            variances = params["covariances"].astype(np.float64)
            weights = params["weights"].astype(np.float64)

        self.precisions = 1.0 / variances
        # The part of each cluster's log-probability that does not depend on the input
        self.log_constant = np.log(weights) - 0.5 * (
            self.dimension * np.log(2 * np.pi) + np.log(variances).sum(axis=1)
        )

    @property
    def dimension(self):
        return self.means.shape[1]

    @property
    def n_clusters(self):
        return self.means.shape[0]

    def predict_proba(self, embeddings):

        x = np.asarray(embeddings, dtype=np.float64)
        distance = np.stack(
            [((x - mean) ** 2 * precision).sum(axis=1)
             for mean, precision in zip(self.means, self.precisions)],
            axis=1,
        )
        log_prob = self.log_constant - 0.5 * distance
        # Subtract the row maximum before exp() to avoid overflow
        log_prob -= log_prob.max(axis=1, keepdims=True)
        probs = np.exp(log_prob)

        return probs / probs.sum(axis=1, keepdims=True)

    def predict_cluster(self, query_embedding):

        return int(self.predict_proba(query_embedding)[0].argmax())
