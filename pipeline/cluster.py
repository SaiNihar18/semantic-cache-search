"""Step 3: embeddings -> GMM parameters and cluster probabilities."""
import numpy as np
from sklearn.mixture import GaussianMixture

from src import config

N_CLUSTERS = 20


def main():
    embeddings = np.load(config.EMBEDDINGS)
    gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type="diag", random_state=42)
    gmm.fit(embeddings)
    config.APP.mkdir(parents=True, exist_ok=True)
    np.savez(config.GMM_PARAMS, weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_)
    np.save(config.PROBABILITIES, gmm.predict_proba(embeddings))
    print(f"Fitted {N_CLUSTERS} clusters (converged: {gmm.converged_}, iterations: {gmm.n_iter_})")


if __name__ == "__main__":
    main()
