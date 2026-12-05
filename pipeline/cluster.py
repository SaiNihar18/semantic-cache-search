"""Step 4: piece embeddings -> GMM parameters and cluster probabilities per post."""
import numpy as np
from sklearn.mixture import GaussianMixture

from pipeline.chunk import load_chunks
from src import config

N_CLUSTERS = 20


def post_vectors(embeddings, doc_of_chunk):
    """One vector per post: the normalised average of its pieces, in post order."""
    doc_ids, rows = np.unique(doc_of_chunk, return_inverse=True)
    totals = np.zeros((len(doc_ids), embeddings.shape[1]), dtype=np.float32)
    np.add.at(totals, rows, embeddings)
    return doc_ids, totals / np.linalg.norm(totals, axis=1, keepdims=True)


def main():
    embeddings = np.load(config.EMBEDDINGS)
    doc_ids, vectors = post_vectors(embeddings, [c["doc_id"] for c in load_chunks()])
    gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type="diag", random_state=42)
    gmm.fit(vectors)
    config.APP.mkdir(parents=True, exist_ok=True)
    np.savez(config.GMM_PARAMS, weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_)
    np.savez(config.PROBABILITIES, doc_ids=doc_ids, probabilities=gmm.predict_proba(vectors))
    print(f"Fitted {N_CLUSTERS} clusters on {len(doc_ids)} posts (converged: {gmm.converged_})")


if __name__ == "__main__":
    main()
