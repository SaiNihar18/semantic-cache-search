"""Step 4: piece embeddings -> PCA + GMM parameters and cluster probabilities per post.

The settings were chosen with eval/choose_clusters.py:
- 384 dimensions make a GMM almost certain about every post, so PCA reduces
  them to 20 first;
- with full covariance, BIC has its lowest point at 20 clusters.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from pipeline.chunk import load_chunks
from src import config

N_DIMENSIONS = 20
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
    pca = PCA(n_components=N_DIMENSIONS, random_state=42)
    reduced = pca.fit_transform(vectors).astype(np.float64)
    gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type="full", random_state=42, max_iter=200)
    gmm.fit(reduced)
    config.APP.mkdir(parents=True, exist_ok=True)
    np.savez(config.GMM_PARAMS, pca_mean=pca.mean_, pca_components=pca.components_,
             weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_)
    np.savez(config.PROBABILITIES, doc_ids=doc_ids, probabilities=gmm.predict_proba(reduced))
    print(f"Fitted {N_CLUSTERS} clusters on {len(doc_ids)} posts in {N_DIMENSIONS} dimensions "
          f"(converged: {gmm.converged_})")


if __name__ == "__main__":
    main()
