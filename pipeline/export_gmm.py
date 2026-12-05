"""Saves the GMM as plain arrays in data/embeddings/gmm_params.npz.

    python -m pipeline.export_gmm          # convert the existing gmm_model.pkl
    python -m pipeline.export_gmm --fit    # train again from document_embeddings.npy

Run  python -m pipeline.write_manifest  afterwards.
"""
import argparse
import pickle

import numpy as np
from sklearn.mixture import GaussianMixture

from src import config

EMBEDDINGS = config.DATA / "embeddings" / "document_embeddings.npy"
PICKLE = config.DATA / "embeddings" / "gmm_model.pkl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true")

    if parser.parse_args().fit:
        gmm = GaussianMixture(n_components=20, covariance_type="diag", random_state=42)
        gmm.fit(np.load(EMBEDDINGS))
    else:
        # Only ever unpickle a file you created yourself.
        with open(PICKLE, "rb") as f:
            gmm = pickle.load(f)

    np.savez(config.GMM_PARAMS, weights=gmm.weights_, means=gmm.means_, covariances=gmm.covariances_)
    print("Saved", config.GMM_PARAMS)


if __name__ == "__main__":
    main()
