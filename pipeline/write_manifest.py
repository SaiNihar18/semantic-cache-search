"""Records which data files belong together. Run after rebuilding any of them.

    python -m pipeline.write_manifest
"""
import json
from datetime import date

import faiss
import numpy as np
import pandas as pd

from src import config
from src.data_check import checksum, data_files


def main():
    index = faiss.read_index(str(config.FAISS_INDEX))
    documents = len(pd.read_csv(config.DOCUMENTS_CSV, usecols=["doc_id"]))
    with np.load(config.GMM_PARAMS) as params:
        gmm_dim = params["means"].shape[1]

    if documents != index.ntotal or gmm_dim != index.d:
        raise SystemExit(f"Refusing to write: CSV {documents} rows, index {index.ntotal} x {index.d}, GMM {gmm_dim}")

    manifest = {
        "model": config.MODEL_NAME,
        "documents": documents,
        "dimension": index.d,
        "created": date.today().isoformat(),
        "checksums": {p.name: checksum(p) for p in data_files()},
    }
    config.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved", config.MANIFEST)


if __name__ == "__main__":
    main()
