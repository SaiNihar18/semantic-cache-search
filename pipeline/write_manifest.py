"""Step 6: records which data files belong together.

    python -m pipeline.write_manifest
"""
import json
import sqlite3
from datetime import date

import faiss
import numpy as np

from src import config
from src.data_check import checksum, data_files


def main():
    index = faiss.read_index(str(config.FAISS_INDEX))
    db = sqlite3.connect(config.DOCUMENTS_DB)
    total, indexed = db.execute("SELECT COUNT(*), SUM(indexed) FROM documents").fetchone()
    chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    db.close()
    with np.load(config.GMM_PARAMS) as params:
        gmm_dim = params["pca_components"].shape[1]

    if chunks != index.ntotal or gmm_dim != index.d:
        raise SystemExit(f"Refusing to write: database {chunks} pieces, "
                         f"index {index.ntotal} x {index.d}, GMM {gmm_dim}")

    manifest = {
        "model": config.MODEL_NAME,
        "documents": indexed,
        "documents_total": total,
        "chunks": chunks,
        "dimension": index.d,
        "created": date.today().isoformat(),
        "checksums": {p.name: checksum(p) for p in data_files()},
    }
    config.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved", config.MANIFEST)


if __name__ == "__main__":
    main()
