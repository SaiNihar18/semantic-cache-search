"""Checks at startup that the data files exist and belong together.

FAISS returns row numbers that are looked up in the CSV, so files built at
different times would silently return the wrong text.
"""
import hashlib
import json
from pathlib import Path

from src import config


class DataMismatchError(RuntimeError):
    pass


def checksum(path: Path) -> str:
    data = Path(path).read_bytes()
    if Path(path).suffix == ".csv":
        # Git converts line endings between Windows and Linux; ignore that.
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def data_files():
    return [config.FAISS_INDEX, config.DOCUMENTS_CSV, config.GMM_PARAMS]


def require_files(paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise DataMismatchError(f"Missing data file(s): {', '.join(missing)}")


def verify(documents: int, index_size: int, index_dim: int, gmm_dim: int):
    require_files([config.MANIFEST, *data_files()])
    manifest = json.loads(config.MANIFEST.read_text(encoding="utf-8"))

    problems = []
    if manifest["model"] != config.MODEL_NAME:
        problems.append(f"data was built with {manifest['model']}, config uses {config.MODEL_NAME}")
    if not manifest["documents"] == documents == index_size:
        problems.append(f"counts differ: manifest {manifest['documents']}, CSV {documents}, index {index_size}")
    if not manifest["dimension"] == index_dim == gmm_dim:
        problems.append(f"dimensions differ: manifest {manifest['dimension']}, index {index_dim}, GMM {gmm_dim}")
    for path in data_files():
        if manifest["checksums"].get(path.name) != checksum(path):
            problems.append(f"{path.name} changed since the manifest was written")

    if problems:
        raise DataMismatchError(
            "Data files do not match: " + "; ".join(problems)
            + ". Rebuild them, then run: python -m pipeline.write_manifest"
        )
