"""The ONNX model must give the same numbers as the library that built the index."""
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.embedding_model import EmbeddingModel

pytestmark = pytest.mark.skipif(
    not (config.MODEL_DIR / "model.onnx").exists(), reason="run: python -m pipeline.download_model")


def test_matches_sentence_transformers():
    with np.load(Path(__file__).parent / "reference_vectors.npz") as saved:
        texts, expected = saved["texts"], saved["vectors"]
    model = EmbeddingModel()
    actual = np.vstack([model.embed(str(t)) for t in texts])
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=1e-4)
