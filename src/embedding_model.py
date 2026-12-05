import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from src import config
from src.data_check import require_files


class EmbeddingModel:
    """all-MiniLM-L6-v2 run with ONNX Runtime.

    It gives the same numbers as sentence-transformers, which still builds the
    index, but needs far less memory than PyTorch on a small free server.
    """

    def __init__(self):

        model = config.MODEL_DIR / "model.onnx"
        tokenizer = config.MODEL_DIR / "tokenizer.json"
        require_files([model, tokenizer])  # python -m pipeline.download_model

        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=config.MODEL_MAX_TOKENS)

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False  # keeps memory from piling up

        self.session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def embed(self, text):
        """A (1, 384) array of length 1."""

        encoded = self.tokenizer.encode(config.QUERY_PREFIXES.get(config.MODEL_NAME, "") + text)
        feed = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        feed = {k: np.array([v], dtype=np.int64) for k, v in feed.items() if k in self.inputs}

        tokens = self.session.run(None, feed)[0]  # (1, tokens, 384)

        # The model's sentence vector is the average of its token vectors
        embedding = tokens.mean(axis=1).astype(np.float32)

        return embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
