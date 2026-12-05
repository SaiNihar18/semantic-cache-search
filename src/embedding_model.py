from sentence_transformers import SentenceTransformer
import faiss

from src import config


class EmbeddingModel:

    def __init__(self):

        # A small model that is fast on CPU. Long documents are split into pieces
        # when the index is built, so that nothing is cut off.
        self.model = SentenceTransformer(config.MODEL_NAME)
        self.query_prefix = config.QUERY_PREFIXES.get(config.MODEL_NAME, "")

    def embed(self, text):

        embedding = self.model.encode([self.query_prefix + text], convert_to_numpy=True)

        faiss.normalize_L2(embedding)

        return embedding
