from sentence_transformers import SentenceTransformer
import faiss

from src import config


class EmbeddingModel:

    def __init__(self):

        # all-MiniLM-L6-v2 is a lightweight 384-dimensional model that is fast on
        # CPU. Note that it only reads the first 256 tokens of any text.
        self.model = SentenceTransformer(config.MODEL_NAME)

    def embed(self, text):

        embedding = self.model.encode([text], convert_to_numpy=True)

        faiss.normalize_L2(embedding)

        return embedding
