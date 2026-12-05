"""Step 3: pieces -> embeddings and data/app/index.faiss."""
import hashlib

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.chunk import embed_text, load_chunks
from src import config

SHARD = 4096


def embed_chunks(model_name, chunks):
    """Normalised embeddings, saved in parts so an interrupted run can resume."""
    texts = [embed_text(c["subject"], c["text"]) for c in chunks]
    key = hashlib.sha256("\x00".join([model_name, *texts]).encode()).hexdigest()[:16]
    folder = config.BUILD / f"embeddings-{key}"
    folder.mkdir(parents=True, exist_ok=True)
    model, parts = None, []
    for number, start in enumerate(range(0, len(texts), SHARD)):
        path = folder / f"{number:03}.npy"
        if not path.exists():
            model = model or SentenceTransformer(model_name)
            part = model.encode(texts[start:start + SHARD], batch_size=64, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
            np.save(path, part)
            print(f"embedded {min(start + SHARD, len(texts))}/{len(texts)}", flush=True)
        parts.append(np.load(path))
    return np.concatenate(parts)


def build_index(embeddings, ids, kind=config.INDEX_KIND):
    """'flat' stores full numbers; 'sq8' and 'fp16' are 4x and 2x smaller."""
    d, metric = embeddings.shape[1], faiss.METRIC_INNER_PRODUCT
    if kind == "flat":
        inner = faiss.IndexFlatIP(d)
    else:
        types = {"sq8": faiss.ScalarQuantizer.QT_8bit, "fp16": faiss.ScalarQuantizer.QT_fp16}
        inner = faiss.IndexScalarQuantizer(d, types[kind], metric)
        inner.train(embeddings)
    # IDMap returns chunk_id values, so results never depend on row order
    index = faiss.IndexIDMap2(inner)
    index.add_with_ids(embeddings, np.asarray(ids, dtype="int64"))
    return index


def main():
    chunks = load_chunks()
    embeddings = embed_chunks(config.MODEL_NAME, chunks)
    np.save(config.EMBEDDINGS, embeddings)
    index = build_index(embeddings, [c["chunk_id"] for c in chunks])
    config.APP.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_INDEX))
    print(f"Indexed {index.ntotal} pieces ({config.INDEX_KIND})")


if __name__ == "__main__":
    main()
