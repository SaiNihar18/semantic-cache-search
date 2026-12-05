"""Step 2: posts -> overlapping pieces small enough for the model to read in full.

Writes data/build/chunks.jsonl.
"""
import json

from transformers import AutoTokenizer

from pipeline.prepare import load_posts
from src import config

MAX_TOKENS = 256        # includes the subject and the 2 special tokens
MAX_SUBJECT_TOKENS = 60
MAX_WORDS = 200
OVERLAP_WORDS = 40
# Both models compared use this same vocabulary, so the pieces are identical
TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"


def spans(token_counts, budget, max_words=MAX_WORDS, overlap=OVERLAP_WORDS):
    """(start, end) word ranges, each within the token budget, overlapping neighbours."""
    result, start, total = [], 0, len(token_counts)
    while start < total:
        end, used = start, 0
        while end < total and end - start < max_words and (used + token_counts[end] <= budget or end == start):
            used += token_counts[end]
            end += 1
        result.append((start, end))
        if end == total:
            break
        # Step back to overlap, but always move forward by at least half a piece
        start = max(end - overlap, start + max(1, (end - start) // 2))
    return result


def chunk_post(post, tokenizer):
    words = post["body"].split()
    encoded = tokenizer([post["subject"] or "-", *words], add_special_tokens=False, verbose=False)["input_ids"]
    budget = MAX_TOKENS - 2 - min(len(encoded[0]), MAX_SUBJECT_TOKENS)
    counts = [len(ids) for ids in encoded[1:]]
    return [" ".join(words[a:b]) for a, b in spans(counts, budget)]


def embed_text(subject, text):
    """What the model reads: the subject keeps each piece in context."""
    return f"{subject}\n\n{text}"


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    config.BUILD.mkdir(parents=True, exist_ok=True)
    chunk_id = posts = 0
    with open(config.CHUNKS, "w", encoding="utf-8") as f:
        for post in load_posts():
            if not post["indexed"]:
                continue
            posts += 1
            for position, text in enumerate(chunk_post(post, tokenizer)):
                f.write(json.dumps({"chunk_id": chunk_id, "doc_id": post["doc_id"], "position": position,
                                    "subject": post["subject"], "text": text}) + "\n")
                chunk_id += 1
    print(f"{chunk_id} pieces from {posts} posts")


def load_chunks():
    with open(config.CHUNKS, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    main()
