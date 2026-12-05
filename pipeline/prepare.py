"""Step 1: raw files -> data/build/posts.jsonl (cleaned, duplicates merged)."""
import hashlib
import json

from pipeline import clean
from src import config

MIN_WORDS = 10


def normalise(text):
    return " ".join(text.lower().split())


def read_posts():
    """Yield (doc_id, category, file name, raw text) in a fixed order."""
    doc_id = 0
    for folder in sorted(p for p in config.RAW.iterdir() if p.is_dir()):
        for path in sorted(folder.iterdir(), key=lambda p: p.name):
            yield doc_id, folder.name, path.name, path.read_text(encoding="latin1")
            doc_id += 1


def main():
    if not config.RAW.is_dir():
        raise SystemExit(f"Missing {config.RAW}. Unpack first: tar -xzf data/20_newsgroups.tar.gz -C data/raw")

    posts, seen, duplicates = [], {}, 0

    for doc_id, category, name, raw in read_posts():
        headers, body = clean.split_message(raw)
        subject = clean.EMAIL.sub("[email]", headers.get("subject", "")).strip()
        shown = clean.display_text(body)
        words = clean.search_body(body)

        # The same message posted to several groups appears in several folders
        keys = []
        if headers.get("message-id"):
            keys.append("id:" + headers["message-id"])
        if shown:
            content = normalise(subject) + "\n" + normalise(body)
            keys.append("text:" + hashlib.sha256(content.encode("latin1", "replace")).hexdigest())

        original = next((seen[k] for k in keys if k in seen), None)
        if original is not None:
            duplicates += 1
            original["source_files"].append(f"{category}/{name}")
            if category not in original["categories"]:
                original["categories"].append(category)
            continue

        post = {
            "doc_id": doc_id,
            "category": category,
            "categories": [category],
            "source_files": [f"{category}/{name}"],
            "newsgroups": [g.strip() for g in headers.get("newsgroups", "").split(",")],
            "subject": subject,
            "display_text": shown,
            "body": words,
            "indexed": len(f"{subject} {words}".split()) >= MIN_WORDS and bool(words),
        }
        posts.append(post)
        for k in keys:
            seen[k] = post

    for post in posts:
        # Main category: the first group the author listed, if we have it
        listed = [g for g in post.pop("newsgroups") if g in post["categories"]]
        if listed:
            post["category"] = listed[0]

    config.BUILD.mkdir(parents=True, exist_ok=True)
    with open(config.POSTS, "w", encoding="utf-8") as f:
        for post in posts:
            f.write(json.dumps(post) + "\n")

    indexed = sum(p["indexed"] for p in posts)
    print(f"{len(posts)} posts, {duplicates} duplicate copies merged, "
          f"{indexed} indexed, {len(posts) - indexed} too short to index")


def load_posts():
    with open(config.POSTS, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def search_text(post):
    """What the embedding model reads."""
    return f"{post['subject']}\n\n{post['body']}"


if __name__ == "__main__":
    main()
