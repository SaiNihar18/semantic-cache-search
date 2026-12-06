"""Downloads the model the running API uses (about 90 MB) into models/.

    python -m pipeline.download_model
"""
import hashlib
import urllib.request

from src import config

# A fixed revision, so every machine gets exactly the same files
BASE = f"https://huggingface.co/sentence-transformers/{config.MODEL_NAME}/resolve/{config.MODEL_REVISION}"


def main():
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for remote, (name, expected) in config.MODEL_FILES.items():
        path = config.MODEL_DIR / name
        if not path.exists():
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BASE}/{remote}", partial)
            partial.replace(path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and actual != expected:
            path.unlink()
            raise SystemExit(f"{name} does not match its checksum; run this again")
        print(f"{name}: {path.stat().st_size / 1024 / 1024:.1f} MB, sha256 {actual}")


if __name__ == "__main__":
    main()
