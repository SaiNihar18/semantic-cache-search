"""Rebuilds everything the API needs.

    python -m pipeline.build
"""
from pipeline import build_db, chunk, cluster, embed, prepare, write_manifest


def main():
    for step in (prepare, chunk, embed, cluster, build_db, write_manifest):
        print(f"--- {step.__name__}", flush=True)
        step.main()


if __name__ == "__main__":
    main()
