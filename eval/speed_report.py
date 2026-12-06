"""Starts the API and times each kind of answer, as measured inside the server.

    python eval/speed_report.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8767"


def main():
    queries = [q["query"] for q in json.loads((ROOT / "eval" / "search_queries.json").read_text())]
    env = {**os.environ, "RATE_LIMIT_PER_MINUTE": "0", "RATE_LIMIT_TOTAL_PER_MINUTE": "0"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8767"],
                              cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = httpx.Client(base_url=URL, timeout=60)
        for _ in range(120):
            try:
                client.get("/health")
                break
            except httpx.TransportError:
                time.sleep(1)

        def ask(query):
            return client.post("/query", json={"query": query}).json()

        times = {"miss (new question)": [], "same text again": [], "reworded, found by meaning": []}
        for query in queries:
            first = ask(query)
            if not first["cache_hit"]:
                times["miss (new question)"].append(first["timings_ms"]["total"])
        for query in queries:
            times["same text again"].append(ask(query)["timings_ms"]["total"])
        for query in queries:
            again = ask("please tell me " + query)
            if again["cache_hit"]:
                times["reworded, found by meaning"].append(again["timings_ms"]["total"])

        report = {kind: {"count": len(v), "typical_ms": round(float(np.median(v)), 2)}
                  for kind, v in times.items() if v}
        # Memory of a fresh process with the whole API loaded
        output = subprocess.run(
            [sys.executable, "-c", "import api.main; from eval.memory import memory_mb; print(memory_mb())"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
        report["server_memory_mb"] = int(output.split()[-1])
        (ROOT / "eval" / "results" / "speed.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
