"""Eval harness: score Token Factory models on the Indonesian task suite.

Each task carries checkable expectations (required substrings / forbidden
substrings), so scoring is deterministic and cheap. Results are cached to
results.jsonl so credits are never spent twice on the same (model, task) pair.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "tasks_id.jsonl"
CACHE = Path(__file__).resolve().parent.parent / "results.jsonl"


def load_tasks(limit: int | None = None) -> list[dict]:
    tasks = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    return tasks[:limit] if limit else tasks


def score(task: dict, answer: str) -> float:
    low = answer.lower()
    checks = [s.lower() in low for s in task.get("must_include", [])]
    checks += [s.lower() not in low for s in task.get("must_not_include", [])]
    return sum(checks) / len(checks) if checks else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True, help="comma-separated Token Factory model IDs")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from .client import complete

    done = set()
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["model"], row["task_id"]))

    with CACHE.open("a") as out:
        for model in args.models.split(","):
            for task in load_tasks(args.limit):
                if (model, task["id"]) in done:
                    continue
                result = complete(model, task["prompt"])
                row = {
                    "model": model, "task_id": task["id"], "category": task["category"],
                    "score": score(task, result.text),
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "latency_ms": round(result.latency_ms, 1),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(row)


if __name__ == "__main__":
    main()
