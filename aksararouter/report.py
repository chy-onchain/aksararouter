"""Aggregate cached eval results into the numbers judges actually see.

Reads results.jsonl rows written by evaluate.py (model, task_id, category,
score, tokens, latency) plus models.json prices, and produces per-model,
per-category quality, p50 latency, cost per task, the quality/cost Pareto
frontier, and savings versus always using the largest model. Pure offline
computation: no API key, no credits spent.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from .router import Model, load_models

RESULTS = Path(__file__).resolve().parent.parent / "results.jsonl"


def load_results(path: Path | None = None) -> list[dict]:
    path = path or RESULTS
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(rows: list[dict], models: list[Model]) -> dict:
    by_id = {m.id: m for m in models}
    per_model: dict[str, dict] = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    for model_id, mrows in grouped.items():
        model = by_id.get(model_id)
        cat_scores: dict[str, list[float]] = defaultdict(list)
        for r in mrows:
            cat_scores[r["category"]].append(r["score"])
        costs = [
            model.est_cost_usd(r.get("input_tokens", 0), r.get("output_tokens", 0))
            if model else 0.0
            for r in mrows
        ]
        per_model[model_id] = {
            "tasks": len(mrows),
            "quality": round(statistics.mean(r["score"] for r in mrows), 4),
            "quality_by_category": {
                c: round(statistics.mean(v), 4) for c, v in sorted(cat_scores.items())
            },
            "p50_latency_ms": round(statistics.median(r["latency_ms"] for r in mrows), 1),
            "cost_per_task_usd": round(statistics.mean(costs), 6) if costs else 0.0,
            "tier": model.tier if model else None,
        }
    return {"models": per_model, "pareto": pareto_frontier(per_model),
            "savings_vs_largest_pct": savings_vs_largest(per_model)}


def pareto_frontier(per_model: dict[str, dict]) -> list[str]:
    """Models not dominated on both quality (higher) and cost (lower)."""
    frontier = []
    for mid, s in per_model.items():
        dominated = any(
            o["quality"] >= s["quality"] and o["cost_per_task_usd"] <= s["cost_per_task_usd"]
            and (o["quality"] > s["quality"] or o["cost_per_task_usd"] < s["cost_per_task_usd"])
            for oid, o in per_model.items() if oid != mid
        )
        if not dominated:
            frontier.append(mid)
    return sorted(frontier, key=lambda m: per_model[m]["cost_per_task_usd"])


def savings_vs_largest(per_model: dict[str, dict], min_quality_ratio: float = 0.95) -> dict:
    """Cheapest model keeping >=95% of the largest model's quality, vs its cost."""
    if not per_model:
        return {}
    largest_id = max(per_model, key=lambda m: (per_model[m]["tier"] or 0))
    largest = per_model[largest_id]
    eligible = [m for m, s in per_model.items()
                if s["quality"] >= min_quality_ratio * largest["quality"]]
    if not eligible or largest["cost_per_task_usd"] == 0:
        return {"largest": largest_id, "eligible": eligible}
    cheapest = min(eligible, key=lambda m: per_model[m]["cost_per_task_usd"])
    pct = 100 * (1 - per_model[cheapest]["cost_per_task_usd"] / largest["cost_per_task_usd"])
    return {"largest": largest_id, "cheapest_eligible": cheapest,
            "savings_pct": round(pct, 1)}


if __name__ == "__main__":
    print(json.dumps(summarize(load_results(), load_models()),
                     ensure_ascii=False, indent=2))
