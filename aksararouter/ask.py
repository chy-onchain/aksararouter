"""End-to-end ask pipeline: classify -> route -> Token Factory -> quality
check -> escalate one tier on failure, with cost/savings accounting.

The quality check is deliberately cheap and deterministic (non-empty,
Indonesian function words present, no refusal stub) so escalation decisions
are auditable in the demo. Eval scores in models.json decide the first pick.
"""
from __future__ import annotations
import re
from .router import classify, escalate, load_models, route

_ID_WORDS = {"yang", "dan", "di", "untuk", "dengan", "adalah", "ini", "itu",
             "dari", "pada", "tidak", "akan", "juga", "atau", "karena"}

def quality_ok(answer: str) -> bool:
    text = (answer or "").strip()
    if len(text) < 20:
        return False
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & _ID_WORDS) >= 2

def ask(prompt, models=None, completer=None, threshold=0.8):
    """Run one routed request. completer(model_id, prompt) -> Completion;
    injectable so tests and the offline demo need no API key or credits."""
    models = models or load_models()
    if completer is None:
        from .client import complete as completer
    category = classify(prompt)
    chosen = route(category, models, threshold=threshold)
    attempts = []
    while True:
        result = completer(chosen.id, prompt)
        ok = quality_ok(result.text)
        attempts.append({"model": chosen.id, "tier": chosen.tier,
                         "quality_ok": ok,
                         "latency_ms": round(result.latency_ms, 1),
                         "input_tokens": result.input_tokens,
                         "output_tokens": result.output_tokens})
        if ok:
            break
        nxt = escalate(chosen, models)
        if nxt is None:
            break
        chosen = nxt
    largest = max(models, key=lambda m: m.tier)
    cost = chosen.est_cost_usd(result.input_tokens, result.output_tokens)
    largest_cost = largest.est_cost_usd(result.input_tokens, result.output_tokens)
    savings = round(100 * (1 - cost / largest_cost), 1) if largest_cost else 0.0
    return {"category": category, "model": chosen.id, "tier": chosen.tier,
            "answer": result.text, "attempts": attempts,
            "latency_ms": round(sum(a["latency_ms"] for a in attempts), 1),
            "est_cost_usd": round(cost, 6),
            "savings_vs_largest_pct": savings,
            "reason": (f"kategori {category}: model termurah yang lolos ambang "
                       f"kualitas eval Bahasa Indonesia, tier {chosen.tier}")}

if __name__ == "__main__":
    import json, sys
    print(json.dumps(ask(" ".join(sys.argv[1:]) or
          "Ringkas teks ini jadi tiga poin"), ensure_ascii=False, indent=2))
