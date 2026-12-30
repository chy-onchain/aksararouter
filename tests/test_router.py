import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aksararouter.evaluate import load_tasks, score
from aksararouter.router import Model, classify, escalate, route

MODELS = [
    Model("small", 1, 0.05, 0.10, {"ringkas": 0.9, "reasoning": 0.5}),
    Model("mid", 2, 0.20, 0.60, {"ringkas": 0.95, "reasoning": 0.85}),
    Model("large", 3, 0.90, 2.70, {"ringkas": 0.97, "reasoning": 0.95}),
]


def test_classify():
    assert classify("Ringkas laporan ini") == "ringkas"
    assert classify("Kenapa harga naik? Hitung dampaknya") == "reasoning"
    assert classify("Perbaiki bug fungsi Python ini") == "coding"
    assert classify("Apa itu fotosintesis?") == "tanya_jawab"


def test_route_picks_cheapest_clearing_threshold():
    assert route("ringkas", MODELS).id == "small"
    assert route("reasoning", MODELS).id == "mid"


def test_route_falls_back_to_largest_when_unmeasured():
    assert route("grounding", MODELS).id == "large"


def test_escalate():
    assert escalate(MODELS[0], MODELS).id == "mid"
    assert escalate(MODELS[2], MODELS) is None


def test_dataset_and_scoring():
    tasks = load_tasks()
    assert len(tasks) >= 6
    assert score(tasks[0], "Harga kopi naik") == 1.0
    assert score(tasks[0], "tidak relevan") == 0.0


def test_report_pareto_and_savings():
    from aksararouter.report import summarize
    rows = []
    for model, score, inp, out in [("small", 0.9, 500, 300), ("mid", 0.95, 500, 300),
                                   ("large", 0.96, 500, 300)]:
        rows.append({"model": model, "task_id": "t1", "category": "ringkas",
                     "score": score, "input_tokens": inp, "output_tokens": out,
                     "latency_ms": 100})
    summary = summarize(rows, MODELS)
    assert summary["models"]["small"]["quality"] == 0.9
    assert "small" in summary["pareto"]
    assert summary["savings_vs_largest_pct"]["cheapest_eligible"] == "mid"
    assert summary["savings_vs_largest_pct"]["savings_pct"] > 50
