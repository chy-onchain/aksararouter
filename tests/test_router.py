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


def test_ask_escalates_on_quality_failure():
    from aksararouter.ask import ask
    from aksararouter.client import Completion
    answers = {"small": "ok", "mid": "Ini jawaban yang cukup panjang dan jelas untuk pengguna."}
    def fake(model, prompt):
        return Completion(answers[model], model, 500, 300, 42.0)
    r = ask("Ringkas laporan ini", models=MODELS, completer=fake)
    assert [a["model"] for a in r["attempts"]] == ["small", "mid"]
    assert r["model"] == "mid" and r["savings_vs_largest_pct"] > 0


def test_dataset_balanced_and_unique():
    import collections
    tasks = load_tasks()
    assert len(tasks) >= 42
    assert len({t["id"] for t in tasks}) == len(tasks)
    counts = collections.Counter(t["category"] for t in tasks)
    assert all(counts[c] >= 4 for c in
               ("ringkas", "ekstraksi", "reasoning", "coding", "grounding"))


def test_ui_offline_dry_run_is_honest():
    import os
    os.environ.pop("NEBIUS_API_KEY", None)
    from aksararouter.app import render
    page = render("Ringkas laporan ini jadi tiga poin")
    assert "dry run offline" in page and "ringkas" in page
