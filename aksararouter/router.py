"""Cost/quality routing policy for Indonesian tasks on Nebius Token Factory.

The policy is deliberately transparent: pick the cheapest model whose measured
quality for the task category clears the threshold; escalate one tier when an
output fails the quality check. Quality numbers must come from evaluate.py
runs against the live catalog, never from guesses.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = ("ringkas", "tanya_jawab", "ekstraksi", "reasoning", "coding", "grounding")

_PATTERNS = {
    "coding": re.compile(r"\b(kode|fungsi|bug|error|python|javascript|sql|api|debug)\b", re.I),
    "ringkas": re.compile(r"\b(ringkas|ringkasan|simpulkan|poin utama|tl;?dr)\b", re.I),
    "ekstraksi": re.compile(r"\b(ekstrak|ambil|daftar|tabel|json|format)\b", re.I),
    "grounding": re.compile(r"\b(terkini|hari ini|terbaru|harga sekarang|jadwal|berita)\b", re.I),
    "reasoning": re.compile(r"\b(kenapa|mengapa|hitung|jika|bandingkan|analisis|strategi)\b", re.I),
}


def classify(text: str) -> str:
    for category in ("coding", "ringkas", "ekstraksi", "grounding", "reasoning"):
        if _PATTERNS[category].search(text):
            return category
    return "tanya_jawab"


@dataclass
class Model:
    id: str
    tier: int
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    quality: dict  # category -> measured score 0..1 from evaluate.py

    def est_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_usd_per_mtok
                + output_tokens * self.output_usd_per_mtok) / 1_000_000


def load_models(path: Path | None = None) -> list[Model]:
    path = path or Path(__file__).with_name("models.json")
    raw = json.loads(path.read_text())
    return [Model(**m) for m in raw["models"]]


def route(category: str, models: list[Model], threshold: float = 0.8,
          input_tokens: int = 500, output_tokens: int = 300) -> Model:
    """Cheapest model clearing the quality threshold; largest model as fallback.

    Models without a measured score for the category are treated as unknown
    and only used when nothing measured clears the threshold, so the router
    never silently trusts an unevaluated model.
    """
    measured = [m for m in models if m.quality.get(category, -1) >= threshold]
    if measured:
        return min(measured, key=lambda m: m.est_cost_usd(input_tokens, output_tokens))
    return max(models, key=lambda m: m.tier)


def escalate(current: Model, models: list[Model]) -> Model | None:
    higher = [m for m in models if m.tier > current.tier]
    return min(higher, key=lambda m: m.tier) if higher else None


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "Ringkas teks ini jadi tiga poin"
    category = classify(text)
    chosen = route(category, load_models())
    print(f"kategori={category} model={chosen.id} tier={chosen.tier}")
