"""Direct Nebius Token Factory client.

Core inference must call Token Factory directly (hackathon rule), so this is a
thin wrapper over the OpenAI-compatible endpoint with latency/cost accounting.
The API key is read from the environment only and never logged.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


def complete(model: str, prompt: str, system: str = "Jawab dalam Bahasa Indonesia.") -> Completion:
    from openai import OpenAI  # imported lazily so tests need no dependency

    api_key = os.environ["NEBIUS_API_KEY"]
    client = OpenAI(base_url=BASE_URL, api_key=api_key)
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        temperature=0.2,
    )
    latency_ms = (time.perf_counter() - start) * 1000
    usage = resp.usage
    return Completion(
        text=resp.choices[0].message.content or "",
        model=model,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_ms=latency_ms,
    )
