"""Direct Nebius Token Factory client (stdlib only, no dependencies).

Core inference calls Token Factory directly (hackathon rule). API key comes
from the environment only and is never logged.
"""
from __future__ import annotations
import json, os, time, urllib.request
from dataclasses import dataclass

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"

@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float

def complete(model, prompt, system="Jawab dalam Bahasa Indonesia.", timeout=60.0):
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        raise RuntimeError("NEBIUS_API_KEY belum diatur di environment")
    body = json.dumps({"model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.2}).encode()
    req = urllib.request.Request(BASE_URL + "chat/completions", data=body,
        method="POST", headers={"Authorization": "Bearer " + key,
                                "Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read())
    usage = payload.get("usage") or {}
    return Completion(
        text=payload["choices"][0]["message"].get("content") or "",
        model=model, input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        latency_ms=(time.perf_counter() - start) * 1000)
