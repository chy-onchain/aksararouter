# AksaraRouter

Indonesian-first open-model router and eval lab, built on
[Nebius Token Factory](https://docs.tokenfactory.nebius.com/) for the
Nebius AI Builder Hackathon.

**Problem.** Teams in Indonesia who want open models cannot tell which model is
good enough for Bahasa Indonesia — formal, informal/slang, code-switched with
English, full of local terms — without paying for the largest model on every
request.

**What AksaraRouter does.** It classifies an Indonesian task, routes it to the
cheapest Token Factory model that clears a quality threshold measured on
AksaraRouter's own Indonesian eval suite, calls the Token Factory API directly
(no third-party router), and shows the answer together with the chosen model,
why it was chosen, latency, token usage, estimated cost, and savings versus
always using the largest model. If an output fails a quality check, the router
escalates one tier automatically.

## Layout

- `aksararouter/router.py` — task classification + cost/quality routing policy
- `aksararouter/client.py` — direct Token Factory client (OpenAI-compatible, stdlib only)
- `aksararouter/ask.py` — classify → route → inference → quality check → tier escalation, with cost/savings accounting
- `aksararouter/app.py` — demo web UI (stdlib, zero dependencies; honest offline dry-run without a key)
- `aksararouter/evaluate.py` — eval harness over the Indonesian task suite
- `aksararouter/report.py` — per-category quality, p50 latency, Pareto frontier, savings vs largest model (offline, from cached results)
- `data/tasks_id.jsonl` — 42 labelled Indonesian eval tasks (formal, slang, code-switched, regional)
- `tests/` — unit tests for the routing policy (no API key needed)

## Run

```bash
export NEBIUS_API_KEY=...   # from Nebius Token Factory, never commit this
python -m aksararouter.router "Ringkas laporan ini jadi tiga poin: ..."
python -m aksararouter.ask "Ringkas laporan ini jadi tiga poin: ..."
python -m aksararouter.app   # demo UI at http://127.0.0.1:8000
python -m aksararouter.evaluate --models model-a,model-b --limit 20
python -m aksararouter.report
python -m pytest tests/
```

Model IDs and per-token prices are read from `aksararouter/models.json`, which
is verified against the live Token Factory catalog before each eval run; the
seed values are placeholders until Builder Program credits are active.

## License

MIT — see `LICENSE`.
