"""Demo web UI (stdlib http.server, zero dependencies).

Live mode: NEBIUS_API_KEY set -> real Token Factory inference via ask().
Offline mode: no key -> clearly-labelled dry run showing the routing
decision only, so judges can inspect the policy without credits. The UI
never fabricates a model answer.
Run: python -m aksararouter.app  (PORT env, default 8000)
"""
from __future__ import annotations
import html, json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs
from .ask import ask
from .report import load_results, summarize
from .router import classify, load_models, route

PAGE = """<!doctype html><html lang="id"><head><meta charset="utf-8">
<title>AksaraRouter — router model terbuka untuk Bahasa Indonesia</title>
<style>body{font-family:system-ui;max-width:760px;margin:2rem auto;padding:0 1rem}
textarea{width:100%} .card{border:1px solid #ccc;border-radius:8px;padding:1rem;margin-top:1rem}
small{color:#555}</style></head><body>
<h1>AksaraRouter</h1>
<p>Router model terbuka <b>langsung di Nebius Token Factory</b>: tugas Bahasa
Indonesia diklasifikasi, diarahkan ke model termurah yang lolos ambang
kualitas eval Bahasa Indonesia kami, lalu ditampilkan beserta alasan,
latensi, biaya, dan penghematan vs model terbesar.</p>
<form method="post"><textarea name="prompt" rows="4"
placeholder="Contoh: Ringkas keluhan pelanggan ini jadi tiga poin: ..."></textarea>
<br><button type="submit">Route &amp; jawab</button></form>
__RESULT__
<div class="card"><h2>Eval lab (Pareto kualitas–biaya)</h2><pre>__REPORT__</pre>
<small>Angka dari results.jsonl hasil run nyata Token Factory; kosong berarti
eval live belum dijalankan, bukan angka karangan.</small></div>
</body></html>"""

def render(prompt=None):
    result = ""
    if prompt:
        if os.environ.get("NEBIUS_API_KEY"):
            r = ask(prompt)
            result = ("<div class=card><h2>Jawaban</h2><p>" + html.escape(r["answer"])
                + "</p><small>kategori " + r["category"] + " · model " + r["model"]
                + " · " + str(r["latency_ms"]) + " ms · estimasi $"
                + str(r["est_cost_usd"]) + " · hemat "
                + str(r["savings_vs_largest_pct"]) + "% vs model terbesar<br>"
                + html.escape(r["reason"]) + "</small></div>")
        else:
            models = load_models(); cat = classify(prompt)
            chosen = route(cat, models)
            result = ("<div class=card><h2>Keputusan routing (dry run offline)</h2>"
                "<p>kategori <b>" + cat + "</b> → model <b>" + chosen.id
                + "</b> (tier " + str(chosen.tier) + ")</p><small>NEBIUS_API_KEY "
                "belum diatur di server ini, jadi tidak ada inference dan tidak "
                "ada jawaban karangan. Dengan key Token Factory, panel ini "
                "menampilkan jawaban nyata + latensi + biaya.</small></div>")
    report = json.dumps(summarize(load_results(), load_models()),
                        ensure_ascii=False, indent=2)
    return PAGE.replace("__RESULT__", result).replace("__REPORT__", html.escape(report))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send(render())
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = parse_qs(self.rfile.read(length).decode())
        self._send(render((data.get("prompt") or [""])[0]))
    def _send(self, body):
        raw = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
    def log_message(self, *args):
        pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print("AksaraRouter UI di http://127.0.0.1:" + str(port))
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
