"""Web interface for the review sentiment analyzer."""
import html
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

from src.data import load_dataset
from src.model import build_model, load_model, predict_with_confidence, save_model, train

MODEL_PATH = "models/sentiment.joblib"
MAX_BATCH = 200
model = None
EXAMPLES = [
    "A gripping story with brilliant performances. I was on the edge of my seat the whole time.",
    "The plot made no sense and the dialogue was painful. I walked out after an hour.",
    "Visually stunning, though the pacing drags in the middle. Still worth seeing for the finale.",
]
STYLE = """
:root { --bg:#f7f7f5; --card:#fff; --text:#1f2328; --muted:#6b7280; --pos:#15803d; --neg:#b91c1c; --accent:#2563eb; }
* { box-sizing: border-box; }
body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
header { background:#111827; color:#fff; padding:1.25rem 2rem; }
header h1 { margin:0; font-size:1.3rem; }
header p { margin:.25rem 0 0; color:#9ca3af; font-size:.9rem; }
main { max-width:760px; margin:2rem auto; padding:0 1rem; }
.card { background:var(--card); border-radius:12px; padding:1.5rem; box-shadow:0 1px 3px rgba(0,0,0,.08); margin-bottom:1.5rem; }
h2 { font-size:1.05rem; margin:0 0 .75rem; }
textarea { width:100%; min-height:130px; font:inherit; padding:.75rem; border:1px solid #d1d5db; border-radius:8px; resize:vertical; }
textarea:focus { outline:2px solid var(--accent); border-color:transparent; }
.row { display:flex; gap:.5rem; align-items:center; flex-wrap:wrap; margin-top:.75rem; }
button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:.6rem 1.25rem; font:inherit; font-weight:600; cursor:pointer; }
.link { background:none; color:var(--accent); padding:.4rem .5rem; font-weight:500; }
.examples { display:flex; gap:.5rem; flex-wrap:wrap; margin-top:.75rem; }
.examples button { background:#eef2ff; color:#1e3a8a; font-weight:500; font-size:.85rem; padding:.4rem .75rem; }
.result { display:flex; align-items:center; gap:1rem; padding:1rem; border-radius:10px; background:#f9fafb; margin-top:1rem; }
.badge { font-weight:700; padding:.25rem .7rem; border-radius:999px; color:#fff; font-size:.9rem; }
.badge.positive { background:var(--pos); } .badge.negative { background:var(--neg); }
.bar { flex:1; height:8px; background:#e5e7eb; border-radius:4px; overflow:hidden; }
.bar span { display:block; height:100%; background:var(--accent); }
table { width:100%; border-collapse:collapse; font-size:.95rem; margin-top:.5rem; }
th,td { text-align:left; padding:.55rem .4rem; border-bottom:1px solid #eef0f2; vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:.85rem; }
td.review { width:65%; }
.muted { color:var(--muted); font-size:.85rem; } .error { color:var(--neg); }
"""
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Sentiment Analyzer</title><style>{style}</style></head><body>
<header><h1>Review Sentiment Analyzer</h1><p>Classifies movie reviews as positive or negative, with a confidence score.</p></header>
<main><section class="card"><h2>Analyze a review</h2>
<form method="post" action="/"><textarea name="text" placeholder="Paste or type a movie review...">{text}</textarea>
<div class="row"><button type="submit" name="mode" value="single">Analyze</button>
<span class="muted">For many reviews, put one per line and press Analyze batch.</span></div>
<div class="row"><button type="submit" name="mode" value="batch" class="link">Analyze batch (one per line)</button></div></form>
<div class="examples"><span class="muted">Try an example:</span>{example_buttons}</div>{result}
</section></main></body></html>"""


def confidence_bar(confidence):
    return f'<div class="bar"><span style="width:{confidence * 100:.0f}%"></span></div>'


def single_result(label, confidence):
    return (f'<div class="result"><span class="badge {label}">{label.title()}</span>'
            f'{confidence_bar(confidence)}<span class="muted">{confidence:.0%} confident</span></div>')


def batch_result(texts, results):
    rows = "".join(f'<tr><td class="review">{html.escape(t[:200])}</td>'
                   f'<td><span class="badge {label}">{label.title()}</span></td>'
                   f'<td>{confidence:.0%}</td></tr>'
                   for t, (label, confidence) in zip(texts, results))
    positives = sum(1 for label, _ in results if label == "positive")
    summary = f"{positives} positive, {len(results)-positives} negative out of {len(results)} reviews."
    return f'<div class="result"><strong>{summary}</strong></div><table><tr><th>Review</th><th>Sentiment</th><th>Confidence</th></tr>{rows}</table>'


def render(text="", result_html=""):
    buttons = "".join(
        f'<button type="button" onclick="document.querySelector(\'textarea\').value={html.escape(repr(e))}">Example {i+1}</button>'
        for i, e in enumerate(EXAMPLES)
    )
    return PAGE.format(style=STYLE, text=html.escape(text), result=result_html, example_buttons=buttons).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(render())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        form = parse_qs(self.rfile.read(length).decode("utf-8"))
        raw = form.get("text", [""])[0]
        mode = form.get("mode", ["single"])[0]
        if mode == "batch":
            texts = [line.strip() for line in raw.splitlines() if line.strip()][:MAX_BATCH]
            if not texts:
                self._send(render(raw, '<p class="error">Enter at least one review.</p>'))
                return
            self._send(render(raw, batch_result(texts, predict_with_confidence(model, texts))))
            return
        text = raw.strip()
        if not text:
            self._send(render(raw, '<p class="error">Please enter a review.</p>'))
            return
        label, confidence = predict_with_confidence(model, [text])[0]
        self._send(render(text, single_result(label, confidence)))

    def log_message(self, format, *args):
        pass


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        data = "data/imdb_reviews.csv" if os.path.exists("data/imdb_reviews.csv") else "data/imdb_sample.csv"
        print(f"No model found. Training on {data}...")
        texts, labels = load_dataset(data)
        save_model(train(build_model(), texts, labels), MODEL_PATH)
    return load_model(MODEL_PATH)


def main():
    global model
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    model = ensure_model()
    server = HTTPServer((host, port), Handler)
    print(f"Serving on http://{host}:{port} (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
