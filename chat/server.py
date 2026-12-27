"""Local chat server.   uv run server.py   then open http://localhost:8017"""
import json, queue, sys, threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from engine import Engine, load_labels

PORT = 8017
STATIC = Path(__file__).resolve().parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}
FILES = {f"/{p.name}": p for p in STATIC.iterdir() if p.suffix in TYPES}
FILES["/"] = STATIC / "index.html"
LABELS = load_labels()
FEATURES = json.dumps([[f, r["label"], r["type"]] for f, r in LABELS.items()]).encode()
MAX_STRENGTH = 2

worker = ThreadPoolExecutor(1)  # MLX arrays stay on this thread
engine = None


def start():
    global engine
    engine = Engine()
    print(f"Ready: http://localhost:{PORT}", flush=True)


def parse(body):
    messages = [{"role": m["role"], "content": str(m["content"])} for m in body["messages"]]
    if not messages or messages[-1]["role"] != "user" or any(m["role"] not in ("user", "assistant") for m in messages):
        raise ValueError("The last message must be yours.")
    mix = {int(f): max(-MAX_STRENGTH, min(MAX_STRENGTH, float(s))) for f, s in body.get("mix", {}).items()}
    if any(f not in LABELS for f in mix):
        raise ValueError("Unknown feature.")
    return messages, {f: s for f, s in mix.items() if s}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def local(self):  # stops other websites reaching the server through the browser
        ok = self.headers.get("Host") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")
        if not ok:
            self.reply(403, b"{}")
        return ok

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/api/features":
            return self.reply(200, FEATURES)
        if self.path == "/api/ready":
            return self.reply(200, json.dumps(engine is not None).encode())
        f = FILES.get(self.path)
        self.reply(200, f.read_bytes(), TYPES[f.suffix]) if f else self.reply(404, b"{}")

    def do_POST(self):
        if not self.local():
            return
        if self.path != "/api/chat" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, b"{}")
        try:
            messages, mix = parse(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self.reply(400, json.dumps({"error": str(e)}).encode())
        if engine is None:
            return self.reply(503, b'{"error": "Gemma is still loading."}')
        q, cancel = queue.Queue(), threading.Event()

        def run():
            gen = engine.generate(messages, mix)
            try:
                for item in gen:
                    if cancel.is_set():
                        break
                    q.put({"text": item} if isinstance(item, str) else item)
            except Exception as e:
                print(f"generation failed: {e!r}", file=sys.stderr, flush=True)
                q.put({"error": "Gemma stopped unexpectedly. Try again."})
            finally:
                gen.close()
                q.put(None)

        worker.submit(run)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while (item := q.get()) is not None:
                self.wfile.write(json.dumps(item).encode() + b"\n")
                self.wfile.flush()
        except OSError:
            cancel.set()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    loading = worker.submit(start)
    loading.add_done_callback(lambda f: f.exception() and (print(f"Could not load Gemma: {f.exception()!r}", file=sys.stderr, flush=True), server.shutdown()))
    print("Loading Gemma…", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
