"""Live view of download.py.   .venv/bin/python progress.py   then open http://localhost:8019"""
import json, subprocess, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from download import CHUNK, ROOT, SAE

PORT = 8019
FONT = Path(__file__).resolve().parent / "static/hanken.woff2"
FILES = [("Gemma, part 1", ROOT / "models/gemma-4-e2b-it-8bit/model-00001-of-00002.safetensors", 5365634455),
         ("Gemma, part 2", ROOT / "models/gemma-4-e2b-it-8bit/model-00002-of-00002.safetensors", 500946703),
         ("Layer 17 features", ROOT / "raw/gemma-loupe" / SAE / "sae.safetensors", 604182864),
         ("Example passages", ROOT / "raw/layer17_max_activations.parquet", 299660418)]
TOTAL = sum(f[2] for f in FILES)
samples, state = deque(maxlen=90), {}


def read(path, size):
    """One character per 8 MB chunk: 1 if it is on disk."""
    n = -(-size // CHUNK)
    if path.exists():
        return "1" * n
    try:
        have = {int(x) // CHUNK for x in Path(f"{path}.done").read_text().split()}
    except (FileNotFoundError, ValueError):
        have = set()
    return "".join("1" if i in have else "0" for i in range(n))


def watch():
    changed, last = time.time(), -1
    while True:
        now, files, got = time.time(), [], 0
        for name, path, size in FILES:
            bits = read(path, size)
            b = sum(min(size, (i + 1) * CHUNK) - i * CHUNK for i, c in enumerate(bits) if c == "1")
            files.append(dict(name=name, size=size, got=b, bits=bits, ready=path.exists()))
            got += b
        if got != last:
            changed, last = now, got
        samples.append((now, got))
        t0, g0 = samples[0]
        rate = (got - g0) / (now - t0) if now - t0 > 5 else 0
        alive = subprocess.run(["pgrep", "-f", "python download.py"], capture_output=True).returncode == 0
        status = "done" if all(f["ready"] for f in files) else "stopped" if not alive else "checking" if got == TOTAL else "stalled" if now - changed > 60 else "running"
        state.update(files=files, got=got, total=TOTAL, rate=rate, status=status)
        time.sleep(1)


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Download</title><link rel="icon" href="data:,">
<style>
@font-face{font-family:Hanken;src:url(/hanken.woff2) format("woff2");font-weight:400 700}
:root{color-scheme:light dark;--bg:light-dark(#dbe6ea,#0f1b21);--ink:light-dark(#14272f,#e6eff2);--dim:light-dark(#526873,#9ab0ba);--off:light-dark(#bfd0d7,#263a44);--on:light-dark(#c2410c,#ff9a5c)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Hanken,system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:48px 20px}
h1{font-size:88px;line-height:1;letter-spacing:-.045em;margin:0 0 10px;font-variant-numeric:tabular-nums}
#line{margin:0;font-size:19px;font-variant-numeric:tabular-nums}
.file{display:flex;justify-content:space-between;gap:12px;margin:32px 0 8px}.file span{color:var(--dim);font-variant-numeric:tabular-nums}
.map{display:grid;grid-template-columns:repeat(auto-fill,minmax(11px,1fr));gap:3px}.map i{aspect-ratio:1;border-radius:2px;background:var(--off);transition:background .5s}.map i.on{background:var(--on)}
@media(prefers-reduced-motion:reduce){.map i{transition:none}}
</style><main><h1 id="pct">0%</h1><p id="line" role="status">Connecting…</p><div id="files"></div></main>
<script>
const $=id=>document.getElementById(id),gb=n=>(n/1e9).toFixed(2)+' GB',F=[];
const left=s=>s<60?'under a minute left':`${Math.round(s/60)} min left`;
const say=d=>({done:'Finished and verified.',checking:'Downloaded. Verifying files…',stopped:'Stopped. Run download.py to resume.',stalled:'No data for a minute. Retrying.',running:d.rate>0?`${(d.rate/1e6).toFixed(1)} MB/s, ${left((d.total-d.got)/d.rate)}`:'Measuring speed…'})[d.status];
const show=d=>{const p=(Math.floor(d.got/d.total*1000)/10).toFixed(1)+'%';
 $('pct').textContent=p;document.title=d.status==='done'?'Done':p+' downloaded';$('line').textContent=`${gb(d.got)} of ${gb(d.total)}. ${say(d)}`;
 d.files.forEach((f,k)=>{
  if(!F[k]){const h=document.createElement('div'),n=document.createElement('b'),s=document.createElement('span'),m=document.createElement('div');h.className='file';m.className='map';m.ariaHidden=true;n.textContent=f.name;h.append(n,s);for(const _ of f.bits)m.append(document.createElement('i'));$('files').append(h,m);F[k]={s,m}}
  F[k].s.textContent=f.ready?`${gb(f.size)}, verified`:`${gb(f.got)} of ${gb(f.size)}`;
  [...f.bits].forEach((b,i)=>F[k].m.children[i].classList.toggle('on',b==='1'))})};
// Polling, because Cloudflare quick tunnels don't carry server-sent events.
(async()=>{for(;;){try{const r=await fetch('/state',{signal:AbortSignal.timeout(8000)});if(!r.ok)throw 0;show(await r.json())}catch{$('line').textContent='Tracker disconnected. Reconnecting…'}await new Promise(r=>setTimeout(r,1000))}})();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        kind = {"/": "text/html; charset=utf-8", "/hanken.woff2": "font/woff2", "/state": "application/json"}.get(self.path)
        self.send_response(200 if kind else 404)
        self.send_header("Content-Type", kind or "text/plain")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.path == "/":
            self.wfile.write(PAGE.encode())
        elif self.path == "/hanken.woff2":
            self.wfile.write(FONT.read_bytes())
        elif kind:
            self.wfile.write(json.dumps(state).encode())


if __name__ == "__main__":
    threading.Thread(target=watch, daemon=True).start()
    while not state:
        time.sleep(0.05)
    print(f"http://localhost:{PORT}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    server.serve_forever()
