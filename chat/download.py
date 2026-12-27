"""Fetch the chat model, the layer 17 autoencoder and its example passages (about 6.8 GB). Safe to stop and rerun.   uv run download.py"""
import hashlib, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
HUB = "https://huggingface.co"
LOUPE = "sae-gemma-4-E2B-32x-1B"
SAE = f"{LOUPE}/language_model.layers.17"
EXAMPLES = f"{LOUPE}/max_activations/language_model_layers_17.parquet"
# (repo, folder, where each file goes; None skips it)
WANT = [("mlx-community/gemma-4-e2b-it-8bit", "", lambda f: ROOT / "models/gemma-4-e2b-it-8bit" / f),
        ("rhizomatous/gemma-loupe", SAE, lambda f: ROOT / "raw/gemma-loupe" / f),
        ("rhizomatous/gemma-loupe", f"{LOUPE}/max_activations", {EXAMPLES: ROOT / "raw/layer17_max_activations.parquet"}.get)]
CHUNK, WORKERS = 8 << 20, 12
got, lock = [0], threading.Lock()


def fetch(url, start, end):
    """Bytes start..end, retrying from wherever a stalled or dropped connection got to."""
    buf, fails = bytearray(), 0
    while len(buf) < end - start + 1:
        before = len(buf)
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + len(buf)}-{end}"})
            with urllib.request.urlopen(req, timeout=12) as r:
                if r.status != 206:
                    raise OSError(f"expected a partial response, got {r.status}")
                while part := r.read(1 << 16):
                    buf += part
                    with lock:
                        got[0] += len(part)
        except OSError as e:
            fails = 0 if len(buf) > before else fails + 1
            if fails > 20:
                raise
            time.sleep(min(10, 1 + fails))
    return bytes(buf)


def main():
    pool, files = ThreadPoolExecutor(WORKERS), []
    for repo, sub, place in WANT:
        for f in json.load(urllib.request.urlopen(f"{HUB}/api/models/{repo}/tree/main/{sub}", timeout=30)):
            path = place(f["path"])
            if path and f["type"] == "file" and f["size"] and not (path.exists() and path.stat().st_size == f["size"]):
                files.append((f"{HUB}/{repo}/resolve/main/{f['path']}", path, f["size"], f.get("lfs", {}).get("oid")))
    files.sort(key=lambda f: f[2])
    total, jobs = 0, []
    for url, path, size, _ in files:
        part, done = Path(f"{path}.part"), Path(f"{path}.done")
        path.parent.mkdir(parents=True, exist_ok=True)
        have = set(done.read_text().split()) if part.exists() and done.exists() else set()
        with open(part, "r+b" if have else "wb") as h:
            h.truncate(size)
        done.write_text("".join(f"{i}\n" for i in have))

        def job(i, url=url, part=part, done=done, size=size):
            data = fetch(url, i, min(size, i + CHUNK) - 1)
            fd = os.open(part, os.O_WRONLY)
            os.pwrite(fd, data, i)
            os.close(fd)
            with lock, open(done, "a") as h:
                h.write(f"{i}\n")

        for i in range(0, size, CHUNK):
            if str(i) not in have:
                total += min(size, i + CHUNK) - i
                jobs.append(pool.submit(job, i))
    t0 = time.time()
    while not all(j.done() for j in jobs):
        time.sleep(5)
        rate = got[0] / (time.time() - t0)
        print(f"{got[0] / 1e6:.0f} of {total / 1e6:.0f} MB, {rate / 1e6:.2f} MB/s, {(total - got[0]) / max(rate, 1) / 60:.0f} min left", flush=True)
    for j in jobs:
        j.result()
    for url, path, size, sha in files:
        part = Path(f"{path}.part")
        if sha and hashlib.file_digest(open(part, "rb"), "sha256").hexdigest() != sha:
            part.unlink()
            raise SystemExit(f"{path.name} was corrupted. Run this again.")
        part.rename(path)
        Path(f"{path}.done").unlink()
    print("Done")


if __name__ == "__main__":
    main()
