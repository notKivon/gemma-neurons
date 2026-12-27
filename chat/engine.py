"""Gemma 4 E2B with feature steering. All MLX work must happen on one thread.

To amplify a feature, we push Gemma's state towards how it looks while reading that feature's
top examples, compared with ordinary text. Pushing along the autoencoder's own decoder direction
was tried first: replies broke down before most topics appeared.
"""
import csv, json, random
from pathlib import Path
import duckdb
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.gemma4_text import DecoderLayer
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "data/models/gemma-4-e2b-it-8bit"
SAE = ROOT / "data/raw/gemma-loupe/sae-gemma-4-E2B-32x-1B/language_model.layers.17/sae.safetensors"
LABELS = ROOT / "layer17_labels.csv"
EXAMPLES = ROOT / "data/raw/layer17_max_activations.parquet"
VECTORS = ROOT / "data/steer"
LAYER, TOPK = 17, 100  # where features are read
PUSH = range(10, 21)  # layers that are steered
UNIT = 0.055  # strength 1.0, as a share of the state's size at each layer
LIMIT = 0.11  # most that a whole mix may add


def load_labels():
    with open(LABELS) as f:
        rows = [r for r in csv.DictReader(f) if r["status"] not in ("failed", "unclear")]
    return {int(r["feature"]): dict(label=r["label"][0].upper() + r["label"][1:], type=r["type"], max=float(r["max_activation"])) for r in rows}


class SteeredLayer(DecoderLayer):
    """Records the layer's output, then pushes it along the steering vector."""

    def __call__(self, *args, **kwargs):
        h, kv, offset = super().__call__(*args, **kwargs)
        self.probe[self.layer_idx] = h
        if (v := self.probe["push"]) is not None:
            x = h.astype(mx.float32)
            h = (x + mx.linalg.norm(x, axis=-1, keepdims=True) * v[self.layer_idx - PUSH.start]).astype(h.dtype)
        return h, kv, offset


class Engine:
    def __init__(self):
        self.labels = load_labels()
        self.model, self.tok = load(str(MODEL))
        self.probe = {"push": None}
        for i in PUSH:
            layer = self.model.layers[i]
            layer.__class__ = SteeredLayer
            object.__setattr__(layer, "probe", self.probe)  # keep it out of the module's parameters
        w = mx.load(str(SAE))
        self.enc, self.enc_b, self.b_dec = (w[k].astype(mx.float16) for k in ("encoder.weight", "encoder.bias", "b_dec"))
        mx.eval(self.enc, self.enc_b, self.b_dec)
        self.eos = set(self.tok.eos_token_ids) | {1, 106}
        self.sampler = make_sampler(temp=1.0, top_p=0.95, top_k=64)
        self.cache, self.cached, self.cached_mix = None, [], {}
        self.vocab, self.db, self.vectors = self.tok.get_vocab(), duckdb.connect(), {}
        VECTORS.mkdir(parents=True, exist_ok=True)
        self.ordinary = self.stored("ordinary", self.ordinary_state)

    def stored(self, name, make):
        path = VECTORS / f"{name}.npy"
        if not path.exists():
            np.save(path, np.array(make()))
        return mx.array(np.load(path))

    def examples(self, features, per):
        return self.db.execute(
            "select feature, context_tokens, token_activations from read_parquet(?) where list_contains(?, feature) "
            "qualify row_number() over (partition by feature order by activation desc) <= ?", [str(EXAMPLES), features, per]).fetchall()

    def mean_state(self, rows):
        """Weighted average state at each steered layer. rows: [(token ids, weights)]"""
        size = max(len(ids) for ids, _ in rows)
        x = mx.array([[2] + ids + [0] * (size - len(ids)) for ids, _ in rows])  # 2 starts a text; readings are wrong without it
        w = mx.array([[0.0] + ws + [0.0] * (size - len(ws)) for _, ws in rows])[..., None]
        self.probe["push"] = None
        self.model.language_model.model(x)
        out = mx.stack([(self.probe[i].astype(mx.float32) * w).sum((0, 1)) / w.sum() for i in PUSH])
        mx.eval(out)
        return out

    def tokens(self, text):
        ids = [self.vocab.get(t.replace(" ", "▁")) for t in json.loads(text)]
        return None if None in ids else ids

    def ordinary_state(self):
        rows = [(ids, [float(i > 2) for i in range(len(ids))]) for _, t, _ in self.examples(random.Random(9).sample(sorted(self.labels), 120), 1) if (ids := self.tokens(t))]
        parts = [self.mean_state(rows[i:i + 20]) for i in range(0, len(rows) - 19, 20)]
        return sum(parts) / len(parts)

    def vector(self, f):
        def make():
            rows = [(ids, [max(a, 0.0) for a in json.loads(acts)]) for _, t, acts in self.examples([f], 20) if (ids := self.tokens(t))]
            v = self.mean_state(rows) - self.ordinary
            return v / mx.linalg.norm(v, axis=-1, keepdims=True)
        if f not in self.vectors:
            self.vectors[f] = self.stored(str(f), make)
        return self.vectors[f]

    def push(self, mix):
        """One vector per steered layer. Large mixes are scaled down together so replies stay readable."""
        if not mix:
            return None
        v = sum(self.vector(f) * (s * UNIT) for f, s in mix.items())
        size = mx.linalg.norm(v, axis=-1, keepdims=True)
        v = v * mx.minimum(1, LIMIT / mx.maximum(size, 1e-6))
        mx.eval(v)
        return v

    def generate(self, messages, mix, max_tokens=700, sampler=None):
        """Yield text pieces, then a final dict saying which features fired on which piece."""
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=False)
        self.probe["push"] = self.push(mix)
        # Attention memory can be reused only if it was built with the same mix.
        n = len(self.cached)
        if self.cache is None or mix != self.cached_mix or n >= len(prompt) or prompt[:n] != self.cached:
            self.cache, self.cached, n = make_prompt_cache(self.model), [], 0
        self.cached_mix = dict(mix)
        cache, self.cache = self.cache, None  # dropped if generation dies part-way
        for i in range(n, len(prompt) - 1, 1024):
            self.model(mx.array([prompt[i:min(i + 1024, len(prompt) - 1)]]), cache=cache)
            mx.eval([c.state for c in cache])
        detok = self.tok.detokenizer
        detok.reset()
        pieces, states, stopped, fed = [], [], "length", list(prompt)
        sampler = sampler or self.sampler

        def step(tok):
            """Queue one forward pass; returns the next token and layer 17's output for this one."""
            logits = self.model(tok[None], cache=cache)[:, -1].astype(mx.float32)
            nxt = sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
            h = self.probe[LAYER][0, -1]
            mx.async_eval(nxt, h)
            return nxt, h

        tok, _ = step(mx.array(prompt[-1:]))
        try:
            for i in range(max_tokens):
                # Start the next pass before reading this token, so the GPU never waits.
                ahead, h = step(tok)
                t = tok.item()
                fed.append(t)
                if t in self.eos:
                    stopped = "end"
                    break
                states.append(h)
                detok.add_token(t)
                pieces.append(detok.last_segment)
                yield pieces[-1]
                tok = ahead
            detok.finalize()
            if (tail := detok.last_segment) and pieces:
                pieces[-1] += tail
                yield tail
        finally:
            self.cache, self.cached = cache, fed
        yield dict(pieces=pieces, fired=self.fired(states), stopped=stopped)

    def fired(self, states, floor=0.15):
        """{feature: [[piece, share of its strongest known activation], ...]} for labelled features."""
        if not states:
            return {}
        x = mx.stack(states).astype(mx.float16) - self.b_dec
        acts = mx.maximum(x @ self.enc.T + self.enc_b, 0)
        idx = mx.argpartition(-acts, TOPK, axis=-1)[:, :TOPK]
        val = mx.take_along_axis(acts, idx, axis=-1)
        out = {}
        for t, (fs, vs) in enumerate(zip(idx.tolist(), val.tolist())):
            for f, v in zip(fs, vs):
                if f in self.labels and (share := v / self.labels[f]["max"]) >= floor:
                    out.setdefault(f, []).append([t, round(share, 2)])
        return out
