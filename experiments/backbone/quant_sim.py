"""How much top-1 agreement do cheaper number formats cost? The base model against copies of it whose matrix multiplies are
rounded to the given format, all fed the same real text. python quant_sim.py submission [--vars a,b]"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench import model as M  # noqa: E402
from gdnbench.e2e_bench import DATA, _compare, load_test_set, make_test_set  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

print(torch.cuda.get_device_properties(0))
W, dims = load_weights(model_path()), load_dims(model_path())
base = M.Qwen35(W, dims)
kind = {}
for L in base.layers:
    for k in ("gate", "up", "down", "qkv", "z", "a", "b", "out", "q", "k", "v", "o"):
        if k in L:
            kind[id(L[k])] = "mlp" if k in ("gate", "up", "down") else "mix"
kind[id(base.embed)] = "head"


def quant(w, bits, group):
    """Symmetric integers with one scale per output row and group of inputs; the scale with the least squared error of a few."""
    O, I = w.shape
    x = w.float().view(O, -1, group or I)
    top = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    m = 2 ** (bits - 1) - 1
    best, err = None, None
    for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6) if bits < 8 else (1.0, 0.95, 0.9):
        s = top * f / m
        y = (x / s).round().clamp(-m - 1, m) * s
        e = ((y - x) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, err = y, e
        else:
            best, err = torch.where(e < err, y, best), torch.minimum(e, err)
    return best.view(O, I).to(w.dtype)


def act8(x):
    s = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return ((x.float() / s).round() * s).to(x.dtype)


# name: (bits/group per kind, only in decode?, 8-bit activations for these kinds)
V = {
    "exact": ({}, True, ()),
    "w8 row": (dict(mlp=(8, 0), mix=(8, 0), head=(8, 0)), True, ()),
    "w8 g128": (dict(mlp=(8, 128), mix=(8, 128), head=(8, 128)), True, ()),
    "w8 g32": (dict(mlp=(8, 32), mix=(8, 32), head=(8, 32)), True, ()),
    "w6 g32": (dict(mlp=(6, 32), mix=(6, 32)), True, ()),
    "w4 g32 mlp": (dict(mlp=(4, 32)), True, ()),
    "head w4 g32": (dict(head=(4, 32)), True, ()),
    "head w6 g32": (dict(head=(6, 32)), True, ()),
    "prefill+decode w8 g128": (dict(mlp=(8, 128), mix=(8, 128)), False, ()),
    "kv8 g256": ({}, True, (), 256),
    "kv8 g32": ({}, True, (), 32),
    "w8 g32 + kv8 g32": (dict(mlp=(8, 32), mix=(8, 32), head=(8, 32)), True, (), 32),
    "w8 g32 + kv8 g64": (dict(mlp=(8, 32), mix=(8, 32), head=(8, 32)), True, (), 64),
    "prefill w8a8 mlp": (dict(mlp=(8, 0)), False, ("mlp",)),
    "prefill w8a8 all": (dict(mlp=(8, 0), mix=(8, 0)), False, ("mlp", "mix")),
}
if "--vars" in sys.argv:
    V = {k: V[k] for k in sys.argv[sys.argv.index("--vars") + 1].split(",")}
cache = {}
cur = dict(cfg=None, decode=False)


class Shim:
    def __getattr__(self, n):
        return getattr(TF, n)

    @staticmethod
    def linear(x, w):
        if cur["cfg"] is None:
            return TF.linear(x, w)
        fmt, only_decode, acts = cur["cfg"][:3]
        k = kind[id(w)]
        if k in fmt and (cur["decode"] or not only_decode):
            key = (id(w), fmt[k])
            if key not in cache:
                cache[key] = quant(w, *fmt[k])
            w = cache[key]
            if k in acts:
                x = act8(x)
        return TF.linear(x, w)


    @staticmethod
    def scaled_dot_product_attention(q, K, V, **kw):
        g = cur["cfg"][3] if cur["cfg"] and len(cur["cfg"]) > 3 and cur["decode"] else None
        if g:                                      # 8-bit cached keys and values, one scale per g numbers
            def r(x):
                y = x.float().reshape(*x.shape[:-1], -1, g)
                s = y.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
                return ((y / s).round() * s).reshape(x.shape).to(x.dtype)
            K, V = r(K), r(V)
        return TF.scaled_dot_product_attention(q, K, V, **kw)


M.F = Shim()
ref, fast = baseline_slots(), load_submission(sys.argv[1]).slots
toks = json.load(open(os.path.join(DATA, "eval_tokens.json")))["token_ids"]
print("eval tokens:", len(toks))
sets = load_test_set()
texts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens.json")))      # man pages, code, licences
print("extra texts:", len(texts), sum(map(len, texts)), "tokens")
# plus prose the model writes itself: sampled continuations of windows of the organizers' text
with torch.no_grad():
    ids = torch.tensor([toks[i * 14:i * 14 + 48] for i in range(64)], device="cuda")
    c = base.new_cache(64, 700)
    cur["cfg"] = None
    lg, seq = base.forward(ids, c, fast)[:, -1], [ids]
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(600):
        top, idx = lg.float().topk(50, -1)
        nxt = idx.gather(-1, torch.multinomial(top.softmax(-1), 1, generator=g))
        seq.append(nxt)
        lg = base.forward(nxt, c, fast)[:, -1]
    prose = torch.cat(seq, 1).tolist()
    del c
big = make_test_set(texts, [(32, 256, 48), (32, 512, 48), (32, 64, 48), (4, 3000, 48)], seed=5)["batches"] + \
    make_test_set(prose, [(32, 256, 48), (32, 512, 48), (32, 64, 48)], seed=6)["batches"]
sets += [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda")) for b in big]
stat = {n: [0, 0, 0.0, 0, 0] for n in V}      # positions, misses, KL sum, prefill positions, prefill misses
t0 = time.time()
with torch.no_grad():
    for prompt, cont in sets:
        (B, T), n = prompt.shape, cont.shape[1]
        cur.update(cfg=None, decode=False)
        cb = base.new_cache(B, T + n)
        lb = [base.forward(prompt, cb, ref)[:, -1]]
        lb += [base.forward(cont[:, j:j + 1], cb, ref)[:, -1] for j in range(n - 1)]
        del cb
        for name, cfg in V.items():
            cur.update(cfg=cfg, decode=False)
            c = base.new_cache(B, T + n)
            for j in range(n):
                ls = base.forward(prompt if j == 0 else cont[:, j - 1:j], c, fast)[:, -1]
                cur["decode"] = True
                ok, _, kl, _ = _compare(lb[j], ls, dims.vocab)
                s = stat[name]
                s[0] += B; s[1] += (~ok).sum(); s[2] += kl.sum()
                if j == 0:
                    s[3] += B; s[4] += (~ok).sum()
            del c
print(f"{time.time() - t0:.0f} s")
for n, (p, miss, kl, pp, pm) in stat.items():
    print(f"{n:26} agreement {1 - int(miss) / p:.4f}  ({int(miss)} of {p} differ)  KL {float(kl) / p:.1e}")
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
