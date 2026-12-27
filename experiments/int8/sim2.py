"""Which cheaper number formats keep the model's answers? The prefill's and the decode's formats are set separately.
Same comparison as evaluate.py (top-1 agreement and KL against the base model). python sim2.py submission --vars a,b"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench import model as M  # noqa: E402
from gdnbench.e2e_bench import DATA, _compare, load_test_set, make_test_set  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

print(torch.cuda.get_device_properties(0).name)
W, dims = load_weights(model_path()), load_dims(model_path())
base = M.Qwen35(W, dims)
kind, group_of = {}, {}                         # weight -> mlp / mix / head;  weight -> its input's name (merged multiplies share one)
for i, L in enumerate(base.layers):
    for k in ("gate", "up", "down", "qkv", "z", "a", "b", "out", "q", "k", "v", "o"):
        if k in L:
            kind[id(L[k])] = "mlp" if k in ("gate", "up", "down") else "mix"
            group_of[id(L[k])] = (i, "gu" if k in ("gate", "up") else k if k in ("down", "out", "o") else "in")
kind[id(base.embed)] = "head"
cur = dict(cfg=None, decode=False, calib=None)
cache = {}
spike_stat = []

# ---- number formats
def fp8(x, top):                                # e4m3 with one scale for the whole tensor; `top` maps to 448, the largest value
    s = 448.0 / top
    return (x.float() * s).clamp(-448, 448).to(torch.float8_e4m3fn).float() / s

def ints(w, bits, group):
    O, I = w.shape
    x = w.float().view(O, -1, group or I)
    top, m = x.abs().amax(-1, keepdim=True).clamp_min(1e-12), 2 ** (bits - 1) - 1
    best = err = None
    for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6) if bits < 8 else (1.0, 0.95, 0.9):
        s = top * f / m
        y = (x / s).round().clamp(-m - 1, m) * s
        e = ((y - x) ** 2).sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best.view(O, I)

def gptq(w, H, fmt, damp=0.01):
    """Round column by column and let the columns still to come make up for each error (GPTQ, Frantar et al. 2022)."""
    w, I = w.float().clone(), w.shape[1]
    H = H.clone()
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    H += torch.eye(I, device=H.device) * H.diagonal().mean() * damp
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    q, step = torch.empty_like(w), 32
    if fmt == "fp8":
        top = w.abs().max()
        rnd = lambda c, s: fp8(c, top)                                                          # noqa: E731
    elif fmt == "i8row":
        full = w.abs().amax(1).clamp_min(1e-12) / 127
        rnd = lambda c, s: (c / full).round().clamp(-127, 127) * full                           # noqa: E731
    else:                                                                                        # ("i", bits): one scale per 32 inputs
        m = 2 ** (fmt[1] - 1) - 1
        rnd = lambda c, s: (c / s).round().clamp(-m - 1, m) * s                                 # noqa: E731
    for b in range(0, I, step):
        e = b + step
        w1, E, U1 = w[:, b:e].clone(), torch.empty_like(w[:, b:e]), U[b:e, b:e]
        s = None
        if fmt not in ("fp8", "i8row"):
            top, best = w1.abs().amax(1).clamp_min(1e-12), None
            for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7):
                t = top * f / m
                r = ((rnd(w1, t[:, None]) - w1) ** 2).sum(1)
                s, best = (t, r) if best is None else (torch.where(r < best, t, s), torch.minimum(r, best))
        for i in range(step):
            c = rnd(w1[:, i], s)
            d = (w1[:, i] - c) / U1[i, i]
            w1[:, i + 1:] -= d[:, None] * U1[i, i + 1:]
            q[:, b + i], E[:, i] = c, d
        w[:, e:] -= E @ U[b:e, e:]
    return q

# ---- what each variant does: prefill format per kind, decode weight bits and method, KV bits (K, V), state bits
NOW = dict(pre={}, w=8, kv=(8, 8), s=0)
V = {
    "now": NOW,
    "fp8": NOW | dict(pre=dict(mlp="fp8", mix="fp8")),
    "fp8 gptq": NOW | dict(pre=dict(mlp="fp8 gptq", mix="fp8 gptq")),
    "fp8 mlp": NOW | dict(pre=dict(mlp="fp8")),
    "fp8 mlp gptq": NOW | dict(pre=dict(mlp="fp8 gptq")),
    "int8 a.5": NOW | dict(pre=dict(mlp="int8 .5", mix="int8 .5")),
    "int8 a1": NOW | dict(pre=dict(mlp="int8 1", mix="int8 1")),
    "int8 a.5 gptq": NOW | dict(pre=dict(mlp="int8 .5 gptq", mix="int8 .5 gptq")),
    "int8 a1 gptq": NOW | dict(pre=dict(mlp="int8 1 gptq", mix="int8 1 gptq")),
    "int8 a1 gptq mlp": NOW | dict(pre=dict(mlp="int8 1 gptq")),
    "state8": NOW | dict(s=8),
    "kv4": NOW | dict(kv=(4, 4)),
    "k8 v4": NOW | dict(kv=(8, 4)),
    "w6 gptq": NOW | dict(w=6),
    "w5 gptq": NOW | dict(w=5),
    "int8 a.5 gptq mlp": NOW | dict(pre=dict(mlp="int8 .5 gptq")),
    "fp8 gptq in+gu": NOW | dict(pre=dict([("in", "fp8 gptq"), ("gu", "fp8 gptq")])),
    "fp8 gptq out+down": NOW | dict(pre=dict([("out", "fp8 gptq"), ("down", "fp8 gptq")])),
    "in+gu int8 out+down fp8": NOW | dict(pre=dict([("in", "int8 .5 gptq"), ("gu", "int8 .5 gptq"), ("out", "fp8 gptq"), ("down", "fp8 gptq")])),
    "in+gu fp8 out+down int8": NOW | dict(pre=dict([("in", "fp8 gptq"), ("gu", "fp8 gptq"), ("out", "int8 .5 gptq"), ("down", "int8 .5 gptq")])),
    "i8 mlp+in": NOW | dict(pre=dict([("mlp", "int8 .5 gptq"), ("in", "int8 .5 gptq")])),
    "i8 mlp fp8 mix": NOW | dict(pre=dict(mlp="int8 .5 gptq", mix="fp8 gptq")),
    "i8 mlp + w6": NOW | dict(pre=dict(mlp="int8 .5 gptq"), w=6),
    "i8 mlp + state8": NOW | dict(pre=dict(mlp="int8 .5 gptq"), s=8),
    "i8 mlp+in + w6": NOW | dict(pre=dict([("mlp", "int8 .5 gptq"), ("in", "int8 .5 gptq")]), w=6),
    "i8 mlp+in + state8": NOW | dict(pre=dict([("mlp", "int8 .5 gptq"), ("in", "int8 .5 gptq")]), s=8),
    "gin plain": NOW | dict(pre=dict(gin="int8 0")), "gu plain": NOW | dict(pre=dict(gu="int8 0")), "down plain": NOW | dict(pre=dict(down="int8 0")),
    "gin+gu plain": NOW | dict(pre=dict(gin="int8 0", gu="int8 0")),
    "down x only": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 0 xonly")),
    "down eq.5": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 .5")),
    "down eq.75": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 .75")),
    "down eq1": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 1")),
    "down eq.5 gptq": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 .5 gptq")),
    "down spikes4": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 0 spikes4")),
    "down spikes8": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 0 spikes8")),
    "down spikes16": NOW | dict(pre=dict(gin="int8 0", gu="int8 0", down="int8 0 spikes16")),
    "all spikes8": NOW | dict(pre=dict(gin="int8 0 spikes8", gu="int8 0 spikes8", down="int8 0 spikes8")),
    "gin+mlp plain": NOW | dict(pre=dict([("gin", "int8 0"), ("mlp", "int8 0")])),                       # GDN input projections and MLPs
    "gin+mlp eq": NOW | dict(pre=dict([("gin", "int8 .5"), ("mlp", "int8 .5")])),
    "gin+mlp gptq": NOW | dict(pre=dict([("gin", "int8 0 gptq"), ("mlp", "int8 0 gptq")])),
    "gin+mlp eq gptq": NOW | dict(pre=dict([("gin", "int8 .5 gptq"), ("mlp", "int8 .5 gptq")])),
    "fp8 gptq + w6": NOW | dict(pre=dict(mlp="fp8 gptq", mix="fp8 gptq"), w=6),
    "fp8 gptq + state8": NOW | dict(pre=dict(mlp="fp8 gptq", mix="fp8 gptq"), s=8),
    "fp8 gptq + w6 + state8": NOW | dict(pre=dict(mlp="fp8 gptq", mix="fp8 gptq"), w=6, s=8),
}
V |= {f"only {i}": NOW | dict(pre=dict([("in", "int8 .5 gptq"), ("mlp", "int8 .5 gptq")]), only=i) for i in range(24)}      # one layer in 8 bits
V |= {f"only {k}": NOW | dict(pre={k: "int8 .5 gptq"}) for k in ("in", "gu", "down")}
V = {k: V[k] for k in sys.argv[sys.argv.index("--vars") + 1].split(",")}
stats = {}                                      # input name -> [largest |x| per channel, X^T X, tokens]


def cached(key, f):
    if key not in cache:
        cache[key] = f()
    return cache[key]


def prefill_mul(x, w, how):
    amax, H, _ = stats[group_of[id(w)]]
    p = how.split()
    if p[0] == "fp8":
        wq = cached((id(w), how), lambda: gptq(w, H, "fp8") if "gptq" in p else fp8(w, w.abs().max().float()))
        return TF.linear(fp8(x, amax.max() * 2), wq)
    s = cached((group_of[id(w)], p[1]), lambda: amax.clamp_min(amax.max() * 1e-4) ** float(p[1]))
    wq = w.float() * s if "xonly" in p else \
        cached((id(w), how), lambda: gptq(w * s, H / s / s[:, None], "i8row") if "gptq" in p else ints(w * s, 8, 0))
    y = x.float() / s
    top = y.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    sp = [int(k[6:]) for k in p if k.startswith("spikes")]
    if sp:                                          # up to so many numbers per row stay exact, if the rest then fits a finer scale
        a, best = y.abs(), top
        for f in (2, 4, 8):
            best = torch.where((a > top / f).sum(-1, keepdim=True) <= sp[0], top / f, best)
        spike_stat.append((top / best).mean())
        z = y.clamp(-best, best)
        return TF.linear((z / (best / 127)).round() * (best / 127) + (y - z), wq)
    t = top / 127
    return TF.linear((y / t).round() * t, wq)


class Shim:
    def __getattr__(self, n):
        return getattr(TF, n)

    @staticmethod
    def linear(x, w):
        if cur["calib"] and id(w) in group_of and group_of[id(w)] not in cur["calib"]:
            cur["calib"].add(group_of[id(w)])
            f = x.float().reshape(-1, x.shape[-1])
            st = stats.setdefault(group_of[id(w)], [0, 0, 0])
            st[0], st[1], st[2] = torch.maximum(f.abs().amax(0), torch.as_tensor(st[0], device=f.device)), st[1] + f.T @ f, st[2] + len(f)
        c, k = cur["cfg"], kind[id(w)]
        if c is None:
            return TF.linear(x, w)
        if k == "head":
            return TF.linear(x, cached((id(w), 8), lambda: ints(w, 8, 32).to(w.dtype)))
        if cur["decode"]:
            b = c["w"]
            f = (lambda: ints(w, 8, 32).to(w.dtype)) if b == 8 else lambda: gptq(w, stats[group_of[id(w)]][1], ("i", b)).to(w.dtype)
            return TF.linear(x, cached((id(w), b), f))
        g = {"o": "out"}.get(group_of[id(w)][1], group_of[id(w)][1])
        gdn = base.layers[group_of[id(w)][0]]["type"] == "linear_attention"
        how = c["pre"].get(k) or c["pre"].get(g) or (c["pre"].get("gin") if g == "in" and gdn else None)
        if how and c.get("only", group_of[id(w)][0]) != group_of[id(w)][0]:
            how = None
        return prefill_mul(x, w, how).to(x.dtype) if how else TF.linear(x, w)

    @staticmethod
    def scaled_dot_product_attention(q, K, V, **kw):
        if cur["cfg"] and cur["decode"]:
            def r(x, bits):
                y, m = x.float().reshape(*x.shape[:-1], -1, 32), 2 ** (bits - 1) - 1
                s = y.abs().amax(-1, keepdim=True).clamp_min(1e-12) / m
                return ((y / s).round() * s).reshape(x.shape).to(x.dtype)
            K, V = r(K, cur["cfg"]["kv"][0]), r(V, cur["cfg"]["kv"][1])
        return TF.scaled_dot_product_attention(q, K, V, **kw)


M.F = Shim()
ref, fast = baseline_slots(), load_submission(sys.argv[1]).slots
toks = json.load(open(os.path.join(DATA, "eval_tokens.json")))["token_ids"]
texts = json.load(open(os.path.join(ROOT, "experiments", "backbone", "tokens.json")))


def write(windows, steps, seed):                 # prose the model writes itself
    ids = torch.tensor(windows, device="cuda")
    c = base.new_cache(len(windows), len(windows[0]) + steps + 1)
    lg, seq, g = base.forward(ids, c, fast)[:, -1], [ids], torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        top, idx = lg.float().topk(50, -1)
        seq.append(idx.gather(-1, torch.multinomial(top.softmax(-1), 1, generator=g)))
        lg = base.forward(seq[-1], c, fast)[:, -1]
    return torch.cat(seq, 1).tolist()


with torch.no_grad():
    t0 = time.time()
    # calibration text: other files and other generated prose than the test uses
    cal = write([toks[i * 25 + 7:i * 25 + 31] for i in range(24)], 480, 77)
    cal += [t[k:k + 500] for t in texts[::4] for k in range(0, len(t) - 500, 4000)][:40]
    for k in range(0, len(cal), 16):
        rows = cal[k:k + 16]
        n = min(map(len, rows))
        cur["calib"] = {None}
        base.forward(torch.tensor([r[:n] for r in rows], device="cuda"), base.new_cache(len(rows), n), fast)
        cur["calib"] = None
    print(f"calibrated on {next(iter(stats.values()))[2]} tokens, {time.time() - t0:.0f} s; largest / typical channel maximum of the inputs:",
          {k[1]: round(float((stats[k][0].max() / stats[k][0].median()))) for k in list(stats)[:4] + list(stats)[9:12]})
    prose = write([toks[i * 14:i * 14 + 48] for i in range(64)], 600, 0)
sets = load_test_set()
held = [t for i, t in enumerate(texts) if i % 4]
big = make_test_set(held, [(32, 256, 48), (32, 512, 48), (32, 64, 48), (4, 3000, 48)], seed=5)["batches"] + \
    make_test_set(prose, [(32, 256, 48), (32, 512, 48), (32, 64, 48)], seed=6)["batches"]
sets += [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda")) for b in big]
if "--short" in sys.argv:                       # a quarter of the steps
    sets = [(p, c[:, :max(4, c.shape[1] // 4)]) for p, c in sets]
stat = {n: [0, 0, 0.0, 0, 0] for n in V}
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
                if cfg["s"] and j % 16 == 0:                                    # the state is stored rounded, once in 16 steps
                    for i, S in c.ssm.items():
                        y = S.reshape(*S.shape[:-1], -1, 32)
                        s = y.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
                        S.copy_(((y / s).round() * s).reshape(S.shape))
                ok, _, kl, _ = _compare(lb[j], ls, dims.vocab)
                s = stat[name]
                s[0] += B; s[1] += (~ok).sum(); s[2] += kl.sum()
                if j == 0:
                    s[3] += B; s[4] += (~ok).sum()
            del c
print(f"tests {time.time() - t0:.0f} s")
for n, (p, miss, kl, pp, pm) in stat.items():
    print(f"RESULT {n:18} agreement {1 - int(miss) / p:.4f}  ({int(miss)} of {p} differ; first token {int(pm)} of {pp})  KL {float(kl) / p:.1e}")
if spike_stat:
    print(f"spikes make the scale {float(torch.stack(spike_stat).mean()):.2f}x finer on average")
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
