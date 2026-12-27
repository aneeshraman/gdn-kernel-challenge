"""pmm.cu against cuBLAS on the model's shapes: python bench_pmm.py DIR [DIR ...]"""
import ctypes as ct
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402
from gdnbench.cuda import load_cuda, ptr, stream  # noqa: E402

print(torch.cuda.get_device_properties(0))
bf, dev = torch.bfloat16, "cuda"
libs = {}
for d in [a for a in sys.argv[1:] if os.path.isdir(a.split(":")[0])]:
    path, _, flags = d.partition(":")
    f = load_cuda([os.path.join(path, "pmm.cu")], name="b_pmm", extra_flags=[f"-D{x}" for x in flags.split("+") if x]).pmm
    P, I = ct.c_void_p, ct.c_int
    f.argtypes, f.restype = [I, P, I, P, P, P, I, I, I, I, ct.c_float, P], I
    libs[d] = f


def timed(fns, rounds=6, reps=4):
    """Median time of each function; they take turns, a few runs each, so that heat and clock changes hit all of them."""
    t = [[] for _ in fns]
    for r in range(rounds + 1):
        for i, fn in enumerate(fns):
            for k in range(reps):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); fn(); b.record(); b.synchronize()
                if r and k:
                    t[i].append(a.elapsed_time(b))
    return [statistics.median(x) for x in t]


import subprocess, threading, time  # noqa: E401,E402


def watch():
    r = subprocess.run('nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,clocks_event_reasons.active --format=csv,noheader -lms 700 & sleep 24; kill %1 2>/dev/null; kill $!', shell=True, capture_output=True, text=True, executable='/bin/bash')
    print('\n'.join(r.stdout.split('\n')[::2]))


th = threading.Thread(target=watch); th.start()
print(f"{'':34}{'cuBLAS':>18}" + "".join(f"{d[-18:]:>19}" for d in libs))
for N in (32768, 1024, 512):
    for name, mode, inp, O in (("wide (norm)", 0, 1024, 8224), ("gate+up (norm, SwiGLU)", 1, 1024, 7168), ("down (residual)", 2, 3584, 1024), ("out (residual)", 2, 2048, 1024)):
        X = torch.randn(N, inp, device=dev, dtype=bf)
        W = torch.randn(O, inp, device=dev, dtype=bf) * 0.03
        w1 = torch.rand(1024, device=dev) + 0.5
        ys = 3584 if mode == 1 else O
        h0 = torch.randn(N, ys, device=dev, dtype=bf)
        out = torch.empty(N, O, device=dev, dtype=bf)
        flop = 2 * N * inp * O
        fns, errs = [lambda: torch.mm(X, W.t(), out=out)], [0.0]
        xn = X.float()
        if mode < 2:
            xn = xn * torch.rsqrt(xn.pow(2).mean(-1, keepdim=True) + 1e-6) * w1
        ref = xn @ W.float().t()
        if mode == 1:
            r = ref.view(N, -1, 2, 8)
            ref = (torch.nn.functional.silu(r[:, :, 0]) * r[:, :, 1]).reshape(N, -1)
        if mode == 2:
            ref = ref + h0.float()
        Wn = (W.float() * w1).to(bf) if mode < 2 else W
        for d, f in libs.items():
            Y = h0.clone()
            sq = X.float().pow(2).view(N, 8, -1).sum(-1).contiguous()

            def go(f=f, Y=Y, sq=sq):
                assert f(mode, ptr(X), inp, ptr(Wn), ptr(sq), ptr(Y), ys, N, O, inp, 1e-6, stream()) == 0
            go()
            err = ((Y.float() - ref).norm() / ref.norm()).item()
            if mode == 2 and ((sq.sum(-1) - Y.float().pow(2).sum(-1)).abs() / sq.sum(-1)).max() > 1e-3:
                err = 1.0
            fns.append(go); errs.append(err)
        ms = timed(fns)
        print(f"{N:6} {name:27}" + "".join(f"{m:9.3f} ({flop / m / 1e9:4.0f}T)" + ("" if e < 6e-3 else f" WRONG {e:.1e}") for m, e in zip(ms, errs)))
        del X, W, h0, out, ref, xn, fns
th.join()
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
