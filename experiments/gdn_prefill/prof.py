"""Cycles per chunk spent in each stage of a fused gdn_prefill, measured by one thread. Usage: prof.py DIR/ours.cu"""
import argparse
import ctypes as ct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
import torch
from gdnbench.cuda import load_cuda, ptr, stream
ap = argparse.ArgumentParser(); ap.add_argument("cu"); ap.add_argument("--warps", default="2,4,8"); ap.add_argument("--defs", default=""); ap.add_argument("--out"); a = ap.parse_args()
names = [(0, "helper: barrier wait"), (11, "helper: store q, k + squares"), (7, "helper: next loads + sums"), (8, "helper: norms, gates"),
         (9, "helper: k.k, q.k products"), (10, "helper: build L, W"), (1, "helper: solve M"), (2, "worker: barrier wait"),
         (12, "worker: use values"), (13, "worker: next loads"), (4, "worker: read state"), (5, "worker: solve + output"),
         (6, "worker: write state"), (3, "worker: loop end")]
B, T, H = 1, 16384, 16
q = torch.nn.functional.silu(torch.randn(B, T, 3 * H * 128, device="cuda") * 1.5).bfloat16()
x, y = torch.randn(B, T, H, device="cuda").bfloat16(), torch.randn(B, T, H, device="cuda").bfloat16()
A, dt = torch.zeros(H, device="cuda"), torch.zeros(H, device="cuda") - 3
s, o = torch.empty(B, H, 128, 128, device="cuda"), torch.empty(B, T, H, 128, device="cuda", dtype=torch.bfloat16)
buf = (ct.c_uint * 16)()
cols = {}
for tag in a.defs.split(","):
    lib = load_cuda([a.cu], name="prof", extra_flags=["-DPROF"] + [f"-D{d}" for d in tag.split("+") if d])
    f = lib.launch; f.argtypes = [ct.c_int] + [ct.c_void_p] * 7 + [ct.c_int] * 3 + [ct.c_void_p]
    for w in map(int, a.warps.split(",")):
        for rep in range(3):
            torch.empty(200 << 20, dtype=torch.uint8, device="cuda").zero_()           # flush the L2 cache
            lib.prof_get(buf, 1)
            f(w, ptr(q), ptr(x), ptr(y), ptr(A), ptr(dt), ptr(s), ptr(o), B, T, H, stream()); torch.cuda.synchronize()
            lib.prof_get(buf, 0)
        cols[f"{tag or 'full'}/w{w}"] = [buf[i] / (T / 16) for i, _ in names]
print(" " * 30 + "".join(f"{k:>18}" for k in cols))
for n, (_, name) in enumerate(names):
    print(f"{name:30}" + "".join(f"{c[n]:18.0f}" for c in cols.values()))
print(f"{'worker total':30}" + "".join(f"{sum(c[7:]):18.0f}" for c in cols.values()))
if a.out:
    open(a.out, "w").write("{}")
