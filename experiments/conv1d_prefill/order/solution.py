"""The whole-row conv1d_prefill with its loads and stores in different orders, for ../duel.py. c<channels per thread>."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401

#  N, ROWS, WHEN, WIDE, STORE, L1
LIST = [(2, 0, 0, 0, 0, 0), (2, 0, 1, 0, 0, 0), (2, 0, 0, 1, 0, 0), (2, 0, 1, 1, 0, 0), (2, 1, 0, 0, 0, 0), (2, 2, 0, 0, 0, 0), (2, 0, 0, 0, 1, 0),
        (2, 0, 0, 0, 0, 1), (2, 1, 1, 0, 0, 0), (2, 2, 1, 0, 0, 0), (2, 1, 0, 0, 1, 0), (2, 2, 0, 0, 1, 0), (2, 0, 1, 0, 1, 0), (2, 1, 0, 0, 0, 1),
        (1, 0, 0, 0, 0, 0), (1, 0, 1, 0, 0, 0), (1, 1, 0, 0, 0, 0), (1, 2, 0, 0, 0, 0), (1, 0, 0, 0, 0, 1), (1, 0, 0, 0, 1, 0)]
_here = Path(__file__).parent
_src = _here / ".build" / "order.cu"
_src.parent.mkdir(exist_ok=True)
_src.write_text("#define VARIANT_LIST " + " ".join(f"V{v}" for v in LIST) + "\n" + (_here / "ours.cu").read_text())
_f = load_cuda([str(_src)], name="conv_order", build_dir=str(_src.parent)).launch
_f.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]


def make(*v):
    def conv1d_prefill(x, weight):
        B, T, C = x.shape
        y, s = torch.empty_like(x), torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
        rc = _f(*v, ptr(x), ptr(weight), ptr(y), ptr(s), B, T, stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc} for {v}")
        return y, s
    return conv1d_prefill


VARIANTS = {f"c{8 * N}" + ["", " new rows first", " newest first"][R] + (" weights first" if K else "") + (" wide weights" if D else "")
            + (" store late" if S else "") + (" skip L1" if L else ""): make(N, R, K, D, S, L) for N, R, K, D, S, L in LIST}
conv1d_prefill = VARIANTS["c16"]
