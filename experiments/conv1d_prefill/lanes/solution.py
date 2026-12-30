"""conv1d_prefill in whole-row blocks, for ../duel.py. Names: s<outputs>c<channels> per thread x<groups of tokens per block>."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401

#  S, N, TILES, LANES, LATE
LIST = [(4, 1, 1, 1, 0), (4, 2, 1, 0, 0), (4, 2, 1, 1, 0), (4, 2, 1, 0, 1), (4, 2, 1, 1, 1), (4, 2, 2, 0, 0), (4, 2, 2, 1, 0),
        (4, 4, 1, 0, 0), (4, 4, 1, 1, 0), (4, 4, 2, 1, 0), (4, 4, 4, 1, 0), (2, 2, 1, 1, 0), (2, 4, 1, 1, 0), (3, 2, 1, 1, 0),
        (5, 2, 1, 1, 0), (6, 2, 1, 1, 0), (8, 2, 1, 1, 0), (6, 4, 1, 1, 0)]
_here = Path(__file__).parent
_src = _here / ".build" / "lanes.cu"
_src.parent.mkdir(exist_ok=True)
_src.write_text("#define VARIANT_LIST " + " ".join(f"V{v}" for v in LIST) + "\n" + (_here / "ours.cu").read_text())
_f = load_cuda([str(_src)], name="conv_lanes", build_dir=str(_src.parent)).launch
_f.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]


def make(*v):
    def conv1d_prefill(x, weight):
        B, T, C = x.shape
        y, s = torch.empty_like(x), torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
        rc = _f(*v, ptr(x), ptr(weight), ptr(y), ptr(s), B, T, stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc} for {v}")
        return y, s
    return conv1d_prefill


VARIANTS = {f"s{S}c{8 * N} x{K}" + (" lanes" if L else "") + (" late" if E else ""): make(S, N, K, L, E) for S, N, K, L, E in LIST}
conv1d_prefill = VARIANTS["s4c16 x1 lanes"]
