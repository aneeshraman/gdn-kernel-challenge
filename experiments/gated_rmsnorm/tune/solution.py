"""gated_rmsnorm in one pass; variants e<elements per lane>w<warps per block>."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, conv1d_prefill, gdn_decode, gdn_prefill  # noqa: F401

_f = load_cuda([str(Path(__file__).with_name("ours.cu"))], name="rmsnorm_tune").launch
_f.argtypes = [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int, ct.c_float, ct.c_void_p]
_f.restype = ct.c_int


def make(v):
    def gated_rmsnorm(x, z, weight, eps):
        y = torch.empty_like(x)
        rc = _f(v, ptr(x), ptr(z), ptr(weight), ptr(y), x.shape[0], eps, stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
        return y
    return gated_rmsnorm


VARIANTS = {n: make(i) for i, n in enumerate(['e4w1', 'e4w2', 'e4w8', 'e8w1', 'e16w4', 'e16w16', 'e32w2', 'e32w4', 'just moving the data'])}
VARIANTS["just moving the data"].limit = True
gated_rmsnorm = VARIANTS["e16w4"]
