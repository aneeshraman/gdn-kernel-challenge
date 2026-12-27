"""conv1d_decode in one pass; variants c<channels per thread>t<threads per block>."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401

_f = load_cuda([str(Path(__file__).with_name("ours.cu"))], name="conv_decode_tune").launch
_f.argtypes = [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_void_p]
_f.restype = ct.c_int


def make(v):
    def conv1d_decode(x, conv_state, weight):
        B, C = x.shape
        assert C % 2048 == 0 and conv_state.shape[-1] == 4
        y = torch.empty_like(x)
        rc = _f(v, ptr(x), ptr(conv_state), ptr(weight), ptr(y), B, C, stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
        return y
    return conv1d_decode


VARIANTS = {n: make(i) for i, n in enumerate(['c2t64', 'c2t128', 'c2t256', 'c2t512', 'c1t128', 'c1t256', 'c1t512', 'just moving the data'])}
VARIANTS["just moving the data"].limit = True
conv1d_decode = VARIANTS["c2t128"]
