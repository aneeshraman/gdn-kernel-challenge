"""conv1d_decode in one pass; variants c<channels per thread>t<threads per block>."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401

_f = load_cuda([str(Path(__file__).with_name("ours.cu"))], name="conv_decode_fused").launch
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


VARIANTS = {n: make(i) for i, n in enumerate(["c2t128", "c2t256", "c4t64", "c4t128", "c4t256", "c8t32", "c8t64", "c8t128", "c8t256", "empty kernel"])}
VARIANTS["empty kernel"].limit = True
conv1d_decode = VARIANTS["c4t128"]
