"""The whole-row conv1d_prefill on its own, for evaluate_scored.py, evaluate.py, compare.py and ../duel.py. The other kernels are the baseline's."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401


_launch = load_cuda([str(Path(__file__).with_name("conv1d_prefill.cu"))], name="conv1d_prefill").launch
_launch.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
_launch.restype = ct.c_int


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    y = torch.empty_like(x)
    state = torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
    rc = _launch(ptr(x), ptr(weight), ptr(y), ptr(state), B, T, stream())
    if rc:
        raise RuntimeError(f"conv1d_prefill: CUDA error {rc}")
    return y, state
