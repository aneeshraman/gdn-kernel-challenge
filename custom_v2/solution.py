from pathlib import Path
import ctypes as ct
import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, gdn_decode, gdn_prefill, gated_rmsnorm

_lib = load_cuda([str(Path(__file__).with_name("ours.cu"))], name="custom_v2")
_launch = _lib.launch
_launch.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
_launch.restype = ct.c_int


def conv1d_prefill(x, w):
    B, T, C = x.shape
    y = torch.empty_like(x)
    s = torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
    rc = _launch(ptr(x), ptr(w), ptr(y), ptr(s), B, T, stream())
    if rc:
        raise RuntimeError(f"CUDA error {rc}")
    return y, s
