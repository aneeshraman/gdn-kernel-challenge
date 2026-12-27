import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_decode

_launch = load_cuda([str(Path(__file__).with_name("ours.cu"))], name="gdn_prefill_pipe2").launch
_launch.argtypes = [ct.c_int] + [ct.c_void_p] * 7 + [ct.c_int] * 3 + [ct.c_void_p]
_launch.restype = ct.c_int


def make(warps):
    def gdn_prefill(qkv, a, b, A_log, dt_bias):
        B, T, C = qkv.shape
        H = A_log.numel()
        assert C == 3 * H * 128
        o = torch.empty((B, T, H, 128), device=qkv.device, dtype=qkv.dtype)
        s = torch.empty((B, H, 128, 128), device=qkv.device, dtype=torch.float32)
        rc = _launch(warps, ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(s), ptr(o), B, T, H, stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
        return o, s
    return gdn_prefill


gdn_prefill = make(4)
VARIANTS = {f"w{w}": make(w) for w in (1, 2, 4, 8)}
