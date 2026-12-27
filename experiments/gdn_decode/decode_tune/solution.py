import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_prefill

_launch = load_cuda([str(Path(__file__).with_name("ours.cu"))], name="gdn_decode_tune").launch
_launch.argtypes = [ct.c_int] + [ct.c_void_p] * 7 + [ct.c_int] * 2 + [ct.c_void_p]
_launch.restype = ct.c_int


def make(variant):
    def gdn_decode(qkv, a, b, A_log, dt_bias, state):
        B, H, D, _ = state.shape
        assert D == 128
        o = torch.empty((B, H, D), device=qkv.device, dtype=qkv.dtype)
        rc = _launch(variant, ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(o), B, H, stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
        return o
    return gdn_decode


VARIANTS = {n: make(i) for i, n in enumerate(['w1', 'w2_inter', 'w4_inter', 'w4', 'w8_inter', 'w4_inter_keep', 'w8_inter_keep'])}
gdn_decode = VARIANTS["w4"]
