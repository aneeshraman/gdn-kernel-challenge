"""gdn_prefill with other splits of the work: W worker + P helper warps per block, a head spread over 8/W blocks.
The submission uses W=2, P=2 for one long prompt and W=4, P=3 otherwise; an L4 has fewer processors than an L40S."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_decode  # noqa: F401  (not tested here)


def make(w, p):
    f = load_cuda([str(Path(__file__).with_name("ours.cu"))], name=f"l4_{w}_{p}", extra_flags=[f"-DWARPS={w}", f"-DHELPERS={p}"]).gdn_prefill_launch
    f.argtypes, f.restype = [ct.c_void_p] * 7 + [ct.c_int] * 3 + [ct.c_void_p], ct.c_int

    def gdn_prefill(qkv, a, b, A_log, dt_bias):
        B, T, _ = qkv.shape
        H = A_log.numel()
        o = torch.empty((B, T, H, 128), device=qkv.device, dtype=qkv.dtype)
        state = torch.empty((B, H, 128, 128), device=qkv.device, dtype=torch.float32)
        assert f(ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(o), B, T, H, stream()) == 0
        return o, state
    return gdn_prefill


VARIANTS = {f"{w}w{p}h": make(w, p) for w, p in ((2, 2), (2, 1), (2, 3), (4, 2), (4, 3), (8, 3))}
gdn_prefill = VARIANTS["4w3h"]
