"""All five kernels, one CUDA kernel launch each (conv1d_prefill is custom_v2's), and the full model (qwen_backbone.py).
gdn_prefill needs bf16 Tensor Cores (Ampere or newer, so not a T4)."""
import ctypes as ct
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from qwen_backbone import Backbone  # noqa: F401


def _load(file, func, n_ptr, n_int, n_float=0):
    f = getattr(load_cuda([str(Path(__file__).with_name(file))], name=Path(file).stem), func)
    f.argtypes = [ct.c_void_p] * n_ptr + [ct.c_int] * n_int + [ct.c_float] * n_float + [ct.c_void_p]
    f.restype = ct.c_int

    def launch(*args):
        rc = f(*args, stream())
        if rc:
            raise RuntimeError(f"{func}: CUDA error {rc}")
    return launch


_conv1d_prefill = _load("conv1d_prefill.cu", "launch", 4, 2)
_conv1d_decode = _load("conv1d_decode.cu", "conv1d_decode_launch", 4, 2)
_gdn_prefill = _load("gdn_prefill.cu", "gdn_prefill_launch", 7, 3)
_gdn_decode = _load("gdn_decode.cu", "gdn_decode_launch", 7, 2)
_gated_rmsnorm = _load("gated_rmsnorm.cu", "gated_rmsnorm_launch", 4, 1, 1)


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    y = torch.empty_like(x)
    state = torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
    _conv1d_prefill(ptr(x), ptr(weight), ptr(y), ptr(state), B, T)
    return y, state


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    assert C % 256 == 0 and conv_state.shape[-1] == 4
    y = torch.empty_like(x)
    _conv1d_decode(ptr(x), ptr(conv_state), ptr(weight), ptr(y), B, C)
    return y


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    B, T, C = qkv.shape
    H = A_log.numel()
    assert C == 3 * H * 128
    o = torch.empty((B, T, H, 128), device=qkv.device, dtype=qkv.dtype)
    state = torch.empty((B, H, 128, 128), device=qkv.device, dtype=torch.float32)
    _gdn_prefill(ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(o), B, T, H)
    return o, state


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B, H, D, _ = state.shape
    assert D == 128
    o = torch.empty((B, H, D), device=qkv.device, dtype=qkv.dtype)
    _gdn_decode(ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(o), B, H)
    return o


def gated_rmsnorm(x, z, weight, eps):
    assert x.shape[-1] == 128
    y = torch.empty_like(x)
    _gated_rmsnorm(ptr(x), ptr(z), ptr(weight), ptr(y), x.shape[0], eps)
    return y
