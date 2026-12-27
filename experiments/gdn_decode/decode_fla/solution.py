"""Comparison only: flash-linear-attention's fused_recurrent gated delta rule kernel (MIT licence, (c) Songlin Yang,
Yu Zhang, Zhiyuan Li), cut down to one token per sequence and reading q, k, v straight from the packed qkv tensor.
https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py"""
import torch
import triton
import triton.language as tl
from gdnbench.reference import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_prefill


@triton.jit
def kernel(qkv, a, b, A_log, dt_bias, S, o, scale, H: tl.constexpr, K: tl.constexpr, BV: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    NV = K // BV
    i_v, i_nh = pid % NV, pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    base = qkv + i_n * 3 * H * K + i_h * K
    p_h = S + i_nh * K * K + o_k[:, None] * K + o_v[None, :]
    b_h = tl.load(p_h)
    b_q = tl.load(base + o_k).to(tl.float32)
    b_k = tl.load(base + H * K + o_k).to(tl.float32)
    b_v = tl.load(base + 2 * H * K + o_v).to(tl.float32)
    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_beta = tl.sigmoid(tl.load(b + i_nh).to(tl.float32))
    x = tl.load(a + i_nh).to(tl.float32) + tl.load(dt_bias + i_h)
    e = tl.exp(x)
    sp = tl.where(x < 20.0, tl.log(1.0 + e) + (e - ((1.0 + e) - 1.0)) / (1.0 + e), x)      # FLA's softplus
    b_h *= tl.exp(-tl.exp(tl.load(A_log + i_h)) * sp)
    b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
    b_h += b_k[:, None] * b_v
    tl.store(o + i_nh * K + o_v, tl.sum(b_h * b_q[:, None], 0).to(o.dtype.element_ty))
    tl.store(p_h, b_h)


def make(BV):
    def gdn_decode(qkv, a, b, A_log, dt_bias, state):
        B, H, D, _ = state.shape
        o = torch.empty((B, H, D), device=qkv.device, dtype=qkv.dtype)
        kernel[(B * H * (D // BV),)](qkv, a, b, A_log, dt_bias, state, o, D ** -0.5, H, D, BV, num_warps=1)
        return o
    return gdn_decode


gdn_decode = make(8)          # FLA's own choice on GPUs other than H100/H200
VARIANTS = {"BV8": gdn_decode, "BV32": make(32)}
