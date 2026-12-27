"""Qwen3.5-0.8B with one-pass CUDA kernels around cuBLAS matrix multiplies.

- Projections that read the same input are merged into one multiply: [qkv | z | a | b], [gate | up], [q | k | v].
- Output projections add straight into the residual stream (h += y W).
- The last layer computes only what the next-token logits need: K and V for every position, the rest for the last one.
- Decode steps run as a CUDA graph over fixed buffers.
"""
import ctypes as ct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from gdnbench.cuda import load_cuda, ptr, stream

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from submission.solution import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: E402,F401

P, I, R = ct.c_void_p, ct.c_int, ct.c_float


def _lib(file):
    return load_cuda([str(HERE / file)], name="bb_" + Path(file).stem)


def _fn(lib, name, *types):
    f = getattr(lib, name)
    f.argtypes = [*types, P]

    def call(*args):
        if f(*[ptr(a) if isinstance(a, torch.Tensor) else a for a in args], stream()):
            raise RuntimeError(f"{name}: CUDA error")
    f.restype = ct.c_int
    return call


def _void(lib, name, *types):
    f = getattr(lib, name)
    f.argtypes, f.restype = [*types, P], None
    return lambda *args: f(*[ptr(a) if isinstance(a, torch.Tensor) else a for a in args], stream())


_g = _lib("glue.cu")
norm = _void(_g, "row_norm", P, P, P, I, R)
swiglu = _void(_g, "swiglu", P, I, I)
attn_in = _void(_g, "attn_in", P, I, P, I, P, P, P, P, P, P, I, I, I, I, P, R)
attn_out = _void(_g, "attn_out", P, P, I, P, I, I)
attn1 = _void(_g, "attn1", P, P, P, P, P, P, P, I, P, I, I)
advance = _void(_g, "advance", P)
conv_pre = _fn(_lib("conv1d_prefill.cu"), "launch", P, P, P, P, I, I, I)
gdn_pre = _fn(_lib("gdn_prefill.cu"), "gdn_prefill_launch", *[P] * 7, I, I, I, I)
conv_dec = _fn(_lib("conv1d_decode.cu"), "conv1d_decode_launch", P, P, P, P, I, I, I)
gdn_dec = _fn(_lib("gdn_decode.cu"), "gdn_decode_launch", *[P] * 7, I, I, I)
rmsnorm = _fn(_lib("gated_rmsnorm.cu"), "gated_rmsnorm_launch", P, P, P, P, I, R, I)

WIDE, C, Z = 8224, 6144, 2048                  # merged row [qkv 6144 | z 2048 | a 16 | b 16]
MAX_POS = 4096 + 256


class Backbone:
    def __init__(self, weights, dims):
        W, d = weights, dims
        self.d, self.dev, self.dt = d, W["embed_tokens.weight"].device, W["embed_tokens.weight"].dtype
        assert (d.hidden, d.conv_dim, d.lin_heads, d.n_heads, d.n_kv_heads, d.head_dim, d.rotary_dim) == (1024, C, 16, 8, 2, 256, 64)
        one = lambda n: (1.0 + W[n].float()).contiguous()                                       # noqa: E731
        self.embed, self.final = W["embed_tokens.weight"], one("norm.weight")
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(gdn=t == "linear_attention", n1=one(p + "input_layernorm.weight"), n2=one(p + "post_attention_layernorm.weight"),
                     gu=torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]]), down=W[p + "mlp.down_proj.weight"])
            q = p + ("linear_attn." if L["gdn"] else "self_attn.")
            if L["gdn"]:
                L.update(wide=torch.cat([W[q + f"in_proj_{n}.weight"] for n in ("qkv", "z", "a", "b")]), out=W[q + "out_proj.weight"],
                         conv_w=W[q + "conv1d.weight"].squeeze(1).contiguous(), A=W[q + "A_log"].float().contiguous(),
                         dt=W[q + "dt_bias"].float().contiguous(), nw=W[q + "norm.weight"].float().contiguous())
            else:
                L.update(q=W[q + "q_proj.weight"], kv=torch.cat([W[q + "k_proj.weight"], W[q + "v_proj.weight"]]), out=W[q + "o_proj.weight"],
                         qkv=torch.cat([W[q + f"{n}_proj.weight"] for n in "qkv"]), qn=one(q + "q_norm.weight"), kn=one(q + "k_norm.weight"))
            self.layers.append(L)
        inv = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.dev) / d.rotary_dim))
        f = torch.arange(MAX_POS, device=self.dev, dtype=torch.float)[:, None] * inv[None]
        self.cs = torch.stack([f.cos().to(self.dt).float(), f.sin().to(self.dt).float()], -1).contiguous()    # [pos, 32, 2]
        self.bufs = {}
        self.pos = torch.zeros((), dtype=torch.int32, device=self.dev)
        self.graph, self.shape = None, None

    def buf(self, name, *shape, dtype=None):
        """A piece of a named work buffer that is kept between calls and only ever grows."""
        dtype = dtype or self.dt
        n = 1
        for s in shape:
            n *= s
        b = self.bufs.get(name)
        if b is None or b.numel() < n or b.dtype != dtype:
            self.bufs[name] = b = None
            self.graph = None                                       # a captured graph may point at the old buffer
            self.bufs[name] = b = torch.empty(n, dtype=dtype, device=self.dev)
        return b[:n].view(shape)

    def mlp(self, L, h, x):
        N = h.shape[0]
        norm(h, L["n2"], x, N, self.d.eps)
        gu = self.buf("wide", N, 7168)
        torch.mm(x, L["gu"].t(), out=gu)
        swiglu(gu, N, 3584)
        h.addmm_(gu[:, :3584], L["down"].t())

    def logits(self, h, x):
        norm(h, self.final, x, h.shape[0], self.d.eps)
        return torch.mm(x, self.embed.t())

    # ---------------------------------------------------------------- prefill
    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        d, (B, T) = self.d, input_ids.shape
        N, cap = B * T, (max_len + 63) // 64 * 64
        if self.shape != (B, cap):
            self.graph, self.shape = None, (B, cap)
        self.K = self.buf("K", len(d.attn_layers), B, 2, cap, 256)
        self.V = self.buf("V", len(d.attn_layers), B, 2, cap, 256)
        self.conv = self.buf("conv", len(d.gdn_layers), B, C, 4)
        self.S = self.buf("S", len(d.gdn_layers), B, 16, 128, 128, dtype=torch.float32)
        h = self.buf("h", N, 1024)
        torch.index_select(self.embed, 0, input_ids.reshape(-1), out=h)
        x = self.buf("x", N, 1024)
        g = a = 0
        for i, L in enumerate(self.layers):
            last = i == d.n_layers - 1
            norm(h, L["n1"], x, N, d.eps)
            if L["gdn"]:
                wide, qkv, o, y = self.buf("wide", N, WIDE), self.buf("qkv", N, C), self.buf("o", N, Z), self.buf("y", N, Z)
                torch.mm(x, L["wide"].t(), out=wide)
                conv_pre(wide, L["conv_w"], qkv, self.conv[g], B, T, WIDE)
                gdn_pre(qkv, wide[:, C + Z:], wide[:, C + Z + 16:], L["A"], L["dt"], self.S[g], o, B, T, 16, WIDE)
                rmsnorm(o, wide[:, C:], L["nw"], y, N * 16, d.eps, WIDE)
                g += 1
            elif not last:
                wide, Q = self.buf("wide", N, 5120), self.buf("Q", B, 8, T, 256)
                torch.mm(x, L["qkv"].t(), out=wide)
                attn_in(wide, 5120, wide[:, 4096:], 5120, L["qn"], L["kn"], self.cs, Q, self.K[a], self.V[a], B, T, cap, 0, None, d.eps)
                o = F.scaled_dot_product_attention(Q, self.K[a, :, :, :T], self.V[a, :, :, :T], is_causal=True, enable_gqa=True, scale=0.0625)
                y = self.buf("y", N, 2048)
                attn_out(o.contiguous(), wide, 5120, y, B, T)
                a += 1
            else:                                                   # only the last position goes on from here
                kv, q1, Q = self.buf("wide", N, 1024), self.buf("q1", B, 4096), self.buf("Q", B, 8, 1, 256)
                torch.mm(x, L["kv"].t(), out=kv)
                torch.mm(x.view(B, T, 1024)[:, -1], L["q"].t(), out=q1)
                attn_in(None, 0, kv, 1024, L["qn"], L["kn"], self.cs, None, self.K[a], self.V[a], B, T, cap, 0, None, d.eps)
                self.q_only(L, q1, Q, B, T - 1)
                o = F.scaled_dot_product_attention(Q, self.K[a, :, :, :T], self.V[a, :, :, :T], enable_gqa=True, scale=0.0625)
                y = self.buf("y", B, 2048)
                attn_out(o.contiguous(), q1, 4096, y, B, 1)
                h, x = h.view(B, T, 1024)[:, -1].contiguous(), x[:B]
            h.addmm_(y, L["out"].t())
            self.mlp(L, h, x)
        self.pos.fill_(T)
        self.ready = False
        return self.logits(h, x)

    def q_only(self, L, q1, Q, B, pos):
        # attn_in also wants k, v rows: give it scratch ones (they land in a scratch cache)
        s = self.buf("scratch", 3, B, 2, 1, 256)
        attn_in(q1, 4096, s[2], 512, L["qn"], L["kn"], self.cs[pos:], Q, s[0], s[1], B, 1, 1, 0, None, self.d.eps)

    # ---------------------------------------------------------------- decode
    def step(self, ids):
        d, (B, cap) = self.d, self.shape
        h = torch.index_select(self.embed, 0, ids)
        x = self.buf("dx", B, 1024)
        wide, qkv, o, y = self.buf("dwide", B, WIDE), self.buf("dqkv", B, C), self.buf("do", B, Z), self.buf("dy", B, 2048)
        Q, segs = self.buf("dQ", B, 8, 1, 256), cap // 64
        parts, sums = self.buf("parts", B * 2 * segs, 16, dtype=torch.float32), self.buf("sums", B * 2 * segs, 256, 4, dtype=torch.float32)
        g = a = 0
        for L in self.layers:
            norm(h, L["n1"], x, B, d.eps)
            if L["gdn"]:
                torch.mm(x, L["wide"].t(), out=wide)
                conv_dec(wide, self.conv[g], L["conv_w"], qkv, B, C, WIDE)
                gdn_dec(qkv, wide[:, C + Z:], wide[:, C + Z + 16:], L["A"], L["dt"], self.S[g], o, B, 16, WIDE)
                rmsnorm(o, wide[:, C:], L["nw"], y, B * 16, d.eps, WIDE)
                g += 1
            else:
                w = wide.view(-1)[:B * 5120].view(B, 5120)
                torch.mm(x, L["qkv"].t(), out=w)
                attn_in(w, 5120, w[:, 4096:], 5120, L["qn"], L["kn"], self.cs, Q, self.K[a], self.V[a], B, 1, cap, 0, self.pos, d.eps)
                attn1(Q, self.K[a], self.V[a], self.pos, parts, sums, w, 5120, y, B, cap)
                a += 1
            h.addmm_(y, L["out"].t())
            norm(h, L["n2"], x, B, d.eps)
            gu = wide.view(-1)[:B * 7168].view(B, 7168)
            torch.mm(x, L["gu"].t(), out=gu)
            swiglu(gu, B, 3584)
            h.addmm_(gu[:, :3584], L["down"].t())
        advance(self.pos)
        return self.logits(h, x)

    @torch.no_grad()
    def decode(self, input_ids):
        if self.graph is None:
            B, cap = self.shape
            self.ids = input_ids.clone()
            keep = [t.clone() for t in (self.conv, self.S)]          # the warm-up step changes these
            pos = self.pos.clone()
            self.out = self.step(self.ids)
            self.conv.copy_(keep[0]); self.S.copy_(keep[1]); self.pos.copy_(pos)
            del keep
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.out = self.step(self.ids)
            self.graph = graph
        self.ids.copy_(input_ids)
        self.graph.replay()
        return self.out.clone()
