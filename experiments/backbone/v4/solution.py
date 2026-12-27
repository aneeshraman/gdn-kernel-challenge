"""Qwen3.5-0.8B as a short chain of CUDA kernels; only the prefill's attention comes from PyTorch (FlashAttention).

- Projections that read the same input are merged into one multiply: [qkv | z | a | b], [gate | up], [q | k | v].
- The multiplies (pmm.cu, qmm.cu) normalize their input and apply SwiGLU or the residual sum to their output on the way.
- The last layer computes only what the next-token logits need: K and V for every position, the rest for the last one.
- Decode steps run as a CUDA graph over fixed buffers. They are limited by memory speed, so they move fewer bytes: weights
  and attention caches in 8 bits (qmm.cu, attn_step.cu), and a Gated DeltaNet state written once in 16 steps (gdn_step.cu).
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
    return load_cuda([str(HERE / file)], name="bb4_" + Path(file).stem)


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
attn_in = _void(_g, "attn_in", P, I, P, I, P, P, P, P, P, P, I, I, I, I, R)
attn_out = _void(_g, "attn_out", P, P, I, P, I, I)
_a = _lib("attn_step.cu")
to8 = _void(_a, "to8", P, P, P, I, I, I)
attn_step = _void(_a, "attn_step", P, I, *[P] * 12, I, I, R)
advance = _void(_a, "advance", P)
qmm_ = _fn(_lib("qmm.cu"), "qmm", I, P, P, P, I, P, P, I, I, I, I, R, P, P)
pmm = _fn(_lib("pmm.cu"), "pmm", I, P, I, P, P, P, I, I, I, I, R)
gdn_step = _fn(_lib("gdn_step.cu"), "gdn_step", P, I, *[P] * 11, I, I, R)
conv_pre = _fn(_lib("conv1d_prefill.cu"), "launch", P, P, P, P, I, I, I)
gdn_pre = _fn(_lib("gdn_prefill.cu"), "gdn_prefill_launch", *[P] * 7, I, I, I, I)
rmsnorm = _fn(_lib("gated_rmsnorm.cu"), "gated_rmsnorm_launch", P, P, P, P, I, R, I)

WIDE, C, Z = 8224, 6144, 2048                  # merged row [qkv 6144 | z 2048 | a 16 | b 16]
MAX_POS = 4096 + 256
R16 = 16                                       # gdn_step.cu writes the state once in this many steps
PLAIN, SWIGLU, RESIDUAL, LOGITS = range(4)


class Q8:
    """A weight matrix [O, I] as 8-bit integers in the layout qmm.cu reads: tiles of 16 outputs x 32 inputs, one scale per
    output and tile. `order` lists which output each row computes."""

    def __init__(self, w, order=None):
        O, self.I = w.shape
        self.rows, T = O // 16, self.I // 32
        dev = w.device
        g, j, m, u, e = torch.meshgrid(*[torch.arange(n, device=dev) for n in (8, 4, 4, 2, 2)], indexing="ij")
        # lane (g, j) holds, for both 16-input halves u, 4 pairs m: rows g, g+8 at inputs 2j.., then at 2j+8..
        row = (g + 8 * (m & 1)).permute(0, 1, 3, 2, 4).reshape(-1)
        col = (16 * u + 2 * j + 8 * (m >> 1) + e).permute(0, 1, 3, 2, 4).reshape(-1)
        data, scale = [], []
        for part in torch.arange(O, device=dev).split(16384) if order is None else order.split(16384):
            x = w[part].float().view(-1, 16, T, 32).transpose(1, 2)                                # [rows, T, 16, 32]
            s = (x.abs().amax(-1) * (256 / 127)).half()                                             # stored times 256
            q = (x / (s.float() / 256).clamp_min(1e-9)[..., None]).round().clamp(-127, 127).to(torch.int8)
            data.append(q[:, :, row, col])
            scale.append(torch.stack([s[..., :8], s[..., 8:]], -1))
        self.data, self.scale = torch.cat(data).contiguous(), torch.cat(scale).contiguous()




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
            pairs = torch.arange(3584, device=self.dev).view(-1, 8)          # a tile holds 8 gate rows, then the same 8 "up" rows
            L["gu"] = L["gu"][torch.cat([pairs, pairs + 3584], 1).reshape(-1)]
            L.update(gu8=Q8(L["gu"]), down8=Q8(L["down"]), out8=Q8(L["out"]),
                     in8=Q8(L["wide"] if L["gdn"] else L["qkv"]))
            self.layers.append(L)
        self.head8 = Q8(self.embed)
        inv = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.dev) / d.rotary_dim))
        f = torch.arange(MAX_POS, device=self.dev, dtype=torch.float)[:, None] * inv[None]
        self.cs = torch.stack([f.cos().to(self.dt).float(), f.sin().to(self.dt).float()], -1).contiguous()    # [pos, 32, 2]
        self.bufs = {}
        self.pos = torch.zeros(2, dtype=torch.int32, device=self.dev)      # position, steps since the prefill
        self.graph, self.shape = None, None
        self.partial = torch.empty(16 * 14 * 320 * 8 * 4, device=self.dev)               # qmm.cu's scratch
        self.done = torch.zeros(64, dtype=torch.int32, device=self.dev)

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

    def mlp(self, L, h):
        N, y = h.shape[0], self.buf("wide", h.shape[0], 3584)
        pmm(SWIGLU, h, 1024, L["gu"], L["n2"], y, 3584, N, 7168, 1024, self.d.eps)
        pmm(RESIDUAL, y, 3584, L["down"], None, h, 1024, N, 1024, 3584, 0.0)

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
        g = a = 0
        for i, L in enumerate(self.layers):
            last = i == d.n_layers - 1
            if L["gdn"]:
                wide, qkv, o, y = self.buf("wide", N, WIDE), self.buf("qkv", N, C), self.buf("o", N, Z), self.buf("y", N, Z)
                pmm(PLAIN, h, 1024, L["wide"], L["n1"], wide, WIDE, N, WIDE, 1024, d.eps)
                conv_pre(wide, L["conv_w"], qkv, self.conv[g], B, T, WIDE)
                gdn_pre(qkv, wide[:, C + Z:], wide[:, C + Z + 16:], L["A"], L["dt"], self.S[g], o, B, T, 16, WIDE)
                rmsnorm(o, wide[:, C:], L["nw"], y, N * 16, d.eps, WIDE)
                g += 1
            elif not last:
                wide, Q = self.buf("wide", N, 5120), self.buf("Q", B, 8, T, 256)
                pmm(PLAIN, h, 1024, L["qkv"], L["n1"], wide, 5120, N, 5120, 1024, d.eps)
                attn_in(wide, 5120, wide[:, 4096:], 5120, L["qn"], L["kn"], self.cs, Q, self.K[a], self.V[a], B, T, cap, 0, d.eps)
                o = F.scaled_dot_product_attention(Q, self.K[a, :, :, :T], self.V[a, :, :, :T], is_causal=True, enable_gqa=True, scale=0.0625)
                y = self.buf("y", N, 2048)
                attn_out(o.contiguous(), wide, 5120, y, B, T)
                a += 1
            else:                                                   # only the last position goes on from here
                kv, q1, Q = self.buf("wide", N, 1024), self.buf("q1", B, 4096), self.buf("Q", B, 8, 1, 256)
                pmm(PLAIN, h, 1024, L["kv"], L["n1"], kv, 1024, N, 1024, 1024, d.eps)
                h = h.view(B, T, 1024)[:, -1].contiguous()
                pmm(PLAIN, h, 1024, L["q"], L["n1"], q1, 4096, B, 4096, 1024, d.eps)
                attn_in(None, 0, kv, 1024, L["qn"], L["kn"], self.cs, None, self.K[a], self.V[a], B, T, cap, 0, d.eps)
                self.q_only(L, q1, Q, B, T - 1)
                o = F.scaled_dot_product_attention(Q, self.K[a, :, :, :T], self.V[a, :, :, :T], enable_gqa=True, scale=0.0625)
                y = self.buf("y", B, 2048)
                attn_out(o.contiguous(), q1, 4096, y, B, 1)
            pmm(RESIDUAL, y, 2048, L["out"], None, h, 1024, h.shape[0], 1024, 2048, 0.0)
            self.mlp(L, h)
        if max_len > T:
            self.start_decode(B, T, cap)
        out = self.buf("logits", B, d.vocab, dtype=torch.half)
        self.qmm(LOGITS, self.head8, h, 1024, self.final, out, d.vocab, B, d.eps)
        return out.clone()

    def qmm(self, out, W, x, xs, w1, y, ys, B, eps):
        """y = x W^T, with RMSNorm of x first if w1 is given."""
        qmm_(out, W.data, W.scale, x, xs, w1, y, ys, B, W.I, W.rows, eps, self.partial, self.done)

    def start_decode(self, B, T, cap):
        """Turn the prefill's caches into the ones the decode steps use."""
        na, ng = self.K.shape[0], self.S.shape[0]
        self.K8, self.V8 = self.buf("K8", na, B, 2, cap, 256, dtype=torch.int8), self.buf("V8", na, B, 2, cap, 256, dtype=torch.int8)
        self.KS, self.VS = self.buf("KS", na, B, 2, cap, 8, dtype=torch.half), self.buf("VS", na, B, 2, cap, 8, dtype=torch.half)
        for a in range(na):
            for x, d, s in ((self.K, self.K8, self.KS), (self.V, self.V8, self.VS)):
                to8(x[a], d[a], s[a], B * 2 * T, T, cap)
        self.S16 = self.buf("S16", ng, B, 16, 128, 128, dtype=torch.half)
        self.S16.copy_(self.S)
        self.PK, self.PS = self.buf("PK", ng, B, 16, R16, 128), self.buf("PS", ng, B, 16, R16, 128, dtype=torch.float32)
        self.CO = self.buf("CO", ng, B, 16, R16 + 1, dtype=torch.float32)
        self.CO.zero_()
        self.CO[..., R16] = 1.0
        self.pos[0], self.pos[1] = T, 0

    def q_only(self, L, q1, Q, B, pos):
        # attn_in also wants k, v rows: give it scratch ones (they land in a scratch cache)
        s = self.buf("scratch", 3, B, 2, 1, 256)
        attn_in(q1, 4096, s[2], 512, L["qn"], L["kn"], self.cs[pos:], Q, s[0], s[1], B, 1, 1, 0, self.d.eps)

    # ---------------------------------------------------------------- decode
    def step(self, ids):
        d, (B, cap) = self.d, self.shape
        h = self.buf("dh", B, 1024)
        torch.index_select(self.embed, 0, ids, out=h)
        wide, y, Q, segs = self.buf("dwide", B, WIDE), self.buf("dy", B, 2048), self.buf("dQ", B, 8, 256), cap // 64
        parts, sums = self.buf("parts", B * 2 * segs, 8, dtype=torch.float32), self.buf("sums", B * 2 * segs, 256, 4, dtype=torch.float32)
        g = a = 0
        for L in self.layers:
            if L["gdn"]:
                self.qmm(PLAIN, L["in8"], h, 1024, L["n1"], wide, WIDE, B, d.eps)
                gdn_step(wide, WIDE, self.conv[g], L["conv_w"], L["A"], L["dt"], L["nw"], self.S16[g], self.PK[g], self.PS[g], self.CO[g], y,
                         self.pos[1:], g % R16, B, d.eps)
                g += 1
            else:
                self.qmm(PLAIN, L["in8"], h, 1024, L["n1"], wide, 5120, B, d.eps)
                attn_step(wide, 5120, L["qn"], L["kn"], self.cs, Q, self.K8[a], self.KS[a], self.V8[a], self.VS[a], self.pos, parts, sums, y, B, cap, d.eps)
                a += 1
            self.qmm(RESIDUAL, L["out8"], y, 2048, None, h, 1024, B, d.eps)
            self.qmm(SWIGLU, L["gu8"], h, 1024, L["n2"], wide, 3584, B, d.eps)
            self.qmm(RESIDUAL, L["down8"], wide, 3584, None, h, 1024, B, d.eps)
        out = self.buf("logits", B, d.vocab, dtype=torch.half)
        self.qmm(LOGITS, self.head8, h, 1024, self.final, out, d.vocab, B, d.eps)
        advance(self.pos)
        return out

    @torch.no_grad()
    def decode(self, input_ids):
        if self.graph is None:
            self.ids = input_ids.clone()
            self.out = self.buf("logits", self.shape[0], self.d.vocab, dtype=torch.half)
            for name, n in (("dh", 1024), ("dwide", WIDE), ("dy", 2048), ("dQ", 2048)):            # allocate before the capture
                self.buf(name, self.shape[0], n)
            segs = self.shape[1] // 64
            self.buf("parts", self.shape[0] * 2 * segs, 8, dtype=torch.float32), self.buf("sums", self.shape[0] * 2 * segs, 1024, dtype=torch.float32)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.step(self.ids)
            self.graph = graph
        self.ids.copy_(input_ids)
        self.graph.replay()
        return self.out.clone()
