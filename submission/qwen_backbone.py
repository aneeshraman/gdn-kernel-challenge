"""Qwen3.5-0.8B with one-pass CUDA kernels around cuBLAS matrix multiplies.

- Projections that read the same input are merged into one multiply: [qkv | z | a | b], [gate | up], [q | k | v].
- Output projections add straight into the residual stream (h += y W).
- The last layer computes only what the next-token logits need: K and V for every position, the rest for the last one.
- Rows are time-major (token, sequence), and each layer of a prefill runs through the prompt in pieces of time whose
  intermediate results fit in the L2 cache. The delta rule and the convolution carry their state from piece to piece.
- Nine tenths of the prefill's multiplications with the weights run in 8 bits, at twice the rate of bf16 (mul8.cu): the input projections and
  the MLPs of all layers but the last. The kernels around them scale the numbers while loading and storing them.
- Decode steps run as a CUDA graph over fixed buffers. They are limited by memory speed, so they move fewer bytes: weights
  and attention caches in 8 bits (qmm.cu, attn_step.cu), and a Gated DeltaNet state written once in 16 steps (gdn_step.cu).
"""
import ctypes as ct
import functools
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from gdnbench.cuda import load_cuda, nvcc_path, ptr, stream

HERE = Path(__file__).resolve().parent / "backbone"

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


def _prefill_lib():
    """The prefill's kernels and the loops that launch them. They call cuBLAS: the CUDA toolkit's copy or, if it has none, PyTorch's."""
    files = [str(HERE / f"{n}.cu") for n in ("pieces", "mul8", "glue", "conv1d_prefill", "gdn_prefill", "gated_rmsnorm")]
    toolkit = Path(nvcc_path()).resolve().parents[1]
    try:
        return load_cuda(files, name="bb_prefill", extra_flags=("-lcublas", "-Xlinker", f"-rpath={toolkit}/lib64"))
    except (RuntimeError, OSError):
        torchs = re.search(r"(\S+)/lib/libcublas\.so\S*", Path("/proc/self/maps").read_text())
        if not torchs:
            raise
        return load_cuda(files, name="bb_prefill", extra_flags=(f"-I{torchs[1]}/include", "-Xlinker", torchs[0]))


_p = _prefill_lib()
mlp_pieces = _fn(_p, "mlp_pieces", P, P, I, I, *[P] * 10, R)
mixer_pieces = _fn(_p, "mixer_pieces", P, P, I, I, I, *[P] * 17, R)
attn_in_pieces = _fn(_p, "attn_in_pieces", P, P, I, I, I, I, *[P] * 13, R)
attn_out_pieces = _fn(_p, "attn_out_pieces", P, P, I, I, I, P, P, P, P)
mul8 = _fn(_p, "mul8", P, P, P, I, I, I)
norm8 = _fn(_p, "norm8", P, P, P, P, I, R)
norm = _void(_p, "row_norm", P, P, P, I, R)
attn_in = _void(_p, "attn_in", P, I, P, I, P, P, P, P, P, P, I, I, I, R)
attn_out = _void(_p, "attn_out", P, P, I, I, P, I, I, I, I)
_a = _lib("attn_step.cu")
to8 = _void(_a, "to8", P, P, P, I, I, I)
attn_step = _void(_a, "attn_step", P, I, *[P] * 12, I, I, R)
advance = _void(_a, "advance", P)
qmm_ = _fn(_lib("qmm.cu"), "qmm", I, P, P, P, I, P, P, I, I, I, I, R, P, P)
gdn_step = _fn(_lib("gdn_step.cu"), "gdn_step", P, I, *[P] * 11, I, I, R)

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


class W8:
    """A weight matrix [O, I] as 8-bit integers q with one scale r per output, fitted to typical inputs x [N, I].

    - A few input channels are far larger than the rest. Channel i is divided by s[i] = sqrt(its largest value), and column i of
      the weights multiplied by it, so that both sides use their 8 bits better (the idea of SmoothQuant, Xiao et al. 2022).
    - The weights are rounded one column at a time, and the columns still to come are changed so that they make up for each
      rounding error on the inputs x (GPTQ, Frantar et al. 2022)."""

    def __init__(self, w, x, block=32):
        top = x.abs().amax(0)
        self.s = top.clamp_min(top.max() * 1e-4).sqrt()
        x, w = x / self.s, w.float() * self.s
        self.r = w.abs().amax(1).clamp_min(1e-12) / 127
        H = (x.T @ x).double()
        H.diagonal().add_(H.diagonal().mean() * 0.01)
        U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
        self.q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
        for b in range(0, w.shape[1], block):
            e = b + block
            now, err, u = w[:, b:e].clone(), torch.empty_like(w[:, b:e]), U[b:e, b:e]
            for i in range(block):
                q = (now[:, i] / self.r).round().clamp(-127, 127)
                err[:, i] = (now[:, i] - q * self.r) / u[i, i]
                now[:, i + 1:] -= err[:, i, None] * u[i, i + 1:]
                self.q[:, b + i] = q
            w[:, e:] -= err @ U[b:e, e:]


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
                         wide=torch.cat([W[q + f"{n}_proj.weight"] for n in "qkv"]), qn=one(q + "q_norm.weight"), kn=one(q + "k_norm.weight"))
            pairs = torch.arange(3584, device=self.dev).view(-1, 8)          # a tile holds 8 gate rows, then the same 8 "up" rows
            L.update(gu8=Q8(L["gu"], torch.cat([pairs, pairs + 3584], 1).reshape(-1)), down8=Q8(L["down"]), out8=Q8(L["out"]),
                     in8=Q8(L["wide"]))
            self.layers.append(L)
        del self.layers[-1]["wide"]                                # its prefill computes K, V and Q apart, see prefill()
        self.head8 = Q8(self.embed)
        inv = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.dev) / d.rotary_dim))
        f = torch.arange(MAX_POS, device=self.dev, dtype=torch.float)[:, None] * inv[None]
        self.cs = torch.stack([f.cos().to(self.dt).float(), f.sin().to(self.dt).float()], -1).contiguous()    # [pos, 32, 2]
        self.bufs = {}
        l2 = torch.cuda.get_device_properties(self.dev).L2_cache_size
        self.mix_rows = self.mlp_rows = 640 * l2 // (48 << 20)              # rows per piece, measured on an L4 (48 MB of L2 cache)
        self.mix_group, self.mlp_group = 4, 4                              # pieces whose output projections run together, measured too
        self.pos = torch.zeros(2, dtype=torch.int32, device=self.dev)      # position, steps since the prefill
        self.graph, self.shape = None, None
        self.partial = torch.empty(16 * 14 * 320 * 8 * 4, device=self.dev)               # qmm.cu's scratch
        self.done = torch.zeros(64, dtype=torch.int32, device=self.dev)
        # The first prefill reads a text the model wrote itself; each layer rounds its weights to 8 bits as the text reaches it.
        text = torch.tensor(json.loads((HERE / "calibration.json").read_text()), device=self.dev)
        self.prefill(text, text.shape[1])
        self.bufs.clear()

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

    @staticmethod
    @functools.lru_cache
    def cuts(T, unit, size):
        """Cut T steps into k pieces of about `size` steps at multiples of `unit`: k, the borders, the longest piece."""
        k = max(1, min(T // unit, round(T / size)))
        c = [i * T // k // unit * unit for i in range(k)] + [T]
        return k, (ct.c_int * (k + 1))(*c), max(b - a for a, b in zip(c, c[1:]))

    def in8(self, n, o):
        """Work space of an 8-bit multiply of n rows: input, its row scales, o 32-bit outputs per row."""
        return self.buf("x8", n, 1024, dtype=torch.int8), self.buf("t", n, dtype=torch.float32), self.buf("y32", n, o, dtype=torch.int32)

    def fit(self, L, h, mlp):
        """Round the weights of the 8-bit multiplies that come next (the MLP's or the mixer's), for inputs like the rows of h."""
        w1 = L["n2" if mlp else "n1"]
        x = h.float() * torch.rsqrt(h.float().square().mean(1, keepdim=True) + self.d.eps) * w1
        if not mlp:
            L["widep"] = W = W8(L.pop("wide"), x)
            L["n1p"] = w1 / W.s
            return
        L["gup"] = W = W8(L.pop("gu"), x)
        L["n2p"] = w1 / W.s
        x8, t, y = self.in8(len(h), 7168)
        norm8(h, L["n2p"], x8, t, len(h), self.d.eps)
        mul8(x8, W.q, y, len(h), 1024, 7168)
        y = y * t[:, None] * W.r
        L["downp"] = D = W8(L.pop("down"), F.silu(y[:, :3584]) * y[:, 3584:])
        W.r[3584:] /= D.s

    def mlp(self, L, h):
        if "gu" in L:
            self.fit(L, h, True)
        k, cut, n = self.cuts(h.shape[0], 1, self.mlp_rows)
        m = n * self.mlp_group
        mlp_pieces(h, cut, k, self.mlp_group, L["n2p"], L["gup"].q, L["gup"].r, L["downp"].q, L["downp"].r, *self.in8(n, 7168),
                   self.buf("d8", m, 3584, dtype=torch.int8), self.buf("td", m, dtype=torch.float32), self.d.eps)

    def mixer(self, L, h, g, B, T):
        if "wide" in L:
            self.fit(L, h, False)
        k, cut, n = self.cuts(T, 16, self.mix_rows / B)
        n *= B
        mixer_pieces(h, cut, k, self.mix_group, B, L["n1p"], L["widep"].q, L["widep"].r, L["conv_w"], L["A"], L["dt"], L["nw"], L["out"],
                     self.conv[g], self.S[g], *self.in8(n, WIDE), self.buf("qkv", n, C), self.buf("o", n, Z), self.buf("y", n * self.mix_group, Z),
                     self.buf("tail", 2, B, C, 4), self.d.eps)

    def attention(self, L, h, a, B, T, cap):
        if "wide" in L:
            self.fit(L, h, False)
        k, cut, n = self.cuts(T, 1, self.mix_rows / B)
        n *= B
        Q, G = self.buf("Q", B, 8, T, 256), self.buf("G", B * T, Z)
        attn_in_pieces(h, cut, k, B, T, cap, L["n1p"], L["widep"].q, L["widep"].r, L["qn"], L["kn"], self.cs, Q, self.K[a], self.V[a], G,
                       *self.in8(n, 5120), self.d.eps)
        o = F.scaled_dot_product_attention(Q, self.K[a, :, :, :T], self.V[a, :, :, :T], is_causal=True, enable_gqa=True, scale=0.0625)
        attn_out_pieces(h, cut, k, B, T, o.contiguous(), G, L["out"], self.buf("y", n, Z))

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
        torch.index_select(self.embed, 0, input_ids.t().reshape(-1), out=h)
        g = a = 0
        for L in self.layers[:-1]:
            if L["gdn"]:
                self.mixer(L, h, g, B, T)
                g += 1
            else:
                self.attention(L, h, a, B, T, cap)
                a += 1
            self.mlp(L, h)
        # the last layer: only the last position goes on from here
        L, x, kv = self.layers[-1], self.buf("x", N, 1024), self.buf("kv", N, 1024)
        q1, Q, y = self.buf("q1", B, 4096), self.buf("Q", B, 8, 1, 256), self.buf("y", B, Z)
        norm(h, L["n1"], x, N, d.eps)
        torch.mm(x, L["kv"].t(), out=kv)
        torch.mm(x[N - B:], L["q"].t(), out=q1)
        attn_in(None, 0, kv, 1024, L["qn"], L["kn"], self.cs, None, self.K[a], self.V[a], B, T, cap, d.eps)
        attn_in(q1, 4096, None, 0, L["qn"], L["kn"], self.cs[T - 1:], Q, None, None, B, 1, 1, d.eps)
        o = F.scaled_dot_product_attention(Q, self.K[a, :, :, :T], self.V[a, :, :, :T], enable_gqa=True, scale=0.0625)
        attn_out(o.contiguous(), q1[:, 256:], 4096, 512, y, B, B, 1, 0)
        h = h[N - B:]
        h.addmm_(y, L["out"].t())
        gu = self.buf("gu", B, 3584)                                # few rows: the decode's multiply is as fast and more exact
        self.qmm(SWIGLU, L["gu8"], h, 1024, L["n2"], gu, 3584, B, d.eps)
        self.qmm(RESIDUAL, L["down8"], gu, 3584, None, h, 1024, B, d.eps)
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
