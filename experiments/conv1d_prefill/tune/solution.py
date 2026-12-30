"""conv1d_prefill: every idea tried after the first submitted version, for compare.py or ../duel.py.
Names: s<outputs>c<channels> per thread, b<threads per block>, w<steps a thread walks>. CONV_SET picks the list to compile."""
import ctypes as ct
import os
from pathlib import Path

import torch
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.reference import conv1d_decode, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: F401

#  S, CH, BLOCK, SEG, PIECE, HINT, FAST
SETS = {
    "ideas": [(4, 2, 256, 1, 0, 0, 0), (4, 2, 256, 1, 0, 0, 1), (4, 2, 256, 1, 0, 1, 1), (4, 2, 256, 1, 0, 2, 1), (4, 2, 256, 1, 0, 3, 1),
              (8, 2, 256, 1, 0, 0, 1), (16, 2, 256, 1, 0, 0, 1), (4, 4, 256, 1, 0, 0, 1), (4, 4, 256, 1, 0, 1, 1), (8, 4, 256, 1, 0, 0, 1),
              (4, 8, 256, 1, 0, 0, 1), (4, 8, 256, 1, 0, 1, 1), (8, 2, 256, 8, 0, 0, 1), (4, 4, 256, 128, 0, 1, 1), (4, 8, 256, 1, 256, 0, 1)],
    "rows": [(4, 8, 256, 1, 0, 0, 1), (4, 8, 768, 1, 0, 0, 0), (4, 8, 768, 1, 0, 0, 1), (4, 8, 768, 1, 0, 2, 1), (4, 8, 768, 1, 0, 1, 1),
             (3, 8, 768, 1, 0, 0, 1), (5, 8, 768, 1, 0, 0, 1), (6, 8, 768, 1, 0, 0, 1), (8, 8, 768, 1, 0, 0, 1), (4, 16, 384, 1, 0, 0, 1),
             (2, 16, 384, 1, 0, 0, 1), (8, 16, 384, 1, 0, 0, 1), (4, 8, 768, 2, 0, 0, 1), (4, 8, 768, 4, 0, 0, 1), (4, 8, 768, 16, 0, 0, 1),
             (2, 8, 768, 4, 0, 0, 1), (4, 16, 384, 4, 0, 0, 1), (8, 8, 768, 2, 0, 0, 1), (4, 8, 768, 1, 64, 0, 1), (4, 16, 384, 1, 64, 0, 1)],
    # the L4 runs: whole-row blocks around the best L40S shapes, then everything else that came close
    "l4a": [(4, 8, 256, 1, 0, 0, 1), (4, 8, 768, 1, 0, 0, 0), (4, 8, 768, 1, 0, 0, 1), (4, 16, 384, 1, 0, 0, 1), (4, 16, 384, 1, 0, 0, 0),
            (2, 16, 384, 1, 0, 0, 1), (3, 8, 768, 1, 0, 0, 1), (5, 8, 768, 1, 0, 0, 1), (6, 8, 768, 1, 0, 0, 1), (8, 16, 384, 1, 0, 0, 1),
            (4, 8, 768, 2, 0, 0, 1), (4, 16, 384, 4, 0, 0, 1)],
    "l4b": [(4, 2, 256, 1, 0, 0, 1), (4, 2, 256, 1, 0, 1, 1), (4, 16, 384, 1, 0, 0, 1), (4, 16, 384, 1, 0, 2, 1), (4, 16, 384, 1, 0, 3, 1),
            (4, 16, 384, 1, 64, 0, 1), (4, 4, 256, 1, 0, 0, 1), (4, 4, 768, 1, 0, 0, 1), (4, 8, 128, 1, 0, 0, 1), (4, 8, 384, 1, 0, 0, 1),
            (8, 4, 256, 1, 0, 0, 1), (2, 4, 256, 1, 0, 0, 1), (2, 8, 256, 1, 0, 0, 1), (1, 8, 256, 1, 0, 0, 1)],
}
#  S, CH, BLOCK, HINT, MODE
LIMITS = {"LIMIT copy s4c2 b256": (4, 2, 256, 0, 0), "LIMIT copy s4c8 b256": (4, 8, 256, 0, 0), "LIMIT copy s4c8 b768": (4, 8, 768, 0, 0),
          "LIMIT copy s4c16 b384": (4, 16, 384, 0, 0), "LIMIT NVIDIA's memcpy": (0, 0, 0, 0, 3), "LIMIT read only": (4, 8, 768, 0, 1),
          "LIMIT write only": (4, 8, 768, 0, 2)}
CHOSEN = SETS[os.environ.get("CONV_SET", "rows")]
_l = [v for v in LIMITS.values() if v[4] < 3]
_here = Path(__file__).parent
_src = _here / ".build" / f"tune_{os.environ.get('CONV_SET', 'rows')}.cu"       # ours.cu with the chosen versions filled in
_src.parent.mkdir(exist_ok=True)
_src.write_text("#define VARIANT_LIST " + " ".join(f"V{v}" for v in CHOSEN) + "\n#define LIMIT_LIST " + " ".join(f"V{v}" for v in _l)
                + "\n" + (_here / "ours.cu").read_text())
_lib = load_cuda([str(_src)], name="conv_tune", build_dir=str(_src.parent))
_lib.launch.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
_lib.limit.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 2 + [ct.c_int] * 2 + [ct.c_void_p]


def make(*v):
    plain = next((u for u in CHOSEN if u[:3] == v[:3] and u[4] == 0), None)      # pieces need sizes that divide evenly

    def conv1d_prefill(x, weight):
        B, T, C = x.shape
        y, s = torch.empty_like(x), torch.empty((B, C, 4), device=x.device, dtype=x.dtype)
        args = ptr(x), ptr(weight), ptr(y), ptr(s), B, T, stream()
        rc = _lib.launch(*v, *args)
        if rc == -2 and plain:
            rc = _lib.launch(*plain, *args)
        if rc:
            raise RuntimeError(f"CUDA error {rc} for {v}")
        return y, s
    return conv1d_prefill


def bound(*v):
    def move(x, weight):
        y = torch.empty_like(x)
        rc = _lib.limit(*v, ptr(x), ptr(y), x.shape[0], x.shape[1], stream())
        if rc:
            raise RuntimeError(f"CUDA error {rc} for {v}")
        return y
    move.limit = True
    return move


VARIANTS = {}
for v in CHOSEN:
    S, CH, BLOCK, SEG, PIECE, HINT, FAST = v
    VARIANTS[f"s{S}c{CH} b{BLOCK}" + (f" w{SEG}" if SEG > 1 else "") + (f" fetch {PIECE} rows first" if PIECE else "")
             + ["", " evict", " evict on last use", " fetch 256B"][HINT] + ("" if FAST else " exact silu")] = make(*v)
VARIANTS.update({n: bound(*v) for n, v in LIMITS.items()})
conv1d_prefill = next(iter(VARIANTS.values()))
