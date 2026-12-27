"""How much faster are 8-bit matrix multiplies than bf16 ones, in the sizes the prefill uses? python bench.py [--out f]"""
import ctypes as ct
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import torch  # noqa: E402
from gdnbench.cuda import load_cuda, ptr, stream  # noqa: E402

print(torch.cuda.get_device_properties(0))
torch.mm(torch.ones(64, 64, device="cuda", dtype=torch.bfloat16), torch.ones(64, 64, device="cuda", dtype=torch.bfloat16))   # loads cuBLAS
lib = load_cuda([os.path.join(HERE, "gemm8.cu")], extra_flags=("-lcublas", "-lcublasLt"))
P, I_ = ct.c_void_p, ct.c_int
for n, t in dict(int8_gemm=[P] * 3 + [I_] * 3 + [P], bf16_gemm=[P] * 3 + [I_] * 3 + [P], fp8_gemm=[P] * 4 + [I_] * 3 + [P], scale_out=[P] * 4 + [I_] * 2 + [P]).items():
    getattr(lib, n).argtypes = t


def ok(rc, what):
    if rc:
        raise RuntimeError(f"{what}: {rc}")


def timed(fn, reps=9):
    fn(); fn()
    t = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        t.append(a.elapsed_time(b))
    return statistics.median(t)


dev = "cuda"
TOK = 32768
for N in (32768, 1024, 512):
    print(f"=== {TOK} tokens, {N} at a time: ms (TOPS)      bf16 |  fp8 | int8 (32-bit result) | int8 + scaling to bf16")
    tot = [0.0] * 4
    for I, O, times in ((1024, 8224, 18), (2048, 1024, 24), (1024, 7168, 24), (3584, 1024, 24), (1024, 5120, 6)):
        x, w = torch.randn(N, I, device=dev), torch.randn(O, I, device=dev)
        xb, wb = x.bfloat16(), w.bfloat16()
        xi, wi = (x * 30).round().clamp(-127, 127).to(torch.int8), (w * 30).round().clamp(-127, 127).to(torch.int8)
        xf, wf = x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)
        yb, yi = torch.empty(N, O, device=dev, dtype=torch.bfloat16), torch.empty(N, O, device=dev, dtype=torch.int32)
        one, sx, sw = torch.ones(1, device=dev), torch.full((N,), 1 / 30, device=dev), torch.full((O,), 1 / 30, device=dev)
        ok(lib.int8_gemm(ptr(xi), ptr(wi), ptr(yi), N, I, O, stream()), "int8")
        want = xi[:64].float() @ wi[:].float().T
        assert torch.equal(want.int(), yi[:64]), "int8 result is wrong"
        ok(lib.scale_out(ptr(yi), ptr(sx), ptr(sw), ptr(yb), N, O, stream()), "scale")
        e8 = ((yb[:64].float() - x[:64] @ w.T).norm() / (x[:64] @ w.T).norm()).item()
        rc = lib.fp8_gemm(ptr(xf), ptr(wf), ptr(yb), ptr(one), N, I, O, stream())
        ef = ((yb[:64].float() - x[:64] @ w.T).norm() / (x[:64] @ w.T).norm()).item() if rc == 0 else float("nan")
        reps = TOK // N

        def many(f):
            def g():
                for _ in range(reps):
                    f()
            return g
        def both():
            lib.int8_gemm(ptr(xi), ptr(wi), ptr(yi), N, I, O, stream()); lib.scale_out(ptr(yi), ptr(sx), ptr(sw), ptr(yb), N, O, stream())
        r = [timed(many(lambda: lib.bf16_gemm(ptr(xb), ptr(wb), ptr(yb), N, I, O, stream()))),
             timed(many(lambda: lib.fp8_gemm(ptr(xf), ptr(wf), ptr(yb), ptr(one), N, I, O, stream()))) if rc == 0 else float("nan"),
             timed(many(lambda: lib.int8_gemm(ptr(xi), ptr(wi), ptr(yi), N, I, O, stream()))), timed(many(both))]
        ops = 2 * TOK * I * O / 1e9
        print(f"{I:5} -> {O:5}   " + " | ".join(f"{t:7.3f} ({ops / t:5.0f})" for t in r) + f"    rel. error fp8 {ef:.3f} int8 {e8:.3f}")
        tot = [a + times * b for a, b in zip(tot, r)]
    print("whole model's multiplies, 8x4096: " + " | ".join(f"{t:7.1f} ms" for t in tot))
print(subprocess.run("nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,power.limit,ecc.mode.current --format=csv", shell=True, capture_output=True, text=True).stdout)
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
