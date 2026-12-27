"""How fast are the model's matrix multiplies through cuBLAS, and does splitting the tokens into cache-sized chunks help?"""
import statistics
import sys
import torch

p = torch.cuda.get_device_properties(0)
print(p)
dev, bf = "cuda", torch.bfloat16


def timed(fn, reps=7):
    fn()
    t = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        t.append(a.elapsed_time(b))
    return statistics.median(t)


def show(name, ms, flop):
    print(f"{name:62}{ms:9.3f} ms {flop / ms / 1e9:8.1f} TFLOPS")


for N in (32768, 4096):
    x = torch.randn(N, 1024, device=dev, dtype=bf)
    print(f"=== {N} tokens")
    for n in (8224, 7168, 6144, 3584, 2080, 2048, 1024):
        W = torch.randn(n, 1024, device=dev, dtype=bf)
        out = torch.empty(N, n, device=dev, dtype=bf)
        show(f"1024 -> {n}  W[out,in]", timed(lambda: torch.mm(x, W.t(), out=out)), 2 * N * 1024 * n)
        if n in (8224, 7168):
            Wt = W.t().contiguous()
            show(f"1024 -> {n}  W[in,out]", timed(lambda: torch.mm(x, Wt, out=out)), 2 * N * 1024 * n)
            del Wt
        del W, out
    for n in (3584, 2048):
        W = torch.randn(1024, n, device=dev, dtype=bf)
        y = torch.randn(N, n, device=dev, dtype=bf)
        h = torch.zeros(N, 1024, device=dev, dtype=bf)
        show(f"{n} -> 1024  W[out,in]", timed(lambda: torch.mm(y, W.t(), out=h)), 2 * N * 1024 * n)
        show(f"{n} -> 1024  added to the residual", timed(lambda: h.addmm_(y, W.t())), 2 * N * 1024 * n)
        del W, y, h
    # a whole MLP's two multiplies, tokens split into chunks that fit in the L2 cache
    Wg, Wd = torch.randn(7168, 1024, device=dev, dtype=bf), torch.randn(1024, 3584, device=dev, dtype=bf)
    h = torch.zeros(N, 1024, device=dev, dtype=bf)
    for c in (N, 8192, 4096, 2048, 1024, 512):
        if c > N:
            continue
        gu = torch.empty(c, 7168, device=dev, dtype=bf)

        def mlp():
            for i in range(0, N, c):
                torch.mm(x[i:i + c], Wg.t(), out=gu)
                h[i:i + c].addmm_(gu[:, :3584], Wd.t())
        show(f"MLP multiplies, {c} tokens at a time", timed(mlp), 2 * N * 1024 * (7168 + 3584))
        del gu
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
