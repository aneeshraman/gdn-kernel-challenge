"""Does Python launch the prefill's kernels fast enough? CPU time until prefill() returns, and total time. python gaps.py DIR..."""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402
from gdnbench import load_dims, load_submission, model_path  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

for d in [a for a in sys.argv[1:] if os.path.isdir(a)]:
    t0 = time.perf_counter()
    bb = load_submission(d).backbone(load_weights(model_path()), load_dims(model_path()))
    torch.cuda.synchronize()
    print(f"{d}: set up in {time.perf_counter() - t0:.1f} s")
    sys.modules.pop("qwen_backbone", None)
    sys.path.pop(0)
    for B, T in ((1, 4096), (8, 512), (8, 4096)):
        ids, cpu, tot = torch.randint(1000, 150000, (B, T), device="cuda"), [], []
        with torch.no_grad():
            for i in range(9):
                torch.cuda.synchronize()
                a = time.perf_counter()
                bb.prefill(ids, T)
                b = time.perf_counter()
                torch.cuda.synchronize()
                cpu.append(1e3 * (b - a)); tot.append(1e3 * (time.perf_counter() - a))
        print(f"  {B}x{T}: prefill() returns after {statistics.median(cpu[2:]):7.2f} ms, the GPU is done after {statistics.median(tot[2:]):7.2f} ms")
    del bb
    torch.cuda.empty_cache()
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
