"""Looks for GPU reads and writes outside of buffers, with NVIDIA's compute-sanitizer: python memcheck.py DIR model|kernels
PyTorch normally cuts its tensors from large blocks, where a small overrun goes unnoticed; here every tensor is an allocation of its own."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if "--child" not in sys.argv:
    r = subprocess.run(["compute-sanitizer", "--tool", "memcheck", "--padding", "512", "--print-limit", "40", sys.executable, "-W", "ignore", "-u",
                        __file__, *sys.argv[1:], "--child"], env=dict(os.environ, PYTORCH_NO_CUDA_MEMORY_CACHING="1"), capture_output=True, text=True)
    lines, seen = (r.stdout + r.stderr).splitlines(), {}
    for i, l in enumerate(lines):                              # one line per kind of error and kernel
        if "Invalid " in l or "rror" in l and "ERROR SUMMARY" not in l:
            at = next((x.split(" at ")[1] for x in lines[i + 1:i + 3] if " at " in x), "")
            key = l.strip("= ") + " in " + at.split("(")[0][:110]
            seen[key] = seen.get(key, 0) + 1
            if seen[key] == 1:
                print("\n".join(x[:200] for x in lines[i:i + 9]))
    print("\n".join(l for l in lines if l.startswith("ok ") or "SUMMARY" in l or "Traceback" in l))
    print("\n".join(f"{n:4} x {k}" for k, n in seen.items()) or "no invalid access found")
    if r.returncode or not lines:
        print("exit", r.returncode, "\n".join(lines[-12:])[:1500])
else:
    import torch
    from gdnbench import load_dims, load_submission, model_path
    from gdnbench.weights import load_weights
    sub = load_submission(sys.argv[1])
    if sys.argv[2] == "kernels":
        from gdnbench import kernel_bench as KB
        from gdnbench.model import Qwen35
        params = KB.LayerParams(Qwen35(load_weights(model_path()), load_dims(model_path())))
        more = dict(conv1d_prefill=[(64, 5), (1, 4096)], conv1d_decode=[1, 64, 512], gdn_prefill=[(1, 15), (64, 33), (1, 2050)], gdn_decode=[1, 64, 512],
                    gated_rmsnorm=[16, 1024, 16384, 20001])
        for name in sub.provided:
            for shape in KB.CHECK_SHAPES[name] + more[name]:
                KB.run_slot(getattr(sub.slots, name), name, KB.make_inputs(name, shape, params, seed=1))
                torch.cuda.synchronize()
                print("ok", name, shape)
    else:
        q = sys.modules["qwen_backbone"]
        if hasattr(q, "W8"):                                   # plain rounding: the fit runs too many small operations for this tool
            class W8:
                def __init__(self, w, x):
                    self.s, w = torch.ones_like(x[0]), w.float()
                    self.r = w.abs().amax(1) / 127
                    self.q = (w / self.r[:, None]).round().to(torch.int8)
            q.W8 = W8
        with torch.no_grad():
            bb = sub.backbone(load_weights(model_path()), load_dims(model_path()))
            for B, T, steps in ((1, 1, 18), (2, 3, 2), (5, 17, 2), (1, 126, 4), (9, 33, 2), (64, 20, 2), (17, 100, 2), (33, 40, 2), (3, 1000, 1), (1, 2100, 1)):
                ids = torch.randint(1000, 150000, (B, T + steps), device="cuda")
                bb.prefill(ids[:, :T], T + steps)
                for i in range(steps):
                    bb.step(ids[:, T + i])
                torch.cuda.synchronize()
                print("ok", B, T, steps)
if "--out" in sys.argv and "--child" not in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
