"""Prefill time against the size of the pieces: python sweep.py DIR"""
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402
from gdnbench import load_dims, load_submission, model_path  # noqa: E402
from gdnbench.e2e_bench import run_scenario  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

p = torch.cuda.get_device_properties(0)
print(p)
bb = load_submission(sys.argv[1]).backbone(load_weights(model_path()), load_dims(model_path()))
big = 1 << 20
ALL = {"in", "gu", "down", "out"}
plans = [(r, r2, own) for r, r2, own in ((1024, 1024, set()), (1024, 1024, ALL), (512, 512, ALL), (512, 1024, ALL), (768, 768, ALL), (256, 512, ALL),
                                         (2048, 2048, ALL), (big, big, ALL), (1024, 1024, {"in", "gu"}), (1024, 1024, {"down", "out"}))]
if hasattr(bb, "mlp_group"):                              # rows per piece (mixer, MLP) and pieces per output projection (mixer, MLP)
    r = 640 * p.L2_cache_size // (48 << 20)
    plans = [(r, r, (1, 1)), (r, r, (2, 2)), (r, r, (4, 4)), (r, r, (1, 4)), (r, r, (4, 1)), (r * 4 // 5, r * 4 // 5, (2, 2)), (r * 6 // 5, r * 6 // 5, (2, 2)),
             (r, r * 6 // 5, (2, 2)), (r * 6 // 5, r, (2, 2)), (r * 7 // 5, r * 7 // 5, (1, 1))]
elif not hasattr(bb, "own"):
    plans = [(r, r2, set()) for r, r2 in ((big, big), (2048, 2048), (1024, 1024), (768, 1024), (512, 1024), (512, 512), (256, 512), (1024, 512), (512, 2048))]
shapes = ((1, 4096), (8, 512), (8, 4096))
res = {}
for rnd in range(3):                                       # twice, in opposite orders: the L4's speed drifts with its temperature
    for k in range(len(plans))[::1 - 2 * (rnd % 2)]:
        bb.mix_rows, bb.mlp_rows, bb.own = plans[k]
        if hasattr(bb, "mlp_group"):
            bb.mix_group, bb.mlp_group = plans[k][2]
        for B, T in shapes:
            sc = dict(kind="prefill", batch=B, prompt=T)
            run_scenario(bb, sc)
            res.setdefault((k, B, T), []).append(statistics.median(run_scenario(bb, sc, seed=i) for i in range(3 if B * T > 9999 else 7)))
for k, (r, r2, own) in enumerate(plans):
    print(f"pieces {r:8} {r2:8}  " + (f"groups {own[0]} {own[1]}" if isinstance(own, tuple) else f"own multiply: {' '.join(sorted(own)) or '-':16}") + "".join(
        f"  {B}x{T} " + " / ".join(f"{t:7.2f}" for t in res[k, B, T]) for B, T in shapes))
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
