"""GPU time per kernel inside a Backbone: python prof.py DIR"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import re  # noqa: E402

import torch  # noqa: E402
from gdnbench import load_dims, load_submission, model_path  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

print(torch.cuda.get_device_properties(0))
bb = load_submission(sys.argv[1]).backbone(load_weights(model_path()), load_dims(model_path()))
for B, T, steps in ((8, 4096, 0), (8, 512, 0), (1, 4096, 0), (64, 1024, 8), (1, 4096, 8)):
    ids = torch.randint(1000, 150000, (B, T), device="cuda")
    with torch.no_grad():
        for _ in range(2):
            bb.prefill(ids, T + 32)
        if steps:
            bb.decode(ids[:, 0])
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            if steps:
                for _ in range(steps):
                    bb.step(ids[:, 0])
            else:
                bb.prefill(ids, T + 32)
            torch.cuda.synchronize()
    ev = [e for e in p.events() if e.device_type.name == "CUDA"]
    span = (max(e.time_range.end for e in ev) - min(e.time_range.start for e in ev)) / 1e3 / max(1, steps)
    agg = {}
    for e in ev:
        a = agg.setdefault(re.sub(r"\(.*|std::enable_if<!\(false\), void>::type |void ", "", e.name) or e.name, [0.0, 0])
        a[0] += (e.time_range.end - e.time_range.start) / 1e3 / max(1, steps)
        a[1] += 1 / max(1, steps)
    print(f"--- B={B} T={T} {'decode, per step' if steps else 'prefill'}: busy {sum(a[0] for a in agg.values()):.3f} ms, span {span:.3f} ms")
    for k, (ms, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:16]:
        print(f"{ms:10.3f} ms {n:6.0f} x  {k[:100]}")
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
