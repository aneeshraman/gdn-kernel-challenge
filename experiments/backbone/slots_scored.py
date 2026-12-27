"""profile_slots.py on the scored scenarios."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import evaluate_scored  # noqa: E402,F401
import profile_slots  # noqa: E402

sys.argv = sys.argv[:1] + [a for a in sys.argv[1:2]]
import torch  # noqa: E402

print(torch.cuda.get_device_properties(0))
from gdnbench import load_dims, model_path  # noqa: E402

print(load_dims(model_path()))
profile_slots.main()

# time per type of GPU operation, one prefill and a few decode steps
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from gdnbench import load_submission  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

bb = SlotBackbone(load_weights(model_path()), load_dims(model_path()), load_submission(sys.argv[1]).slots)
for B, T, steps in ((8, 4096, 0), (64, 1024, 8), (1, 4096, 8)):
    ids = torch.randint(1000, 150000, (B, T), device="cuda")
    with torch.no_grad():
        bb.prefill(ids, T + 16)
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
            if steps:
                for _ in range(steps):
                    bb.decode(ids[:, 0])
            else:
                bb.prefill(ids, T + 16)
            torch.cuda.synchronize()
    rows = [e for e in p.key_averages() if e.device_type.name == "CUDA" or e.self_device_time_total > 0]
    agg = sorted(((e.key, e.self_device_time_total / 1e3 / max(1, steps), e.count // max(1, steps)) for e in p.events().key_averages()
                  if e.self_device_time_total > 0), key=lambda r: -r[1])
    print(f"--- B={B} T={T} {'decode, per step' if steps else 'prefill'}")
    for k, ms, n in agg[:22]:
        print(f"{ms:10.3f} ms {n:6d} x  {k[:110]}")
