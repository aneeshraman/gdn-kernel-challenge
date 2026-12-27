"""A harder test of a Backbone than the development set: more text, odd sizes, long decodes, reused buffers, memory use,
and decode timed as in the final scoring (32 steps together, median of 3). python agree.py DIR"""
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import evaluate_scored  # noqa: E402,F401
import torch  # noqa: E402
from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.e2e_bench import _compare, make_test_set, run_scenario  # noqa: E402
from gdnbench.settings import E2E_SCENARIOS  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

print(torch.cuda.get_device_properties(0))
W, dims = load_weights(model_path()), load_dims(model_path())
base = SlotBackbone(W, dims, baseline_slots())
sub = load_submission(sys.argv[1]).backbone(load_weights(model_path()), dims)
texts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens.json")))
rng = random.Random(1)
cfg = [(1, 1, 40), (1, 2, 20), (3, 3, 20), (5, 4, 20), (7, 17, 40), (9, 33, 40), (1, 4096, 100), (17, 100, 40), (33, 250, 40), (2, 2049, 60),
       (64, 512, 40), (4, 64, 256), (64, 64, 24), (12, 777, 40), (64, 65, 24), (31, 1000, 24), (6, 3000, 24), (32, 256, 40), (40, 300, 40), (1, 700, 256)]
tot = miss = 0
kls = 0.0
with torch.no_grad():
    for i, c in enumerate(cfg):
        b = make_test_set(texts, [c], seed=i)["batches"][0]
        prompt, cont = torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda")
        (B, T), n, m = prompt.shape, cont.shape[1], 0
        for j in range(n):
            lb = base.prefill(prompt, T + n) if j == 0 else base.decode(cont[:, j - 1])
            ls = sub.prefill(prompt, T + n) if j == 0 else sub.decode(cont[:, j - 1])
            ok, _, kl, finite = _compare(lb, ls, dims.vocab)
            assert finite
            m += int((~ok).sum()); kls += float(kl.sum())
        tot += B * n; miss += m
        print(f"batch {B:3} prompt {T:5} steps {n:4}: {m:4} of {B * n:5} differ")
    print(f"TOTAL agreement {1 - miss / tot:.4f} ({miss} of {tot} differ), KL {kls / tot:.1e}")
    base.cache = None
    torch.cuda.empty_cache()
    for sc in E2E_SCENARIOS:
        run_scenario(sub, sc, seed=99)
        t = [run_scenario(sub, sc, seed=i) for i in range(3 if sc["kind"] == "decode" else 9)]
        print(f"{sc['name']:22} {statistics.median(t):9.3f} ms" + (" per step, 32 steps timed together" if sc["kind"] == "decode" else ""))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    sub.prefill(torch.randint(1000, 150000, (64, 4096), device="cuda"), 4096 + 256)
    sub.decode(torch.randint(1000, 150000, (64,), device="cuda"))
    print(f"largest allowed input, 64 x 4096: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB in use, both models' weights included")
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
