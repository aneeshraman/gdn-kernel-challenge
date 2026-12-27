"""Accuracy by kind of text: how often a Backbone's top token differs from the base model's, in other languages and in code.
tokens_kinds.json holds manual pages in 15 languages, Hindi interface texts, and program sources. python kinds.py DIR"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import torch  # noqa: E402
from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.e2e_bench import _compare, make_test_set  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

W, dims = load_weights(model_path()), load_dims(model_path())
base, sub = SlotBackbone(W, dims, baseline_slots()), load_submission(sys.argv[1]).backbone(load_weights(model_path()), dims)
cfg = [(32, 128, 48), (8, 512, 48), (16, 40, 64), (2, 2000, 48)] * 2
total = [0, 0, 0.0]
with torch.no_grad():
    for kind, texts in json.load(open(os.path.join(HERE, "tokens_kinds.json"))).items():
        n = miss = 0
        kls = 0.0
        for i, (B, T, D) in enumerate(cfg):
            b = make_test_set(texts, [(B, T, D)], seed=i)["batches"][0]
            prompt, cont = torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda")
            for j in range(D):
                a = base.prefill(prompt, T + D) if j == 0 else base.decode(cont[:, j - 1])
                s = sub.prefill(prompt, T + D) if j == 0 else sub.decode(cont[:, j - 1])
                ok, _, kl, finite = _compare(a, s, dims.vocab)
                assert finite
                miss += int((~ok).sum()); kls += float(kl.sum()); n += B
        total = [total[0] + n, total[1] + miss, total[2] + kls]
        print(f"KIND {kind:24} agreement {1 - miss / n:.4f} ({miss} of {n} differ), KL {kls / n:.1e}")
print(f"TOTAL agreement {1 - total[1] / total[0]:.4f} ({total[1]} of {total[0]} differ), KL {total[2] / total[0]:.1e}")
if "--out" in sys.argv:
    open(sys.argv[sys.argv.index("--out") + 1], "w").write("{}")
