"""Writes the text that the 8-bit weights are fitted to: the base model continues 64 short prompts (seeds.json: stories, facts,
code, letters, ...) by plain sampling, so no outside text is needed and none of the test texts are seen. python make_calibration.py --out FILE"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import torch  # noqa: E402
from gdnbench import load_dims, load_submission, model_path  # noqa: E402
from gdnbench.model import Qwen35  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

LEN = 384
base = Qwen35(load_weights(model_path()), load_dims(model_path()))
slots = load_submission(os.path.join(HERE, "..", "..", "submission")).slots
ids = torch.tensor(json.load(open(os.path.join(HERE, "seeds.json"))), device="cuda")
gen = torch.Generator(device="cuda").manual_seed(2026)
with torch.no_grad():
    cache = base.new_cache(len(ids), LEN)
    logits, seq = base.forward(ids, cache, slots)[:, -1], [ids]
    for _ in range(LEN - ids.shape[1]):
        seq.append(torch.multinomial(logits.float().softmax(-1), 1, generator=gen))
        logits = base.forward(seq[-1], cache, slots)[:, -1]
out = torch.cat(seq, 1)
print(out.shape, "tokens;", out.unique().numel(), "different ones")
json.dump(out.tolist(), open(sys.argv[sys.argv.index("--out") + 1], "w"), separators=(",", ":"))
