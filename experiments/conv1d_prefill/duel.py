#!/usr/bin/env python3
"""Head-to-head timing of close conv1d_prefill versions: python experiments/conv1d_prefill/duel.py DIR [DIR ...] [--seconds 12]
The first version of the last DIR is the reference. Same checks, cold cache and event timing as the organizers, but every
round runs all versions in a random order and each is compared with the reference of the same round, so 0.2% is visible."""
import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import evaluate_scored  # noqa: E402,F401
import torch  # noqa: E402
from gdnbench import kernel_bench as KB  # noqa: E402
from gdnbench.model import Qwen35  # noqa: E402
from gdnbench.settings import BENCH_SHAPES, CHECK_SHAPES, TOLERANCES  # noqa: E402
from gdnbench.slots import load_submission  # noqa: E402
from gdnbench.timing import L2Flush, Spin  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--seconds", type=float, default=12)
ap.add_argument("--out")
a = ap.parse_args()
SLOT = "conv1d_prefill"
P = KB.LayerParams(Qwen35.from_pretrained())
cands = {}
for d in a.dirs:
    fn = getattr(load_submission(d).slots, SLOT)
    cands.update({f"{Path(d).name}:{n}".rstrip(":"): f for n, f in (fn.__globals__.get("VARIANTS") or {"": fn}).items()})
    ref = f"{Path(d).name}"
gpu = torch.cuda.get_device_properties(0)
report = dict(gpu=gpu.name, memory_mib=gpu.total_memory >> 20, reference=ref, checks={}, timing={})
print(f"{gpu.name}, {gpu.total_memory >> 20} MiB, L2 {gpu.L2_cache_size >> 20} MiB; allowed errors {TOLERANCES[SLOT]}")
for name, fn in list(cands.items()):
    if getattr(fn, "limit", False):
        continue
    worst, bad = [[0.0, 0.0], [0.0, 0.0]], []
    for j, s in enumerate(CHECK_SHAPES[SLOT] + [(1, 2), (2, 4), (5, 7), (3, 130), (2, 513)] + BENCH_SHAPES[SLOT]):
        ok, m = KB.check_case(fn, SLOT, KB.make_inputs(SLOT, s, P, seed=100 + j))
        for x in m:
            if "rel_l2" in x:
                e = worst[x["index"]]
                e[:] = max(e[0], x["rel_l2"]), max(e[1], x["max_rel"])
        if not ok:
            bad.append((KB.shape_str(s), [str(x["error"])[:200] for x in m if "error" in x]))
    report["checks"][name] = dict(failed=bad, worst=worst)
    if bad:
        print("FAILED", name, bad[:2])
        del cands[name]
print("largest errors (overall / single value): " + "; ".join(sorted({f"y {w['worst'][0][0]:.1e} / {w['worst'][0][1]:.1e}, state "
      f"{w['worst'][1][0]:.0e}" for w in report["checks"].values()})))
flush, spin, rng = L2Flush(), Spin(0.3), random.Random(0)
for s in BENCH_SHAPES[SLOT]:
    work = [KB.make_inputs(SLOT, s, P, seed=1000 + k) for k in range(2)]
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    t, names = {n: [] for n in cands}, list(cands)

    def once(n, rep):
        flush(); spin(); ev[0].record(); out = cands[n](*work[rep % 2]); ev[1].record(); ev[1].synchronize(); del out
        return ev[0].elapsed_time(ev[1])
    est = sum(once(n, r) for r in range(2) for n in names) / 2
    rounds = max(40, min(600, int(a.seconds * 1e3 / (est * 1.25 + 0.9 * len(names)))))
    for r in range(rounds):
        rng.shuffle(names)
        for n in names:
            t[n].append(once(n, r))
    print(f"--- {KB.shape_str(s)}: {rounds} rounds")
    rows = []
    for n, v in t.items():
        d = sorted(100 * (x / y - 1) for x, y in zip(v, t[ref]))
        k = len(d) // 10
        d = d[k:len(d) - k]                                   # without the 10% most extreme rounds on each side
        rows.append((st.median(v), n, st.fmean(d), st.stdev(d) / len(d) ** 0.5 if n != ref else 0.0))
    report["timing"][KB.shape_str(s)] = {n: dict(median_ms=m, diff_pct=x, stderr=e) for m, n, x, e in rows}
    for m, n, x, e in sorted(rows, key=lambda q: q[2]):
        print(f"{m:8.4f} ms  {x:+6.2f}% (+-{2 * e:.2f})  {n}")
    del work
    torch.cuda.empty_cache()
if a.out:
    json.dump(report, open(a.out, "w"), indent=1)
