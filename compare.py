#!/usr/bin/env python3
"""Compare several versions of one kernel on the same GPU: python compare.py SLOT DIR [DIR ...] [--out FILE]

Uses the organizers' own correctness checks and interleaved timer, on the scored shapes. A solution.py can hold more
than one version in VARIANTS = {name: function}. A function with .limit = True is timed but not checked: it is a
speed limit (e.g. just reading and rewriting the state), not a real kernel.
"""
import argparse
import json
import statistics

import evaluate_scored  # noqa: F401  (switches the settings to the scored shapes)
import torch
from gdnbench import kernel_bench as KB
from gdnbench import timing
from gdnbench import reference
from gdnbench.model import Qwen35
from gdnbench.settings import BENCH_SHAPES, CHECK_SHAPES
from gdnbench.slots import load_submission
from gdnbench.timing import L2Flush, Spin, interleaved



class Median(float):
    """The organizers' median, which also remembers the mean: event times come in ~1 us steps, too coarse for the
    smallest kernels, and the mean of many runs resolves less than one step."""


class _Stats:
    @staticmethod
    def median(t):
        m = Median(statistics.median(t))
        m.mean = statistics.fmean(sorted(t)[:max(1, len(t) * 9 // 10)])       # without the slowest 10%
        return m


timing.statistics = _Stats
ap = argparse.ArgumentParser()
ap.add_argument("slot")
ap.add_argument("dirs", nargs="+")
ap.add_argument("--shapes", help="other sizes to time, e.g. 8x512,8x4096")
ap.add_argument("--out")
a = ap.parse_args()
if a.shapes:
    sizes = [tuple(map(int, s.split("x"))) for s in a.shapes.split(",")]
    BENCH_SHAPES[a.slot] = [s if len(s) > 1 else s[0] for s in sizes]

P = KB.LayerParams(Qwen35.from_pretrained())
cands = {"baseline": getattr(reference, a.slot)}
for d in a.dirs:
    fn = getattr(load_submission(d).slots, a.slot)
    variants = fn.__globals__.get("VARIANTS") or {"": fn}
    cands.update({f"{d}:{n}".rstrip(":"): f for n, f in variants.items()})

report = dict(gpu=torch.cuda.get_device_name(0), memory_mib=torch.cuda.get_device_properties(0).total_memory >> 20,
              slot=a.slot, checks={}, timing=[])
print(f"{report['gpu']}, {report['memory_mib']} MiB")
for name, fn in list(cands.items()):
    if name == "baseline" or getattr(fn, "limit", False):
        continue
    bad, worst = [], {}
    for j, s in enumerate(CHECK_SHAPES[a.slot] + BENCH_SHAPES[a.slot]):
        ok, m = KB.check_case(fn, a.slot, KB.make_inputs(a.slot, s, P, seed=100 + j))
        for x in m:                         # largest errors seen, per output tensor
            if "rel_l2" in x:
                e = worst.setdefault(x["index"], [0.0, 0.0])
                e[:] = max(e[0], x["rel_l2"]), max(e[1], x["max_rel"])
        if not ok:
            bad.append((KB.shape_str(s), [x["error"][:300] for x in m if "error" in x]))
    report["checks"][name] = bad or "ok"
    print(f"check {name}: {bad or 'ok'}   worst errors " + ", ".join(f"{a:.1e}/{b:.1e}" for a, b in worst.values()))
    if bad:
        del cands[name]

for s in BENCH_SHAPES[a.slot]:
    sets = [KB.make_inputs(a.slot, s, P, seed=1000 + k) for k in range(2)]
    work = [KB.clone_args(x) for x in sets]

    def prepare(name, rep):
        for i in KB.SPEC[a.slot]["inplace"]:
            work[rep % 2][i].copy_(sets[rep % 2][i])

    t = interleaved({n: (lambda rep, f=f: f(*work[rep % 2])) for n, f in cands.items()}, prepare=prepare,
                    flush=L2Flush(), spin=Spin(1.0), target_s=4.0, min_reps=20, max_reps=200)
    report["timing"].append(dict(shape=KB.shape_str(s), **t))
    print(f"--- {KB.shape_str(s)} ({t['baseline']['reps']} reps)")
    for n, r in sorted(t.items(), key=lambda kv: kv[1]["median_ms"].mean):
        print(f"{r['median_ms']:9.4f} ms   mean {r['median_ms'].mean:9.4f}   min {r['min_ms']:9.4f}   {n}")
    del sets, work
    torch.cuda.empty_cache()
if a.out:
    json.dump(report, open(a.out, "w"), indent=1)
