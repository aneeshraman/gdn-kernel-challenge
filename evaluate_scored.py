#!/usr/bin/env python3
"""evaluate.py, but on the shapes and scenarios that are actually scored (GDN_GPU_and_Scoring.pdf, section 3).

The handout's gdnbench/settings.py still has the older development shapes. This replaces them in memory only, so
gdnbench/ and evaluate.py stay identical to the organizers' copies. Takes the same arguments as evaluate.py.

One difference from final scoring: evaluate.py reports the median time of a single decode step, while the
organizers time all 32 steps together and take the median of 3 rounds.
"""
import gdnbench.settings as settings

SCORED_SHAPES = {
    "gdn_prefill": [(64, 512), (1, 16384)],         # 10 + 5 points
    "gdn_decode": [512, 64],                        # 10 + 5
    "gated_rmsnorm": [1_048_576, 1024],             # 2 + 2
    "conv1d_prefill": [(64, 512), (1, 16384)],      # 2 + 1
    "conv1d_decode": [512, 64],                     # 2 + 1
}
SCORED_SCENARIOS = [
    dict(name="prefill_b1_t4096", kind="prefill", batch=1, prompt=4096),                # 5 points
    dict(name="prefill_b8_t512", kind="prefill", batch=8, prompt=512),                  # 5
    dict(name="prefill_b8_t4096", kind="prefill", batch=8, prompt=4096),                # 10
    dict(name="decode_b1_ctx4096", kind="decode", batch=1, prompt=4096, steps=32),      # 10
    dict(name="decode_b64_ctx1024", kind="decode", batch=64, prompt=1024, steps=32),    # 10
]

# In place: the benchmark modules import these same objects by name.
assert SCORED_SHAPES.keys() == settings.BENCH_SHAPES.keys()
settings.BENCH_SHAPES.update(SCORED_SHAPES)
settings.E2E_SCENARIOS[:] = SCORED_SCENARIOS

if __name__ == "__main__":
    import evaluate
    evaluate.main()
