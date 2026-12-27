# Gated DeltaNet Kernel Challenge

My entry for the GPU inference track of the IICPC Winter AI Hackathon 2026: five CUDA kernels for the Gated DeltaNet
layer, and a faster Qwen3.5-0.8B built around them. Everything is tuned for the scoring GPU, an NVIDIA L4 (24 GB).

## Results

Measured on an NVIDIA L4 with the organizers' evaluator, at the scored sizes. All correctness checks pass.

| Kernel | Size | Baseline | This entry | Speedup |
|---|---|---:|---:|---:|
| `conv1d_prefill` | 64 × 512 | 96.47 ms | 3.456 ms | 27.9× |
| | 1 × 16384 | 48.36 ms | 1.726 ms | 28.0× |
| `conv1d_decode` | B = 512 | 1.561 ms | 0.279 ms | 5.6× |
| | B = 64 | 0.133 ms | 0.036 ms | 3.7× |
| `gdn_prefill` | 64 × 512 | 115.36 ms | 2.708 ms | 42.6× |
| | 1 × 16384 | 84.85 ms | 1.533 ms | 55.4× |
| `gdn_decode` | B = 512 | 22.78 ms | 4.690 ms | 4.9× |
| | B = 64 | 2.783 ms | 0.593 ms | 4.7× |
| `gated_rmsnorm` | 1,048,576 rows | 37.69 ms | 3.434 ms | 11.0× |
| | 1,024 rows | 0.041 ms | 0.0082 ms | 5.0× |

| Full model | Baseline | This entry | Speedup |
|---|---:|---:|---:|
| Prefill, 1 × 4096 | 631.1 ms | 99.5 ms | 6.3× |
| Prefill, 8 × 512 | 580.7 ms | 102.3 ms | 5.7× |
| Prefill, 8 × 4096 | 5105.9 ms | 882.2 ms | 5.8× |
| Decode step, 1 sequence after 4096 tokens | 42.74 ms | 4.00 ms | 10.7× |
| Decode step, 64 sequences after 1024 tokens | 67.46 ms | 11.76 ms | 5.7× |

The full model agrees with the base model on 99.42% of next tokens (limit: 98%), with a mean KL of 9.6e-4 (limit: 1e-2).

## Build and run

You need an NVIDIA GPU with bf16 Tensor Cores (Ampere or newer, so not a T4), the CUDA toolkit (`nvcc`) and Python.
Tested with CUDA 13.0, Python 3.12 and PyTorch 2.14.0. There is no separate build step: the kernels are compiled with
`nvcc` the first time they are loaded.

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B')"
python evaluate_scored.py submission      # the scored sizes
python evaluate.py submission             # the kit's development sizes
```

Add `--kernels-only` or `--e2e-only` to run one half. Without a GPU of your own, the same check runs on
[Modal](https://modal.com):

```bash
modal run modal_eval.py --scored --args "submission"
```

## How it works

An L4 has plenty of compute for this model but little memory bandwidth, so most of the design is about moving less data.

**Kernels.** Each one is a single launch that reads its input once.

- `conv1d_prefill` computes strips of 4 tokens from the 7 inputs they share, so no input is loaded twice by a thread.
- `conv1d_decode` keeps a channel's 4-token window in one 64-bit word, so adding a token is a shift.
- `gdn_prefill` applies the delta rule 16 tokens at a time with Tensor Cores. The state stays in registers for the whole
  sequence, while helper warps prepare the next chunks.
- `gdn_decode` works out both reads of the state in one pass, because the read after the write can be computed from the
  old state.
- `gated_rmsnorm` loads each row once and sums its squares across the threads.

**Full model** (`submission/qwen_backbone.py`).

- Projections that read the same input are merged into one matrix multiply.
- A prefill runs each layer through the prompt in pieces that fit in the L2 cache. The convolution and the delta rule
  carry their state from piece to piece.
- Decode is limited by memory speed, so weights and attention caches are stored in 8 bits, and the delta rule's state is
  written back once every 16 steps instead of every step. The steps run as one CUDA graph.

## What's in this repository

| Path | Contents |
|---|---|
| `submission/` | The entry: `solution.py` (the kernels), `qwen_backbone.py` (the full model) and their CUDA sources |
| `evaluate_scored.py` | The organizers' evaluator, run on the scored sizes |
| `modal_eval.py` | Runs the evaluator, or any test here, on a Modal GPU |
| `compare.py` | Times several versions of one kernel on the same GPU |
| `experiments/` | Other versions of the kernels, and the speed and accuracy tests behind the design |
| `custom/`, `custom_v2/` | My first two versions of `conv1d_prefill`; the second is the one in the submission |
| `cudnn*/`, `nchw*/`, `dao/` | Library versions of `conv1d_prefill`, for comparison |
| Everything else | The organizers' kit, unchanged |

## Credits

- **cuBLAS**, through PyTorch, does the prefill's large matrix multiplies.
- **PyTorch's scaled dot-product attention** (FlashAttention, Tri Dao et al.) does the prefill's full attention.
- The way of processing the delta rule in chunks follows *Parallelizing Linear Transformers with the Delta Rule over
  Sequence Length* and *Gated Delta Networks* (Songlin Yang et al.). Their library,
  [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT), was used for timing comparisons;
  `experiments/gdn_decode/decode_fla` is adapted from it.
- `dao/` contains [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) by Dao-AILab (BSD 3-Clause), also for
  comparison only.
- The kernels and the rest of the model code in `submission/` were written for this hackathon, with Claude Code as an AI
  assistant for design, code and testing.
