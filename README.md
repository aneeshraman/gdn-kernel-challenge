# Gated DeltaNet Kernel Challenge

My entry for the GPU inference track of the IICPC Winter AI Hackathon 2026: five CUDA kernels for the Gated DeltaNet
layer, and a faster Qwen3.5-0.8B built around them. Everything is tuned for the scoring GPU, an NVIDIA L4 (24 GB).

## Results

Measured on an NVIDIA L4 with the organizers' evaluator, at the scored sizes. All correctness checks pass.

| Kernel | Size | Baseline | This entry | Speedup |
|---|---|---:|---:|---:|
| `conv1d_prefill` | 64 × 512 | 96.52 ms | 3.295 ms | 29.3× |
| | 1 × 16384 | 48.35 ms | 1.671 ms | 28.9× |
| `conv1d_decode` | B = 512 | 1.561 ms | 0.280 ms | 5.6× |
| | B = 64 | 0.133 ms | 0.036 ms | 3.7× |
| `gdn_prefill` | 64 × 512 | 114.45 ms | 2.636 ms | 43.4× |
| | 1 × 16384 | 90.36 ms | 1.510 ms | 59.8× |
| `gdn_decode` | B = 512 | 22.78 ms | 4.686 ms | 4.9× |
| | B = 64 | 2.782 ms | 0.592 ms | 4.7× |
| `gated_rmsnorm` | 1,048,576 rows | 37.66 ms | 3.434 ms | 11.0× |
| | 1,024 rows | 0.041 ms | 0.0092 ms | 4.5× |

| Full model | Baseline | This entry | Speedup |
|---|---:|---:|---:|
| Prefill, 1 × 4096 | 621.6 ms | 75.7 ms | 8.2× |
| Prefill, 8 × 512 | 574.2 ms | 72.6 ms | 7.9× |
| Prefill, 8 × 4096 | 5111.7 ms | 679.7 ms | 7.5× |
| Decode step, 1 sequence after 4096 tokens | 42.06 ms | 4.00 ms | 10.5× |
| Decode step, 64 sequences after 1024 tokens | 67.42 ms | 11.80 ms | 5.7× |

The full model agrees with the base model on 99.2% of next tokens (limit: 98%), with a mean KL of 1.6e-3 (limit: 1e-2).
On two larger tests it agrees on 99.0% (14,240 tokens of English and code, `experiments/backbone/agree.py`) and 98.6%
(30,400 tokens of 16 other languages and code, `experiments/backbone/kinds.py`).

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

An L4 has plenty of compute but little memory bandwidth, so the kernels and the decode steps are designed to move less
data. The full model's prefill is different: it is limited by how fast the GPU can multiply.

**Kernels.** Each one is a single launch that reads its input once.

- `conv1d_prefill` computes strips of 4 tokens from the 7 inputs they share, so no input is loaded twice by a thread. A
  block covers all 6,144 channels of its strip, so it reads and writes unbroken stretches of memory.
- `conv1d_decode` keeps a channel's 4-token window in one 64-bit word, so adding a token is a shift.
- `gdn_prefill` applies the delta rule 16 tokens at a time with Tensor Cores. The state stays in registers for the whole
  sequence, while helper warps prepare the next chunks.
- `gdn_decode` works out both reads of the state in one pass, because the read after the write can be computed from the
  old state.
- `gated_rmsnorm` loads each row once and sums its squares across the threads.

**Full model** (`submission/qwen_backbone.py`).

- Projections that read the same input are merged into one matrix multiply.
- A prefill runs each layer through the prompt in pieces that fit in the L2 cache. The convolution and the delta rule
  carry their state from piece to piece. The loops that launch these pieces are in C++, because Python was too slow to
  keep the GPU busy.
- Nine tenths of the prefill's multiplications with the weights use 8-bit integers, which Tensor Cores multiply twice as
  fast as bf16.
  Every token has its own scale for its inputs, and every output has its own scale for its weights. The weights are
  rounded while the model loads, using a text that the base model wrote itself from 64 short prompts. This makes
  loading take about a minute.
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
| `custom/`, `custom_v2/` | My first two versions of `conv1d_prefill`; the submission's version grew out of the second |
| `cudnn*/`, `nchw*/`, `dao/` | Library versions of `conv1d_prefill`, for comparison |
| Everything else | The organizers' kit, unchanged |

## Credits

- **cuBLAS** does the prefill's large matrix multiplies.
- **PyTorch's scaled dot-product attention** (FlashAttention, Tri Dao et al.) does the prefill's full attention.
- The 8-bit weights are rounded with the method of *GPTQ* (Elias Frantar et al., 2022), and evening out large and small
  input channels is the idea of *SmoothQuant* (Guangxuan Xiao et al., 2022). The code for both was written for this entry.
- The way of processing the delta rule in chunks follows *Parallelizing Linear Transformers with the Delta Rule over
  Sequence Length* and *Gated Delta Networks* (Songlin Yang et al.). Their library,
  [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT), was used for timing comparisons;
  `experiments/gdn_decode/decode_fla` is adapted from it.
- `dao/` contains [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) by Dao-AILab (BSD 3-Clause), also for
  comparison only.
- The kernels and the rest of the model code in `submission/` were written for this hackathon, with Claude Code as an AI
  assistant for design, code and testing. The first two versions of `conv1d_prefill` were written with OpenAI Codex and
  Google Antigravity.
