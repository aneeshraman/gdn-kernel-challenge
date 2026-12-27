#!/bin/bash
# One task of the L4 job (Google Cloud Run, image pytorch/pytorch:2.14.0-cuda13.0-cudnn9-devel).
#   bash l4_job.sh TASK OUT_DIR
# plan.sh (next to this file, optional) replaces the default tasks: it gets the task number.
#   0: full model, 1: kernels (organizers' evaluator, scored sizes), 2: settings to tune
cd "$(dirname "$0")/.." || exit 1
T=$1; OUT=$2; mkdir -p "$OUT"; LOG=/tmp/task$T.log
{
date; nvidia-smi; nvcc --version | tail -2
pip install -q --break-system-packages safetensors huggingface_hub 2>&1 | grep -v -i "warn\|notice"
python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3.5-0.8B'))" 2>&1 | tail -1
export HF_HUB_OFFLINE=1
date
if [ -f experiments/plan.sh ]; then . experiments/plan.sh; else
case $T in
0) python -W ignore -u evaluate_scored.py submission --e2e-only --out /tmp/r.json ;;
1) python -W ignore -u evaluate_scored.py submission --kernels-only --out /tmp/r.json ;;
2) python -W ignore -u compare.py gdn_prefill experiments/gdn_prefill/l4 submission --out /tmp/r.json
   date; python -W ignore -u experiments/backbone/sweep.py submission
   date; python -W ignore -u experiments/backbone/prof.py submission ;;
esac
fi
echo "[exit code $?]"; date
} 2>&1 | tee "$LOG"
cp "$LOG" "$OUT/task$T.log"; cp /tmp/r.json "$OUT/task$T.json" 2>/dev/null; exit 0
