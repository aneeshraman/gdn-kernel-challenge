"""Run the evaluator on a Modal L4, the scoring GPU. From GDN_GPU_and_Scoring.pdf, section 2, plus --scored and --queue.

Queue a run and walk away (the laptop can be off; needs both --detach and --queue):
    modal run --detach modal_eval.py --queue --scored --args "custom --slots conv1d_prefill --kernels-only"
Wait for it here instead (stops if the laptop disconnects); the report is also saved as score_modal.json:
    modal run modal_eval.py --scored --args "custom --slots conv1d_prefill --kernels-only"

--scored uses the officially scored shapes (evaluate_scored.py); without it, the handout's development shapes.

Every run saves results/<name>.json (report) and results/<name>.log (output) in the qwen35-weights volume, for good:
    modal volume ls qwen35-weights results
    modal volume get qwen35-weights results/<name>.json

Compare several versions of one kernel on the same GPU (separate runs can land on faster or slower machines):
    modal run --detach modal_eval.py --queue --compare --args "gdn_decode decode_reg decode_2pass"

Use another GPU for comparisons (only the L4 is scored) by putting GDN_GPU=T4 in front of "modal run".

Download the model ahead of time, without a GPU:
    modal run --detach modal_eval.py::prepare
"""
import os
import pathlib
import time

import modal

HERE = pathlib.Path(__file__).parent
RESULTS = pathlib.Path("/models/results")
GPU = os.environ.get("GDN_GPU", "L4")   # read on the laptop when the run is submitted
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")  # includes nvcc
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")   # add your own requirements here
    .env({"HF_HOME": "/models/hf"})
    .add_local_dir(HERE, "/root/handout", ignore=["**/__pycache__", "**/.build", "**/score*.json"])
)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)
app = modal.App("gdn-eval", image=image)


def run_and_save(cmd: str, name: str) -> None:
    """Run cmd, copy its output to results/<name>.log, and keep the log even if cmd fails."""
    import subprocess
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        with open(RESULTS / f"{name}.log", "w") as log:
            p = subprocess.Popen(cmd, shell=True, cwd="/root/handout", text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = p.wait()
            log.write(f"\n[exit code {code}]\n")
    finally:
        weights.commit()
    if code:
        raise RuntimeError(f"exit code {code}; see results/{name}.log in the volume")


@app.function(volumes={"/models": weights}, timeout=1800)
def prepare():
    from huggingface_hub import snapshot_download
    path = snapshot_download("Qwen/Qwen3.5-0.8B")
    run_and_save(f"nvcc --version; ls -laL {path}; python -c 'import torch; print(torch.__version__)'", "prepare")


@app.function(gpu=GPU, volumes={"/models": weights}, timeout=2 * 3600, scaledown_window=5)
def evaluate(args: str, script: str, name: str) -> str:
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3.5-0.8B")          # downloaded once, then cached in the volume
    weights.commit()
    run_and_save("nvidia-smi; python -W ignore -c 'import torch; print(torch.cuda.get_device_properties(0))'; "
                 f"python -u {script} {args} --out {RESULTS}/{name}.json", name)
    return (RESULTS / f"{name}.json").read_text()


@app.local_entrypoint()
def main(args: str = "--baseline", scored: bool = False, queue: bool = False, compare: bool = False, script: str = ""):
    script = script or "compare.py" if compare or script else "evaluate_scored.py" if scored else "evaluate.py"
    label = pathlib.Path(args.split()[0].strip("-")).name
    name = f"{label}-{GPU}-{time.strftime('%Y%m%d-%H%M%S')}"
    if queue:
        for i, one in enumerate(args.split(";;")):          # "a ;; b" queues several runs, each on its own GPU
            n = f"{name}-{i}" if ";;" in args else name
            call = evaluate.spawn(one.strip(), script, n)
            print(f"queued {call.object_id}; when it finishes: modal volume get qwen35-weights results/{n}.json")
    else:
        (HERE / "score_modal.json").write_text(evaluate.remote(args, script, name))
        print(f"report: score_modal.json (also results/{name}.json in the volume)")
