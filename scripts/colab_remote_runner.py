"""Remote runner executed on Colab VM via `colab exec -f`.

Supports PHASE=setup (extract tarball + install packages once) and
PHASE=run (run a single METHOD while reusing /content/dendritic_swr_ckpt/data_cache).
"""

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path("/content/dendritic-swr")
CKPT_DIR = Path("/content/dendritic_swr_ckpt")
TAR_PATH = Path("/content/dendritic-swr.tar.gz")

PHASE = os.environ.get("PHASE", "run")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B")
METHOD = os.environ.get("METHOD", "all")
BENCHMARK = os.environ.get("BENCHMARK", "fineweb_edu")
SAMPLES_PER_TASK = os.environ.get("SAMPLES_PER_TASK", "2000")
BATCH_SIZE = os.environ.get("BATCH_SIZE", "4")
GRAD_ACCUM = os.environ.get("GRAD_ACCUM", "4")
SEED = os.environ.get("SEED", "42")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[Runner] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def do_setup() -> None:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Runner] Extracting {TAR_PATH} -> {WORK_DIR}", flush=True)
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        tf.extractall(WORK_DIR)
    if TAR_PATH.exists():
        TAR_PATH.unlink()

    run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "transformers>=4.51",
            "datasets>=2.20",
            "accelerate>=0.33",
        ]
    )
    print("[Runner] Setup complete.", flush=True)


def do_run() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    marker = CKPT_DIR / ".current_method"
    prev_method = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""

    if prev_method != METHOD:
        # Switching to a new method: clear previous method's checkpoint/log files while preserving data_cache/
        for fname in ("latest.pt", "best.pt", "final_results.json", "metrics.jsonl", "train.log"):
            fpath = CKPT_DIR / fname
            if fpath.exists():
                fpath.unlink()
        marker.write_text(METHOD, encoding="utf-8")
    else:
        print(f"[Runner] Retrying same method={METHOD}; preserving latest.pt for auto-resume.", flush=True)

    print(
        f"[Runner] Starting method={METHOD} | model={MODEL_NAME} | benchmark={BENCHMARK} | seed={SEED}",
        flush=True,
    )
    try:
        run_cmd(
            [
                sys.executable,
                "-u",
                "train.py",
                "--method",
                METHOD,
                "--benchmark",
                BENCHMARK,
                "--model_name",
                MODEL_NAME,
                "--checkpoint_dir",
                str(CKPT_DIR),
                "--local_mode",
                "--num_tasks",
                "6",
                "--samples_per_task",
                SAMPLES_PER_TASK,
                "--save_steps",
                "200",
                "--sleep_steps",
                "50",
                "--batch_size",
                BATCH_SIZE,
                "--grad_accum",
                GRAD_ACCUM,
                "--seq_len",
                "256",
                "--seed",
                SEED,
            ],
            cwd=WORK_DIR,
        )
    except subprocess.CalledProcessError:
        log_file = CKPT_DIR / "train.log"
        if log_file.exists():
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]
            print("=== REMOTE train.log TAIL (last 50 lines) ===", flush=True)
            print("\n".join(lines), flush=True)
        raise

    for fname in ("best.pt", "final_results.json", "metrics.jsonl", "train.log"):
        fpath = CKPT_DIR / fname
        size = fpath.stat().st_size if fpath.exists() else -1
        print(f"[Runner] Artifact {fpath}: {size} bytes", flush=True)
        if size <= 0 and fname in ("best.pt", "final_results.json"):
            raise RuntimeError(f"Required artifact missing or empty: {fpath}")


def main() -> None:
    if PHASE == "setup":
        do_setup()
    elif PHASE == "run":
        do_run()
    else:
        raise ValueError(f"Unknown PHASE: {PHASE}")


if __name__ == "__main__":
    main()
