"""Local CPU smoke test for full wake-sleep cycle, baselines, and auto-resume."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_train(args: list[str]) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "train.py"), *args]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="dendritic_swr_smoke_"))
    try:
        # 1. Full end-to-end run across dendritic_swr + lora + ewc
        full_dir = tmp_root / "full_run"
        _run_train(
            [
                "--dummy_mode",
                "--local_mode",
                "--checkpoint_dir",
                str(full_dir),
                "--method",
                "all",
                "--num_tasks",
                "3",
                "--samples_per_task",
                "24",
                "--max_steps_per_task",
                "4",
                "--save_steps",
                "2",
                "--sleep_steps",
                "3",
                "--batch_size",
                "2",
                "--grad_accum",
                "2",
                "--seq_len",
                "32",
            ]
        )

        for fname in ("best.pt", "latest.pt", "metrics.jsonl", "train.log", "final_results.json"):
            fpath = full_dir / fname
            assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty: {fpath}"

        final_json = json.loads((full_dir / "final_results.json").read_text(encoding="utf-8"))
        for method in ("dendritic_swr", "lora", "ewc"):
            assert method in final_json["results"], f"Missing method {method} in final_results.json"

        # 2. Interrupt + Auto-Resume verification
        resume_dir = tmp_root / "resume_run"
        common_args = [
            "--dummy_mode",
            "--local_mode",
            "--checkpoint_dir",
            str(resume_dir),
            "--method",
            "dendritic_swr",
            "--num_tasks",
            "3",
            "--samples_per_task",
            "24",
            "--max_steps_per_task",
            "4",
            "--save_steps",
            "2",
            "--sleep_steps",
            "3",
            "--batch_size",
            "2",
            "--grad_accum",
            "2",
            "--seq_len",
            "32",
        ]

        _run_train([*common_args, "--stop_after_steps", "5"])
        ckpt = torch.load(resume_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert ckpt["global_step"] == 5, f"Expected global_step=5, got {ckpt['global_step']}"
        assert ckpt["swr_buffer_state"] is not None, "SWR buffer state was not saved."
        assert len(ckpt["swr_buffer_state"]["episodes"]) > 0, "Expected non-empty SWR buffer at step 5."

        # Resume from latest.pt to completion
        _run_train(common_args)
        for fname in ("best.pt", "latest.pt", "metrics.jsonl", "train.log", "final_results.json"):
            fpath = resume_dir / fname
            assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty after resume: {fpath}"

        resumed_json = json.loads((resume_dir / "final_results.json").read_text(encoding="utf-8"))
        assert "dendritic_swr" in resumed_json["results"]

        # 3. Verify eval.py can load best.pt cleanly
        eval_res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "eval.py"),
                "--checkpoint_path",
                str(resume_dir / "best.pt"),
                "--dummy_mode",
                "--num_tasks",
                "3",
                "--samples_per_task",
                "24",
                "--seq_len",
                "32",
                "--batch_size",
                "2",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if eval_res.returncode != 0:
            raise RuntimeError(f"eval.py failed:\n{eval_res.stdout}\n{eval_res.stderr}")

        # 4. Verify lora_replay ablation baseline end-to-end
        replay_dir = tmp_root / "lora_replay_run"
        _run_train(
            [
                "--dummy_mode",
                "--local_mode",
                "--checkpoint_dir",
                str(replay_dir),
                "--method",
                "lora_replay",
                "--num_tasks",
                "3",
                "--samples_per_task",
                "24",
                "--max_steps_per_task",
                "4",
                "--save_steps",
                "2",
                "--sleep_steps",
                "3",
                "--batch_size",
                "2",
                "--grad_accum",
                "2",
                "--seq_len",
                "32",
            ]
        )
        replay_json = json.loads((replay_dir / "final_results.json").read_text(encoding="utf-8"))
        assert "lora_replay" in replay_json["results"], "Missing lora_replay in final_results.json"
        print("SMOKE TEST PASSED: full run + interrupt/auto-resume + eval.py + lora_replay verified.")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
