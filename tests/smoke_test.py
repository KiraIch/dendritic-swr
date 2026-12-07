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

        # 4. Verify all ablations & recent CL baselines end-to-end
        all_new_methods = (
            "dendritic_no_sleep,dendritic_random_replay,lora_surprisal_replay,"
            "lora_kl_replay,dendritic_no_frozen_teacher,dendritic_no_ce_anchor,"
            "dendritic_no_l2_anchor,lora_param_matched,o_lora,der,si"
        )
        new_dir = tmp_root / "new_methods_run"
        _run_train(
            [
                "--dummy_mode",
                "--local_mode",
                "--checkpoint_dir",
                str(new_dir),
                "--method",
                all_new_methods,
                "--num_tasks",
                "2",
                "--samples_per_task",
                "16",
                "--max_steps_per_task",
                "2",
                "--save_steps",
                "2",
                "--sleep_steps",
                "2",
                "--batch_size",
                "2",
                "--grad_accum",
                "2",
                "--seq_len",
                "32",
            ]
        )
        new_json = json.loads((new_dir / "final_results.json").read_text(encoding="utf-8"))
        for m in all_new_methods.split(","):
            assert m in new_json["results"], f"Missing {m} in final_results.json"
            assert "wall_clock_sec" in new_json["results"][m], f"Missing wall_clock_sec for {m}"
            assert "trainable_params_eval" in new_json["results"][m], f"Missing trainable_params_eval for {m}"
        assert "wake_pre_sleep_ppls" in new_json["results"]["dendritic_no_sleep"]
        assert "dendrite_on_final_ppl" in new_json["results"]["dendritic_random_replay"]

        # 5. Unit test #8: teacher_mode must NOT mutate branch_usage during sleep
        sys.path.insert(0, str(REPO_ROOT))
        from src.models.dendritic_layer import DendriticSWRModel

        m_test = DendriticSWRModel(dummy_mode=True, torch_dtype=torch.float32)
        m_test.train()
        snap = m_test.snapshot_slow_weights()
        before_usage = [l.branch_usage.clone() for l in m_test.dendritic_layers]
        dummy_x = torch.randint(0, 64, (2, 16))
        with torch.no_grad(), m_test.teacher_mode(snap):
            _ = m_test(input_ids=dummy_x)
        for l, b in zip(m_test.dendritic_layers, before_usage):
            assert torch.allclose(l.branch_usage, b), "teacher_mode mutated branch_usage!"

        # 6. Regression test: cached int32/uint8 datasets MUST reload as torch.long
        from src.data.stream_dataset import build_fineweb_edu_stream

        cache_dir = tmp_root / "cache_test"
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            [
                {
                    "task_id": 0,
                    "domain": "physics_astronomy",
                    "train_ids": torch.randint(0, 64, (4, 16), dtype=torch.int32),
                    "train_mask": torch.ones((4, 16), dtype=torch.uint8),
                    "eval_ids": torch.randint(0, 64, (2, 16), dtype=torch.int32),
                    "eval_mask": torch.ones((2, 16), dtype=torch.uint8),
                }
            ],
            cache_dir / "fineweb_1domains_6_16_s42.pt",
        )
        loaded_tasks = build_fineweb_edu_stream(
            tokenizer=None,
            cache_dir=cache_dir,
            num_tasks=1,
            samples_per_task=6,
            seq_len=16,
            seed=42,
        )
        assert loaded_tasks[0]["train"][0]["input_ids"].dtype == torch.long
        assert loaded_tasks[0]["eval"][0]["attention_mask"].dtype == torch.long

        print("SMOKE TEST PASSED: full run + auto-resume + eval.py + all 11 new methods + #8 & cache-dtype tests verified.")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
