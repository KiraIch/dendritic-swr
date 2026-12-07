"""Merge per-method final_results.json files into a unified suite final_results.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.metrics import format_comparison_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-method results into final_results.json.")
    parser.add_argument("--results_dir", type=str, required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    per_method_dir = results_dir / "per_method"
    files = sorted(per_method_dir.glob("*_final_results.json"))
    if not files:
        raise FileNotFoundError(f"No *_final_results.json files found in {per_method_dir}")

    merged_results: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for fpath in files:
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if not meta:
            meta = {
                "model_name": data.get("model_name"),
                "benchmark": data.get("benchmark", "fineweb_edu"),
                "num_tasks": data.get("num_tasks", 6),
                "samples_per_task": data.get("samples_per_task", 2000),
                "seed": data.get("seed", 42),
            }
        for k, v in data.get("results", {}).items():
            merged_results[k] = v

    out_payload = {
        **meta,
        "results": merged_results,
        "comparison_table_md": format_comparison_table(merged_results),
    }
    out_path = results_dir / "final_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Concatenate per-method metrics.jsonl & train.log so generate_experiment_log.py works seamlessly
    merged_metrics = []
    for fpath in sorted(per_method_dir.glob("*_metrics.jsonl")):
        merged_metrics.append(fpath.read_text(encoding="utf-8"))
    if merged_metrics:
        (results_dir / "metrics.jsonl").write_text("".join(merged_metrics), encoding="utf-8")

    merged_logs = []
    for fpath in sorted(per_method_dir.glob("*_train.log")):
        merged_logs.append(fpath.read_text(encoding="utf-8"))
    if merged_logs:
        (results_dir / "train.log").write_text("".join(merged_logs), encoding="utf-8")

    print(f"Merged {len(merged_results)} methods into {out_path}")


if __name__ == "__main__":
    main()
