"""Generate EXPERIMENT_LOG.md from results/final_results.json and results/metrics.jsonl."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _format_ppl_matrix(ppl_matrix: list[list[float]]) -> str:
    if not ppl_matrix:
        return "_No matrix data available._\n"
    n = len(ppl_matrix)
    header = "| After Task | " + " | ".join(f"T{j}" for j in range(n)) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in range(n)) + " |"
    rows = [header, sep]
    for i, row in enumerate(ppl_matrix):
        vals = " | ".join(f"{v:.4f}" for v in row)
        rows.append(f"| Task {i} | {vals} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment log Markdown.")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--output", type=str, default="EXPERIMENT_LOG.md")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    final_path = results_dir / "final_results.json"
    metrics_path = results_dir / "metrics.jsonl"

    if not final_path.exists() or final_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty {final_path}")

    final_data: dict[str, Any] = json.loads(final_path.read_text(encoding="utf-8"))
    sleep_events: list[dict[str, Any]] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("event") == "sleep_consolidation":
                sleep_events.append(rec)

    bench_name = final_data.get("benchmark", "fineweb_edu")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# `dendritic-swr` Experiment Log",
        "",
        f"- **Generated**: {ts}",
        f"- **Backbone Model**: `{final_data.get('model_name', 'Qwen/Qwen2.5-0.5B')}`",
        f"- **Benchmark**: `{bench_name}` ({final_data.get('num_tasks', 6)} tasks × {final_data.get('samples_per_task', 2000)} samples/task)",
        f"- **Seed**: `{final_data.get('seed', 42)}`",
        "",
        "## 1. Overall Continual Learning Comparison",
        "",
        final_data.get("comparison_table_md", "_No comparison table._"),
        "",
        "## 2. Sleep SWR Consolidation Telemetry (`dendritic_swr`)",
        "",
    ]

    if sleep_events:
        lines.extend(
            [
                "| Task | Domain | KL Start | KL End | Steps Run | Branches Reset | Episodes Cleared |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ev in sleep_events:
            lines.append(
                f"| {ev.get('task_id')} | `{ev.get('domain')}` | "
                f"{ev.get('sleep_kl_start', 0.0):.4f} | {ev.get('sleep_kl_end', 0.0):.4f} | "
                f"{ev.get('sleep_steps_run', 0)} | {ev.get('branches_reset', 0)} | "
                f"{ev.get('cleared_items', 0)} |"
            )
    else:
        lines.append("_No sleep consolidation events recorded._")

    lines.extend(["", "## 3. Per-Task Perplexity Matrices ($6 \\times 6$)", ""])
    results = final_data.get("results", {})
    for method, mdata in results.items():
        lines.append(f"### `{method}`")
        lines.append("")
        lines.append(_format_ppl_matrix(mdata.get("ppl_matrix", [])))

    lines.extend(["## 4. Saved Artifacts Verification", ""])
    for fname in ("best.pt", "final_results.json", "metrics.jsonl", "train.log"):
        fpath = results_dir / fname
        if fpath.exists():
            lines.append(f"- `{args.results_dir}/{fname}`: {fpath.stat().st_size:,} bytes")
        elif fname == "best.pt" and (results_dir / "per_method").exists():
            ckpts = sorted((results_dir / "per_method").glob("*_best.pt"))
            if ckpts:
                for c in ckpts:
                    lines.append(f"- `{args.results_dir}/per_method/{c.name}`: {c.stat().st_size:,} bytes")
            else:
                lines.append(f"- `{args.results_dir}/best.pt`: MISSING")
        else:
            lines.append(f"- `{args.results_dir}/{fname}`: MISSING")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
