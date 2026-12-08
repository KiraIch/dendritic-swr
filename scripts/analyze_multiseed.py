"""Aggregate multi-seed final_results.json files into mean ± std and paired t-tests."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(var)


def _paired_ttest(a: list[float], b: list[float]) -> tuple[float, float]:
    """Return two-sided paired Student's t-statistic and p-value."""
    n = min(len(a), len(b))
    if n < 2:
        return 0.0, 1.0
    diffs = [a[i] - b[i] for i in range(n)]
    mean_d, std_d = _mean_std(diffs)
    if std_d < 1e-12:
        return 0.0, 1.0
    t_stat = mean_d / (std_d / math.sqrt(n))
    try:
        from scipy import stats  # type: ignore

        p_val = float(stats.t.sf(abs(t_stat), df=n - 1) * 2.0)
    except Exception:
        if n - 1 == 2:
            # Exact analytical two-sided Student's t p-value for df=2
            p_val = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
        else:
            p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return t_stat, p_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze multi-seed continual learning results.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Paths to final_results.json files.")
    parser.add_argument("--output", type=str, default="MULTISEED_SUMMARY.md")
    parser.add_argument("--reference_method", type=str, default="dendritic_swr")
    args = parser.parse_args()

    by_method: dict[str, list[dict[str, Any]]] = {}
    distinct_seeds: set[int] = set()
    for p_str in args.inputs:
        data = json.loads(Path(p_str).read_text(encoding="utf-8"))
        if "seed" in data:
            distinct_seeds.add(int(data["seed"]))
        for method, mdata in data.get("results", {}).items():
            by_method.setdefault(method, []).append(mdata)

    seed_list = sorted(distinct_seeds)
    lines = [
        "# Multi-Seed Statistical Summary",
        "",
        f"- **Seeds aggregated**: {len(seed_list)} (`{seed_list}`, from {len(args.inputs)} result files: `{', '.join(args.inputs)}`)",
        "",
        "| Method | Avg Final PPL (mean ± std) | BWT NLL (mean ± std) | Forgetting % (mean ± std) | FWT NLL (mean ± std) | Paired t-test vs `dendritic_swr` (PPL p-value) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    ref_ppls = [float(x["avg_final_ppl"]) for x in by_method.get(args.reference_method, [])]
    for method, items in by_method.items():
        ppls = [float(x["avg_final_ppl"]) for x in items]
        bwts = [float(x["bwt_nll"]) for x in items]
        forgs = [float(x["forgetting_rate_pct"]) for x in items]
        fwts = [float(x["fwt_nll"]) for x in items]

        mp, sp = _mean_std(ppls)
        mb, sb = _mean_std(bwts)
        mf, sf = _mean_std(forgs)
        mw, sw = _mean_std(fwts)

        if method == args.reference_method or len(ref_ppls) != len(ppls):
            p_str = "-"
        else:
            t_stat, p_val = _paired_ttest(ref_ppls, ppls)
            p_str = f"t={t_stat:+.2f}, p={p_val:.4f}"

        lines.append(
            f"| `{method}` | {mp:.4f} ± {sp:.4f} | {mb:+.4f} ± {sb:.4f} | "
            f"{mf:.2f}% ± {sf:.2f}% | {mw:+.4f} ± {sw:.4f} | {p_str} |"
        )

    out_path = Path(args.output)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote multi-seed summary to {out_path}")


if __name__ == "__main__":
    main()
