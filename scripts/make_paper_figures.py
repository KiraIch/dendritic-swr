"""Build paper figures from results*/final_results.json.

Run with the project environment:
    /Users/hibiki/miniforge3/envs/dendritic-swr/bin/python scripts/make_paper_figures.py
Outputs go to paper/figures/ (PNG + PDF). Numbers are read from the JSON files only.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})


def load(rel: str) -> dict:
    return json.loads((ROOT / rel / "final_results.json").read_text())["results"]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=200)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1
def fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f2f2f2", ec="#444444", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, text=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1})
        if text:
            ax.text((x1 + x2) / 2 + 0.45, (y1 + y2) / 2, text, ha="left", va="center", fontsize=7)

    ax.text(2.0, 5.7, "Wake (task t)", ha="center", fontweight="bold")
    ax.text(6.0, 5.7, "Sleep (end of task t)", ha="center", fontweight="bold")
    ax.text(10.0, 5.7, "Evaluation", ha="center", fontweight="bold")

    box(0.2, 3.7, 3.6, 1.2, "Frozen MLP (basal)\n+ rank-4 slow adapter\n(frozen in wake)", "#e8eef7")
    box(0.2, 2.0, 3.6, 1.2, "Apical bank: 8 branches,\ntop-2 routing, calcium gate\n(trained in wake)", "#fbe9d7")
    box(0.2, 0.3, 3.6, 1.1, "Surprisal-gated\nreplay buffer (512)", "#e6f2e6")
    arrow(2.0, 2.0, 2.0, 1.4, "admit")

    box(4.2, 3.7, 3.6, 1.2, "Teacher: frozen snapshot of\nbasal + slow + apical (ON)", "#fbe9d7")
    box(4.2, 2.0, 3.6, 1.2, "Student: slow adapter only\n(apical OFF, trained)", "#e8eef7")
    box(4.2, 0.3, 3.6, 1.1, "Loss: KL(teacher || student)\n+ CE anchor + L2 anchor", "#f2f2f2")
    arrow(6.0, 3.7, 6.0, 3.2, "logits")
    arrow(6.0, 2.0, 6.0, 1.4)
    arrow(3.8, 0.85, 4.2, 0.85)

    box(8.4, 3.7, 3.4, 1.2, "Slow adapter after sleep\n(196,608 params, 0.8B)", "#e8eef7")
    box(8.4, 2.0, 3.4, 1.2, "Apical branches OFF\n(reported numbers)", "#f2f2f2")
    box(8.4, 0.3, 3.4, 1.1, "PPL on all tasks seen\n(and on unseen tasks)", "#f2f2f2")
    arrow(7.8, 2.6, 8.4, 4.0, "")
    arrow(10.1, 3.7, 10.1, 3.2)
    arrow(10.1, 2.0, 10.1, 1.4)
    save(fig, "fig1_architecture")


# ---------------------------------------------------------------- Figure 2
def fig2_high_shift() -> None:
    res = load("results_suite4_high_shift")
    methods = [("dendritic_swr", "Dendritic (this work)"), ("der", "DER"), ("lora", "LoRA")]
    tasks = ["code", "math", "med", "fin", "ja", "de"]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
    vmax = 0.0
    mats = []
    for key, _ in methods:
        m = np.array(res[key]["ppl_matrix"])
        rel = np.full_like(m, np.nan)
        for i in range(6):
            for j in range(6):
                if i >= j:
                    rel[i, j] = (m[i, j] - m[j, j]) / m[j, j] * 100.0
        mats.append(rel)
        vmax = max(vmax, float(np.nanmax(rel)))
    vmax = max(vmax, 1.0)
    for ax, (key, title), rel in zip(axes, methods, mats):
        im = ax.imshow(rel, cmap="Reds", vmin=0, vmax=vmax)
        ax.set_title(f"{title}\nforgetting {res[key]['forgetting_rate_pct']:.2f}%")
        ax.set_xticks(range(6), tasks, rotation=45)
        ax.set_xlabel("evaluated task")
        for i in range(6):
            for j in range(6):
                if i > j:
                    ax.text(j, i, f"{rel[i, j]:.0f}", ha="center", va="center", fontsize=6)
    axes[0].set_yticks(range(6), [f"after {t}" for t in tasks])
    fig.colorbar(im, ax=axes, shrink=0.8, label="PPL change vs. right after learning the task (%)")
    save(fig, "fig2_high_shift_heatmap")


# ---------------------------------------------------------------- Figure 3
def fig3_ablation() -> None:
    main = load("results_qwen35_0.8b")
    lr = load("results_qwen35_0.8b_lora_replay")
    abl = load("results_suite1_ablations")
    rows = [
        ("Dendritic (full)", main["dendritic_swr"], "#d95f02", False),
        ("+ random replay", abl["dendritic_random_replay"], "#d95f02", False),
        ("no L2 anchor", abl["dendritic_no_l2_anchor"], "#d95f02", False),
        ("no CE anchor", abl["dendritic_no_ce_anchor"], "#d95f02", False),
        ("no frozen teacher", abl["dendritic_no_frozen_teacher"], "#d95f02", False),
        ("no sleep*", abl["dendritic_no_sleep"], "#d95f02", True),
        ("LoRA", main["lora"], "#1b6ca8", False),
        ("EWC", main["ewc"], "#1b6ca8", False),
        ("LoRA + random replay", lr["lora_replay"], "#1b6ca8", False),
        ("LoRA + KL replay", abl["lora_kl_replay"], "#1b6ca8", False),
        ("LoRA + surprisal replay", abl["lora_surprisal_replay"], "#1b6ca8", False),
        ("LoRA param-matched", abl["lora_param_matched"], "#1b6ca8", False),
    ]
    labels = [r[0] for r in rows]
    ppl = [r[1]["avg_final_ppl"] for r in rows]
    forg = [r[1]["forgetting_rate_pct"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    y = np.arange(len(rows))[::-1]
    ymin, ymax = 16.0, 16.8
    for ax, vals, xlabel in ((axes[0], ppl, "Avg final PPL (lower is better)"), (axes[1], forg, "Forgetting % (clipped at 0)")):
        for yi, v, (_, _, col, conf) in zip(y, vals, rows):
            ax.barh(yi, v, color=col, hatch="//" if conf else None, edgecolor="black" if conf else col)
        ax.set_xlabel(xlabel)
    axes[0].set_xlim(ymin, ymax)
    axes[0].set_yticks(y, labels)
    for yi, v in zip(y, ppl):
        if v > ymax:
            axes[0].text(ymax - 0.02, yi, f"{v:.2f} (off scale)", ha="right", va="center", fontsize=7, color="white")
    axes[1].set_xlim(0, 30)
    fig.text(0.5, -0.04, "* no-sleep was evaluated with apical branches ON; the other dendritic rows with OFF, so it is not comparable. "
             "Qwen3.5-0.8B, seed 42, single run.", ha="center", fontsize=7)
    save(fig, "fig3_ablation")


if __name__ == "__main__":
    fig1_architecture()
    fig2_high_shift()
    fig3_ablation()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
