"""Figures for the revision, built only from analysis/revision_out/summary.json and train_curves.json.

Run from the repository root after revision_analysis.py:  python analysis/revision_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "revision_out"
FIG = ROOT / "paper_preprint_v2" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

S = json.load(open(OUT / "summary.json"))
CURVES = json.load(open(OUT / "train_curves.json"))

# Okabe-Ito (colour-blind safe); identity is also carried by marker shape.
C = {"fp32": "#0072B2", "int8": "#E69F00", "int4": "#D55E00"}
MK = {"fp32": "o", "int8": "s", "int4": "^"}
METH = ["lora", "lora_r16", "dora", "adapter", "ia3"]
MLAB = {"zeroshot": "Zero-shot", "lora": "LoRA r=8", "lora_r16": "LoRA r=16", "dora": "DoRA",
        "adapter": "Adapter", "ia3": "IA$^3$"}
MCOL = {"lora": "#0072B2", "lora_r16": "#56B4E9", "dora": "#009E73", "adapter": "#E69F00", "ia3": "#CC79A7"}
MODELS = [("smolvlm_256m", "SmolVLM-256M"), ("smolvlm_500m", "SmolVLM-500M")]

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
                     "grid.color": "#dddddd", "legend.frameon": False, "savefig.dpi": 300})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig: paired deltas (forest)
P = S["paired_vs_zeroshot_fp32"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
rows = METH
for ax, (m, title) in zip(axes, MODELS):
    ax.axvline(0, color="#555555", lw=0.7)
    for i, meth in enumerate(rows):
        for j, q in enumerate(["fp32", "int8", "int4"]):
            k = f"{m}|{meth}|{q}"
            if k not in P:
                continue
            d = P[k]
            y = i + (j - 1) * 0.22
            ax.errorbar(d["delta"], y, xerr=[[d["delta"] - d["ci"][0]], [d["ci"][1] - d["delta"]]],
                        fmt=MK[q], color=C[q], ms=3.5, lw=0.9, capsize=1.5,
                        label=q.upper() if i == 0 else None)
    # zero-shot quantized
    for j, q in enumerate(["int8", "int4"]):
        k = f"{m}|zeroshot|{q}"
        d = P[k]
        y = len(rows) + (j - 0.5) * 0.22
        ax.errorbar(d["delta"], y, xerr=[[d["delta"] - d["ci"][0]], [d["ci"][1] - d["delta"]]],
                    fmt=MK[q], color=C[q], ms=3.5, lw=0.9, capsize=1.5)
    ax.set_yticks(range(len(rows) + 1))
    ax.set_yticklabels([MLAB[r] for r in rows] + ["Zero-shot (quant.)"])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel(r"$\Delta$ overall vs. zero-shot FP32 (95% CI)")
    ax.grid(axis="x")
axes[0].legend(loc="lower left", fontsize=7, handletextpad=0.2)
fig.tight_layout()
save(fig, "fig_paired_deltas")

# ---------------------------------------------------------------- Fig: answer behaviour
Cfg = S["configs"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
allm = ["zeroshot"] + METH
x = np.arange(len(allm))
w = 0.38
for mi, (m, title) in enumerate(MODELS):
    yes = [Cfg[f"{m}|{k}|fp32"]["yes_rate"] for k in allm]
    ln = [Cfg[f"{m}|{k}|fp32"]["long_len"] for k in allm]
    lf = [Cfg[f"{m}|{k}|fp32"]["long"] for k in allm]
    col = ["#999999", "#333333"][mi]
    hatch = [None, "////"][mi]
    for ax, vals in zip(axes, [yes, ln, lf]):
        ax.bar(x + (mi - 0.5) * w, vals, w, color="white", edgecolor=col, hatch=hatch, lw=0.8,
               label=title.replace("SmolVLM-", ""))
gold_yes = S.get("gold_yes_rate", 0.4701195219123506)
axes[0].axhline(gold_yes, color="#D55E00", lw=0.9, ls="--", label='"yes" share in reference answers')
axes[0].set_ylabel('share of "yes" (yes/no items)')
axes[1].set_ylabel("words per long-form answer")
axes[2].set_ylabel("long-form token F1")
for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels([MLAB[k] for k in allm], rotation=55, ha="right", fontsize=6.5)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
save(fig, "fig_behaviour")

# ---------------------------------------------------------------- Fig: training curves
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
for ax, (m, title) in zip(axes, MODELS):
    for meth in METH:
        cs = CURVES.get(f"{m}|{meth}")
        if not cs:
            continue
        steps = np.array([s for s, _ in cs[0]])
        L = np.array([[l for _, l in c] for c in cs])
        mu = L.mean(0)
        ax.plot(steps, mu, color=MCOL[meth], lw=1.1, label=MLAB[meth])
        ax.fill_between(steps, L.min(0), L.max(0), color=MCOL[meth], alpha=0.15, lw=0)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("training examples (one update per 4)")
    ax.set_yscale("log")
    ax.grid(axis="y")
axes[0].set_ylabel("training loss (log)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
save(fig, "fig_training")

# ---------------------------------------------------------------- Fig: quantization agreement
A = S["quant_agreement_vs_fp32"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
allm = ["zeroshot"] + METH
x = np.arange(len(allm))
w = 0.38
for ax, (m, title) in zip(axes, MODELS):
    for j, q in enumerate(["int8", "int4"]):
        vals = [100 * A[f"{m}|{k}|{q}"]["identical"] for k in allm]
        ax.bar(x + (j - 0.5) * w, vals, w, color=C[q], edgecolor="white", lw=0.5, label=q.upper(),
               hatch=None if q == "int8" else "////")
        for xi, v in zip(x + (j - 0.5) * w, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=5.5, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([MLAB[k] for k in allm], rotation=30, ha="right", fontsize=6.5)
    ax.set_title(title, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
axes[0].set_ylabel("answers identical to FP32 (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
save(fig, "fig_quant_agreement")
print("figures written to", FIG)
