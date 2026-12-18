"""LaTeX tables for the revision, generated only from analysis/revision_out/summary.json.

Run from the repository root after revision_analysis.py:  python analysis/revision_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.load(open(ROOT / "analysis" / "revision_out" / "summary.json"))
TAB = ROOT / "paper_arxiv" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

MODELS = [("smolvlm_256m", "256M"), ("smolvlm_500m", "500M")]
METHODS = ["zeroshot", "lora", "lora_r16", "dora", "adapter", "ia3"]
ML = {"zeroshot": "Zero-shot", "lora": "LoRA ($r{=}8$)", "lora_r16": "LoRA ($r{=}16$)",
      "dora": "DoRA ($r{=}8$)", "adapter": "Bottleneck adapter", "ia3": "IA$^3$"}
C = S["configs"]
P = S["paired_vs_zeroshot_fp32"]


def f3(x):
    return f"{x:.3f}"


def sgn(x, d=3):
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def pfmt(p):
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def ms(k, key="overall"):
    v = C[k]
    if v["n_seeds"] > 1:
        return f"{v[key]:.3f}\\,{{\\scriptsize$\\pm${v[key + '_sd']:.3f}}}"
    return f"{v[key]:.3f}"


def write(name, body):
    if body.startswith("\\begin{table}[t]"):
        i = body.index("\\begin{tabular}")
        body = body[:i] + "\\resizebox{\\columnwidth}{!}{%\n" + body[i:]
        body = body.replace("\\end{tabular}\n\\end{table}", "\\end{tabular}}\n\\end{table}")
    (TAB / name).write_text(body, encoding="ascii")


# ------------------------------------------------------------ Table: main accuracy
best = {}
for m, _ in MODELS:
    for col in ["fp32", "int8", "int4"]:
        best[(m, col)] = max(C[f"{m}|{meth}|{col}"]["overall"] for meth in METHODS)
lines = []
for m, lab in MODELS:
    lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{SmolVLM-{lab}}}}} \\\\")
    for meth in METHODS:
        cells = []
        for q in ["fp32", "int8", "int4"]:
            k = f"{m}|{meth}|{q}"
            s = ms(k)
            if abs(C[k]["overall"] - best[(m, q)]) < 1e-12:
                s = "\\textbf{" + s.split("\\,")[0] + "}" + ("\\," + s.split("\\,", 1)[1] if "\\," in s else "")
            cells.append(s)
        k = f"{m}|{meth}|fp32"
        cells += [f3(C[k]["short"]), f3(C[k]["yn"]), f3(C[k]["nonyn_short"]), f3(C[k]["long"])]
        lines.append(f"\\quad {ML[meth]} & " + " & ".join(cells) + " \\\\")
    if m != MODELS[-1][0]:
        lines.append("\\midrule")
write("tab_main.tex", r"""\begin{table*}[t]
\caption{Accuracy on the full VQA-RAD test split ($n{=}451$). Overall score is given as mean\,$\pm$\,s.d.\ over three training seeds (zero-shot is deterministic: one run). The four right-hand columns break the FP32 result down by answer form: short-form exact match ($n{=}390$), its yes/no subset ($n{=}251$) and non-yes/no remainder ($n{=}139$), and long-form token F1 ($n{=}61$). Bold: best overall score per model and precision.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{Overall score by inference precision} & \multicolumn{4}{c}{FP32 breakdown by answer form} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
Method & FP32 & INT8 & INT4 & Short-form EM & Yes/no & Other short & Long-form F1 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ------------------------------------------------------------ Table: paired statistics
lines = []
for m, lab in MODELS:
    lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{SmolVLM-{lab}}}: reference zero-shot FP32 = {C[m + '|zeroshot|fp32']['overall']:.3f}}} \\\\")
    for meth in METHODS:
        for q in ["fp32", "int8"]:
            k = f"{m}|{meth}|{q}"
            if k not in P:
                continue
            d = P[k]
            name = f"{ML[meth]}, {q.upper()}"
            lines.append(" & ".join([
                "\\quad " + name, sgn(d["delta"]), f"[{sgn(d['ci'][0])}, {sgn(d['ci'][1])}]",
                pfmt(d["p_perm"]), pfmt(d["p_holm"]), sgn(d["d_short"]), sgn(d["d_long"]),
                f"{d['n_seeds_mcnemar_sig']}/{len(d['mcnemar'])}"]) + " \\\\")
    if m != MODELS[-1][0]:
        lines.append("\\midrule")
write("tab_paired.tex", r"""\begin{table*}[t]
\caption{Paired comparison with the zero-shot FP32 model of the same size on VQA-RAD ($n{=}451$). $\Delta$ is the mean per-question difference in score after averaging each question over the three seeds; the 95\% CI is a paired bootstrap over questions (10{,}000 resamples); $p$ is a two-sided sign-flip permutation test (10{,}000 permutations) and $p_{\mathrm{Holm}}$ is Holm-adjusted over the 17 comparisons per model (INT4 rows are in the family but shown in Fig.~\ref{fig:paired}). The last column counts the seeds whose exact McNemar test on short-form questions gives $p<0.05$.}
\label{tab:paired}
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lccccccc}
\toprule
System & $\Delta$ overall & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ & $\Delta$ short-form & $\Delta$ long-form & McNemar $p{<}0.05$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ------------------------------------------------------------ Table: training cost
T = S["training"]
lines = []
for m, lab in MODELS:
    for meth in ["lora", "lora_r16", "dora", "adapter", "ia3"]:
        t = T[f"{m}|{meth}"]
        pct = 100 * t["trainable"] / t["total"]
        lines.append(f"{lab} & {ML[meth]} & {t['trainable'] / 1e6:.2f} ({pct:.2f}\\%) & "
                     f"{t['wall_min']:.1f}\\,{{\\scriptsize$\\pm${t['wall_min_sd']:.1f}}} & {t['rss']:.2f} & "
                     f"{t['loss_first']:.2f} $\\rightarrow$ {t['loss_last']:.2f} \\\\")
    if m != MODELS[-1][0]:
        lines.append("\\midrule")
write("tab_train.tex", r"""\begin{table}[t]
\caption{Training cost on the CPU (150 optimizer steps, three seeds). Trainable parameters are counted from the saved adapter tensors (the bottleneck adapter count includes its inserted modules); wall-clock is mean\,$\pm$\,s.d.\ in minutes; loss is the mean over seeds at the first and last logged step.}
\label{tab:train}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\toprule
Model & Method & Trainable (M) & Time (min) & RSS (GB) & Loss \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------ Table: efficiency
lines = []
for m, lab in MODELS:
    for meth in ["zeroshot", "lora_r16"]:
        for q in ["fp32", "int8", "int4"]:
            k = f"{m}|{meth}|{q}"
            v = C[k]
            lines.append(f"{lab} & {ML[meth]} & {q.upper()} & {v['p50']:.2f} & {v['p95']:.2f} & {v['rss']:.2f} & {v['disk']:.0f} \\\\")
    if m != MODELS[-1][0]:
        lines.append("\\midrule")
write("tab_efficiency.tex", r"""\begin{table}[t]
\caption{Inference cost on the CPU for VQA-RAD ($n{=}451$; LoRA rows are means over three seeds). Latency is end-to-end per question (image preprocessing, prefill, and greedy decoding). Weight storage is the analytic size of parameters and buffers, counting INT4 weights at 4 bits; in memory, INT4 values are held in 8-bit containers.}
\label{tab:eff}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lllcccc}
\toprule
Model & Method & Prec. & p50 (s) & p95 (s) & Peak RSS (GB) & Weights (MB) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------ Table: question category
cats = ["verification (is/does/...)", "what", "where", "which", "how (many/...)", "other"]
clab = {"verification (is/does/...)": "Is/does/are", "what": "What", "where": "Where", "which": "Which",
        "how (many/...)": "How (many)", "other": "Other"}
cnt = S["category_by_type"]
systems = [("smolvlm_256m|zeroshot|fp32", "256M ZS"), ("smolvlm_256m|lora_r16|fp32", "256M L16"),
           ("smolvlm_500m|zeroshot|fp32", "500M ZS"), ("smolvlm_500m|lora_r16|fp32", "500M L16"),
           ("smolvlm_500m|lora_r16|int8", "500M L16-8"), ("smolvlm_500m|lora_r16|int4", "500M L16-4")]
CS = S["category_scores"]
lines = []
for c in cats:
    n = cnt[c]["short"] + cnt[c]["long"]
    lines.append(f"{clab[c]} & {n} ({cnt[c]['long']}) & " + " & ".join(f3(CS[k][c]) for k, _ in systems) + " \\\\")
write("tab_category.tex", r"""\begin{table}[t]
\caption{Score by question type (first word of the question) on VQA-RAD. $n$ gives the number of questions, with the long-form count in parentheses. ZS: zero-shot; L16: LoRA ($r{=}16$), FP32 unless marked -8 (INT8) or -4 (INT4); seed means.}
\label{tab:category}
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lccccccc}
\toprule
Type & $n$ & """ + " & ".join(l for _, l in systems) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------ Table: transfer
TR = S["transfer"]
lines = []
for m, lab in MODELS:
    for meth in ["zeroshot", "lora", "lora_r16", "dora"]:
        for q in ["fp32", "int8"]:
            cells = []
            for ds in ["slake", "pathvqa"]:
                k = f"{ds}|{m}|{meth}|{q}"
                v = TR[k]
                if "delta" in v:
                    cells.append(f"{v['overall']:.3f} & {sgn(v['delta'])} & {pfmt(v['p_perm'])}")
                else:
                    cells.append(f"{v['overall']:.3f} & -- & --")
            lines.append(f"{lab} & {ML[meth]}, {q.upper()} & " + " & ".join(cells) + " \\\\")
    if m != MODELS[-1][0]:
        lines.append("\\midrule")
write("tab_transfer.tex", r"""\begin{table}[t]
\caption{Transfer of VQA-RAD-trained adapters (seed 0) to SLAKE (English test, $n{=}1061$) and the first 300 PathVQA test questions, without further training. $\Delta$ and $p$ (sign-flip permutation) are relative to zero-shot FP32 of the same model.}
\label{tab:transfer}
\centering
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{3}{c}{SLAKE} & \multicolumn{3}{c}{PathVQA (300)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Model & System & Score & $\Delta$ & $p$ & Score & $\Delta$ & $p$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("tables written to", TAB)
