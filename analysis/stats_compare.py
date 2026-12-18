"""Compare PEFT vs zero-shot with bootstrap CIs and McNemar on closed questions.

Reads prediction jsonl under results/eval_*_full* when available,
falls back to any matching run folders.
Writes results/stats_compare.md and paper/tables/tab_stats.tex
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from src.metrics import bootstrap_ci, mcnemar_closed, per_sample_scores, score_predictions

RES = ROOT / "results"


def load_preds(run_dir: Path) -> Optional[Tuple[List[str], List[str], List[str]]]:
    pred = run_dir / "predictions.jsonl"
    if not pred.exists():
        return None
    preds, golds, types = [], [], []
    for line in pred.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        preds.append(r.get("pred", ""))
        golds.append(r.get("gold", ""))
        types.append(r.get("answer_type", "closed"))
    return preds, golds, types


def find_run(patterns: List[str]) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(RES.glob(pat))
        # Prefer full-eval folders
        full = [h for h in hits if "full" in h.name and h.is_dir()]
        if full:
            return full[-1]
        dirs = [h for h in hits if h.is_dir()]
        if dirs:
            return dirs[-1]
    return None


def summarize(name: str, run: Path, base: Optional[Path] = None) -> Dict:
    data = load_preds(run)
    if data is None:
        return {"name": name, "error": "no predictions"}
    preds, golds, types = data
    metrics = score_predictions(preds, golds, types)
    scores = per_sample_scores(preds, golds, types)
    mean, lo, hi = bootstrap_ci(scores, n_boot=2000, seed=0)
    out = {
        "name": name,
        "run": run.name,
        "n": len(preds),
        "overall": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "closed_acc": metrics["closed_acc"],
        "open_f1": metrics["open_f1"],
        "n_closed": metrics["n_closed"],
        "n_open": metrics["n_open"],
    }
    if base is not None:
        b = load_preds(base)
        if b is not None:
            bp, bg, bt = b
            # Align by length if needed (same gold order expected)
            n = min(len(preds), len(bp))
            out["mcnemar"] = mcnemar_closed(bp[:n], preds[:n], golds[:n], types[:n])
            # Paired bootstrap delta
            bs = per_sample_scores(bp[:n], bg[:n], bt[:n])
            as_ = per_sample_scores(preds[:n], golds[:n], types[:n])
            rng = np.random.default_rng(0)
            deltas = []
            for _ in range(2000):
                idx = rng.integers(0, n, n)
                deltas.append(as_[idx].mean() - bs[idx].mean())
            deltas = np.sort(deltas)
            out["delta_mean"] = float(as_.mean() - bs.mean())
            out["delta_ci"] = [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]
    return out


def main() -> None:
    base = find_run(
        [
            "eval_smolvlm_500m_zeroshot_fp32_vqarad_full*",
            "eval_smolvlm_500m_zeroshot_fp32_vqa_rad*",
            "eval_smolvlm_500m_zeroshot_fp32_vqarad*",
        ]
    )
    candidates = [
        ("500M DoRA INT4", ["eval_smolvlm_500m_dora_int4_vqarad_full*", "eval_smolvlm_500m_dora_int4_vqarad_s*"]),
        ("500M LoRA-r16 INT8", ["eval_smolvlm_500m_lora_r16_int8_vqarad_full*", "eval_smolvlm_500m_lora_r16_int8_vqarad_s*"]),
        ("500M LoRA INT8", ["eval_smolvlm_500m_lora_int8_vqarad_full*", "eval_smolvlm_500m_lora_int8_vqarad_s*"]),
        ("500M IA3 INT4", ["eval_smolvlm_500m_ia3_int4_vqarad_full*", "eval_smolvlm_500m_ia3_int4_vqarad_s*"]),
    ]
    rows = []
    if base is None:
        print("No zero-shot baseline predictions found.")
    else:
        rows.append(summarize("500M zero-shot FP32", base))
        for label, pats in candidates:
            run = find_run(pats)
            if run is None:
                print("missing", label)
                continue
            rows.append(summarize(label, run, base=base))

    md = ["# Statistical comparison vs 500M zero-shot FP32", ""]
    tex_lines = [
        r"\begin{table}[!t]",
        r"\caption{Statistical comparison against SmolVLM-500M zero-shot FP32.}",
        r"\label{tab:stats}",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"System & $n$ & Overall [95\% CI] & $\Delta$ [95\% CI] & McNemar $p$ \\",
        r"\midrule",
    ]
    for r in rows:
        if "error" in r:
            md.append(f"- {r['name']}: {r['error']}")
            continue
        md.append(
            f"- **{r['name']}** (`{r['run']}`): n={r['n']}, overall={r['overall']:.3f} "
            f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}], closed={r['closed_acc']:.3f}, openF1={r['open_f1']:.3f}"
        )
        delta = r.get("delta_mean")
        dci = r.get("delta_ci")
        mc = r.get("mcnemar") or {}
        if delta is not None:
            md.append(
                f"  - Δoverall={delta:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]; "
                f"McNemar p={mc.get('pvalue', float('nan')):.4f} (b={mc.get('b')}, c={mc.get('c')})"
            )
            tex_lines.append(
                f"{r['name']} & {r['n']} & {r['overall']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] & "
                f"{delta:+.3f} [{dci[0]:+.3f},{dci[1]:+.3f}] & {mc.get('pvalue', float('nan')):.3f} \\\\"
            )
        else:
            tex_lines.append(
                f"{r['name']} & {r['n']} & {r['overall']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] & -- & -- \\\\"
            )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "stats_compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "paper" / "tables" / "tab_stats.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print("\n".join(md))
    print("wrote", RES / "stats_compare.md")


if __name__ == "__main__":
    main()
