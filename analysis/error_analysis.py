"""Clinically oriented error taxonomy for medical VQA predictions.

Categories:
  - closed_correct / closed_wrong
  - open_empty (model produced blank / EOS-like)
  - open_partial (0 < F1 < 1)
  - open_exact (F1 == 1 after normalize)
  - open_wrong (F1 == 0, non-empty)
  - polarity_flip (yes<->no on closed)

Writes results/error_analysis.md and paper/tables/tab_errors.tex
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from src.metrics import exact_match, normalize_text, token_f1

RES = ROOT / "results"


def classify(pred: str, gold: str, atype: str) -> str:
    p = normalize_text(pred)
    g = normalize_text(gold)
    if atype == "closed":
        if exact_match(pred, gold) > 0.5:
            return "closed_correct"
        if {p, g} <= {"yes", "no"} and p != g:
            return "polarity_flip"
        return "closed_wrong"
    if not p:
        return "open_empty"
    f1 = token_f1(pred, gold)
    if f1 >= 0.999:
        return "open_exact"
    if f1 > 0:
        return "open_partial"
    return "open_wrong"


def analyze_run(run_dir: Path) -> Optional[Dict]:
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        return None
    counts: Counter = Counter()
    examples: Dict[str, List[Dict]] = defaultdict(list)
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cat = classify(r.get("pred", ""), r.get("gold", ""), r.get("answer_type", "closed"))
        counts[cat] += 1
        if len(examples[cat]) < 3:
            examples[cat].append(
                {
                    "q": (r.get("question") or "")[:120],
                    "gold": r.get("gold"),
                    "pred": r.get("pred"),
                }
            )
    n = sum(counts.values())
    return {"run": run_dir.name, "n": n, "counts": dict(counts), "examples": dict(examples)}


def prefer_full(pattern: str) -> Optional[Path]:
    hits = sorted(p for p in RES.glob(pattern) if p.is_dir())
    if not hits:
        return None
    full = [h for h in hits if "full" in h.name]
    return (full or hits)[-1]


def main() -> None:
    targets = [
        ("500M zero-shot FP32", "eval_smolvlm_500m_zeroshot_fp32_vqa*"),
        ("500M DoRA INT4", "eval_smolvlm_500m_dora_int4_vqarad*"),
        ("500M LoRA-r16 INT8", "eval_smolvlm_500m_lora_r16_int8_vqarad*"),
        ("500M LoRA-r16 FP32", "eval_smolvlm_500m_lora_r16_fp32_vqarad*"),
    ]
    md = ["# Error analysis (medical VQA)", ""]
    tex = [
        r"\begin{table}[!t]",
        r"\caption{Error taxonomy on VQA-RAD predictions (counts).}",
        r"\label{tab:errors}",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"System & Closed OK & Closed wrong & Yes/No flip & Open empty & Open partial & Open wrong \\",
        r"\midrule",
    ]
    cats = [
        "closed_correct",
        "closed_wrong",
        "polarity_flip",
        "open_empty",
        "open_partial",
        "open_wrong",
    ]
    for label, pat in targets:
        run = prefer_full(pat)
        if run is None:
            md.append(f"- {label}: missing")
            continue
        rep = analyze_run(run)
        assert rep is not None
        c = rep["counts"]
        md.append(f"## {label} (`{rep['run']}`, n={rep['n']})")
        for k in cats + ["open_exact"]:
            md.append(f"- {k}: {c.get(k, 0)}")
        md.append("")
        md.append("Examples:")
        for k, exs in rep["examples"].items():
            for ex in exs[:1]:
                md.append(f"- [{k}] Q: {ex['q']} | gold={ex['gold']} | pred={ex['pred']}")
        md.append("")
        tex.append(
            f"{label} & {c.get('closed_correct', 0)} & {c.get('closed_wrong', 0)} & "
            f"{c.get('polarity_flip', 0)} & {c.get('open_empty', 0)} & "
            f"{c.get('open_partial', 0)} & {c.get('open_wrong', 0)} \\\\"
        )

    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (RES / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "paper" / "tables" / "tab_errors.tex").write_text("\n".join(tex), encoding="utf-8")
    print("\n".join(md[:40]))
    print("wrote", RES / "error_analysis.md")


if __name__ == "__main__":
    main()
