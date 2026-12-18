"""Summarize full-eval revision results for the paper."""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

RES = Path(r"E:\Research\Paper2\results")
rows = []
for d in sorted(RES.glob("eval_*")):
    er = d / "eval_result.json"
    if not er.exists():
        continue
    if "full" not in d.name and "transfer" not in d.name:
        # keep only revision full / transfer runs
        continue
    j = json.load(open(er, encoding="utf-8"))
    m = j.get("metrics") or {}
    lat = j.get("latency") or {}
    rows.append(
        {
            "run": d.name,
            "model": j.get("model"),
            "method": j.get("method"),
            "quant": j.get("quant"),
            "dataset": j.get("dataset"),
            "seed": j.get("seed", 0),
            "n": j.get("n_samples"),
            "overall": j.get("overall_mean", m.get("overall")),
            "closed": m.get("closed_acc"),
            "open_f1": m.get("open_f1"),
            "ci_lo": (j.get("overall_ci95") or [None, None])[0],
            "ci_hi": (j.get("overall_ci95") or [None, None])[1],
            "p50": lat.get("p50_e2e_s"),
            "rss": j.get("peak_rss_gb"),
        }
    )

df = pd.DataFrame(rows)
df.to_csv(RES / "full_eval_summary.csv", index=False)
print("rows", len(df))

# VQA-RAD means
rad = df[df["dataset"] == "vqa_rad"].copy()
g = (
    rad.groupby(["model", "method", "quant"], as_index=False)
    .agg(
        overall=("overall", "mean"),
        closed=("closed", "mean"),
        open_f1=("open_f1", "mean"),
        p50=("p50", "mean"),
        rss=("rss", "mean"),
        n_seeds=("overall", "count"),
        n=("n", "first"),
    )
    .sort_values("overall", ascending=False)
)
print("\n=== VQA-RAD full means ===")
print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\n=== Best per model vs zeroshot fp32 ===")
for model in ["smolvlm_256m", "smolvlm_500m"]:
    sub = g[g["model"] == model]
    zs = sub[(sub["method"] == "zeroshot") & (sub["quant"] == "fp32")]
    peft = sub[sub["method"] != "zeroshot"]
    if zs.empty or peft.empty:
        continue
    z = zs.iloc[0]
    b = peft.iloc[0]
    print(
        f"{model}: ZS ov={z['overall']:.3f} closed={z['closed']:.3f} open={z['open_f1']:.3f} | "
        f"BEST {b['method']} {b['quant']} ov={b['overall']:.3f} closed={b['closed']:.3f} open={b['open_f1']:.3f} "
        f"dov={b['overall']-z['overall']:+.3f} dcl={b['closed']-z['closed']:+.3f}"
    )

print("\n=== Transfer (means) ===")
tr = df[df["dataset"].isin(["slake", "pathvqa"])]
tg = (
    tr.groupby(["model", "method", "quant", "dataset"], as_index=False)
    .agg(overall=("overall", "mean"), closed=("closed", "mean"), open_f1=("open_f1", "mean"), n=("n", "first"))
    .sort_values(["dataset", "model", "overall"], ascending=[True, True, False])
)
print(tg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
g.to_csv(RES / "full_vqarad_means.csv", index=False)
tg.to_csv(RES / "full_transfer_means.csv", index=False)
