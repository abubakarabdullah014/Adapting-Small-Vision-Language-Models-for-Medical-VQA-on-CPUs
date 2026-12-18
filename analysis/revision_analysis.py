"""Zero-compute re-analysis of logged predictions for the arXiv / journal revision.

Reads only files already on disk (results/eval_*/predictions.jsonl, results/eval_runs.jsonl,
checkpoints/*/train_result.json, checkpoints/*/adapter/*.safetensors headers). No model is run.

Outputs go to analysis/revision_out/: summary.json plus LaTeX table fragments and figures.

Run from the repository root:  python analysis/revision_analysis.py
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "analysis" / "revision_out"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from src.metrics import exact_match, normalize_text, token_f1  # noqa: E402

MODELS = ["smolvlm_256m", "smolvlm_500m"]
METHODS = ["zeroshot", "lora", "lora_r16", "dora", "adapter", "ia3"]
QUANTS = ["fp32", "int8", "int4"]
SEEDS = [0, 1, 2]
N_BOOT = 10000
N_PERM = 10000
RNG = np.random.default_rng(20261214)

MLABEL = {"smolvlm_256m": "256M", "smolvlm_500m": "500M"}
METH_LABEL = {
    "zeroshot": "Zero-shot",
    "lora": "LoRA $r{=}8$",
    "lora_r16": "LoRA $r{=}16$",
    "dora": "DoRA $r{=}8$",
    "adapter": "Adapter",
    "ia3": "IA$^3$",
}


# ---------------------------------------------------------------- loading
def load_preds(run_dir: Path):
    rows = [json.loads(l) for l in open(run_dir / "predictions.jsonl", encoding="utf-8")]
    rows.sort(key=lambda r: int(r["sample_id"].rsplit("_", 1)[1]))
    return rows


def score_rows(rows):
    s = []
    for r in rows:
        if r["answer_type"] == "closed":
            s.append(exact_match(r["pred"], r["gold"]))
        else:
            s.append(token_f1(r["pred"], r["gold"]))
    return np.asarray(s, dtype=float)


def run_dir_for(model, method, quant, seed=None, dataset="vqarad"):
    if dataset == "vqarad":
        if method == "zeroshot":
            return RES / f"eval_{model}_zeroshot_{quant}_vqarad_full"
        return RES / f"eval_{model}_{method}_{quant}_vqarad_full_s{seed}"
    if method == "zeroshot":
        return RES / f"eval_{model}_zeroshot_{quant}_{dataset}_full"
    return RES / f"eval_{model}_{method}_{quant}_{dataset}_transfer_full"


eval_log = {}
for line in open(RES / "eval_runs.jsonl", encoding="utf-8"):
    r = json.loads(line)
    eval_log[r["run_name"]] = r  # last entry wins (re-runs overwrite)

# ---------------------------------------------------------------- VQA-RAD
runs = {}  # (model, method, quant) -> list of dict(seed, rows, scores, log)
mismatches = []
for m in MODELS:
    for meth in METHODS:
        for q in QUANTS:
            seeds = [None] if meth == "zeroshot" else SEEDS
            lst = []
            for sd in seeds:
                d = run_dir_for(m, meth, q, sd)
                if not (d / "predictions.jsonl").exists():
                    continue
                rows = load_preds(d)
                sc = score_rows(rows)
                log = eval_log.get(d.name)
                if log is not None and abs(log["metrics"]["overall"] - sc.mean()) > 1e-9:
                    mismatches.append((d.name, log["metrics"]["overall"], sc.mean()))
                lst.append(dict(seed=sd, rows=rows, scores=sc, log=log))
            if lst:
                runs[(m, meth, q)] = lst

ref_rows = runs[("smolvlm_500m", "zeroshot", "fp32")][0]["rows"]
N = len(ref_rows)
atype = np.array([r["answer_type"] for r in ref_rows])
gold = [normalize_text(r["gold"]) for r in ref_rows]
questions = [r["question"] for r in ref_rows]
is_short = atype == "closed"
is_long = ~is_short
is_yn = np.array([g in {"yes", "no"} for g in gold])

# check the question order is identical in every run
for k, lst in runs.items():
    for x in lst:
        assert [r["sample_id"] for r in x["rows"]] == [r["sample_id"] for r in ref_rows], k


def qcat(q: str) -> str:
    w = normalize_text(q).split()
    if not w:
        return "other"
    first = w[0]
    if first in {"is", "are", "does", "do", "was", "were", "can", "could", "has", "have", "did", "will", "should"}:
        return "verification (is/does/...)"
    if first in {"what", "whats"}:
        return "what"
    if first in {"where"}:
        return "where"
    if first == "how":
        return "how (many/...)"
    if first == "which":
        return "which"
    return "other"


cats = np.array([qcat(q) for q in questions])


def pred_norm(x):
    return [normalize_text(r["pred"]) for r in x["rows"]]


def cfg_stats(lst):
    """Per-seed metrics then mean and sd across seeds."""
    per = defaultdict(list)
    for x in lst:
        sc = x["scores"]
        pn = pred_norm(x)
        per["overall"].append(sc.mean())
        per["short"].append(sc[is_short].mean())
        per["long"].append(sc[is_long].mean())
        per["yn"].append(sc[is_yn].mean())
        per["nonyn_short"].append(sc[is_short & ~is_yn].mean())
        per["long_len"].append(np.mean([len(pn[i].split()) for i in np.where(is_long)[0]]))
        per["long_empty"].append(np.mean([len(pn[i].split()) == 0 for i in np.where(is_long)[0]]))
        yn_idx = np.where(is_yn)[0]
        per["yes_rate"].append(np.mean([pn[i] == "yes" for i in yn_idx]))
        per["yn_valid"].append(np.mean([pn[i] in {"yes", "no"} for i in yn_idx]))
        lg = x["log"]
        if lg:
            per["p50"].append(lg["latency"]["p50_e2e_s"])
            per["p95"].append(lg["latency"]["p95_e2e_s"])
            per["rss"].append(lg["peak_rss_gb"])
            per["disk"].append(lg["disk_size_mb"])
            per["wall"].append(lg["wall_clock_s"])
    out = {}
    for k, v in per.items():
        v = np.asarray(v, float)
        out[k] = float(v.mean())
        out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    out["n_seeds"] = len(lst)
    return out


summary = {"N": N, "n_short": int(is_short.sum()), "n_long": int(is_long.sum()),
           "n_yesno": int(is_yn.sum()), "n_short_nonyn": int((is_short & ~is_yn).sum()),
           "gold_yes_rate": float(np.mean([g == "yes" for g, y in zip(gold, is_yn) if y])),
           "score_mismatches_vs_log": mismatches}
summary["category_counts"] = dict(Counter(cats.tolist()))
summary["category_by_type"] = {c: {"short": int(((cats == c) & is_short).sum()),
                                   "long": int(((cats == c) & is_long).sum())} for c in sorted(set(cats))}

cfg = {}
for k, lst in runs.items():
    cfg["|".join(k)] = cfg_stats(lst)
summary["configs"] = cfg


# ---------------------------------------------------------------- paired tests
def paired_bootstrap(diff):
    idx = RNG.integers(0, len(diff), size=(N_BOOT, len(diff)))
    b = diff[idx].mean(axis=1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def signflip_p(diff):
    obs = abs(diff.mean())
    signs = RNG.choice([-1.0, 1.0], size=(N_PERM, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (N_PERM + 1))


def mcnemar_exact(a, b):
    """a, b: 0/1 arrays (correct) on the same items. Returns (b10, b01, p)."""
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    if n10 + n01 == 0:
        return n10, n01, 1.0
    p = binomtest(n10, n10 + n01, 0.5).pvalue
    return n10, n01, float(p)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


paired = {}
for m in MODELS:
    base = runs[(m, "zeroshot", "fp32")][0]["scores"]
    fam_keys, fam_p = [], []
    for meth in METHODS:
        for q in QUANTS:
            if (meth, q) == ("zeroshot", "fp32") or (m, meth, q) not in runs:
                continue
            lst = runs[(m, meth, q)]
            seed_mean = np.mean([x["scores"] for x in lst], axis=0)
            diff = seed_mean - base
            lo, hi = paired_bootstrap(diff)
            p = signflip_p(diff)
            dshort = diff[is_short].mean()
            dlong = diff[is_long].mean()
            mc = [mcnemar_exact(x["scores"][is_short], base[is_short]) for x in lst]
            key = f"{m}|{meth}|{q}"
            paired[key] = dict(delta=float(diff.mean()), ci=[lo, hi], p_perm=p,
                               d_short=float(dshort), d_long=float(dlong),
                               mcnemar=[dict(seed=x["seed"], better=a, worse=b, p=pp)
                                        for x, (a, b, pp) in zip(lst, mc)],
                               n_seeds_mcnemar_sig=int(sum(pp < 0.05 for _, _, pp in mc)))
            fam_keys.append(key)
            fam_p.append(p)
    for key, ph in zip(fam_keys, holm(np.array(fam_p))):
        paired[key]["p_holm"] = ph
summary["paired_vs_zeroshot_fp32"] = paired

# quantization agreement (same seed, same adapter): fraction of identical normalized answers
agree = {}
for m in MODELS:
    for meth in METHODS:
        if (m, meth, "fp32") not in runs:
            continue
        f = {x["seed"]: pred_norm(x) for x in runs[(m, meth, "fp32")]}
        fs = {x["seed"]: x["scores"] for x in runs[(m, meth, "fp32")]}
        for q in ["int8", "int4"]:
            if (m, meth, q) not in runs:
                continue
            ag, dsc = [], []
            for x in runs[(m, meth, q)]:
                pn = pred_norm(x)
                ag.append(np.mean([a == b for a, b in zip(pn, f[x["seed"]])]))
                dsc.append(x["scores"].mean() - fs[x["seed"]].mean())
            agree[f"{m}|{meth}|{q}"] = dict(identical=float(np.mean(ag)), d_overall=float(np.mean(dsc)))
summary["quant_agreement_vs_fp32"] = agree

# seed variance of PEFT configs
seed_sd = [v["overall_sd"] for k, v in cfg.items() if v["n_seeds"] == 3]
summary["seed_sd_overall"] = dict(median=float(np.median(seed_sd)), max=float(np.max(seed_sd)))

# category breakdown for key systems (seed mean)
cat_tab = {}
for key in [("smolvlm_500m", "zeroshot", "fp32"), ("smolvlm_500m", "lora_r16", "int8"),
            ("smolvlm_500m", "lora_r16", "fp32"), ("smolvlm_500m", "lora_r16", "int4"),
            ("smolvlm_256m", "zeroshot", "fp32"), ("smolvlm_256m", "lora_r16", "fp32")]:
    sm = np.mean([x["scores"] for x in runs[key]], axis=0)
    cat_tab["|".join(key)] = {c: float(sm[cats == c].mean()) for c in sorted(set(cats))}
summary["category_scores"] = cat_tab

# ---------------------------------------------------------------- transfer
transfer = {}
for ds, tag in [("slake", "slake"), ("pathvqa", "pathvqa")]:
    for m in MODELS:
        bd = run_dir_for(m, "zeroshot", "fp32", dataset=tag)
        brow = load_preds(bd)
        bsc = score_rows(brow)
        at = np.array([r["answer_type"] for r in brow])
        for meth in ["zeroshot", "lora", "lora_r16", "dora"]:
            for q in ["fp32", "int8"]:
                d = run_dir_for(m, meth, q, dataset=tag)
                if not (d / "predictions.jsonl").exists():
                    continue
                rows = load_preds(d)
                assert [r["sample_id"] for r in rows] == [r["sample_id"] for r in brow]
                sc = score_rows(rows)
                diff = sc - bsc
                ent = dict(overall=float(sc.mean()), short=float(sc[at == "closed"].mean()),
                           long=float(sc[at != "closed"].mean()), n=len(sc),
                           n_short=int((at == "closed").sum()))
                if (meth, q) != ("zeroshot", "fp32"):
                    lo, hi = paired_bootstrap(diff)
                    ent.update(delta=float(diff.mean()), ci=[lo, hi], p_perm=signflip_p(diff))
                transfer[f"{tag}|{m}|{meth}|{q}"] = ent
summary["transfer"] = transfer

# ---------------------------------------------------------------- training
def safetensors_numel(path: Path) -> int:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    tot = 0
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        tot += math.prod(v["shape"])
    return tot


train = {}
for d in sorted(CKPT.glob("train_*")):
    r = json.load(open(d / "train_result.json"))
    mm = re.match(r"train_(smolvlm_\d+m)_(.+)_vqarad_s(\d)", d.name)
    m, meth, sd = mm.group(1), mm.group(2), int(mm.group(3))
    trainable = r["param_counts"].get("trainable", 0)
    st = list((d / "adapter").glob("*.safetensors")) if (d / "adapter").exists() else []
    if trainable == 0 and st:
        trainable = sum(safetensors_numel(p) for p in st)
    h = r.get("history") or []
    train.setdefault(f"{m}|{meth}", []).append(dict(
        seed=sd, wall=r["wall_clock_s"], rss=r["peak_rss_gb"], trainable=int(trainable),
        total=r["param_counts"]["total"], loss_first=h[0]["loss"] if h else None,
        loss_last=h[-1]["loss"] if h else None,
        curve=[(x["step"], x["loss"]) for x in h]))
train_sum = {}
for k, lst in train.items():
    train_sum[k] = dict(
        wall_min=float(np.mean([x["wall"] for x in lst]) / 60),
        wall_min_sd=float(np.std([x["wall"] for x in lst], ddof=1) / 60),
        rss=float(np.mean([x["rss"] for x in lst])),
        trainable=lst[0]["trainable"], total=lst[0]["total"],
        loss_first=float(np.mean([x["loss_first"] for x in lst])),
        loss_last=float(np.mean([x["loss_last"] for x in lst])),
        n=len(lst))
summary["training"] = train_sum

json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
json.dump({k: [x["curve"] for x in v] for k, v in train.items()}, open(OUT / "train_curves.json", "w"))
print("score mismatches vs logged metrics:", len(mismatches))
print("N", N, "short", int(is_short.sum()), "long", int(is_long.sum()), "yes/no", int(is_yn.sum()))
print("wrote", OUT / "summary.json")
