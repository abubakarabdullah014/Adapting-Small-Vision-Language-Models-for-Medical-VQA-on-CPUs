"""Full-data experiment: three LoRA r=16 seeds vs the neutral-prompt zero-shot model (Table V of the preprint).
Run from the repository root:  python analysis/compare_three_seeds.py
"""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.metrics import score_predictions
R=str(ROOT/"results_fulltrain_final")+"/"
L=lambda p:[json.loads(l) for l in open(R+p+"/predictions.jsonl",encoding="utf-8")]
z=L("zeroshot_neutral"); S=[L(f"lora_r16_full_s{k}") for k in range(3)]
for s in S: assert [r["sample_id"] for r in z]==[r["sample_id"] for r in s] and [r["gold"] for r in z]==[r["gold"] for r in s]
sc=lambda rows:np.array([score_predictions([r["pred"]],[r["gold"]],[r["answer_type"]])["overall"] for r in rows])
a=sc(z); B=[sc(s) for s in S]
for k in range(3): print("seed",k,"eval_result",json.load(open(R+f"lora_r16_full_s{k}/eval_result.json")), "recomputed",B[k].mean().round(4))
t=np.array([r["answer_type"] for r in z]); yn=np.array([r["gold"] in("yes","no") for r in z])
groups=[("all",np.ones(len(a),bool)),("short",t=="closed"),("long",t=="open"),("yes/no",yn),("short, not yes/no",(t=="closed")&~yn)]
def test(d,g):
    bs=d[g.integers(0,len(d),(10000,len(d)))].mean(1); fl=(g.choice([-1,1],(10000,len(d)))*d).mean(1)
    return np.percentile(bs,2.5),np.percentile(bs,97.5),((abs(fl)>=abs(d.mean())-1e-12).sum()+1)/10001
print("\n== each seed vs original ==")
for n,m in groups:
    row=[]
    for k in range(3):
        d=(B[k]-a)[m]; lo,hi,p=test(d,np.random.default_rng(0)); row.append(f"s{k} {B[k][m].mean():.4f} ({d.mean():+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.3f})")
    ms=[B[k][m].mean() for k in range(3)]
    print(f"{n:18s} n={m.sum():3d} orig {a[m].mean():.4f} | mean of seeds {np.mean(ms):.4f} sd {np.std(ms,ddof=1):.4f} | "+" | ".join(row))
print("\n== seed-averaged per-question score vs original ==")
mb=np.mean(B,0)
for n,m in groups:
    d=(mb-a)[m]; lo,hi,p=test(d,np.random.default_rng(1)); print(f"{n:18s} {a[m].mean():.4f} -> {mb[m].mean():.4f} diff {d.mean():+.4f} CI [{lo:+.4f},{hi:+.4f}] p={p:.4f}")
yes=lambda rows:round(np.mean([r["pred"].strip().lower().startswith("yes") for r,k in zip(rows,yn) if k]),3)
print("\nsays yes on yes/no: orig",yes(z),"seeds",[yes(s) for s in S],"reference",round(np.mean([r["gold"]=="yes" for r,k in zip(z,yn) if k]),3))
print("seed agreement on exact answer (short):",[round(np.mean([x["pred"].strip().lower()==y["pred"].strip().lower() for x,y,k in zip(S[i],S[j],t=="closed") if k]),3) for i,j in((0,1),(0,2),(1,2))])
for k in range(3):
    i=json.load(open(R+f"lora_r16_full_s{k}/train_result.json")); print("seed",k,{x:(round(v,3) if isinstance(v,float) else v) for x,v in i.items() if not isinstance(v,(list,dict))})
