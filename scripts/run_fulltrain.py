"""Full-data LoRA run for SmolVLM-500M on VQA-RAD (CPU), resumable.

Protocol fixed before running: LoRA r=16, alpha=32, dropout 0.05, AdamW lr 2e-4 (constant), all 1,793
training pairs, 3 epochs, batch 1 x 4 accumulation, seeds 0/1/2, FP32. The LAST checkpoint is evaluated
once on the 451 test questions; the test set is never used to choose a checkpoint.
Every question gets the same neutral prompt in training and testing (no hint from the reference answer).
Outputs go to results_fulltrain/ and do not touch the earlier logs.

Run: python scripts/run_fulltrain.py            (re-run the same command to resume)
     python scripts/run_fulltrain.py --smoke    (quick test, separate folder)
"""
import argparse, ctypes, json, os, random, sys, time
os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import psutil, torch
from datasets import load_dataset
from src.data.medvqa import _normalize_answer, build_prompt, classify_answer_type
from src.evaluate import generate_answer
from src.metrics import score_predictions
from src.models.registry import configure_cpu, load_model_and_processor
from src.train import apply_peft, prepare_batch

ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--seeds", default="0,1,2")
a = ap.parse_args()
OUT = ROOT / ("results_fulltrain_smoke" if a.smoke else "results_fulltrain"); OUT.mkdir(exist_ok=True)
EPOCHS, ACC, LR, SAVE = 3, 4, 2e-4, (4 if a.smoke else 100)


def say(*x):
    s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True)
    with open(OUT / "progress.log", "a", encoding="utf-8") as f: f.write(s + "\n")


def atomic(path, fn):
    tmp = Path(str(path) + ".tmp"); fn(tmp); os.replace(tmp, path)


def item(ds, i):  # decode one image at a time to save memory
    r = ds[i]; ans = _normalize_answer(str(r["answer"]))
    return dict(image=r["image"].convert("RGB"), question=str(r["question"]), answer=ans,
                answer_type=classify_answer_type(ans), prompt=build_prompt(str(r["question"]), "open"))


def load():
    return load_model_and_processor("smolvlm_500m", "float32", "cpu", "data_cache")


def train(seed, ds, d):
    n = len(ds); total = 12 if a.smoke else n * EPOCHS
    order = []
    for e in range(EPOCHS):
        o = list(range(n)); random.Random(1000 * seed + e).shuffle(o); order += o
    torch.manual_seed(seed)
    model, proc, spec = load()
    model = apply_peft(model, "lora", dict(lora_r=16, lora_alpha=32)); model.train()
    P = {k: p for k, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(P.values(), lr=LR, weight_decay=0.01)
    ck, pos, hist, spent = d / "last.pt", 0, [], 0.0
    if ck.exists():
        st = torch.load(ck, map_location="cpu")
        with torch.no_grad():
            for k, p in P.items(): p.copy_(st["lora"][k])
        opt.load_state_dict(st["opt"]); pos, hist, spent = st["pos"], st["hist"], st["spent"]
        say(f"seed {seed}: resumed at {pos}/{total}")
    t0, run, peak, start = time.perf_counter(), [], 0, pos
    while pos < total:
        torch.manual_seed(10_000_000 * (seed + 1) + pos)
        enc = prepare_batch(proc, [item(ds, order[pos])], "cpu", 384, spec.family)
        loss = model(**enc).loss
        if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at {pos}")
        (loss / ACC).backward(); run.append(loss.item()); pos += 1
        peak = max(peak, psutil.Process().memory_info().rss / 2**30)
        if pos % ACC == 0 or pos == total:
            torch.nn.utils.clip_grad_norm_(P.values(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if pos % SAVE == 0 or pos == total:  # SAVE is a multiple of ACC, so no gradient is lost
            el = spent + time.perf_counter() - t0
            hist.append(dict(examples=pos, loss=sum(run) / len(run), elapsed_s=el)); run = []
            s = dict(lora={k: p.detach().clone() for k, p in P.items()}, opt=opt.state_dict(), pos=pos, hist=hist, spent=el)
            atomic(ck, lambda t: torch.save(s, t))
            eta = (total - pos) * (time.perf_counter() - t0) / (pos - start) / 3600
            say(f"seed {seed}: {pos}/{total} questions, loss {hist[-1]['loss']:.3f}, {eta:.1f} h left for this seed")
    model.save_pretrained(d / "adapter")
    info = dict(seed=seed, examples=total, updates=-(-total // ACC), wall_clock_s=hist[-1]["elapsed_s"], peak_rss_gb=peak,
                lr=LR, epochs=EPOCHS, n_train=n, history=hist, torch=torch.__version__)
    atomic(d / "train_result.json", lambda t: t.write_text(json.dumps(info, indent=1), encoding="utf-8"))


def evaluate(name, adapter, ds, d):
    model, proc, _ = load()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter.as_posix()).merge_and_unload()
    model.eval(); part = d / "predictions.partial.jsonl"
    rows = []
    if part.exists():
        for l in part.read_text(encoding="utf-8").splitlines():
            try: rows.append(json.loads(l))
            except ValueError: break
        part.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    N = 4 if a.smoke else len(ds)
    for i in range(len(rows), N):
        x = item(ds, i); t = time.perf_counter()
        txt, ntok = generate_answer(model, proc, x["image"], x["question"], "open", 24)  # errors stop the run, never score as blank
        rows.append(dict(sample_id=f"vqarad_test_{i}", question=x["question"], gold=x["answer"], pred=txt,
                         answer_type=x["answer_type"], latency_s=time.perf_counter() - t, n_tokens=ntok))
        with open(part, "a", encoding="utf-8") as f: f.write(json.dumps(rows[-1]) + "\n")
        if (i + 1) % 50 == 0: say(f"{name}: tested {i + 1}/{N}")
    m = score_predictions([r["pred"] for r in rows], [r["gold"] for r in rows], [r["answer_type"] for r in rows])
    os.replace(part, d / "predictions.jsonl")
    atomic(d / "eval_result.json", lambda t: t.write_text(json.dumps(dict(name=name, metrics=m), indent=1), encoding="utf-8"))
    say(f"{name}: DONE overall {m['overall']:.4f}, short {m['closed_acc']:.4f}, long F1 {m['open_f1']:.4f}")


def main():
    if os.name == "nt":  # keep Windows awake only while this program runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    b = psutil.sensors_battery()
    if b and not b.power_plugged: say("WARNING: the charger is NOT plugged in")
    configure_cpu(8)
    tr = load_dataset("flaviagiammarino/vqa-rad", split="train", cache_dir="data_cache")
    te = load_dataset("flaviagiammarino/vqa-rad", split="test", cache_dir="data_cache")
    assert (len(tr), len(te)) == (1793, 451)
    say(f"start; free memory {psutil.virtual_memory().available / 2**30:.1f} GB")
    z = OUT / "zeroshot_neutral"; z.mkdir(exist_ok=True)
    if not (z / "eval_result.json").exists(): evaluate("zero-shot", None, te, z)
    for s in [int(v) for v in ([0] if a.smoke else a.seeds.split(","))]:
        d = OUT / f"lora_r16_full_s{s}"; d.mkdir(exist_ok=True)
        if not (d / "train_result.json").exists(): train(s, tr, d)
        if not (d / "eval_result.json").exists(): evaluate(f"seed {s}", d / "adapter", te, d)
    say("ALL FINISHED")


if __name__ == "__main__":
    main()