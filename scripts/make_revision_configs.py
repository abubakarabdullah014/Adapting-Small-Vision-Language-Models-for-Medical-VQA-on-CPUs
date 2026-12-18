"""Create full-test revision eval configs (no 50-sample cap) from trained checkpoints.

Writes configs under configs/revision/ and a priority queue list.
Does not delete the original 50-sample configs.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
OUT = CFG / "revision"
OUT.mkdir(parents=True, exist_ok=True)


def dump(name: str, cfg: dict) -> Path:
    path = OUT / f"{name}.yaml"
    path.write_text(yaml.dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def base(**kwargs):
    d = {
        "device": "cpu",
        "dtype": "float32",
        "num_threads": 8,
        "cache_dir": "data_cache",
        "results_dir": "results",
        "output_dir": "results",
        "max_pixels": 100352,
        "max_length": 384,
        "max_new_tokens": 24,
        "resume": True,
        "n_boot": 2000,
        # Full split: omit max_eval_samples (None = all)
    }
    d.update(kwargs)
    return d


def main() -> None:
    paths: list[str] = []
    models = ["smolvlm_256m", "smolvlm_500m"]
    quants = ["fp32", "int8", "int4"]

    # Priority A: zero-shot full VQA-RAD
    for m in models:
        for q in quants:
            name = f"eval_{m}_zeroshot_{q}_vqarad_full"
            dump(
                name,
                base(
                    run_name=name,
                    model=m,
                    method="zeroshot",
                    quant=q,
                    dataset="vqa_rad",
                    eval_split="test",
                    seed=0,
                ),
            )
            paths.append(name)

    # Priority B: PEFT full VQA-RAD (all trained seeds)
    methods = ["lora", "lora_r16", "adapter", "ia3", "dora"]
    for m in models:
        for method in methods:
            for seed in (0, 1, 2):
                ckpt = ROOT / "checkpoints" / f"train_{m}_{method}_vqarad_s{seed}"
                if not ckpt.exists():
                    print(f"[skip missing ckpt] {ckpt.name}")
                    continue
                for q in quants:
                    name = f"eval_{m}_{method}_{q}_vqarad_full_s{seed}"
                    dump(
                        name,
                        base(
                            run_name=name,
                            model=m,
                            method=method,
                            quant=q,
                            dataset="vqa_rad",
                            eval_split="test",
                            adapter_path=str(ckpt.relative_to(ROOT)).replace("\\", "/"),
                            seed=seed,
                        ),
                    )
                    paths.append(name)

    # Priority C: transfer baselines + top PEFT adapters (seed 0)
    for m in ["smolvlm_500m", "smolvlm_256m"]:
        for ds, tag in [("slake", "slake"), ("pathvqa", "pathvqa")]:
            for q in ["fp32", "int8"]:
                name = f"eval_{m}_zeroshot_{q}_{tag}_full"
                dump(
                    name,
                    base(
                        run_name=name,
                        model=m,
                        method="zeroshot",
                        quant=q,
                        dataset=ds,
                        eval_split="test",
                        seed=0,
                        **({"max_eval_samples": 300} if ds == "pathvqa" else {}),
                    ),
                )
                paths.append(name)
            for method in ["lora_r16", "dora", "lora"]:
                ckpt = ROOT / "checkpoints" / f"train_{m}_{method}_vqarad_s0"
                if not ckpt.exists():
                    continue
                for q in ["fp32", "int8"]:
                    name = f"eval_{m}_{method}_{q}_{tag}_transfer_full"
                    dump(
                        name,
                        base(
                            run_name=name,
                            model=m,
                            method=method,
                            quant=q,
                            dataset=ds,
                            eval_split="test",
                            adapter_path=str(ckpt.relative_to(ROOT)).replace("\\", "/"),
                            seed=0,
                            **({"max_eval_samples": 300} if ds == "pathvqa" else {}),
                        ),
                    )
                    paths.append(name)

    # de-duplicate while preserving order
    seen = set()
    uniq = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    paths = uniq

    queue_file = ROOT / "results" / "revision_queue.txt"
    queue_file.write_text("\n".join(paths) + "\n", encoding="utf-8")
    print(f"wrote {len(list(OUT.glob('*.yaml')))} configs to {OUT}")
    print(f"wrote queue list ({len(paths)} jobs) -> {queue_file}")


if __name__ == "__main__":
    main()
