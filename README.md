# Adapting Small Vision–Language Models for Medical VQA on CPUs

CPU-only benchmark of parameter-efficient fine-tuning (PEFT) and low-bit quantization for small vision–language models on medical visual question answering (VQA).

**Repository:** [github.com/abubakarabdullah014/Adapting-Small-Vision-Language-Models-for-Medical-VQA-on-CPUs](https://github.com/abubakarabdullah014/Adapting-Small-Vision-Language-Models-for-Medical-VQA-on-CPUs)

## Authors

1. **Abu Bakar Abdullah** — Air University, Islamabad — abubakar.abdullah549@gmail.com  
2. **Mohsin Abdul** — Chongqing University of Posts and Telecommunications, China — abdulmohsin9696@gmail.com  

## What this repo contains

| Path | Description |
|------|-------------|
| `src/` | Training, evaluation, PEFT methods, quantization, metrics, profiling |
| `configs/` | YAML experiment configs; `configs/revision/` holds the 128 full-test-split runs reported in the preprint |
| `scripts/` | Resumable CPU queues (`run_cpu_queue.py`, `run_revision_queue.py`) and the full-data experiment (`run_fulltrain.py`) |
| `analysis/` | Scripts that rebuild every number, table and figure from the saved logs (`revision_analysis.py`, `revision_tables.py`, `revision_figures.py`, `compare_three_seeds.py`) |
| `analysis/revision_out/` | Computed summary (`summary.json`) and training curves |
| `results/eval_*_full*/predictions.jsonl` | Per-question predictions of all 96 VQA-RAD and 32 transfer runs |
| `checkpoints/*/train_result.json` | Training logs (loss, time, memory) of the 30 short-budget adapters |
| `results_fulltrain_final/` | Full-data experiment: zero-shot and three LoRA (r=16) seeds with predictions, logs, trained adapters and `COMPARISON_three_seeds.txt` |

**Not included:** base model weights, the Hugging Face cache, intermediate checkpoints (`last.pt`) and the 30 short-budget adapter weights. `revision_analysis.py` reads adapter files to count trainable parameters, so that one column of Table I needs the adapters to be retrained.

## Full-data experiment (preprint, December 2026)

LoRA (r=16) on SmolVLM-500M, all 1,793 VQA-RAD training pairs, 3 epochs, seeds 0/1/2, neutral prompt, CPU only (about 6 h per seed on an i7-1185G7):

| | Zero-shot | LoRA, full data (mean of 3 seeds) |
|---|---|---|
| Overall (451 questions) | 0.434 | 0.481 |
| Seed-averaged difference | | +0.047, 95% CI [+0.011, +0.083], p = 0.010 |

```powershell
python scripts\run_fulltrain.py            # resumable; writes results_fulltrain/
python analysis\compare_three_seeds.py     # reads results_fulltrain_final/
```

## Methods

- PEFT: LoRA (r=8, r=16), bottleneck adapters, IA³, DoRA  
- Precision: FP32, INT8, INT4 (weight-only, CPU)  
- Models: SmolVLM-256M-Instruct, SmolVLM-500M-Instruct  
- Primary dataset: VQA-RAD (optional SLAKE / PathVQA transfer)

## Hardware target

- Intel Core i7-class laptop CPU (tested on i7-1185G7)  
- ~16 GB RAM  
- No CUDA / GPU required  

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Install CPU torch if needed: https://pytorch.org

# Resumable experiment queue (skips jobs listed in results/queue_done.txt)
$env:HF_HUB_DISABLE_SYMLINKS_WARNING=1
python scripts\run_cpu_queue.py

# Summaries from logs
python analysis\make_tables.py
python analysis\make_figures.py
```

## Key results

See the preprint and `analysis/revision_out/summary.json`. Short-budget PEFT runs (150 training examples) give small, non-significant gains; the full-data run gives a modest, significant gain (+0.047); INT8 is lossless; naive INT4 is harmful.

## Data

Prediction files contain question and reference-answer text from the datasets: VQA-RAD (Lau et al., 2018; CC0 1.0), SLAKE (Liu et al., 2021; CC BY 4.0) and PathVQA (He et al., 2020; MIT). Please cite the original datasets. Images are not redistributed. In the public VQA-RAD release, 446 of the 451 test questions concern images that also occur in the training split.

## License / citation

Code and logged results accompany the paper *Adapting Small Vision–Language Models for Medical VQA on CPUs*. Please cite the published version when available.
