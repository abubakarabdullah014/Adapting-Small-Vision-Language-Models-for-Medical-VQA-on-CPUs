"""Run revision full-eval configs in priority order (resumable).

Usage:
  python scripts/make_revision_configs.py
  python scripts/run_revision_queue.py
  python scripts/run_revision_queue.py --priority A   # zeroshot only
  python scripts/run_revision_queue.py --priority AB  # zeroshot + VQA-RAD PEFT
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "revision"
DONE = ROOT / "results" / "revision_queue_done.txt"
FAILED = ROOT / "results" / "revision_queue_failed.txt"
QUEUE = ROOT / "results" / "revision_queue.txt"


def load_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def mark(path: Path, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(name + "\n")


def priority_ok(name: str, level: str) -> bool:
    level = level.upper()
    is_zs = "zeroshot" in name and ("vqarad" in name or "vqa_rad" in name)
    is_peft_rad = ("vqarad_full" in name) and ("zeroshot" not in name)
    is_transfer = ("slake" in name) or ("pathvqa" in name)
    if level == "A":
        return bool(is_zs and not is_transfer)
    if level == "AB":
        return bool((is_zs and not is_transfer) or is_peft_rad)
    if level in {"C", "T", "TRANSFER"}:
        return bool(is_transfer)
    return True  # ABC / all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priority", default="ABC", help="A | AB | ABC")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not QUEUE.exists():
        print("Missing revision_queue.txt — run: python scripts/make_revision_configs.py")
        return 1

    done = load_set(DONE)
    names = [ln.strip() for ln in QUEUE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    todo = [n for n in names if n not in done and priority_ok(n, args.priority)]
    print(f"revision jobs: {len(todo)} remaining (priority={args.priority}, done={len(done)})")

    for name in todo:
        cfg = CFG / f"{name}.yaml"
        if not cfg.exists():
            print(f"[missing cfg] {name}")
            mark(FAILED, name)
            continue
        cmd = [sys.executable, str(ROOT / "src" / "evaluate.py"), "--config", str(cfg)]
        print("RUN", " ".join(cmd))
        if args.dry_run:
            continue
        rc = subprocess.call(cmd, cwd=str(ROOT))
        if rc == 0:
            mark(DONE, name)
        else:
            print(f"[fail rc={rc}] {name}")
            mark(FAILED, name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
