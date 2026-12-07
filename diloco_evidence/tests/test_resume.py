"""
Resume-equivalence test: a run that is stopped mid-way and resumed from its
checkpoint must end with bit-identical parameters to an uninterrupted run.

    python tests/test_resume.py            # CPU, ~1-2 min
    python tests/test_resume.py --device cuda
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def make_data(d: Path) -> None:
    rng = np.random.default_rng(0)
    # Markov-ish tokens so the model actually learns something
    base = rng.integers(0, 500, size=400_000).astype(np.uint16)
    base[1::2] = (base[0::2] * 7 + 3) % 500
    base.tofile(d / "train.bin")
    base[:50_000].tofile(d / "val.bin")


def cfg_text(data_dir: Path, out: Path, method: str, device: str) -> str:
    return f"""
run_name: t
model: {{preset: debug, vocab_size: 512}}
data: {{corpus: memmap, data_dir: {data_dir}, token_budget: 40960, eval_token_budget: 2048, seq_len: 32}}
inner_optimizer: {{lr: 3.0e-3, warmup_tokens: 2000}}
outer_optimizer: {{type: nesterov, outer_lr: 0.7, momentum: 0.9, reset_inner: true}}
distribution: {{method: {method}, M_workers: 2, H_inner_steps: 5, local_batch_size: 8, micro_batch_size: 4}}
runtime: {{seed: 0, device: {device}, precision: fp32, compile: false}}
eval: {{eval_every_tokens: 8192, checkpoint_every_tokens: 1000000000, checkpoint_every_minutes: 0, log_every_steps: 1}}
output_dir: {out}
"""


def run(cfg: Path, name: str, extra_env=None) -> int:
    import os
    env = dict(os.environ, **(extra_env or {}))
    return subprocess.run([sys.executable, "scripts/train.py", "--config", str(cfg),
                           "--override", f"run_name={name}"], cwd=ROOT, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    try:
        make_data(tmp)
        for method in ["diloco", "dp_adamw", "periodic_avg"]:
            cfg = tmp / f"{method}.yaml"
            cfg.write_text(cfg_text(tmp, tmp / "runs", method, a.device))
            assert run(cfg, f"{method}_full") == 0
            # Stop immediately via an already-expired deadline -> checkpoint after 1 step, exit 3
            rc = run(cfg, f"{method}_split", {"TRAIN_DEADLINE": "1"})
            assert rc == 3, f"expected resumable exit 3, got {rc}"
            n = 1
            while rc == 3 and n < 4:      # stop a few more times, then finish
                rc = run(cfg, f"{method}_split", {"TRAIN_DEADLINE": "1"}); n += 1
            assert run(cfg, f"{method}_split") == 0
            A = torch.load(tmp / "runs" / f"{method}_full" / "final_model.pt")
            B = torch.load(tmp / "runs" / f"{method}_split" / "final_model.pt")
            diff = max((A[k].float() - B[k].float()).abs().max().item() for k in A)
            print(f"{method:13s} stopped/resumed {n}x  max|Δθ| = {diff:.3e}  ->",
                  "PASS" if diff == 0 else "FAIL")
            assert diff == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
