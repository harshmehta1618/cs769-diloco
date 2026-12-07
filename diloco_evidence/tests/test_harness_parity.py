"""
E0 harness parity (plan §6.1): the same global batch split over 1, 2 or 4
"devices" (micro-steps whose gradients are summed, exactly what an all-reduce
computes) must give the same loss trace up to floating-point tolerance.
Runs 160M, real C4 data, 200 optimizer steps, global batch 32 x 1024.

  python tests/test_harness_parity.py      (GPU)   -> runs/_e0_parity/parity.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "_e0_parity"


def run(devices: int) -> list[float]:
    name = f"parity_dev{devices}"
    ov = [f"run_name={name}", f"output_dir={OUT}", "distribution.method=sw_adamw",
          f"distribution.local_batch_size={32 // devices}", f"distribution.grad_accumulation={devices}",
          "data.token_budget=6553600", "eval.log_every_steps=1", "eval.eval_every_tokens=1000000000000",
          "eval.checkpoint_every_tokens=1000000000000", "eval.checkpoint_every_minutes=0",
          "runtime.compile=false", "data.eval_token_budget=65536"]
    subprocess.run([sys.executable, "scripts/train.py", "--config", "configs/e2_attribution_160m.yaml",
                    "--override", *ov], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    rows = [json.loads(l) for l in open(OUT / name / "run_summary.jsonl")]
    return [r["train_loss"] for r in rows if "train_loss" in r]


def main():
    traces = {d: run(d) for d in (1, 2, 4)}
    res = {}
    for d in (2, 4):
        diffs = [abs(a - b) for a, b in zip(traces[1], traces[d])]
        res[f"dev1_vs_dev{d}"] = {"max_abs_diff": max(diffs), "mean_abs_diff": sum(diffs) / len(diffs),
                                  "final_loss_dev1": traces[1][-1], f"final_loss_dev{d}": traces[d][-1]}
    res["pass"] = all(v["max_abs_diff"] < 0.05 for k, v in res.items() if k.startswith("dev"))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "parity.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
