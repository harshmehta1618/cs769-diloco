"""
Hyperparameter Tuning & Sensitivity Sweep Engine.

Implements the pre-registered hyperparameter tuning protocol from Section 6.8 & Week 3
of the CS769 project plan:
  1. Outer Hyperparameter Sensitivity: Grid search over outer_lr x momentum for
     DiLoCo and SNOO (yielding the outer LR x momentum heatmap for the paper).
  2. Inner Learning Rate Fairness: Equal tuning budget across DP-AdamW, SNOO,
     and DiLoCo over a declared candidate search space.

Usage:
  # Fast pilot screening of outer LR and momentum on GPU 0:
  python scripts/tune_hyperparams.py --sweep outer --token_budget 2000000 --gpu 0

  # Inner LR sweep across methods:
  python scripts/tune_hyperparams.py --sweep inner --method diloco --gpu 0

  # 5-second sanity dry-run:
  python scripts/tune_hyperparams.py --dry_run
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def parse_final_metrics(summary_csv_path: Path) -> Dict[str, float]:
    """Extract final evaluation metrics from a run's run_summary.csv."""
    if not summary_csv_path.exists():
        return {}
    try:
        df = pd.read_csv(summary_csv_path)
        last_row = df.iloc[-1].to_dict()
        val_loss = last_row.get("final_val_loss")
        val_ppl = last_row.get("final_val_ppl")
        wall_time = last_row.get("wall_time")
        tokens = last_row.get("total_tokens")

        # Fallback if final_ columns are NaN in intermediate step logging
        if pd.isna(val_loss):
            val_loss_series = df["val_loss"].dropna()
            if not val_loss_series.empty:
                val_loss = val_loss_series.iloc[-1]
        if pd.isna(val_ppl):
            val_ppl_series = df["val_ppl"].dropna()
            if not val_ppl_series.empty:
                val_ppl = val_ppl_series.iloc[-1]

        return {
            "val_loss": float(val_loss) if pd.notna(val_loss) else float("nan"),
            "val_ppl": float(val_ppl) if pd.notna(val_ppl) else float("nan"),
            "tokens": float(tokens) if pd.notna(tokens) else float("nan"),
        }
    except Exception as e:
        print(f"[WARN] Failed to parse {summary_csv_path}: {e}")
        return {}


def run_single_config(
    base_config: str,
    run_name: str,
    overrides: List[str],
    dry_run: bool = False,
    gpu: Optional[str] = None,
) -> Dict[str, float]:
    """Execute train.py with specific overrides and return performance metrics."""
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    cmd = [
        sys.executable,
        "scripts/train.py",
        "--config",
        base_config,
        "--override",
        f"run_name={run_name}",
        *overrides,
    ]
    if dry_run:
        cmd.append("--dry_run")

    print(f"\n[SWEEP RUN] {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, env=env)
    elapsed = time.time() - t0

    if res.returncode != 0:
        print(f"[FAIL] Run {run_name} failed with exit code {res.returncode}")
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "elapsed_s": elapsed}

    summary_file = Path("runs") / run_name / "run_summary.csv"
    metrics = parse_final_metrics(summary_file)
    metrics["elapsed_s"] = elapsed
    return metrics


def sweep_outer(
    base_config: str,
    method: str,
    outer_lrs: List[float],
    momentums: List[float],
    token_budget: Optional[int],
    dry_run: bool,
    gpu: Optional[str],
    results_csv: Path,
) -> List[Dict]:
    """Sweep outer learning rate and momentum grid."""
    print("=" * 70)
    print(f"  Starting Outer Hyperparameter Sweep ({method.upper()})")
    print(f"  Outer LRs:  {outer_lrs}")
    print(f"  Momentums:  {momentums}")
    if token_budget:
        print(f"  Token Budget Override: {token_budget:,}")
    print("=" * 70)

    rows = []
    total_runs = len(outer_lrs) * len(momentums)
    idx = 0

    for olr in outer_lrs:
        for mom in momentums:
            idx += 1
            run_name = f"tune_outer_{method}_olr{olr}_mom{mom}"
            overrides = [
                f"distribution.method={method}",
                f"outer_optimizer.outer_lr={olr}",
                f"outer_optimizer.momentum={mom}",
            ]
            if token_budget:
                overrides.append(f"data.token_budget={token_budget}")
                overrides.append(f"eval.eval_every_tokens={token_budget // 2}")

            print(f"\n--- [{idx}/{total_runs}] Outer LR: {olr} | Momentum: {mom} ---")
            metrics = run_single_config(base_config, run_name, overrides, dry_run=dry_run, gpu=gpu)

            row = {
                "sweep_type": "outer",
                "method": method,
                "outer_lr": olr,
                "momentum": mom,
                "inner_lr": None,
                "val_loss": metrics.get("val_loss", float("nan")),
                "val_ppl": metrics.get("val_ppl", float("nan")),
                "elapsed_s": metrics.get("elapsed_s", 0.0),
                "run_name": run_name,
            }
            rows.append(row)
            save_results(rows, results_csv)

    return rows


def sweep_inner(
    base_config: str,
    methods: List[str],
    inner_lrs: List[float],
    token_budget: Optional[int],
    dry_run: bool,
    gpu: Optional[str],
    results_csv: Path,
) -> List[Dict]:
    """Sweep inner learning rates across specified methods for fairness protocol."""
    print("=" * 70)
    print(f"  Starting Inner LR Fairness Sweep")
    print(f"  Methods:   {methods}")
    print(f"  Inner LRs: {inner_lrs}")
    if token_budget:
        print(f"  Token Budget Override: {token_budget:,}")
    print("=" * 70)

    rows = []
    total_runs = len(methods) * len(inner_lrs)
    idx = 0

    for m in methods:
        for ilr in inner_lrs:
            idx += 1
            run_name = f"tune_inner_{m}_ilr{ilr}"
            overrides = [
                f"distribution.method={m}",
                f"inner_optimizer.lr={ilr}",
            ]
            if token_budget:
                overrides.append(f"data.token_budget={token_budget}")
                overrides.append(f"eval.eval_every_tokens={token_budget // 2}")

            print(f"\n--- [{idx}/{total_runs}] Method: {m} | Inner LR: {ilr} ---")
            metrics = run_single_config(base_config, run_name, overrides, dry_run=dry_run, gpu=gpu)

            row = {
                "sweep_type": "inner",
                "method": m,
                "outer_lr": None,
                "momentum": None,
                "inner_lr": ilr,
                "val_loss": metrics.get("val_loss", float("nan")),
                "val_ppl": metrics.get("val_ppl", float("nan")),
                "elapsed_s": metrics.get("elapsed_s", 0.0),
                "run_name": run_name,
            }
            rows.append(row)
            save_results(rows, results_csv)

    return rows


def save_results(rows: List[Dict], output_file: Path) -> None:
    """Save rows incrementally to CSV."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "sweep_type", "method", "inner_lr", "outer_lr", "momentum",
        "val_loss", "val_ppl", "elapsed_s", "run_name"
    ]
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def print_summary_table(rows: List[Dict]) -> None:
    """Print a clean Markdown table summarizing the tuning results."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("  HYPERPARAMETER TUNING SUMMARY")
    print("=" * 70)
    # Sort by val_loss ascending (best first)
    sorted_df = df.sort_values(by="val_loss", ascending=True)
    print(sorted_df.to_string(index=False))

    valid = sorted_df.dropna(subset=["val_loss"])
    if not valid.empty:
        best = valid.iloc[0]
        print("\n" + "*" * 70)
        print(f"  OPTIMAL CONFIGURATION: Run '{best['run_name']}'")
        print(f"  Method:     {best['method']}")
        if pd.notna(best['outer_lr']):
            print(f"  Outer LR:   {best['outer_lr']}")
        if pd.notna(best['momentum']):
            print(f"  Momentum:   {best['momentum']}")
        if pd.notna(best['inner_lr']):
            print(f"  Inner LR:   {best['inner_lr']}")
        print(f"  Val Loss:   {best['val_loss']:.4f}  |  Val PPL: {best['val_ppl']:.2f}")
        print("*" * 70)


def main():
    parser = argparse.ArgumentParser(description="CS769 Hyperparameter Tuning Suite")
    parser.add_argument(
        "--sweep",
        choices=["outer", "inner", "both"],
        default="outer",
        help="Type of sweep: outer (outer_lr x momentum), inner (inner_lr), or both",
    )
    parser.add_argument("--base_config", default="configs/e1_pilot_60m.yaml", help="Base YAML configuration")
    parser.add_argument("--method", default="diloco", help="Target method for outer sweep (diloco, snoo)")
    parser.add_argument(
        "--outer_lrs",
        nargs="+",
        type=float,
        default=[0.3, 0.7, 1.0, 1.2],
        help="Outer learning rate grid",
    )
    parser.add_argument(
        "--momentums",
        nargs="+",
        type=float,
        default=[0.0, 0.7, 0.9, 0.95],
        help="Outer momentum grid",
    )
    parser.add_argument(
        "--inner_lrs",
        nargs="+",
        type=float,
        default=[1e-4, 3e-4, 1e-3, 3e-3],
        help="Inner learning rate grid for fairness sweep",
    )
    parser.add_argument(
        "--token_budget",
        type=int,
        default=None,
        help="Token budget override (e.g. 2000000 for fast screening)",
    )
    parser.add_argument("--gpu", default="0", help="GPU index to assign (e.g. 0)")
    parser.add_argument("--dry_run", action="store_true", help="1-2 step dry run verification")
    parser.add_argument("--output_file", default="runs/tuning/tuning_results.csv", help="Summary CSV output path")
    args = parser.parse_args()

    results_csv = Path(args.output_file)
    all_rows = []

    if args.sweep in ("outer", "both"):
        rows = sweep_outer(
            base_config=args.base_config,
            method=args.method,
            outer_lrs=args.outer_lrs,
            momentums=args.momentums,
            token_budget=args.token_budget,
            dry_run=args.dry_run,
            gpu=args.gpu,
            results_csv=results_csv,
        )
        all_rows.extend(rows)

    if args.sweep in ("inner", "both"):
        methods = [args.method] if args.method != "diloco" else ["dp_adamw", "snoo", "diloco"]
        rows = sweep_inner(
            base_config=args.base_config,
            methods=methods,
            inner_lrs=args.inner_lrs,
            token_budget=args.token_budget,
            dry_run=args.dry_run,
            gpu=args.gpu,
            results_csv=results_csv,
        )
        all_rows.extend(rows)

    print_summary_table(all_rows)


if __name__ == "__main__":
    main()
