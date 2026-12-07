"""
Hyperparameter Sensitivity Heatmap Plotter.

Visualizes the outer LR x outer momentum grid search (Table 3 / Appendix Figure in paper plan).
Plots validation loss across (outer_lr, momentum) pairs to identify optimal regimes and
quantify stability of the outer Nesterov lookahead mechanism.

Usage:
    python analysis/plot_hp_heatmap.py \
        --results_csv runs/tuning/tuning_results.csv \
        --output figures/fig_hp_heatmap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_heatmap(
    results_csv: Path,
    output_path: Path,
    method: str = "diloco",
    title: str | None = None,
) -> None:
    if not results_csv.exists():
        raise FileNotFoundError(f"Results CSV not found: {results_csv}")

    df = pd.read_csv(results_csv)

    # Filter for outer sweep and chosen method
    sub_df = df[(df["sweep_type"] == "outer") & (df["method"] == method)].copy()
    if sub_df.empty:
        # Fallback: maybe sweep_type column wasn't set, try filtering on non-null outer_lr & momentum
        sub_df = df[df["outer_lr"].notna() & df["momentum"].notna()].copy()

    if sub_df.empty:
        raise ValueError(f"No outer sweep data found in {results_csv} for method='{method}'.")

    # Pivot: momentum on Y-axis (rows), outer_lr on X-axis (columns)
    pivot = sub_df.pivot(index="momentum", columns="outer_lr", values="val_loss")
    # Sort index descending so high momentum is near the top
    pivot = pivot.sort_index(ascending=False)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)

    # Use a reversed colormap: lower loss = darker/cooler green-blue
    cmap = sns.color_palette("YlGnBu_r", as_cmap=True)

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap=cmap,
        cbar_kws={"label": "Final Validation Cross-Entropy Loss"},
        linewidths=1.0,
        linecolor="white",
        ax=ax,
        square=True,
    )

    # Find the minimum cell and mark it
    min_val = pivot.min().min()
    for y_idx, mom in enumerate(pivot.index):
        for x_idx, olr in enumerate(pivot.columns):
            if np.isclose(pivot.loc[mom, olr], min_val):
                ax.add_patch(
                    plt.Rectangle(
                        (x_idx, y_idx),
                        1,
                        1,
                        fill=False,
                        edgecolor="#e63946",
                        lw=3,
                        clip_on=False,
                    )
                )

    ax.set_title(
        title or f"Outer Hyperparameter Sensitivity ({method.upper()})\nValidation Loss across Outer LR × Momentum",
        fontsize=13,
        pad=14,
        fontweight="bold",
    )
    ax.set_xlabel(r"Outer Learning Rate ($\eta_{\mathrm{outer}}$)", fontsize=11, labelpad=8)
    ax.set_ylabel(r"Outer Momentum ($\mu_{\mathrm{outer}}$)", fontsize=11, labelpad=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] Sensitivity heatmap saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Hyperparameter Sensitivity Heatmap")
    parser.add_argument("--results_csv", default="runs/tuning/tuning_results.csv", help="Path to tuning CSV")
    parser.add_argument("--output", default="figures/fig_hp_heatmap.png", help="Output PNG path")
    parser.add_argument("--method", default="diloco", help="Method to plot (diloco or snoo)")
    parser.add_argument("--title", default=None, help="Custom plot title")
    args = parser.parse_args()

    plot_heatmap(
        results_csv=Path(args.results_csv),
        output_path=Path(args.output),
        method=args.method,
        title=args.title,
    )


if __name__ == "__main__":
    main()
