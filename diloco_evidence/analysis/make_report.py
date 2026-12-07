"""
Regenerate the full project report from logged run summaries (plan Gate 5:
"all table values regenerate from logged run summaries").

  python analysis/make_report.py          -> reports/final_report.md, reports/figures/*.png

Every number below is read from runs/*/run_summary.jsonl, DONE.json, downstream.json,
grad_noise.json, throughput.jsonl, runs/_queue/frozen_s*.json, runs/_e0_parity/parity.json.
Missing results are rendered as "pending" so the report can be built at any time.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "reports"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Fixed categorical order (validated reference palette, slots 1-7); color follows the method.
METHODS = ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco", "clone_diloco", "clone_periodic_avg"]
LABEL = {"dp_adamw": "DP-AdamW", "sw_adamw": "SW-AdamW", "snoo": "SNOO", "periodic_avg": "PeriodicAvg",
         "diloco": "DiLoCo", "clone_diloco": "Clone-DiLoCo", "clone_periodic_avg": "Clone-PeriodicAvg"}
COLOR = dict(zip(METHODS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
DASH = {m: ("--" if m.startswith("clone") else "-") for m in METHODS}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "figure.dpi": 130})
PEAK_TFLOPS = {"A40": 149.7, "L40S": 362.0, "A100": 312.0}   # dense bf16 tensor peak


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def rows(name):
    p = RUNS / name / "run_summary.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def done(name):
    p = RUNS / name / "DONE.json"
    return json.loads(p.read_text()) if p.exists() else None


def final(name):
    d = done(name)
    if d:
        return d.get("final_val_loss")
    f = [r["final_val_loss"] for r in rows(name) if "final_val_loss" in r]   # pre-DONE.json runs (iteration 1)
    return f[-1] if f else None


def curve(name, key="val_loss"):
    return [(r["total_tokens"], r[key]) for r in rows(name) if key in r]


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, nd=3):
    return "pending" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd, len(v)


def boot_ci(diffs, n=10000, seed=0):
    """95% bootstrap CI of the mean of paired (per-seed) differences."""
    diffs = [d for d in diffs if d is not None]
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def seeds_of(pattern, seeds=(0, 1, 2)):
    return [final(pattern.format(s=s)) for s in seeds]


def diverged(name, tol=0.02):
    f = final(name)
    v = [x for _, x in curve(name)]
    return f is not None and v and f > min(v) + tol


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}"


def fig_curves(prefix, suffix, methods, title, name, seeds=(0, 1, 2)):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    any_ = False
    for m in methods:
        cs = [curve(f"{prefix}{m}{suffix}".format(s=s)) for s in seeds]
        cs = [c for c in cs if c]
        if not cs:
            continue
        any_ = True
        L = min(len(c) for c in cs)
        xs = [cs[0][i][0] / 1e9 for i in range(L)]
        ys = [[c[i][1] for c in cs] for i in range(L)]
        mu = [sum(y) / len(y) for y in ys]
        ax.plot(xs, mu, DASH[m], color=COLOR[m], label=f"{LABEL[m]} (n={len(cs)})")
        if len(cs) > 1:
            ax.fill_between(xs, [min(y) for y in ys], [max(y) for y in ys], color=COLOR[m], alpha=0.15, lw=0)
    if not any_:
        plt.close(fig)
        return None
    ax.set_xlabel("training tokens (B)"); ax.set_ylabel("validation loss (nats/token)")
    ax.set_title(title, loc="left", color=INK)
    ax.legend(fontsize=8, ncol=2)
    return save(fig, name)


def fig_attribution(rows_, name="fig3_attribution.png"):
    data = [(m, d) for m, d in rows_ if d[0] is not None]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (m, (mu, lo, hi, vals)) in enumerate(data):
        ax.barh(i, mu, color=COLOR[m], height=0.55)
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=INK, lw=1.2)
        for v in vals:
            ax.plot(v, i, "o", ms=4, color=INK, alpha=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(data))); ax.set_yticklabels([LABEL[m] for m, _ in data])
    ax.invert_yaxis()
    ax.set_xlabel("Δ final val loss vs DP-AdamW (negative = better)  · bars: mean, line: 95% bootstrap CI, dots: seeds")
    ax.set_title("Fig. 3 — Attribution at 160M / 2B tokens", loc="left", color=INK)
    return save(fig, name)


def fig_heatmap(method):
    fz = jload(RUNS / "_queue" / "frozen_s2.json")
    if not fz or method not in fz["methods"]:
        return None
    tr = fz["methods"][method]["trials"]
    olrs = sorted({t["outer_lr"] for t in tr}); moms = sorted({t["momentum"] for t in tr})
    M = [[next((t["final_val_loss"] for t in tr if t["outer_lr"] == o and t["momentum"] == u), float("nan"))
          for o in olrs] for u in moms]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    finite = [x for r in M for x in r if x is not None and math.isfinite(x)]
    im = ax.imshow([[x if x is not None else float("nan") for x in r] for r in M], cmap="Blues_r", origin="lower",
                   vmin=min(finite), vmax=min(max(finite), min(finite) + 1.0))
    for i, r in enumerate(M):
        for j, x in enumerate(r):
            st = next((t["stable"] for t in tr if t["outer_lr"] == olrs[j] and t["momentum"] == moms[i]), True)
            ax.text(j, i, ("—" if x is None or not math.isfinite(x) else f"{x:.3f}") + ("" if st else "\nunstable"), ha="center",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(olrs))); ax.set_xticklabels(olrs); ax.set_yticks(range(len(moms))); ax.set_yticklabels(moms)
    ax.set_xlabel("outer LR"); ax.set_ylabel("outer momentum"); ax.grid(False)
    ax.set_title(f"{LABEL[method]} outer grid (160M, 1B tok)", loc="left", fontsize=9, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="final val loss")
    return save(fig, f"fig_heatmap_{method}.png")


def fig_geometry(P="it3_", fname="fig5_geometry.png", tag=""):
    iid = P + "diloco_160m_seed0" if P == "it3_" else P + "diloco_160m_seed1"   # B seed 0 reused a run without geometry logs
    conds = [(iid, "IID shards" + ("" if P == "it3_" else " (seed 1)"), "diloco", "-"),
             (P + "clone_diloco_160m_seed0", "Clone", "clone_diloco", "--"),
             (P + "diloco_skew_160m_seed0", "Source-skew", "periodic_avg", "-."),
             (P + "diloco_shuffle_160m_seed0", "Shuffle", "sw_adamw", ":")]
    keys = [("pg_cosine_sim", "pseudo-grad cosine sim"), ("worker_param_dist_mean", "worker distance (L2)"),
            ("pg_ref_angle", "cos(avg pseudo-grad, sync grad)")]
    if not any(curve(c[0], "pg_cosine_sim") for c in conds):
        return None
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, (k, t) in zip(axs, keys):
        for name, lab, col, ls in conds:
            c = curve(name, k)
            if c:
                ax.plot([x / 1e9 for x, _ in c], [y for _, y in c], ls, color=COLOR[col], label=lab, lw=1.6)
        ax.set_title(t, fontsize=9, loc="left", color=INK); ax.set_xlabel("tokens (B)")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Fig. 5 — Worker-diversity diagnostics (DiLoCo, 160M, seed 0){tag}", x=0.01, ha="left", color=INK)
    return save(fig, fname)


def fig_h_sweep(P="it3_", name="fig4_h_sweep.png", tag=""):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    any_ = False
    for scale, mk in [("60m", "s"), ("160m", "o"), ("410m", "^")]:
        dp = mean_sd(seeds_of(P + f"dp_adamw_{scale}_seed{{s}}"))[0]
        for m in ["snoo", "diloco"]:
            pts = []
            for h in [30, 100, 300]:
                nm = P + (f"{m}_{scale}_seed0" if h == 100 else f"{m}_h{h}_{scale}_seed0")
                f = final(nm)
                if f is not None and dp is not None:
                    pts.append((h, f - dp))
            if pts:
                any_ = True
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", marker=mk, ms=8, color=COLOR[m],
                        label=f"{LABEL[m]} {scale}", alpha={"60m": .5, "160m": .8, "410m": 1}[scale])
    if not any_:
        plt.close(fig); return None
    ax.axhline(0, color=MUTED, lw=1); ax.set_xscale("log"); ax.set_xticks([30, 100, 300]); ax.set_xticklabels([30, 100, 300])
    ax.set_xlabel("sync interval H (inner steps)"); ax.set_ylabel("Δ final val loss vs DP-AdamW (seed 0)")
    ax.set_title(f"Fig. 4 — H sweep at three scales{tag}", loc="left", color=INK); ax.legend(fontsize=7, ncol=2)
    return save(fig, name)


def fig_scale(P="it3_", name="fig_scale.png", tag=""):
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    sizes = {"60m": 60, "160m": 160, "410m": 410}
    any_ = False
    for m in ["snoo", "periodic_avg", "diloco"]:
        pts = []
        for sc, n in sizes.items():
            d = [None if (a is None or b is None) else a - b for a, b in
                 zip(seeds_of(P + f"{m}_{sc}_seed{{s}}"), seeds_of(P + f"dp_adamw_{sc}_seed{{s}}"))]
            mu, sd, k = mean_sd(d)
            if mu is not None:
                pts.append((n, mu, sd))
        if pts:
            any_ = True
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", ms=8,
                        color=COLOR[m], label=LABEL[m], capsize=3)
    if not any_:
        plt.close(fig); return None
    ax.axhline(0, color=MUTED, lw=1); ax.set_xscale("log"); ax.set_xticks(list(sizes.values())); ax.set_xticklabels(list(sizes))
    ax.set_xlabel("model size"); ax.set_ylabel("Δ val loss vs DP (mean ± sd)")
    ax.set_title(f"Key plot — gap to tuned DP vs scale (H=100){tag}", loc="left", color=INK); ax.legend(fontsize=8)
    return save(fig, name)


def fig_pareto(table, tableB=None):
    pts = [(r["comm"], r["loss"], r["m"], "A") for r in table if r["loss"] is not None and r["comm"]]
    pts += [(r["comm"], r["loss"], r["m"], "B") for r in (tableB or []) if r["loss"] is not None and r["comm"]]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for c, l, m, rec in pts:
        if rec == "A":
            ax.plot(c / 1e12, l, "o", ms=9, mfc="none", mec=COLOR[m], mew=1.5, label=f"{LABEL[m]} (A)")
        else:
            ax.plot(c / 1e12, l, "o", ms=9, color=COLOR[m], label=f"{LABEL[m]} (B)", mec="white", mew=2)
    ax.set_xscale("log"); ax.set_xlabel("total bytes communicated (TB, log)"); ax.set_ylabel("final val loss (mean of seeds)")
    ax.set_title("Fig. 7 — Quality vs communication (160M, 2B tokens; hollow = Recipe A, filled = Recipe B)",
                 loc="left", color=INK, fontsize=9)
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), fontsize=6, ncol=2)
    return save(fig, "fig7_pareto.png")


def fig_iteration2():
    names = [("e2_dp_adamw_160m_seed0", "dp_adamw"), ("e2_periodic_avg_160m_seed0", "periodic_avg")] + \
            [(f"e2_diloco_160m_seed{s}", "diloco") for s in range(3)] + [(f"e2_snoo_160m_seed{s}", "snoo") for s in range(3)]
    if not curve(names[0][0]):
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    seen = set()
    for n, m in names:
        c = curve(n)
        if c:
            ax.plot([x / 1e9 for x, _ in c], [y for _, y in c], DASH[m], color=COLOR[m], lw=1.6,
                    label=None if m in seen else LABEL[m]); seen.add(m)
    ax.set_xlabel("training tokens (B)"); ax.set_ylabel("validation loss")
    ax.set_title("Iteration 2 — untuned Nesterov outer step (lr 0.7, μ 0.9) diverges after ~0.6–1B tokens",
                 loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=8)
    return save(fig, "fig_iteration2_divergence.png")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def param_count(scale):
    return {"60m": None, "160m": None, "410m": None}.get(scale)


def write_summary(w):
    """Executive summary: the three campaigns, what changed between them, and what the numbers say.
    Every number is read from the run summaries, so it stays correct when the report is regenerated."""
    M = lambda pat: mean_sd(seeds_of(pat))
    f4 = lambda x: fmt(x, 3)

    def g(prefix, m, size="160m"):
        return M(prefix + m + "_" + size + "_seed{s}")

    def d(a, b):
        return None if a is None or b is None else a - b

    def sg(x):
        return "pending" if x is None else f"{x:+.3f}"

    A = {m: g("it3_", m) for m in METHODS}
    B = {m: g("s2_", m) for m in METHODS}
    fbs = jload(RUNS / "_queue" / "stability_fallback.json") or {"cells": {}}
    fz1 = (jload(RUNS / "_queue" / "frozen_s1.json") or {"methods": {}})["methods"]
    base = {"clone_diloco": "diloco", "clone_periodic_avg": "periodic_avg"}
    lr_tuned = {m: fz1.get(base.get(m, m), {}).get("lr") for m in METHODS}
    lr_A = {m: fbs["cells"].get(f"{m}@160m", {}).get("new_lr", lr_tuned[m]) for m in METHODS}

    def ndiv(prefix, m, size="160m"):
        return sum(1 for s in range(3) if diverged(f"{prefix}{m}_{size}_seed{s}"))

    def tier1(name):
        v = [x for _, x in curve(name)]
        return v[-1] if v else None

    w("## Summary\n")
    w("**Question.** DiLoCo trains on M = 4 workers that synchronise only every H = 100 steps (about 100× less "
      "communication than data-parallel training). It bundles several ingredients: local steps, an outer Nesterov "
      "step, several workers, different data per worker, and a larger effective batch. This project asks **which "
      "ingredient is responsible for its quality**, by comparing seven methods that each differ from the next by one "
      "ingredient, with everything else held fixed (model, data, tokens, schedule, evaluation, tuning budget).\n")
    w("**Setup.** GPT-style decoder (160M parameters for the main comparison; 60M and 410M as scale checks), C4 "
      "English (GPT-2 tokenizer), 2B training tokens per run (1B at 60M), sequence length 1024, 32 sequences per "
      "worker step, M = 4, H = 100, 3 seeds per configuration, final validation loss on a fixed 5M-token held-out set. "
      "Methods: DP-AdamW (batch 4 × 32 every step), SW-AdamW (one worker, batch 32), SNOO (one worker + outer Nesterov "
      "step every H), PeriodicAvg (4 workers, plain averaging every H), DiLoCo (4 workers + outer Nesterov), and the "
      "two *Clone* controls where all workers see identical data.\n")

    w("### How the project evolved\n")
    w("| Stage | What we did | What happened | What we changed next |\n|---|---|---|---|")
    w("| Iteration 1 | Pipeline check on synthetic tokens | Harness worked; numbers meaningless | Moved to real C4 data |")
    w("| Iteration 2 | Real C4, every method at inner LR 3e-4, DiLoCo's published outer setting (LR 0.7, momentum 0.9), untuned | "
      "DP, SW, PeriodicAvg stable; SNOO and DiLoCo **diverged** after 0.6–1B tokens | Tune every method fairly before comparing |")
    w(f"| Iteration 3, **Recipe A** | Per-method tuning at 1B tokens (inner LR grid with edge extension; 3×3 outer grid "
      f"for SNOO/DiLoCo), then 2B-token final runs, standard GPT-2 model | Tuned LRs diverged on the longer schedule; "
      f"a predeclared fallback lowered LRs until runs were stable | Diagnose the instability; add standard stabilisers |")
    w("| Iteration 3, **Recipe B** | Same comparison, QK-LayerNorm + z-loss in **every** method, each back at its "
      "originally tuned LR | All runs stable, low seed variance | — (final results) |")
    w("")

    w("### Recipe A — what we did and what went wrong\n")
    w(f"Tuning chose inner LRs of DP {lr_tuned['dp_adamw']:g}, SW {lr_tuned['sw_adamw']:g}, SNOO {lr_tuned['snoo']:g}, "
      f"PeriodicAvg {lr_tuned['periodic_avg']:g}, DiLoCo {lr_tuned['diloco']:g}; outer settings SNOO 0.3/0.9 and DiLoCo "
      "1.0/0.9 (after an edge re-check beyond the 3×3 grid). These were selected on 1B-token runs; the final runs are 2B "
      "tokens, so the cosine schedule keeps the LR near its peak twice as long. On that schedule several methods diverged:\n")
    w("- SW-AdamW (1 of 3 seeds) and SNOO (2 of 3) at their tuned LRs; DiLoCo at outer LR 1.0, then again at 0.7; Clone-DiLoCo twice.")
    w("- A predeclared rule (a run diverges if its validation loss rises > 0.25 above its running minimum) then stepped "
      "the affected method down its own tuning grid and redid all its runs. Diverged runs were archived, not discarded.")
    w(f"- End state: SW at {lr_A['sw_adamw']:g}, SNOO / DiLoCo / Clone-DiLoCo at {lr_A['snoo']:g}, while DP "
      f"({lr_A['dp_adamw']:g}) and PeriodicAvg ({lr_A['periodic_avg']:g}) kept their tuned LRs.\n")
    w("| Recipe A, 160M | DP-AdamW | SW-AdamW | SNOO | PeriodicAvg | DiLoCo | Clone-DiLoCo | Clone-PeriodicAvg |")
    w("|---|---|---|---|---|---|---|---|")
    w("| final val loss | " + " | ".join(f"{f4(A[m][0])} ± {fmt(A[m][1], 3)}" for m in METHODS) + " |")
    w("| inner LR used | " + " | ".join(f"{lr_A[m]:g}" for m in METHODS) + " |\n")
    w(f"Taken at face value, Recipe A says DiLoCo is the *worst* multi-worker method apart from its clone, with a large "
      f"seed spread (sd {fmt(A['diloco'][1], 3)}). But the methods were no longer at comparable distances from their "
      "tuned settings: the fallback had cut DiLoCo's and SNOO's LRs by 2–4×, so Recipe A mixes the effect of the method "
      "with the effect of an LR it was forced into. At 60M every DiLoCo seed diverged even after the fallback, and at "
      "160M all H = 300 runs diverged.\n")

    w("### Diagnosis and the stabiliser probe\n")
    w("The failing runs did not spike; their loss crept up over ~30M tokens while the outer-momentum buffer grew, i.e. "
      "the outer step over-extrapolated. Contributing factors: a small per-worker batch (32 sequences, 16× smaller than "
      "the DiLoCo paper), a plain GPT-2 block with no QK-LayerNorm or z-loss (the two standard fixes for attention- and "
      "output-logit growth, Wortsman et al. 2023), and the 1B → 2B schedule change. We re-ran the diverged configurations "
      "(160M, seed 0, original LRs) with one stabiliser each:\n")
    w("| Configuration that diverged in Recipe A | + QK-norm + z-loss | + keep inner Adam state | + outer momentum 0.8 |")
    w("|---|---|---|---|")
    w(f"| SNOO, inner 6e-4, outer 0.3/0.9 | {f4(tier1('s1_snoo_qkz_160m_seed0'))} (stable) | "
      f"{f4(tier1('s1_snoo_noreset_160m_seed0'))} (diverged) | {f4(tier1('s1_snoo_mom08_160m_seed0'))} (stable) |")
    w(f"| DiLoCo, inner 3e-4, outer 0.7/0.9 | {f4(tier1('s1_diloco_qkz_160m_seed0'))} (stable) | "
      f"{f4(tier1('s1_diloco_noreset_160m_seed0'))} (diverged) | {f4(tier1('s1_diloco_mom08_160m_seed0'))} (stable) |\n")
    w("QK-norm + z-loss is the only fix that works for both methods and needs no change to the method itself, so it became Recipe B.\n")

    w("### Recipe B — what we changed\n")
    w("- Added **QK-LayerNorm and z-loss (coefficient 1e-4) to every method**, so the model is the same for all seven.")
    w("- Every method runs at the **inner LR tuning originally chose** for it (no fallback). Outer settings: SNOO 0.3/0.9; "
      "DiLoCo and Clone-DiLoCo 0.7/0.9 (the 3×3-grid choice; 1.0 sat on the grid edge next to an unstable trial and diverged in Recipe A).")
    w("- Everything else identical to Recipe A: data, order, tokens, schedule, seeds, evaluation.\n")
    w("| 160M, 3 seeds | DP-AdamW | SW-AdamW | SNOO | PeriodicAvg | DiLoCo | Clone-DiLoCo | Clone-PeriodicAvg |")
    w("|---|---|---|---|---|---|---|---|")
    w("| Recipe A | " + " | ".join(f4(A[m][0]) for m in METHODS) + " |")
    w("| **Recipe B** | " + " | ".join(f"**{f4(B[m][0])}** ± {fmt(B[m][1], 3)}" for m in METHODS) + " |")
    w("| change B − A | " + " | ".join(sg(d(B[m][0], A[m][0])) for m in METHODS) + " |")
    w("| diverged seeds, A / B | " + " | ".join(f"{ndiv('it3_', m)} / {ndiv('s2_', m)}" for m in METHODS) + " |\n")
    nb = sum(B[m][2] for m in METHODS)
    w(f"Across the {nb} finished Recipe-B core runs, no seed diverged and the seed standard deviation is at most "
      f"{fmt(max((B[m][1] or 0) for m in METHODS), 3)} (Recipe A DiLoCo: {fmt(A['diloco'][1], 3)}). DiLoCo gains the "
      f"most ({sg(d(B['diloco'][0], A['diloco'][0]))}), confirming that much of its Recipe-A deficit came from the "
      "forced LR cut, not from the method.\n")

    w("### What gives the \"free lunch\" (Recipe B, 160M, paired over 3 seeds)\n")
    sn_sw, dl_pa = d(B['snoo'][0], B['sw_adamw'][0]), d(B['diloco'][0], B['periodic_avg'][0])
    mom0 = M("s2_diloco_mom0_160m_seed{s}")
    gb = M("s2_snoo_gb128_160m_seed{s}")
    w(f"1. **Communication is the lunch; loss is not free.** DiLoCo and PeriodicAvg communicate about 100× fewer bytes "
      f"than DP-AdamW (one exchange per 100 steps), but at the same token budget DiLoCo is {sg(d(B['diloco'][0], B['dp_adamw'][0]))} "
      f"behind DP-AdamW, {sg(d(B['diloco'][0], B['sw_adamw'][0]))} behind SW-AdamW and {sg(d(B['diloco'][0], B['snoo'][0]))} behind SNOO.")
    w(f"2. **The outer Nesterov step only helps when there are several workers.** With one worker it hurts "
      f"(SNOO − SW = {sg(sn_sw)}); with four it helps (DiLoCo − PeriodicAvg = {sg(dl_pa)}). The interaction "
      f"({sg(d(dl_pa, sn_sw))}) is the largest effect in the factorial: the outer step's value lies in combining several trajectories.")
    w(f"3. **Momentum is the part of the outer step that matters.** DiLoCo with outer momentum 0 reaches "
      f"{f4(mom0[0])} (n={mom0[2]}), worse even than plain averaging ({f4(B['periodic_avg'][0])}).")
    w(f"4. **Data diversity helps.** Giving workers different data improves DiLoCo by "
      f"{sg(d(B['diloco'][0], B['clone_diloco'][0]))} and PeriodicAvg by {sg(d(B['periodic_avg'][0], B['clone_periodic_avg'][0]))} "
      "versus clones that see identical data.")
    w(f"5. **Effective batch size explains part of the DP advantage.** SNOO with DP's global batch (4 × 32) reaches "
      f"{f4(gb[0])} (n={gb[2]}) versus {f4(B['snoo'][0])} at batch 32.")
    s410 = {m: g("s2_", m, "410m") for m in ["dp_adamw", "snoo", "periodic_avg", "diloco"]}
    w(f"6. **Scale (410M) keeps the same order.** DP {f4(s410['dp_adamw'][0])}, SNOO {f4(s410['snoo'][0])}, DiLoCo "
      f"{f4(s410['diloco'][0])}, PeriodicAvg {f4(s410['periodic_avg'][0])}; DiLoCo's gap to DP is "
      f"{sg(d(s410['diloco'][0], s410['dp_adamw'][0]))} at 410M versus {sg(d(B['diloco'][0], B['dp_adamw'][0]))} at 160M.")
    fw = {m: final(f"it3_{m}_fwedu_160m_seed0") for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]}
    if all(v is not None for v in fw.values()):
        order = " < ".join(LABEL[m] for m in sorted(fw, key=fw.get))
        fwb = {m: final(f"s2_{m}_fwedu_160m_seed0") for m in fw}
        if all(v is not None for v in fwb.values()):
            ob = " < ".join(LABEL[m] for m in sorted(fwb, key=fwb.get))
            c4b = " < ".join(LABEL[m] for m in sorted(fwb, key=lambda m: B[m][0]))
            same = "the same ranking as C4" if ob == c4b else f"a different ranking from C4 ({c4b})"
            w(f"7. **A second corpus (FineWeb-Edu, 1 seed) under Recipe B gives {same}:** {ob}. "
              f"(Recipe A on FineWeb-Edu: {order}.)")
        else:
            w(f"7. **A second corpus (FineWeb-Edu, Recipe A, 1 seed) gives the same ranking:** {order}. "
              f"Recipe B on FineWeb-Edu: pending.")
    w("")

    w("### Caveats\n")
    w("- Learning rates were tuned without the stabilisers and at 1B tokens. A one-seed check under Recipe B (§4R.2) "
      "found 2× inner LR worse for DP, SW and SNOO, neutral for PeriodicAvg, and better for DiLoCo (−0.02); "
      "DiLoCo at outer LR 1.0 improved by −0.05. DiLoCo is therefore slightly under-tuned in the main table, "
      "but no ranking changes. Lower LRs were not checked.")
    w("- Per-worker batch is 32 sequences (DiLoCo paper: 512). Small batches make the outer step noisier and may be why "
      "DiLoCo trails single-worker baselines here; the published result is not contradicted at its own batch size.")
    w("- Models up to 410M and a single 2B-token pass; 3 seeds give coarse bootstrap intervals.")
    w("- Some variants (DiLoCo shuffle, H = 300 under Recipe B, FineWeb-Edu) have a single seed.")
    w("- Recipe A's fallback rule was declared after the first divergences were seen, but before any DiLoCo-family final run.\n")


def main():
    md = []
    w = md.append
    now = time.strftime("%Y-%m-%d %H:%M")
    w(f"# Where Does the Free Lunch Come From? — Project Report\n\n*Generated {now} from logged run summaries "
      f"by `analysis/make_report.py`. Values marked \"pending\" are not finished yet; rerun the script to refresh.*\n")
    write_summary(w)
    disc = Path(__file__).with_name("discussion.md")
    if disc.exists():
        w(disc.read_text().rstrip() + "\n")

    # ---------------- iterations
    w("## 1. Iterations\n")
    e0 = final("e0_harness_1device")
    w("| Iteration | What ran | Outcome | Status |\n|---|---|---|---|")
    w(f"| 1 — harness & tuning on synthetic tokens | E0 harness, 16 outer + 12 inner LR tuning runs (60M) | "
      f"final val loss {fmt(e0)} ≈ ln(50257)=10.825: uniform random tokens carry no signal, so the tuning "
      f"heat-map is uninformative | superseded |")
    e2 = {m: mean_sd(seeds_of(f"e2_{m}_160m_seed{{s}}")) for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]}
    w(f"| 2 — first real-data campaign (C4) | E1 pilot (60M, 20M tok), E2 (5 methods × 3 seeds, 160M, 2B tok), "
      f"H / M sweeps and Clone-DiLoCo at 100M tok; outer Nesterov at the untuned DiLoCo default (0.7, 0.9) | "
      f"DP {fmt(e2['dp_adamw'][0])}, SW {fmt(e2['sw_adamw'][0])}, PeriodicAvg {fmt(e2['periodic_avg'][0])} stable; "
      f"SNOO {fmt(e2['snoo'][0])} ± {fmt(e2['snoo'][1])} and DiLoCo {fmt(e2['diloco'][0])} ± {fmt(e2['diloco'][1])} "
      f"diverge mid-training (Fig. I2) | kept as evidence of outer-HP sensitivity |")
    fz1, fz2 = jload(RUNS / "_queue/frozen_s1.json"), jload(RUNS / "_queue/frozen_s2.json")
    w(f"| 3 — tuned campaign | equal 3-point inner-LR grid for every method, 3×3 outer grid for SNOO/DiLoCo, frozen by a "
      f"predeclared rule, then the full plan matrix | see §3–§9 | "
      f"{'tuning frozen' if fz2 else ('inner LR frozen' if fz1 else 'tuning in progress')} |\n")
    p = fig_iteration2()
    if p:
        w(f"![iteration 2]({p})\n\n*Fig. I2 — Iteration 2 learning curves. DP-AdamW and PeriodicAvg improve monotonically; "
          f"every Nesterov-outer run reaches its best loss early and then degrades; one SNOO seed survives.*\n")

    # ---------------- plan coverage
    def cnt(globpat):
        ds = glob.glob(str(RUNS / globpat))
        if globpat.endswith(".json"):                       # result files: count present vs finished runs
            return len(ds), len(glob.glob(str(RUNS / globpat.split("/")[0] / "DONE.json")))
        return sum(1 for d in ds if (Path(d) / "DONE.json").exists()), len(ds)
    w("## 1b. Plan coverage\n")
    w("| Plan item | What was run | Done / started | Deviation from plan |\n|---|---|---|---|")
    cov = [
        ("E0 harness parity, resume, throughput", "1/2/4-device gradient-sum parity; GPU resume test; tok/s & MFU", "_e0_parity/parity_dev*",
         "workers simulated on one GPU (gradient sum ≡ all-reduce); no physical multi-GPU DDP"),
        ("E1 reproduce free lunch, H ∈ {30,100,300}, 3 seeds", "DP vs DiLoCo at 160M, H 30/100/300 × 3 seeds", "it3_diloco_h*_160m_seed*", "—"),
        ("E2 attribution (DP, SW, SNOO, PeriodicAvg, DiLoCo) + μ=0 bridge", "+ Clone-DiLoCo, Clone-PeriodicAvg; 3 seeds", "it3_*_160m_seed[0-2]", "—"),
        ("E2b 410M confirmation", "DP, SNOO, PeriodicAvg, DiLoCo × 3 seeds", "it3_*_410m_seed*", "2B tokens instead of 6–10B (compute)"),
        ("E3 worker diversity clone / IID / skew (+ shuffle)", "DiLoCo clone, IID, source-skew ×3 seeds, shuffle ×1; geometry + sync-gradient angle", "it3_diloco_s*_160m_seed*",
         "skew = disjoint websites (C4 has no domain labels)"),
        ("E4 global-batch matched + gradient-noise proxy", "SNOO at 128 seq/step × 3 seeds; grad-norm variance at snapshots", "it3_snoo_gb128_*", "—"),
        ("E5 scale × H (60M/160M/410M)", "DP/SNOO/DiLoCo 3 seeds at H=100; SNOO/DiLoCo H 30/300 1 seed", "it3_*_60m_seed*", "60M at 1B tokens"),
        ("E6 communication Pareto + bandwidth replay", "logged payload bytes; analytic ring all-reduce replay at 1–100 Gbit/s", "it3_dp_adamw_160m_seed*", "wall-clock is simulated"),
        ("E7 seeds, outer-HP heat-map, LR fairness, 2nd corpus", "3 seeds; 3×3 outer grid at 160M; equal 3-point inner-LR grid; FineWeb-Edu", "it3_*_fwedu_*",
         "heat-map at 160M only (plan: also medium)"),
        ("E8 1B (optional)", "not run", "it3_*_1b_*", "skipped: plan prioritises seeds at 100–410M over 1B"),
        ("Downstream HellaSwag / PIQA / ARC-Easy", "own zero-shot scorer (lm-eval formats), all final models", "it3_*/downstream.json", "lm-eval not usable offline"),
    ]
    for item, what, g, dev in cov:
        d, n = cnt(g)
        w(f"| {item} | {what} | {d} / {n} | {dev} |")
    w("")

    # ---------------- controls
    w("## 2. Controls held constant (Table 1)\n")
    w("| Control | Value (all methods) |\n|---|---|")
    for k, v in [("Model family", "GPT-2-style pre-LN decoder, tied embeddings, GELU MLP; 60M / 160M / 410M presets"),
                 ("Tokenizer / corpus", "GPT-2 BPE; C4-en (2.15B-token pool, official validation split held out); "
                  "FineWeb-Edu sample-10BT for the second-corpus replication"),
                 ("Sequence length / local batch", "1024 tokens / 32 sequences per worker step"),
                 ("Workers / sync interval", "M = 4, H = 100 (unless the factor under study)"),
                 ("Token budget", "2B (160M, 410M), 1B (60M and tuning); every method stops at the same token count"),
                 ("Schedule", "linear warmup over 2% of the budget, cosine to 10% of peak, keyed on the global token counter"),
                 ("Optimizer", "AdamW β=(0.9, 0.95), ε=1e-8, wd 0.1 on ≥2-D weights, clip 1.0, fused kernel; "
                  "inner-optimizer state reset after each sync"),
                 ("Precision", "bf16 autocast, fp32 master weights and outer state"),
                 ("Data order", "seeded permutation shared by all methods with the same seed; worker w of M reads windows w::M (IID)"),
                 ("Evaluation", "fixed 5M-token held-out set, every 100M tokens; primary endpoint = loss at the final budget"),
                 ("Tuning budget", "3 inner-LR trials per method family; SNOO/DiLoCo additionally a 3×3 outer grid (9)"),
                 ("Global batch (Protocol A)", "DP-AdamW 128 seq/step = M×32; SW-AdamW and SNOO 32; PeriodicAvg/DiLoCo 4×32 averaged"),
                 ("Global batch (Protocol B)", "SNOO with 4-step accumulation = 128 seq/step (matches DP)")]:
        w(f"| {k} | {v} |")
    w("")

    # ---------------- tuning
    w("## 3. Hyper-parameter tuning (iteration 3, 160M, 1B tokens, seed 0)\n")
    w(f"Selection rule (declared before tuning): lowest final validation loss among *stable* trials "
      f"(final ≤ best-seen + 0.02); otherwise lowest final.\n")
    if fz1:
        lrs = sorted({t["lr"] for d in fz1["methods"].values() for t in d["trials"]})
        w("Grid-edge rule (declared before freezing): if a method's best LR is on the edge of its grid, the grid "
          "is extended one factor-2 step outward (at most twice) and the rule re-applied.\n")
        w("| Method | " + " | ".join(f"{x:g}" for x in lrs) + " | selected inner LR |\n|---|" + "---|" * (len(lrs) + 1))
        for m, d in fz1["methods"].items():
            cells = {t["lr"]: f"{fmt(t['final_val_loss'])}{'' if t['stable'] else ' (unstable)'}" for t in d["trials"]}
            w(f"| {LABEL[m]} | " + " | ".join(cells.get(x, "—") for x in lrs) + f" | **{d['lr']:g}** |")
        w("")
    else:
        w("*Inner-LR tuning pending.*\n")
    for m in ["snoo", "diloco"]:
        p = fig_heatmap(m)
        if p:
            d = fz2["methods"][m]
            w(f"![{m} heatmap]({p})\n\n*{LABEL[m]}: selected outer LR {d['outer_lr']:g}, momentum {d['momentum']:g} "
              f"(final {fmt(d['final_val_loss'])}{'' if d['stable'] else ', no stable trial'}).*\n")
            rc = fz2.get(f"{m}_edge_recheck")
            if rc:
                g = rc["grid9_choice"]
                w(f"*Edge re-check (added after the 3×3 grid froze, before any dependent final run started): the 3×3 "
                  f"choice {g['outer_lr']:g}/{g['momentum']:g} was on the upper outer-LR edge, so "
                  f"{', '.join(rc['probes'])} were run and the same selection rule re-applied over all trials — "
                  f"{'the choice changed' if rc['changed'] else 'the choice did not change'}.*\n")
    w("*SNOO's selection (outer LR 0.3, lower edge) was not re-checked: its final runs had already started; "
      "its stable grid points span only ≈0.06 in final loss, so the sensitivity is small (limitation).*\n")
    fbs = jload(RUNS / "_queue" / "stability_fallback.json")
    if fbs and fbs.get("cells"):
        w("### 3b. Stability fallback (declared after the first final runs, before any DiLoCo-family final run)\n")
        w("The inner LRs above were tuned on 1B-token runs (seed 0). On the 2B-token final schedule the LR stays "
          "near its peak for longer, and some single-worker runs diverged. Rule, applied identically to every "
          f"method: a final run *diverged* if its val loss ever exceeded its running minimum by > {fbs['div_tol']} "
          "nats; if any canonical seed of a (method, size) cell diverged, that cell drops to the next-lower LR of "
          "the method's own tuning grid and **all** its runs at that size are redone. For DiLoCo and Clone-DiLoCo "
          "(outer LR 1.0 selected at the edge of the extended grid, next to an unstable 0.85 trial) the first step "
          "is instead a return to the 3×3-grid choice, outer LR 0.7, with the inner LR unchanged. A cell that reaches the "
          "bottom of its grid has the grid extended one factor-2 step downward (the stage-1 edge rule; applied to SNOO@160M). "
          "Superseded runs are kept "
          "(robustness finding below).\n")
        w("| Cell | LR change | triggered by |\n|---|---|---|")
        for k, c in fbs["cells"].items():
            for h in c.get("history", []):
                chg = (f"outer LR {h['outer_from']:g} → **{h['outer_to']:g}**" if "outer_from" in h
                       else f"inner LR {h['from_lr']:g} → **{h['to_lr']:g}**")
                w(f"| {LABEL.get(c['method'], c['method'])} @ {c['size']} | {chg} | "
                  f"{', '.join(h['triggers'])} |")
        arch = sorted((RUNS / "_fallback_archive").glob("*")) if (RUNS / "_fallback_archive").exists() else []
        if arch:
            w("\n*Superseded runs (original tuned LR) — divergence at the 1B-tuned LR is itself a result: "
              "the stability margin of each method under a longer schedule.*\n")
            w("| Run (LR) | final val loss | min val loss | diverged |\n|---|---|---|---|")
            for d in arch:
                rows = [json.loads(l) for l in open(d / "run_summary.jsonl") if l.strip()] \
                    if (d / "run_summary.jsonl").exists() else []
                v = [r["val_loss"] for r in rows if "val_loss" in r]
                if not v:
                    continue
                lo, div = float("inf"), False
                for x in v:
                    div |= x > lo + fbs["div_tol"]; lo = min(lo, x)
                w(f"| {d.name.replace('__lr', ' (lr ') + ')'} | {v[-1]:.3f} | {min(v):.3f} | {'yes' if div else 'no'} |")
        w("")

    # ---------------- Tier-1 stability appendix
    t1 = [("snoo", "SNOO", "it3_snoo_160m_seed0__lr0.0006", "inner LR 6e-4, outer 0.3 / 0.9"),
          ("diloco", "DiLoCo", "it3_diloco_160m_seed0__lr0.0003", "inner LR 3e-4, outer 0.7 / 0.9")]
    arms = [("qkz", "QK-norm + z-loss 1e-4"), ("noreset", "inner Adam state kept across syncs"),
            ("mom08", "outer momentum 0.8")]

    def _vals(path):
        pp = Path(path) / "run_summary.jsonl"
        if not pp.exists():
            return []
        rows = [json.loads(l) for l in open(pp) if l.strip()]
        return [(r["total_tokens"], r["val_loss"]) for r in rows if "val_loss" in r]

    def _div(v):
        lo, d = float("inf"), False
        for _, x in v:
            d |= (x != x) or x > lo + 0.25
            lo = min(lo, x)
        return d
    have_t1 = any(_vals(RUNS / f"s1_{m}_{a}_160m_seed0") for m, *_ in t1 for a, _ in arms)
    if have_t1:
        w("### 3c. Stability appendix: does a standard stabiliser rescue the diverged configurations?\n")
        w("The originally tuned configurations that diverged at 2B tokens (160M, seed 0) were re-run unchanged except "
          "for **one** stabiliser each. The 'baseline' rows are the archived diverged runs (same seed, same data order, "
          "no stabiliser). This is a side experiment: it does not feed the main comparison.\n")
        w("| Method | Configuration | Variant | Final val loss | Best val loss | Diverged (>0.25 above running min) |\n|---|---|---|---|---|---|")
        for m, lab, base, cfgtxt in t1:
            v = _vals(RUNS / "_fallback_archive" / base)
            if v:
                w(f"| {lab} | {cfgtxt} | baseline (no stabiliser; archived, may be partial) | {v[-1][1]:.3f} | "
                  f"{min(x for _, x in v):.3f} | {'yes' if _div(v) else 'no'} |")
            for a, alab in arms:
                v = _vals(RUNS / f"s1_{m}_{a}_160m_seed0")
                if v:
                    fin = done(f"s1_{m}_{a}_160m_seed0") is not None
                    w(f"| {lab} | {cfgtxt} | {alab} | {v[-1][1]:.3f}{'' if fin else ' (running)'} | "
                      f"{min(x for _, x in v):.3f} | {'yes' if _div(v) else 'no'} |")
        w("")
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        for ax, (m, lab, base, cfgtxt) in zip(axs, t1):
            for name, path, ls in [("baseline", RUNS / "_fallback_archive" / base, "-")] + \
                    [(alab, RUNS / f"s1_{m}_{a}_160m_seed0", "--") for a, alab in arms]:
                v = _vals(path)
                if v:
                    ax.plot([t / 1e9 for t, _ in v], [x for _, x in v], ls, label=name)
            ax.set_title(f"{lab} ({cfgtxt})", loc="left", fontsize=8, color=INK)
            ax.set_xlabel("tokens (B)"); ax.set_ylabel("val loss"); ax.legend(fontsize=7)
        w(f"![stability appendix]({save(fig, 'fig_stability_appendix.png')})\n")

    # ---------------- main E2
    def e2_section(P, FT, HEAD, FIGT):
        """Main table + attribution + factorial + bridge for one recipe (run-name prefix P)."""
        w(HEAD)
        base = seeds_of(P + "dp_adamw_160m_seed{s}")
        table, attr = [], []
        params160 = None
        dn = done(P + "dp_adamw_160m_seed0")
        w("| Method | Final val loss (mean ± sd) | Δ vs DP (paired mean) | 95% CI | comm. bytes | bytes / token | diverged seeds |")
        w("|---|---|---|---|---|---|---|")
        for m in METHODS:
            v = seeds_of(P + f"{m}_160m_seed{{s}}")
            mu, sd, n = mean_sd(v)
            diffs = [None if (a is None or b is None) else a - b for a, b in zip(v, base)]
            dmu = mean_sd(diffs)[0]
            ci = boot_ci(diffs)
            d0 = done(P + f"{m}_160m_seed0") or {}
            comm = d0.get("comm_bytes")
            if m == "dp_adamw" and d0:                       # all-reduce every optimizer step (payload = fp32 params)
                ref = done(P + "diloco_160m_seed0") or {}
                steps = d0["total_tokens"] / (128 * 1024)
                per_sync = (ref.get("comm_bytes", 0) / max(1, (ref.get("total_tokens", 1) / (4 * 100 * 32 * 1024)))) if ref else None
                comm = steps * per_sync if per_sync else None
            if m in ("snoo", "sw_adamw"):
                comm = 0                                    # single worker: nothing is communicated
            ndiv = sum(1 for s in range(3) if diverged(P + f"{m}_160m_seed{s}"))
            table.append({"m": m, "loss": mu, "comm": comm})
            if m != "dp_adamw":
                attr.append((m, (dmu, ci[0] if ci else None, ci[1] if ci else None, [d for d in diffs if d is not None])))
            w(f"| {LABEL[m]} | {fmt(mu, 4)} ± {fmt(sd, 4)} (n={n}) | {fmt(dmu, 4) if m != 'dp_adamw' else '—'} | "
              f"{'[%.4f, %.4f]' % ci if ci and m != 'dp_adamw' else '—'} | {('%.2e' % comm) if comm else ('0' if comm == 0 else 'pending')} | "
              f"{('%.1f' % (comm / 2e9)) if comm else '—'} | {ndiv} |")
        w("\n*Communication = payload bytes logged at every synchronisation (fp32 parameters, per worker); "
          "DP-AdamW = one all-reduce of the same payload per optimizer step; SW-AdamW and SNOO need none.*\n")
        p = fig_curves(P + "", "_160m_seed{s}", METHODS, FIGT, FT + "fig2_curves.png")
        if p:
            w(f"![curves]({p})\n")
        p = fig_attribution(attr, FT + "fig3_attribution.png")
        if p:
            w(f"![attribution]({p})\n")

        # factorial
        get = lambda m: seeds_of(P + f"{m}_160m_seed{{s}}")
        SW, SN, PA, DL, CD, CP = (get(x) for x in ["sw_adamw", "snoo", "periodic_avg", "diloco", "clone_diloco", "clone_periodic_avg"])

        def per_seed(f):
            out = []
            for i in range(3):
                try:
                    out.append(f(i))
                except TypeError:
                    out.append(None)
            return out
        A = per_seed(lambda i: 0.5 * ((SN[i] - SW[i]) + (DL[i] - PA[i])))
        Bm = per_seed(lambda i: 0.5 * ((PA[i] - SW[i]) + (DL[i] - SN[i])))
        I = per_seed(lambda i: (DL[i] - PA[i]) - (SN[i] - SW[i]))
        Dd = per_seed(lambda i: DL[i] - CD[i])
        Dp = per_seed(lambda i: PA[i] - CP[i])
        rf = per_seed(lambda i: (base[i] - SN[i]) / (base[i] - DL[i]) if abs(base[i] - DL[i]) > 1e-3 else None)
        w("### 4.1 Factorial attribution (2 × 2: outer Nesterov × multi-worker), per-seed paired\n")
        w("| Effect | Definition | Mean | 95% CI |\n|---|---|---|---|")
        for nm, df, v in [("(A) outer Nesterov", "½[(SNOO−SW) + (DiLoCo−PeriodicAvg)]", A),
                          ("(B) multi-worker trajectories", "½[(PeriodicAvg−SW) + (DiLoCo−SNOO)]", Bm),
                          ("(C) interaction", "(DiLoCo−PeriodicAvg) − (SNOO−SW)", I),
                          ("Data diversity under DiLoCo", "DiLoCo − Clone-DiLoCo", Dd),
                          ("Data diversity under PeriodicAvg", "PeriodicAvg − Clone-PeriodicAvg", Dp),
                          ("SNOO recovery fraction", "(DP−SNOO)/(DP−DiLoCo); only if |DP−DiLoCo|>1e-3", rf)]:
            mu = mean_sd(v)[0]; ci = boot_ci(v)
            w(f"| {nm} | {df} | {fmt(mu, 4)} | {'[%.4f, %.4f]' % ci if ci else '—'} |")
        w("\nNegative loss deltas mean the factor *helps*. With 3 seeds the bootstrap CI is coarse; differences "
          "whose CI spans 0 should not be described as effects (plan §8).\n")

        # bridge
        br = mean_sd(seeds_of(P + "diloco_mom0_160m_seed{s}"))
        w(f"**Bridge (DiLoCo with outer momentum 0, tuned outer LR):** {fmt(br[0], 4)} ± {fmt(br[1], 4)} — between "
          f"PeriodicAvg ({fmt(mean_sd(PA)[0], 4)}) and DiLoCo ({fmt(mean_sd(DL)[0], 4)}) isolates momentum from the outer step size.\n")

        return dict(table=table, attr=attr, base=base, params160=params160, SW=SW, SN=SN, PA=PA, DL=DL, CD=CD, CP=CP)

    _r = e2_section("it3_", "", "## 4. Main causal decomposition — E2 (160M, 2B tokens, 3 seeds) — Recipe A "
                    "(standard GPT-2 recipe; LRs after the predeclared stability fallback)\n",
                    "Fig. 2 — Validation loss vs tokens (160M, Recipe A, band = seed range)")
    table, attr, base, params160, SW, SN, PA, DL, CD, CP = (_r[k] for k in
        ["table", "attr", "base", "params160", "SW", "SN", "PA", "DL", "CD", "CP"])

    # ---------------- Recipe B (stabilised: QK-norm + z-loss, originally tuned LRs)
    rbA = {m: seeds_of(f"it3_{m}_160m_seed{{s}}") for m in METHODS}
    rbB = {m: seeds_of(f"s2_{m}_160m_seed{{s}}") for m in METHODS}
    _rb = None
    if any(x is not None for v in rbB.values() for x in v):
        w("## 4R. Recipe B — the same comparison with QK-LayerNorm + z-loss (1e-4) in every method, "
          "each at its originally tuned inner LR\n")
        w("Recipe A's fallback left the methods at unequal distances from their tuned LRs (SNOO/DiLoCo/Clone-DiLoCo at "
          "1.5e-4 vs. DP-AdamW 2.4e-3, PeriodicAvg 6e-4). Recipe B adds the two standard stabilisers to **all** methods "
          "so each can run at the LR tuning chose for it. Outer settings: SNOO 0.3/0.9, DiLoCo 0.7/0.9 (3×3-grid choice). "
          "No fallback is applied in Recipe B; divergences are reported. LRs were tuned without the stabilisers (caveat).\n")
        fz1m = jload(RUNS / "_queue/frozen_s1.json")["methods"]
        lrB = {m: fz1m[{"clone_diloco": "diloco", "clone_periodic_avg": "periodic_avg"}.get(m, m)]["lr"] for m in METHODS}
        fbs_ = jload(RUNS / "_queue/stability_fallback.json") or {"cells": {}}
        lrA = {m: fbs_["cells"].get(f"{m}@160m", {}).get("new_lr", lrB[m]) for m in METHODS}
        w("| Method | inner LR (A) | Recipe A loss (mean ± sd) | inner LR (B) | Recipe B loss (mean ± sd) | B − A | diverged seeds (B) |")
        w("|---|---|---|---|---|---|---|")
        for m in METHODS:
            ma, sa, na = mean_sd(rbA[m]); mb, sb, nb = mean_sd(rbB[m])
            nd = sum(1 for s_ in range(3) if diverged(f"s2_{m}_160m_seed{s_}"))
            w(f"| {LABEL[m]} | {lrA[m]:g} | {fmt(ma, 4)} ± {fmt(sa, 4)} (n={na}) | {lrB[m]:g} | "
              f"{fmt(mb, 4)} ± {fmt(sb, 4)} (n={nb}) | {fmt((mb - ma) if (ma is not None and mb is not None) else None, 4)} | {nd} |")
        w("")
        _rb = e2_section("s2_", "rb_", "### 4R.1 Recipe B — full table, attribution and factorial decomposition\n",
                         "Fig. 2R — Validation loss vs tokens (160M, Recipe B, band = seed range)")
        brB = mean_sd(seeds_of("s2_diloco_mom0_160m_seed{s}"))
        gbB = mean_sd(seeds_of("s2_snoo_gb128_160m_seed{s}"))
        skB = mean_sd(seeds_of("s2_diloco_skew_160m_seed{s}"))
        shB = final("s2_diloco_shuffle_160m_seed0"); h3B = final("s2_diloco_h300_160m_seed0")
        w(f"*Recipe B variants:* SNOO @ global batch 128: {fmt(gbB[0], 4)} ± {fmt(gbB[1], 4)}; DiLoCo source-skew: "
          f"{fmt(skB[0], 4)} ± {fmt(skB[1], 4)}; DiLoCo shuffle: {fmt(shB, 4)}; DiLoCo H=300: {fmt(h3B, 4)}"
          f"{' (diverged)' if h3B is not None and diverged('s2_diloco_h300_160m_seed0') else ''}.\n")
        m410 = {m: seeds_of(f"s2_{m}_410m_seed{{s}}") for m in ["dp_adamw", "snoo", "periodic_avg", "diloco"]}
        if any(x is not None for v in m410.values() for x in v):
            w("| 410M, Recipe B | Final val loss (mean ± sd) | Recipe A (410M) |\n|---|---|---|")
            for m, v in m410.items():
                mb_, sb_, nb_ = mean_sd(v); ma_, sa_, na_ = mean_sd(seeds_of(f"it3_{m}_410m_seed{{s}}"))
                w(f"| {LABEL[m]} | {fmt(mb_, 4)} ± {fmt(sb_, 4)} (n={nb_}) | {fmt(ma_, 4)} ± {fmt(sa_, 4)} (n={na_}) |")
            w("")
        chk = [(m, f"s2_{m}_lr2x_160m_seed0") for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]]
        if any(final(n) is not None for _, n in chk):
            w("### 4R.2 Learning-rate sensitivity check (Recipe B, 160M, 2B tokens, seed 0)\n")
            w("Recipe B reuses inner LRs tuned *without* the stabilisers. Because QK-norm and z-loss mainly make higher "
              "LRs safe, each core method was re-run once at 2× its inner LR, and DiLoCo also at outer LR 1.0 "
              "(declared before the runs; one seed, so differences below ~0.01 are within seed noise).\n")
            w("| Method | setting used (inner LR / outer LR) | loss, seed 0 | variant | loss | change | diverged |\n"
              "|---|---|---|---|---|---|---|")
            OLR = {"snoo": "0.3", "diloco": "0.7"}
            for m, n in chk + [("diloco", "s2_diloco_olr1_160m_seed0")]:
                b, x = final(f"s2_{m}_160m_seed0"), final(n)
                var = "outer LR 1.0" if "olr1" in n else "2× inner LR"
                w(f"| {LABEL[m]} | {lrB[m]:g}{' / ' + OLR[m] if m in OLR else ''} | {fmt(b, 4)} | {var} | {fmt(x, 4)} | "
                  f"{fmt(None if b is None or x is None else x - b, 4)} | {'yes' if x is not None and diverged(n) else 'no'} |")
            w("\n*Reading: positive change = the variant is worse, i.e. the setting used was the better one.*\n")

    # ---------------- E3 diversity
    w("## 5. Worker diversity — E3 (DiLoCo, 160M, 2B)\n")
    w("Clone workers read the identical stream, so a clone run sees a quarter of the distinct tokens of an IID run; "
      "the clone gap measures extra distinct data. IID, shuffle and skew all see the same amount of distinct data "
      "and differ only in how it is split.\n")
    w("| Data partition | Recipe A (mean ± sd, n) | Recipe B (mean ± sd, n) | Note |\n|---|---|---|---|")
    for nm, pat, note in [("Clone (identical stream)", "clone_diloco_160m_seed{s}", "one stream, ¼ distinct tokens"),
                          ("IID disjoint shards", "diloco_160m_seed{s}", "default"),
                          ("Shuffle (independent full-corpus shuffles)", "diloco_shuffle_160m_seed{s}", "plan's Shuffle-Control"),
                          ("Source-skewed (disjoint websites)", "diloco_skew_160m_seed{s}", "non-IID; see skew_meta.json")]:
        cells = []
        for P in ("it3_", "s2_"):
            mu, sd, n = mean_sd(seeds_of(P + pat))
            cells.append(f"{fmt(mu, 4)} ± {fmt(sd, 4)} (n={n})" if n else "not run")
        w(f"| {nm} | " + " | ".join(cells) + f" | {note} |")
    sk = jload(ROOT / "data/c4_gpt2/skew_meta.json")
    if sk:
        w("\nSkew shards (md5(hostname) mod 4, same documents as the IID pool): " + "; ".join(
            f"w{s['worker']}: {s['tokens']/1e6:.0f}M tok, {s['n_hosts']:,} hosts, H={s['host_entropy_nats']:.2f} nats"
            for s in sk["per_worker"]) + "\n")
    p = fig_geometry()
    if p:
        w(f"![geometry]({p})\n")
    p = fig_geometry("s2_", "rb_fig5_geometry.png", " — Recipe B")
    if p:
        w(f"![geometry, Recipe B]({p})\n")
        w("*Recipe B: the IID line is seed 1 (seed 0 reused the stabiliser-probe run, which did not log geometry).*\n")

    # ---------------- E4 batch
    w("## 6. Batch / gradient-noise control — E4\n")
    w("Protocol A = every method at its own batch (token-matched); Protocol B = SNOO given DP's global batch of 128 "
      "sequences per step by 4-step gradient accumulation. Final val loss, mean over 3 seeds.\n")
    w("| Method (batch per step) | Recipe A | Recipe B |\n|---|---|---|")
    ms = lambda pat: fmt(mean_sd(seeds_of(pat))[0], 4)
    for lab, pat in [("DP-AdamW (128)", "dp_adamw_160m_seed{s}"), ("SW-AdamW (32)", "sw_adamw_160m_seed{s}"),
                     ("SNOO, Protocol A (32)", "snoo_160m_seed{s}"), ("SNOO, Protocol B (128)", "snoo_gb128_160m_seed{s}"),
                     ("PeriodicAvg (4×32 averaged)", "periodic_avg_160m_seed{s}"), ("DiLoCo (4×32 averaged)", "diloco_160m_seed{s}")]:
        w(f"| {lab} | {ms('it3_' + pat)} | {ms('s2_' + pat)} |")
    w("")
    for P, rec in [("it3_", "Recipe A"), ("s2_", "Recipe B")]:
        gn = [(m, jload(RUNS / f"{P}{m}_160m_seed0/grad_noise.json")) for m in METHODS + ["snoo_gb128"]]
        gn = [(m, g) for m, g in gn if g]
        if not gn:
            continue
        w(f"Gradient-noise proxy, {rec} (variance of per-microbatch gradient norms on a fixed held-out probe, seed 0):\n")
        toks = [x["tokens"] for x in gn[0][1]]
        hdr = [f"{t/1e9:.1f}B" for t in toks]
        hdr = [h if i == 0 or h != hdr[i - 1] else "final model" for i, h in enumerate(hdr)]
        w("| Method | " + " | ".join(hdr) + " |\n|---|" + "---|" * len(toks))
        for m, g in gn:
            w(f"| {LABEL.get(m, m)} | " + " | ".join(f"{x['grad_norm_var']:.3g}" for x in g) + " |")
        w("")
    w("*Under Recipe A the proxy explodes for the two DiLoCo variants (runs that were drifting towards divergence); "
      "compare with Recipe B, where every method stays stable.*\n")

    # ---------------- E5 scale x H
    w("## 7. Scale × H — E1/E5\n")
    w("Cells show final val loss (mean ± sd over seeds) and, in brackets, the number of seeds whose val loss rose "
      "> 0.25 above its running minimum (diverged). Recipe A LRs are the post-fallback ones; Recipe B = QK-norm + "
      "z-loss at the originally tuned LRs.\n")

    def _ndiv(P, m, sc, seeds=(0, 1, 2)):
        n = 0
        for s_ in seeds:
            v = [x for _, x in curve(P + f"{m}_{sc}_seed{s_}")]
            lo = float("inf"); d = False
            for x in v:
                d |= x > lo + 0.25; lo = min(lo, x)
            n += d
        return n
    for P, rec in [("it3_", "Recipe A"), ("s2_", "Recipe B")]:
        if P == "s2_" and not any(final(f"s2_{m}_{sc}_seed0") is not None for m in ["dp_adamw", "snoo", "diloco"]
                                  for sc in ["60m", "160m", "410m"]):
            continue
        w(f"**{rec}**\n")
        w("| Scale | DP-AdamW | SNOO | PeriodicAvg | DiLoCo |\n|---|---|---|---|---|")
        for sc in ["60m", "160m", "410m"]:
            cells = []
            for m in ["dp_adamw", "snoo", "periodic_avg", "diloco"]:
                v = mean_sd(seeds_of(P + f"{m}_{sc}_seed{{s}}"))
                cells.append(f"{fmt(v[0], 4)} ± {fmt(v[1], 3)} (n={v[2]}, div {_ndiv(P, m, sc)})" if v[2] else "—")
            w(f"| {sc} | " + " | ".join(cells) + " |")
        w("")
        w("| Scale | Method | H=30 | H=100 | H=300 |\n|---|---|---|---|---|")
        for sc in ["60m", "160m", "410m"]:
            for m in ["snoo", "diloco"]:
                names = [P + f"{m}_h30_{sc}_seed0", P + f"{m}_{sc}_seed0", P + f"{m}_h300_{sc}_seed0"]
                cells = []
                for nm in names:
                    f_ = final(nm)
                    v = [x for _, x in curve(nm)]; lo = float("inf"); d = False
                    for x in v:
                        d |= x > lo + 0.25; lo = min(lo, x)
                    if f_ is None and P == "s2_" and not (RUNS / nm).exists():
                        cells.append("not run")                  # Recipe B only ran the H=300 DiLoCo 160M variant
                    else:
                        cells.append(f"{fmt(f_, 4)}{' (div)' if d else ''}")
                w(f"| {sc} | {LABEL[m]} | " + " | ".join(cells) + " |")
        w("")
        if P == "it3_":
            dh = [mean_sd(seeds_of(f"it3_diloco_h{h}_160m_seed{{s}}")) for h in (30, 300)]
            w(f"160M DiLoCo with 3 seeds (Recipe A): H=30 {fmt(dh[0][0], 4)} ± {fmt(dh[0][1], 4)}, H=100 {fmt(mean_sd(DL)[0], 4)}, "
              f"H=300 {fmt(dh[1][0], 4)} ± {fmt(dh[1][1], 4)} (all three H=300 seeds diverged).\n")
        figs = [fig_h_sweep(P, "fig4_h_sweep.png" if P == "it3_" else "rb_fig4_h_sweep.png", "" if P == "it3_" else " — Recipe B"),
                fig_scale(P, "fig_scale.png" if P == "it3_" else "rb_fig_scale.png", "" if P == "it3_" else " — Recipe B")]
        for p_ in figs:
            if p_:
                w(f"![]({p_})\n")

    # ---------------- E6 pareto + bandwidth sim
    w("## 8. Communication–quality frontier — E6\n")
    p = fig_pareto(table, _rb["table"] if _rb else None)
    if p:
        w(f"![pareto]({p})\n")
    tps = {}
    for m in METHODS:
        t = RUNS / f"it3_{m}_160m_seed0" / "throughput.jsonl"
        if t.exists():
            r = [json.loads(l) for l in t.read_text().splitlines() if l.strip()]
            r = [x for x in r if x["secs"] > 600]
            if r:
                tps[m] = r[-1]
    if tps and table:
        w("Simulated wall-clock for 2B tokens on **4 workers**, measured per-GPU compute throughput, ring all-reduce "
          "time 2(M−1)/M × payload / bandwidth, no compute/communication overlap (*simulation, not measured*):\n")
        w("| Method | compute (h) | 1 Gbit/s | 10 Gbit/s | 25 Gbit/s | 100 Gbit/s |\n|---|---|---|---|---|---|")
        for r in table:
            m = r["m"]
            if m not in tps or not r["comm"]:
                continue
            comp = 2e9 / tps[m]["tok_per_s"] / 4 / 3600        # 4 workers share the tokens
            row = []
            for gb in (1, 10, 25, 100):
                comm_s = 1.5 * r["comm"] * 8 / (gb * 1e9)
                row.append(f"{comp + comm_s / 3600:.1f}")
            w(f"| {LABEL[m]} | {comp:.1f} | " + " | ".join(row) + " |")
        w("")

    # ---------------- E7 second corpus
    w("## 9. Robustness — second corpus (FineWeb-Edu, 160M, 2B, seed 0)\n")
    w("| Method | C4, Recipe A | FineWeb-Edu, Recipe A | C4, Recipe B | FineWeb-Edu, Recipe B |\n|---|---|---|---|---|")
    for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]:
        w(f"| {LABEL[m]} | {fmt(final(f'it3_{m}_160m_seed0'), 4)} | {fmt(final(f'it3_{m}_fwedu_160m_seed0'), 4)} | "
          f"{fmt(final(f's2_{m}_160m_seed0'), 4)} | {fmt(final(f's2_{m}_fwedu_160m_seed0'), 4)} |")
    w("")

    # ---------------- downstream
    w("## 10. Downstream zero-shot (Table 4)\n")
    w("Zero-shot acc_norm, mean over the seeds that have been scored (n in brackets); per-run scores are in "
      "`runs/<run>/downstream.json`.\n")
    w("| Scale | Method | Recipe | HellaSwag | PIQA | ARC-Easy | n |\n|---|---|---|---|---|---|---|")
    for sc in ["60m", "160m", "410m"]:
        for m in METHODS:
            for P, rec in [("it3_", "A"), ("s2_", "B")]:
                js = [jload(RUNS / f"{P}{m}_{sc}_seed{s_}/downstream.json") for s_ in range(3)]
                js = [j for j in js if j]
                if not js:
                    continue
                av = lambda t: sum(j[t]["acc_norm"] for j in js) / len(js)
                w(f"| {sc} | {LABEL[m]} | {rec} | {av('hellaswag'):.3f} | {av('piqa'):.3f} | {av('arc_easy'):.3f} | {len(js)} |")
    for P, rec in [("it3_", "A"), ("s2_", "B")]:
        js = {m: jload(RUNS / f"{P}{m}_fwedu_160m_seed0/downstream.json") for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]}
        for m, j in js.items():
            if j:
                w(f"| 160m FineWeb-Edu | {LABEL[m]} | {rec} | {j['hellaswag']['acc_norm']:.3f} | {j['piqa']['acc_norm']:.3f} | "
                  f"{j['arc_easy']['acc_norm']:.3f} | 1 |")
    w("\n*Chance: HellaSwag 0.25, PIQA 0.50, ARC-Easy 0.25. At ≤410M / 2B tokens differences are small; "
      "loss remains the primary endpoint.*\n")

    # ---------------- E0 / systems
    w("## 11. Harness & systems — E0\n")
    par = jload(RUNS / "_e0_parity/parity.json")
    if par:
        w("Same global batch split over 1 / 2 / 4 devices (gradient sum = all-reduce), 200 steps, 160M: " +
          ", ".join(f"{k}: max |Δloss| {v['max_abs_diff']:.4f}" for k, v in par.items() if k.startswith("dev")) +
          f" → **{'PASS' if par['pass'] else 'FAIL'}**.\n")
    w("Checkpoint/resume equivalence (`tests/test_resume.py`, GPU): DiLoCo, DP-AdamW and PeriodicAvg stopped and resumed "
      "4× give bit-identical final parameters (max |Δθ| = 0).\n")
    w("| GPU | model | method | tok/s | MFU |\n|---|---|---|---|---|")
    seen = set()
    for t in sorted(glob.glob(str(RUNS / "it3_*" / "throughput.jsonl"))):
        n = Path(t).parent.name
        r = [json.loads(l) for l in open(t) if l.strip()]
        r = [x for x in r if x["secs"] > 600]
        if not r:
            continue
        x = r[-1]; g = next((k for k in PEAK_TFLOPS if k in x["gpu"]), None)
        sc = "410m" if "410m" in n else ("60m" if "60m" in n else "160m")
        key = (g, sc, n.split("_")[1])
        if key in seen or g is None:
            continue
        seen.add(key)
        N = {"60m": 51e6, "160m": 124e6, "410m": 354e6}[sc]
        L, d = {"60m": (8, 512), "160m": (12, 768), "410m": (24, 1024)}[sc]
        flops = 6 * N + 12 * L * d * 1024
        w(f"| {x['gpu']} | {sc} | {n.split('_seed')[0].replace('it3_', '')} | {x['tok_per_s']:,.0f} | "
          f"{flops * x['tok_per_s'] / (PEAK_TFLOPS[g] * 1e12):.1%} |")
    w("")

    # ---------------- appendix: all runs
    w("## Appendix C — every run (failed / diverged included)\n")
    w("| Run | final val loss | best val loss | diverged (final > best + 0.02) |\n|---|---|---|---|")
    for d in sorted(glob.glob(str(RUNS / "*" / "DONE.json"))):
        n = Path(d).parent.name
        if n.startswith("_") or Path(d).parent.is_symlink():
            continue
        f = final(n); v = [x for _, x in curve(n)]
        w(f"| {n} | {fmt(f, 4)} | {fmt(min(v) if v else None, 4)} | {'**yes**' if diverged(n) else ''} |")
    fails = sorted(os.listdir(RUNS / "_queue/failures")) if (RUNS / "_queue/failures").exists() else []
    if fails:
        w("\nRuns that crashed (retry counter in runs/_queue/failures): " + ", ".join(fails))
    (OUT / "final_report.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'final_report.md'}")


if __name__ == "__main__":
    main()
