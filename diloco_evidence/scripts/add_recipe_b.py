"""
Recipe B — stabilised campaign (declared 2026-11-15 14:40).

Motivation. Under the standard GPT-2 recipe (Recipe A) the 1B-tuned learning rates were unstable on the
2B schedule for the small-batch / two-loop methods; the predeclared fallback then ran SNOO, DiLoCo and
Clone-DiLoCo at 1.5e-4 while DP-AdamW (2.4e-3) and PeriodicAvg (6e-4) kept their tuned LRs. The Tier-1
probe showed QK-LayerNorm + z-loss (1e-4) removes the instability at the tuned LR. Recipe B therefore
re-runs the main comparison with QK-norm + z-loss applied to EVERY method, each at its ORIGINALLY tuned
inner LR (frozen_s1) — i.e. the controlled comparison the plan intended, with a recipe that lets all
methods use the LR that tuning chose for them.

Fixed choices (declared here, not tuned post hoc):
  * outer settings: SNOO 0.3/0.9 (stage-2 choice); DiLoCo & Clone-DiLoCo 0.7/0.9 — the 3x3-grid choice.
    The extended-grid pick 1.0 sat on the grid edge next to an unstable trial and diverged in Recipe A.
  * no stability fallback for Recipe B: a divergence is reported as-is.
  * inner LRs were tuned WITHOUT the stabilisers; QK-norm/z-loss shift LR optima only slightly
    (Wortsman et al. 2023), and we accept that caveat rather than re-tune.
  * micro_batch_size=16 at 160M (memory only; identical math).
Priority: core seed 0 first, then seeds 1-2, then attribution variants, then 410M (dropped if time runs out).
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "runs" / "_queue"
MAN, LOCK = Q / "manifest.json", Q / "manifest_edit.lock"

fz1 = json.loads((Q / "frozen_s1.json").read_text())["methods"]
LR = {m: fz1[m]["lr"] for m in fz1}
LR["clone_diloco"], LR["clone_periodic_avg"] = LR["diloco"], LR["periodic_avg"]
OUTER = {"snoo": (0.3, 0.9), "diloco": (0.7, 0.9), "clone_diloco": (0.7, 0.9)}
TWO_LOOP = {"snoo", "periodic_avg", "diloco", "clone_diloco", "clone_periodic_avg"}
CORE = ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco", "clone_diloco", "clone_periodic_avg"]
STAB = ["model.qk_norm=true", "model.z_loss=0.0001"]


def entry(name, m, seed, size, prio, extra=(), reuse=None):
    cfg = {"160m": "configs/it3_160m.yaml", "410m": "configs/it3_410m.yaml", "60m": "configs/it3_60m.yaml"}[size]
    ov = [f"run_name={name}", f"distribution.method={m}", f"runtime.seed={seed}",
          f"inner_optimizer.lr={LR[m]:g}", *STAB]
    if m in OUTER:
        ov += [f"outer_optimizer.outer_lr={OUTER[m][0]}", f"outer_optimizer.momentum={OUTER[m][1]}"]
    if size == "160m":
        ov.append("distribution.micro_batch_size=16")
    ov += list(extra)
    e = {"stage": 3, "exp": f"RB-{size}", "name": name, "config": cfg, "tokens": 1_000_000_000 if size == "60m" else 2_000_000_000, "model": size,
         "priority": prio, "kind": "train",
         "args": ["--override", *ov] + (["--log_geometry"] if m in TWO_LOOP and size == "160m" else [])}
    if reuse:
        e["reuse"] = reuse
    return e


runs = []
for s in (0, 1, 2):
    for m in CORE:
        reuse = "s1_diloco_qkz_160m_seed0" if (m, s) == ("diloco", 0) else None   # identical configuration
        runs.append(entry(f"s2_{m}_160m_seed{s}", m, s, "160m", 20 if s == 0 else 21, reuse=reuse))
for s in (0, 1, 2):
    runs.append(entry(f"s2_diloco_mom0_160m_seed{s}", "diloco", s, "160m", 22, ["outer_optimizer.momentum=0.0"]))
    runs.append(entry(f"s2_snoo_gb128_160m_seed{s}", "snoo", s, "160m", 22, ["distribution.grad_accumulation=4"]))
    runs.append(entry(f"s2_diloco_skew_160m_seed{s}", "diloco", s, "160m", 22, ["data.shard_mode=skew"]))
runs.append(entry("s2_diloco_shuffle_160m_seed0", "diloco", 0, "160m", 22, ["data.shard_mode=shuffle"]))
runs.append(entry("s2_diloco_h300_160m_seed0", "diloco", 0, "160m", 22, ["distribution.H_inner_steps=300"]))
for s in (0, 1, 2):
    for m in ["dp_adamw", "snoo", "periodic_avg", "diloco"]:
        runs.append(entry(f"s2_{m}_410m_seed{s}", m, s, "410m", 23))
# 60M (plan E5 scale-down): under Recipe A every SNOO/DiLoCo seed diverged even at the fallback LRs (cheap: ~1 GPU-h each)
for s in (0, 1, 2):
    for m in ["dp_adamw", "snoo", "diloco"]:
        runs.append(entry(f"s2_{m}_60m_seed{s}", m, s, "60m", 22))
for h in (30, 300):
    for m in ["snoo", "diloco"]:
        runs.append(entry(f"s2_{m}_h{h}_60m_seed0", m, 0, "60m", 22, [f"distribution.H_inner_steps={h}"]))

for _ in range(60):
    try:
        os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); break
    except FileExistsError:
        time.sleep(5)
else:
    sys.exit("could not take manifest lock")
try:
    man = json.loads(MAN.read_text())
    have = {r["name"] for r in man}
    new = [r for r in runs if r["name"] not in have]
    for r in man:                                   # stage-4 analysis must also cover Recipe B runs
        if r.get("kind") == "script":
            r["cmd"] = [c.replace("@runs:it3_*|e2_*:", "@runs:it3_*|e2_*|s2_*:")
                         .replace("@runs:it3_*_160m_seed*", "@runs:it3_*_160m_seed*|s2_*_160m_seed*") for c in r["cmd"]]
    i = next((k for k, r in enumerate(man) if r["stage"] >= 4), len(man))
    out = man[:i] + new + man[i:]
    tmp = MAN.with_suffix(".rb.tmp"); tmp.write_text(json.dumps(out, indent=2)); tmp.replace(MAN)
    gpu_h = sum(r["tokens"] / {"160m": 130_000, "410m": 50_000, "60m": 300_000}[r["model"]] / 3600 for r in new if not r.get("reuse"))
    print(f"added {len(new)} Recipe-B runs (~{gpu_h:.0f} GPU-h); "
          f"160m: {sum(r['model']=='160m' for r in new)}, 410m: {sum(r['model']=='410m' for r in new)}")
finally:
    LOCK.unlink(missing_ok=True)
