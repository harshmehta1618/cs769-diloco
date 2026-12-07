"""
Tier-1 stability appendix (declared 2026-11-14, after SNOO/DiLoCo diverged at 2B tokens).
Re-runs the ORIGINALLY tuned, previously diverged 160M seed-0 configurations with ONE stabiliser each:
  qkz     : QK-LayerNorm + z-loss 1e-4
  noreset : inner AdamW state kept across sync rounds (reset_inner=false)
  mom08   : outer momentum 0.8 instead of 0.9
Baselines = the archived diverged runs in runs/_fallback_archive (same seed, same config, no stabiliser).
Queued at the lowest priority (after the main campaign), outside the stability-fallback regex (names s1_*).
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "runs" / "_queue"
MAN, LOCK = Q / "manifest.json", Q / "manifest_edit.lock"

BASE = {"snoo": dict(lr="6e-4", olr="0.3", mom="0.9"), "diloco": dict(lr="3e-4", olr="0.7", mom="0.9")}
ARMS = {"qkz": ["model.qk_norm=true", "model.z_loss=0.0001"],
        "noreset": ["outer_optimizer.reset_inner=false"],
        "mom08": ["outer_optimizer.momentum=0.8"]}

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
    new = []
    for m, b in BASE.items():
        for arm, extra in ARMS.items():
            name = f"s1_{m}_{arm}_160m_seed0"
            if name in have:
                continue
            ov = [f"run_name={name}", f"distribution.method={m}", "runtime.seed=0",
                  f"inner_optimizer.lr={b['lr']}", f"outer_optimizer.outer_lr={b['olr']}",
                  f"outer_optimizer.momentum={b['mom']}", *extra]
            new.append({"stage": 3, "exp": "T1-stability", "name": name, "config": "configs/it3_160m.yaml",
                        "tokens": 2_000_000_000, "model": "160m", "priority": 9, "kind": "train",
                        "args": ["--override", *ov]})
    i = next((k for k, r in enumerate(man) if r["stage"] >= 4), len(man))
    tmp = MAN.with_suffix(".t1.tmp"); tmp.write_text(json.dumps(man[:i] + new + man[i:], indent=2)); tmp.replace(MAN)
    print(f"added {len(new)} runs:", [r["name"] for r in new])
finally:
    LOCK.unlink(missing_ok=True)
