"""
Self-resuming, staged experiment queue for the Prajna Slurm cluster.

  python scripts/run_queue.py build      # (re)write runs/_queue/manifest.json (keeps finished runs)
  python scripts/run_queue.py status     # progress / ETA of every run, grouped by stage
  python scripts/run_queue.py freeze     # force the tuning-selection step (normally automatic)
  bash   scripts/submit_pool.sh l40 1 24 # start a 1-GPU pool job (partition, gpus, hours)

Stages (plan: "staged pruning" — tune, freeze, then run the predeclared cells):
  0  iteration 2 (first real-data campaign, untuned outer optimizer)   [already done]
  1  inner-LR tuning, every method family, 160M, 1B tokens, seed 0
  2  outer (lr x momentum) grid for SNOO and DiLoCo at their tuned inner LR
  3  final campaign (iteration 3) with frozen hyperparameters
  4  analysis tasks (E0 parity, downstream zero-shot, gradient noise, report)
Stage s+1 opens only when stage s is complete and its selection has been frozen
(runs/_queue/frozen_s<s>.json). Arguments like {T1:dp_adamw:lr} are filled in from
the frozen files when a run is claimed.

Each GPU slot of a pool job repeatedly claims a run (lock file + heartbeat), runs it
(train.py auto-resumes from the newest checkpoint and checkpoints + exits with code 3
before the Slurm limit), and records DONE / retries failures (MAX_FAILS). When
claimable work remains at the end of a job the pool tops the pool count back up.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "runs" / "_queue"
LOCKS = Q / "locks"
FAILS = Q / "failures"
MANIFEST = Q / "manifest.json"
MAX_FAILS = 3
STALE_SECS = 15 * 60
STALL_MIN = 90             # watchdog: kill a run whose log has not advanced for this long (410M H=300 logs every ~25-50 min)
EXIT_RESUMABLE = 3
POOL_TARGET = {"a40": 3, "l40": 4, "dgx": 4}
STABLE_TOL = 0.02          # predeclared: final val loss may exceed the run's best by <= 0.02

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------
TUNE_LRS = [3e-4, 6e-4, 1.2e-3]
OUTER_LRS = [0.3, 0.5, 0.7]
OUTER_MOMS = [0.6, 0.8, 0.9]
DEFAULT_OUTER = (0.5, 0.8)        # conservative outer setting used during inner-LR tuning
SEEDS = [0, 1, 2]
CORE = ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco", "clone_diloco", "clone_periodic_avg"]
TWO_LOOP = {"snoo", "periodic_avg", "diloco", "clone_diloco", "clone_periodic_avg"}


def tuned(method: str) -> list[str]:
    """Overrides that inject the frozen hyper-parameters for `method` (clones inherit their parent)."""
    base = {"clone_diloco": "diloco", "clone_periodic_avg": "periodic_avg"}.get(method, method)
    ov = [f"inner_optimizer.lr={{T1:{base}:lr}}"]
    if base in ("snoo", "diloco"):
        ov += [f"outer_optimizer.outer_lr={{T2:{base}:outer_lr}}", f"outer_optimizer.momentum={{T2:{base}:momentum}}"]
    return ov


MAX_EXT = 2


def t1_entry(m: str, lr: float) -> dict:
    name = f"t1_{m}_lr{lr:g}"
    ov = [f"distribution.method={m}", f"inner_optimizer.lr={lr:g}", "runtime.seed=0"]
    if m in ("snoo", "diloco"):
        ov += [f"outer_optimizer.outer_lr={DEFAULT_OUTER[0]}", f"outer_optimizer.momentum={DEFAULT_OUTER[1]}"]
    return {"stage": 1, "exp": "TUNE-inner", "name": name, "config": "configs/it3_160m_tune.yaml",
            "tokens": 1_000_000_000, "model": "160m", "priority": 0, "kind": "train", "method": m, "lr": lr,
            "args": ["--override", f"run_name={name}", *ov]}


def iteration2_manifest() -> list[dict]:
    """Iteration 2 (already complete): kept so status/report see it."""
    runs = []

    def add(exp, name, config, overrides, tokens, model, extra=()):
        runs.append({"stage": 0, "exp": exp, "name": name, "config": config, "tokens": tokens, "model": model,
                     "priority": 0, "args": ["--override", f"run_name={name}", *overrides, *extra]})
    for m in ["dp_adamw", "snoo", "diloco"]:
        add("E1", f"e1_pilot_{m}_seed0", "configs/e1_pilot_60m.yaml", [f"distribution.method={m}", "runtime.seed=0"], 20_000_000, "60m")
    for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]:
        for s in SEEDS:
            add("E2", f"e2_{m}_160m_seed{s}", "configs/e2_attribution_160m.yaml",
                [f"distribution.method={m}", f"runtime.seed={s}"], 2_000_000_000, "160m")
    for m in ["diloco", "periodic_avg"]:
        for h in [50, 100, 200, 500]:
            add("E3", f"e3_{m}_h{h}_seed0", "configs/e3_horizon_h.yaml",
                [f"distribution.method={m}", f"distribution.H_inner_steps={h}", "runtime.seed=0"], 100_000_000, "160m", ["--log_geometry"])
        for M in [1, 2, 4, 8]:
            add("E4", f"e4_{m}_m{M}_seed0", "configs/e4_worker_scaling.yaml",
                [f"distribution.method={m}", f"distribution.M_workers={M}", "runtime.seed=0"], 100_000_000, "160m")
    add("E5", "e5_clone_diloco_seed0", "configs/e5_clone_diloco.yaml", ["runtime.seed=0"], 100_000_000, "160m")
    return runs


def iteration3_manifest() -> list[dict]:
    runs = []

    def add(stage, exp, name, config, overrides, tokens, model, prio, geometry=False, reuse=None, kind="train", cmd=None):
        e = {"stage": stage, "exp": exp, "name": name, "config": config, "tokens": tokens, "model": model,
             "priority": prio, "kind": kind,
             "args": ["--override", f"run_name={name}", *overrides] + (["--log_geometry"] if geometry else [])}
        if reuse:
            e["reuse"] = reuse
        if cmd:
            e["cmd"] = cmd
        runs.append(e)

    T = "configs/it3_160m_tune.yaml"
    # ---- stage 1: inner LR, every family, equal 3-point grid (+ edge extensions at freeze) ------------
    for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]:
        for lr in TUNE_LRS:
            runs.append(t1_entry(m, lr))
    # ---- stage 2: outer grid at tuned inner LR (heatmap; plan E7) ------------------------------------
    for m in ["snoo", "diloco"]:
        for olr in OUTER_LRS:
            for mom in OUTER_MOMS:
                ov = [f"distribution.method={m}", f"inner_optimizer.lr={{T1:{m}:lr}}", "runtime.seed=0",
                      f"outer_optimizer.outer_lr={olr}", f"outer_optimizer.momentum={mom}"]
                reuse = None
                if (olr, mom) == DEFAULT_OUTER:
                    reuse = f"t1_{m}_lr{{T1:{m}:lr_tag}}"      # identical config already run in stage 1
                add(2, "TUNE-outer", f"t2_{m}_olr{olr:g}_mom{mom:g}", T, ov, 1_000_000_000, "160m", 0, reuse=reuse)
    # ---- stage 3: final campaign -----------------------------------------------------------------
    C = "configs/it3_160m.yaml"
    for m in CORE:                                            # plan E2 (+ user's clone controls)
        for s in SEEDS:
            reuse = None
            if m in ("dp_adamw", "sw_adamw", "periodic_avg"):
                reuse = f"e2_{m}_160m_seed{s}?{{T1:{m}:lr}}==0.0003"   # iteration-2 run is identical if LR unchanged
            add(3, "E2-core", f"it3_{m}_160m_seed{s}", C, [f"distribution.method={m}", f"runtime.seed={s}", *tuned(m)],
                2_000_000_000, "160m", 0, geometry=m in TWO_LOOP, reuse=reuse)
    for s in SEEDS:                                           # plan E2 bridge: DiLoCo with outer momentum 0
        add(3, "E2-bridge", f"it3_diloco_mom0_160m_seed{s}", C,
            ["distribution.method=diloco", f"runtime.seed={s}", "inner_optimizer.lr={T1:diloco:lr}",
             "outer_optimizer.outer_lr={T2:diloco:outer_lr}", "outer_optimizer.momentum=0.0"],
            2_000_000_000, "160m", 0, geometry=True)
    L = "configs/it3_410m.yaml"                               # plan E2b: 410M scale confirmation
    for m in ["dp_adamw", "snoo", "periodic_avg", "diloco"]:
        for s in SEEDS:
            add(3, "E2b-410m", f"it3_{m}_410m_seed{s}", L, [f"distribution.method={m}", f"runtime.seed={s}", *tuned(m)],
                2_000_000_000, "410m", 1)
    for mode in ["skew", "shuffle"]:                          # plan E3: worker diversity (clone & iid are in core)
        for s in (SEEDS if mode == "skew" else [0]):
            add(3, "E3-diversity", f"it3_diloco_{mode}_160m_seed{s}", C,
                ["distribution.method=diloco", f"data.shard_mode={mode}", f"runtime.seed={s}", *tuned("diloco")],
                2_000_000_000, "160m", 2, geometry=True)
    for s in SEEDS:                                           # plan E4: global-batch matched SNOO (128 seq/step)
        add(3, "E4-batch", f"it3_snoo_gb128_160m_seed{s}", C,
            ["distribution.method=snoo", "distribution.grad_accumulation=4", f"runtime.seed={s}", *tuned("snoo")],
            2_000_000_000, "160m", 2, geometry=True)
    for h in [30, 300]:                                       # plan E1/E5: H sweep at 160M (H=100 is core)
        for s in SEEDS:
            add(3, "E1/E5-H", f"it3_diloco_h{h}_160m_seed{s}", C,
                ["distribution.method=diloco", f"distribution.H_inner_steps={h}", f"runtime.seed={s}", *tuned("diloco")],
                2_000_000_000, "160m", 3, geometry=True)
        add(3, "E1/E5-H", f"it3_snoo_h{h}_160m_seed0", C,
            ["distribution.method=snoo", f"distribution.H_inner_steps={h}", "runtime.seed=0", *tuned("snoo")],
            2_000_000_000, "160m", 3, geometry=True)
        for m in ["snoo", "diloco"]:                          # plan E5 at 410M (1 seed wide)
            add(3, "E5-H-410m", f"it3_{m}_h{h}_410m_seed0", L,
                [f"distribution.method={m}", f"distribution.H_inner_steps={h}", "runtime.seed=0", *tuned(m)],
                2_000_000_000, "410m", 3)
    S = "configs/it3_60m.yaml"                                # plan E5 at 60M
    for m in ["dp_adamw", "snoo", "diloco"]:
        for s in SEEDS:
            add(3, "E5-60m", f"it3_{m}_60m_seed{s}", S, [f"distribution.method={m}", f"runtime.seed={s}", *tuned(m)],
                1_000_000_000, "60m", 4)
    for h in [30, 300]:
        for m in ["snoo", "diloco"]:
            add(3, "E5-60m", f"it3_{m}_h{h}_60m_seed0", S,
                [f"distribution.method={m}", f"distribution.H_inner_steps={h}", "runtime.seed=0", *tuned(m)],
                1_000_000_000, "60m", 4)
    F = "configs/it3_fwedu_160m.yaml"                         # plan E7: second corpus
    for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]:
        add(3, "E7-corpus2", f"it3_{m}_fwedu_160m_seed0", F, [f"distribution.method={m}", "runtime.seed=0", *tuned(m)],
            2_000_000_000, "160m", 5, geometry=m in TWO_LOOP)
    # ---- stage 4: analysis ------------------------------------------------------------------------
    add(4, "E0", "task_e0_parity", "", [], 0, "task", 0, kind="script", cmd=["tests/test_harness_parity.py"])
    add(4, "E4", "task_grad_noise", "", [], 0, "task", 0, kind="script",
        cmd=["scripts/grad_noise.py", "@runs:it3_*_160m_seed*"])
    for k in range(6):
        add(4, "downstream", f"task_downstream_{k}", "", [], 0, "task", 0, kind="script",
            cmd=["scripts/eval_downstream.py", f"@runs:it3_*|e2_*:{k}/6"])
    add(4, "report", "task_report", "", [], 0, "task", 1, kind="script", cmd=["analysis/make_report.py"])
    runs.sort(key=lambda r: (r["stage"], r["priority"], -r["tokens"]))
    return runs


# ---------------------------------------------------------------------------
# Manifest / state helpers
# ---------------------------------------------------------------------------

def load_manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text())


def run_dir(r) -> Path:
    return ROOT / "runs" / ("_tasks/" + r["name"] if r.get("kind") == "script" else r["name"])


def is_done(r) -> bool:
    return (run_dir(r) / "DONE.json").exists()


def n_fails(r) -> int:
    f = FAILS / r["name"]
    return int(f.read_text()) if f.exists() else 0


def frozen(stage: int) -> dict | None:
    p = Q / f"frozen_s{stage}.json"
    return json.loads(p.read_text()) if p.exists() else None


def finished(r) -> bool:
    return is_done(r) or n_fails(r) >= MAX_FAILS


def gate_open(r, man) -> bool:
    s = r["stage"]
    if s <= 1:
        return True
    if s in (2, 3):
        return frozen(s - 1) is not None
    if s == 4:                                                # stage 4: Recipe-A campaign trained -> first full report
        return all(finished(x) for x in man if x["stage"] <= 3 and not x["exp"].startswith(("RB-", "T1-")))
    return all(finished(x) for x in man if x["stage"] <= 4)   # stage 5: everything (incl. Recipe B) -> final re-analysis


_TOK = re.compile(r"\{T(\d):([a-z_]+):([a-z_]+)\}")


def resolve(text: str) -> str:
    def sub(mo):
        st, method, key = int(mo.group(1)), mo.group(2), mo.group(3)
        fz = frozen(st)
        if fz is None:
            raise KeyError(f"stage {st} not frozen")
        v = fz["methods"][method][key]
        return f"{v:g}" if isinstance(v, float) else str(v)
    return _TOK.sub(sub, text)


def apply_reuse(r) -> bool:
    """If an identical, finished run exists, link it instead of retraining. Returns True if linked."""
    spec = r.get("reuse")
    if not spec or is_done(r):
        return False
    try:
        spec = resolve(spec)
    except KeyError:
        return False
    src, _, cond = spec.partition("?")
    if cond:
        lhs, rhs = cond.split("==")
        if abs(float(lhs) - float(rhs)) > 1e-12:
            return False
    src_dir = ROOT / "runs" / src
    if not (src_dir / "DONE.json").exists():
        return False
    dst = run_dir(r)
    if dst.exists() and not dst.is_symlink():
        return False                       # never clobber a real run directory
    if not dst.exists():
        dst.symlink_to(src_dir.name)
    print(f"REUSE {r['name']} -> {src} (identical configuration)", flush=True)
    return True


# ---------------------------------------------------------------------------
# Tuning selection (predeclared rule)
# ---------------------------------------------------------------------------

def _curve(name: str):
    p = ROOT / "runs" / name / "run_summary.jsonl"
    if not p.exists():
        return None, None
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    vals = [r["val_loss"] for r in rows if "val_loss" in r]
    fin = [r["final_val_loss"] for r in rows if "final_val_loss" in r]
    return (fin[-1] if fin else None), (min(vals) if vals else None)


def select(cands: list[tuple[dict, str]]) -> dict:
    """
    Rule: among a method's trials pick the lowest FINAL validation loss among *stable*
    trials (finite, final <= best-seen + STABLE_TOL); if none is stable, the lowest final.
    """
    scored = []
    for params, name in cands:
        f, m = _curve(name)
        if f is None or not math.isfinite(f):
            scored.append((float("inf"), False, params, name, f))
            continue
        scored.append((f, f <= m + STABLE_TOL, params, name, f))
    stable = [x for x in scored if x[1]]
    best = min(stable or scored, key=lambda x: x[0])
    return {**best[2], "run": best[3], "final_val_loss": best[4], "stable": best[1],
            "trials": [{"run": n, **p, "final_val_loss": fv, "stable": st} for _, st, p, n, fv in scored]}


def try_freeze(stage: int, man) -> bool:
    if frozen(stage) is not None:
        return False
    if not all(finished(r) for r in man if r["stage"] == stage):
        return False
    lock = Q / f"freeze_s{stage}.v2.lock"      # (freeze_s*.lock without .v2 blocks pools running older code)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    try:
        out = {"rule": f"min final val loss among stable trials (final <= best + {STABLE_TOL}); else min final",
               "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "methods": {}}
        if stage == 1:
            added = []
            for m in ["dp_adamw", "sw_adamw", "snoo", "periodic_avg", "diloco"]:
                grid = sorted(r["lr"] for r in man if r["stage"] == 1 and r.get("method") == m)
                sel = select([({"lr": lr}, f"t1_{m}_lr{lr:g}") for lr in grid])
                # Predeclared edge rule: if the best LR lies on the grid boundary, extend the grid
                # one factor-2 step outward (at most MAX_EXT times per method) before freezing.
                if len(grid) < len(TUNE_LRS) + MAX_EXT and sel["lr"] in (grid[0], grid[-1]):
                    new = sel["lr"] * 2 if sel["lr"] == grid[-1] else sel["lr"] / 2
                    added.append(t1_entry(m, new))
                    continue
                sel["lr_tag"] = f"{sel['lr']:g}"
                out["methods"][m] = sel
            if added:
                man2 = load_manifest() + added
                tmp = MANIFEST.with_suffix(".tmp"); tmp.write_text(json.dumps(man2, indent=2)); tmp.replace(MANIFEST)
                print("EXTEND stage 1 grid: " + ", ".join(e["name"] for e in added), flush=True)
                return True                              # new work opened; freeze later
        elif stage == 2:
            for m in ["snoo", "diloco"]:
                out["methods"][m] = select([({"outer_lr": o, "momentum": u}, f"t2_{m}_olr{o:g}_mom{u:g}")
                                            for o in OUTER_LRS for u in OUTER_MOMS])
        (Q / f"frozen_s{stage}.json").write_text(json.dumps(out, indent=2))
        print(f"FROZE stage {stage}: " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'trials'}
                                                     for k, v in out["methods"].items()}), flush=True)
        return True
    finally:
        lock.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Locking / pools
# ---------------------------------------------------------------------------

def try_claim(r, slot_id: str) -> bool:
    LOCKS.mkdir(parents=True, exist_ok=True)
    lock = LOCKS / f"{r['name']}.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime > STALE_SECS:
        lock.unlink(missing_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(slot_id)
    return True


def release(r) -> None:
    (LOCKS / f"{r['name']}.lock").unlink(missing_ok=True)


def heartbeat(r, stop: threading.Event) -> None:
    lock = LOCKS / f"{r['name']}.lock"
    while not stop.wait(60):
        try:
            os.utime(lock)
        except FileNotFoundError:
            pass


def _holds_waiter(slot_id: str) -> bool:
    p = LOCKS / "_waiter.lock"
    try:
        return p.read_text() == slot_id
    except FileNotFoundError:
        return False


def claimable(man) -> list[dict]:
    out = []
    for r in man:
        if r["stage"] == 0 or finished(r) or not gate_open(r, man):
            continue
        if apply_reuse(r):
            continue
        lk = LOCKS / f"{r['name']}.lock"
        if lk.exists() and time.time() - lk.stat().st_mtime <= STALE_SECS:
            continue                                    # held by a live pool (heartbeat refreshes mtime)
        out.append(r)                                   # free, or a stale lock that try_claim() will reclaim
    return out


def ensure_pools(exclude_job: str = "") -> None:
    """Top up pool jobs per partition to POOL_TARGET (never counts the calling job)."""
    try:
        q = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %j"],
                           capture_output=True, text=True, timeout=60).stdout.split("\n")
    except Exception as e:
        print(f"ensure_pools: squeue failed ({e})", flush=True)
        return
    for part, target in POOL_TARGET.items():
        have = sum(1 for l in q if l.strip().endswith(f"diloco-pool-{part}") and l.split()[0] != exclude_job)
        for _ in range(max(0, target - have)):
            rc = subprocess.run(["bash", "scripts/submit_pool.sh", part, "1", "24"], cwd=ROOT).returncode
            print(f"ensure_pools: submit {part} -> rc={rc}", flush=True)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

CHILDREN: set[subprocess.Popen] = set()


def _forward_signal(signum, _frame):
    for p in list(CHILDREN):
        try:
            p.send_signal(signal.SIGUSR1)
        except Exception:
            pass


def _expand(cmd: list[str]) -> list[str]:
    """'@runs:<glob>|<glob>:k/n' -> the k-th of n slices of matching finished run dirs."""
    out = []
    for c in cmd:
        if not c.startswith("@runs:"):
            out.append(c)
            continue
        spec = c[len("@runs:"):]
        part = None
        if re.search(r":\d+/\d+$", spec):
            spec, part = spec.rsplit(":", 1)
        dirs = sorted({str(d) for g in spec.split("|") for d in (ROOT / "runs").glob(g)
                       if (d / "DONE.json").exists()})
        if part:
            k, n = map(int, part.split("/"))
            dirs = dirs[k::n]
        out += dirs
    return out


def slot_loop(gpu: str, deadline: float, slot_id: str, jid: str) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TRAIN_DEADLINE=str(deadline))
    while time.time() < deadline - 15 * 60:
        man = load_manifest()
        for s in (1, 2):
            if try_freeze(s, man):
                ensure_pools(exclude_job=jid)            # a new stage opened: bring pools back up
        try:                                             # stability fallback (stability_fallback.py)
            import stability_fallback
            stability_fallback.tick()
            man = load_manifest()
        except Exception as e:
            print(f"[{slot_id}] fallback tick error: {e}", flush=True)
        if (Q / "held_diloco.json").exists():            # DiLoCo outer-LR edge re-check (recheck_outer.py)
            try:
                import recheck_outer
                if recheck_outer.refreeze():
                    man = load_manifest()
            except Exception as e:                       # never let the re-check kill a pool
                print(f"[{slot_id}] recheck error: {e}", flush=True)
        todo = claimable(man)
        r = next((x for x in todo if try_claim(x, slot_id)), None)
        if r is None:
            # Stage boundary: runs still finishing elsewhere will open gated work (or a grid
            # extension). Wait for them rather than exit, so a pool is alive to freeze & continue.
            # Only ONE pool waits (waiter lock with heartbeat), and only at a tuning boundary.
            running = [x for x in man if x["stage"] in (1, 2) and not finished(x)
                       and (LOCKS / f"{x['name']}.lock").exists()]
            gated = [x for x in man if x["stage"] in (2, 3) and not finished(x) and not gate_open(x, man)]
            waiter = {"name": "_waiter"}
            if running and gated and time.time() < deadline - 30 * 60 and \
                    (_holds_waiter(slot_id) or try_claim(waiter, slot_id)):
                os.utime(LOCKS / "_waiter.lock")
                time.sleep(300)
                continue
            if _holds_waiter(slot_id):
                release({"name": "_waiter"})
            break
        if _holds_waiter(slot_id):
            release({"name": "_waiter"})
        stop = threading.Event()
        threading.Thread(target=heartbeat, args=(r, stop), daemon=True).start()
        rd = run_dir(r)
        rd.mkdir(parents=True, exist_ok=True)
        log = rd / f"{'task' if r.get('kind') == 'script' else 'train'}_{jid}_gpu{gpu}.log"
        try:
            if r.get("kind") == "script":
                cmd = [sys.executable, "-u", *_expand(r["cmd"])]
            else:
                cmd = [sys.executable, "-u", "scripts/train.py", "--config", r["config"],
                       *[resolve(a) for a in r["args"]]]
        except KeyError as e:
            print(f"[{slot_id}] cannot resolve {r['name']}: {e}", flush=True)
            stop.set(); release(r); continue
        print(f"[{slot_id}] START {r['name']} -> {log}", flush=True)
        with open(log, "a") as lf:
            lf.write(" ".join(cmd) + "\n"); lf.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            CHILDREN.add(p)
            stalled = False
            while True:
                try:
                    rc = p.wait(timeout=60); break
                except subprocess.TimeoutExpired:
                    pass
                if time.time() - log.stat().st_mtime > STALL_MIN * 60:      # hung GPU / node: no log line
                    stalled = True
                    p.kill(); rc = p.wait()
                    break
            CHILDREN.discard(p)
        stop.set()
        if stalled:
            print(f"[{slot_id}] STALL {r['name']}: no log output for {STALL_MIN} min; killed, released for "
                  f"resume elsewhere; this pool exits (node may be bad)", flush=True)
            release(r)
            break
        if rc == 0:
            if r.get("kind") == "script":
                (rd / "DONE.json").write_text(json.dumps({"finished": time.time()}))
            print(f"[{slot_id}] DONE  {r['name']}", flush=True)
        elif rc == EXIT_RESUMABLE:
            print(f"[{slot_id}] PAUSE {r['name']} (checkpointed before time limit)", flush=True)
            release(r)
            break
        else:
            FAILS.mkdir(parents=True, exist_ok=True)
            k = n_fails(r) + 1
            (FAILS / r["name"]).write_text(str(k))
            print(f"[{slot_id}] FAIL  {r['name']} rc={rc} (attempt {k}/{MAX_FAILS}); see {log}", flush=True)
        release(r)


def worker(args) -> None:
    start = float(os.environ.get("POOL_START", time.time()))
    deadline = start + args.time_limit_min * 60
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    signal.signal(signal.SIGUSR1, _forward_signal)
    signal.signal(signal.SIGTERM, _forward_signal)
    jid = os.environ.get("SLURM_JOB_ID", "local")
    print(f"pool job {jid} on {socket.gethostname()} gpus={gpus} deadline={time.ctime(deadline)}", flush=True)
    threads = [threading.Thread(target=slot_loop, args=(g, deadline, f"{jid}/gpu{g}", jid)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    left = claimable(load_manifest())
    if left:
        print(f"{len(left)} claimable runs remain -> topping up pools", flush=True)
        ensure_pools(exclude_job=jid)
    else:
        print("pool exiting; nothing claimable right now (gated stages open automatically)", flush=True)


# ---------------------------------------------------------------------------
# Status / ETA
# ---------------------------------------------------------------------------

def _progress(r):
    p = run_dir(r) / "run_summary.jsonl"
    tok, tps = 0, None
    if p.exists():
        try:
            with open(p, "rb") as f:
                f.seek(max(0, p.stat().st_size - 65536))
                rows = []
                for l in f.read().decode(errors="ignore").splitlines():
                    try:
                        rows.append(json.loads(l))
                    except Exception:
                        pass
            if rows:
                tok = rows[-1].get("total_tokens", 0)
                if len(rows) > 2:
                    dt = rows[-1]["wall_time"] - rows[0]["wall_time"]
                    dk = rows[-1]["total_tokens"] - rows[0]["total_tokens"]
                    if dt > 30 and dk > 0:
                        tps = dk / dt
        except Exception:
            pass
    return tok, tps


def status(args) -> None:
    man = load_manifest()
    rate = {"60m": 300_000, "160m": 130_000, "410m": 50_000, "task": 1}
    left_by_stage: dict = {}
    print(f"{'run':38s} {'st':2s} {'state':8s} {'progress':>17s} {'tok/s':>8s} {'GPU-h':>6s}")
    for r in man:
        if r["stage"] == 0 and not args.all:
            continue
        tok, tps = _progress(r)
        if is_done(r):
            st, tok = ("REUSED" if run_dir(r).is_symlink() else "DONE"), r["tokens"]
        elif n_fails(r) >= MAX_FAILS:
            st = "FAILED"
        elif (LOCKS / f"{r['name']}.lock").exists():
            st = "RUNNING"
        elif not gate_open(r, man):
            st = "GATED"
        else:
            st = "PENDING" if tok == 0 else "PAUSED"
        left = 0.0 if st in ("DONE", "REUSED", "FAILED") else (r["tokens"] - tok) / (tps or rate[r["model"]]) / 3600
        left_by_stage[r["stage"]] = left_by_stage.get(r["stage"], 0) + left
        print(f"{r['name']:38s} {r['stage']:<2d} {st:8s} {tok/1e6:8.0f}/{r['tokens']/1e6:<6.0f}M "
              f"{(f'{tps:,.0f}' if tps else '-'):>8s} {left:6.1f}")
    for s in (1, 2):
        fz = frozen(s)
        if fz:
            print(f"frozen stage {s}: " + ", ".join(
                f"{m}: " + "/".join(f"{k}={v:g}" for k, v in d.items() if k in ("lr", "outer_lr", "momentum"))
                for m, d in fz["methods"].items()))
    tot = sum(left_by_stage.values())
    print("\nGPU-hours left by stage: " + ", ".join(f"s{k}={v:.0f}" for k, v in sorted(left_by_stage.items())) +
          f"  | total {tot:.0f}  (wall ≈ GPU-h / #GPUs, e.g. {tot/8:.0f} h on 8)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    w = sub.add_parser("worker")
    w.add_argument("--time_limit_min", type=float, required=True)
    w.add_argument("--resubmit", default="")
    s = sub.add_parser("status")
    s.add_argument("--all", action="store_true", help="also list iteration-2 runs")
    sub.add_parser("freeze")
    a = ap.parse_args()
    if a.cmd == "build":
        Q.mkdir(parents=True, exist_ok=True)
        m = iteration2_manifest() + iteration3_manifest()
        MANIFEST.write_text(json.dumps(m, indent=2))
        print(f"wrote {MANIFEST}: {len(m)} entries "
              + ", ".join(f"stage {k}: {sum(1 for r in m if r['stage'] == k)}" for k in range(5)))
    elif a.cmd == "worker":
        worker(a)
    elif a.cmd == "freeze":
        man = load_manifest()
        for st in (1, 2):
            try_freeze(st, man)
    else:
        status(a)
