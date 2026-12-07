"""
Stability fallback (declared 2026-11-13 23:30, after SNOO 2/3 and SW-AdamW 1/3 final 160M seeds
diverged at learning rates that were stable in the 1B-token tuning runs; before any DiLoCo-family
final run had started).

RULE (identical for every method):
  * A final run DIVERGED if at any evaluation its val loss exceeds its own running minimum by
    more than DIV_TOL = 0.25 nats.
  * Cells are (method, model size). Trigger runs are the canonical seeds  it3_{method}_{size}_seed{s}.
  * If any trigger run of a cell diverged at the cell's current inner LR, the cell drops to the
    next-lower inner LR in that method's own stage-1 tuning grid (clones use their parent's grid)
    and EVERY stage-3 run of that method at that size (all seeds, all variants: batch-matched,
    H sweep, second corpus, diversity, bridge) is redone at the new LR. Outer settings unchanged.
  * Applied again if a fallback run diverges (as long as a lower grid LR exists).
  * Superseded runs are kept in runs/_fallback_archive/<name>__lr<old> and reported.

  python scripts/stability_fallback.py tick     (idempotent; run by cron every 10 min)
  python scripts/stability_fallback.py status
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_queue as rq                                     # noqa: E402

DIV_TOL = 0.25
STATE = rq.Q / "stability_fallback.json"
ARCHIVE = ROOT / "runs" / "_fallback_archive"
HELD = rq.Q / "held_diloco.json"
EDIT_LOCK = rq.Q / "manifest_edit.lock"
PARENT = {"clone_diloco": "diloco", "clone_periodic_avg": "periodic_avg"}
SIZES = {"60m", "160m", "410m"}


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"rule": __doc__.split("RULE (identical for every method):")[1].split("python scripts")[0].strip(),
            "div_tol": DIV_TOL, "cells": {}, "pending": []}


def save_state(st):
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=2)); tmp.replace(STATE)


def write_manifest(m):
    tmp = rq.MANIFEST.with_suffix(".fb.tmp"); tmp.write_text(json.dumps(m, indent=2)); tmp.replace(rq.MANIFEST)


def val_curve(rd: Path):
    p = rd / "run_summary.jsonl"
    if not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "val_loss" in r:
            out.append(r["val_loss"])
    return out


def diverged(rd: Path) -> bool:
    lo = float("inf")
    for v in val_curve(rd):
        if v != v or v > lo + DIV_TOL:          # NaN or spike above running minimum
            return True
        lo = min(lo, v)
    return False


def method_of(e):
    for a in e["args"]:
        if a.startswith("distribution.method="):
            return a.split("=", 1)[1]
    return None


# Grid-edge extension (same rule as stage 1): when a cell has exhausted its tuning grid, the grid is
# extended one factor-2 step downward. Declared 2026-11-14 09:40 for SNOO@160m (seed 2 diverged at 3e-4).
EXTRA_GRID = {"snoo": [1.5e-4]}


def grid(method):
    fz = rq.frozen(1)
    base = PARENT.get(method, method)
    return sorted({t["lr"] for t in fz["methods"][base]["trials"]} | set(EXTRA_GRID.get(base, [])))


def real(c):
    return bool(c) and "new_lr" in c          # guard entries (no new_lr) are ignored by this version


def cell_lr(st, method, size):
    c = st["cells"].get(f"{method}@{size}")
    return c["new_lr"] if real(c) else rq.frozen(1)["methods"][PARENT.get(method, method)]["lr"]


def set_lr(e, lr):
    e["args"] = [f"inner_optimizer.lr={lr:g}" if a.startswith("inner_optimizer.lr=") else a for a in e["args"]]


def lock_holder(name):
    p = rq.LOCKS / f"{name}.lock"
    try:
        if time.time() - p.stat().st_mtime > rq.STALE_SECS:
            return None
        return p.read_text().strip()
    except FileNotFoundError:
        return None


OUTER_FALLBACK = {"diloco": 0.7, "clone_diloco": 0.7}   # user decision 2026-11-14: outer LR 1.0 kept,
# but a DiLoCo-family cell that diverges first returns to the 3x3-grid choice 0.7 (inner LR unchanged);
# only if it diverges again does the inner-LR step below apply.


def set_outer(e, olr):
    e["args"] = [f"outer_optimizer.outer_lr={olr:g}" if a.startswith("outer_optimizer.outer_lr=") else a
                 for a in e["args"]]


def apply(st, man, held, method, size, triggers):
    key = f"{method}@{size}"
    c = st["cells"].get(key, {})
    c = c if real(c) else {}
    old = cell_lr(st, method, size)
    level = c.get("level", 0) + 1
    hist = c.get("history", [])
    cur_outer = rq.frozen(2)["methods"]["diloco"]["outer_lr"] if method in OUTER_FALLBACK else None
    if method in OUTER_FALLBACK and not c.get("outer_done") and cur_outer > OUTER_FALLBACK[method] + 1e-12:
        o_new = OUTER_FALLBACK[method]
        hist.append({"outer_from": cur_outer, "outer_to": o_new, "from_lr": old, "to_lr": old,
                     "triggers": triggers, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        st["cells"][key] = {"method": method, "size": size, "new_lr": old, "level": level, "history": hist,
                            "outer_done": True, "outer_lr": o_new}
        fb = {"level": level, "old_lr": old, "new_lr": old, "outer_lr": o_new, "tag": f"olr{cur_outer:g}"}
        edit = lambda e: set_outer(e, o_new)
        what = f"outer lr {cur_outer:g} -> {o_new:g}"
    else:
        lower = [x for x in grid(method) if x < old - 1e-12]
        if not lower:
            if not c.get("exhausted"):
                st["cells"][key] = {"method": method, "size": size, "new_lr": old, "exhausted": True,
                                    "level": level - 1, "history": hist}
                log(f"{key}: diverged at lr={old:g} but no lower grid LR exists; leaving as is")
            return man, held
        new = max(lower)
        hist.append({"from_lr": old, "to_lr": new, "triggers": triggers, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        st["cells"][key] = {**c, "method": method, "size": size, "new_lr": new, "level": level, "history": hist}
        fb = {"level": level, "old_lr": old, "new_lr": new, "tag": f"lr{old:g}"}
        if c.get("outer_done"):
            fb["outer_lr"] = c["outer_lr"]
        edit = lambda e: (set_lr(e, new), c.get("outer_done") and set_outer(e, c["outer_lr"]))
        what = f"inner lr {old:g} -> {new:g}"
    hit = lambda e: e["stage"] == 3 and e.get("kind", "train") == "train" and method_of(e) == method \
        and e["model"] == size
    keep = []
    for e in man:
        if not hit(e):
            keep.append(e); continue
        e = dict(e); e["fallback"] = dict(fb)
        edit(e)
        holder = lock_holder(e["name"])
        if holder:                                          # running at the old setting: pause it
            jid = holder.split("/")[0]
            subprocess.run(["/opt/slurm/bin/scancel", "--full", "--signal=USR1", jid], capture_output=True)   # abs path: cron has no PATH
            log(f"{key}: paused {e['name']} (job {jid}) to redo with {what}")
        st["pending"].append(e)
    for e in held:                                          # DiLoCo runs still held by recheck_outer
        if hit(e):
            edit(e); e["fallback"] = dict(fb)
    log(f"FALLBACK {key}: {what} (level {level}); triggers {triggers}; {len(man) - len(keep)} runs to redo")
    return keep, held


def process_pending(st, man):
    still = []
    first3 = next((i for i, r in enumerate(man) if r["stage"] >= 3), len(man))
    readd = []
    for e in st["pending"]:
        if lock_holder(e["name"]):
            still.append(e); continue                       # waiting for the paused run to exit
        rd = rq.run_dir(e)
        if rd.exists() or rd.is_symlink():
            ARCHIVE.mkdir(parents=True, exist_ok=True)
            dst = ARCHIVE / f"{e['name']}__{e['fallback'].get('tag', 'lr%g' % e['fallback']['old_lr'])}"
            if dst.exists():
                dst = ARCHIVE / f"{dst.name}_{int(time.time())}"
            rd.rename(dst)
            log(f"archived {e['name']} -> {dst.relative_to(ROOT)}")
        (rq.FAILS / e["name"]).unlink(missing_ok=True)
        readd.append(e)
    st["pending"] = still
    names = {r["name"] for r in man}
    readd = [e for e in readd if e["name"] not in names]
    return man[:first3] + readd + man[first3:]


def tick():
    try:
        os.close(os.open(EDIT_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        if time.time() - EDIT_LOCK.stat().st_mtime > 600:
            EDIT_LOCK.unlink(missing_ok=True)
        return
    try:
        st = load_state()
        man = rq.load_manifest()
        held = json.loads(HELD.read_text()) if HELD.exists() else []
        n_held = json.dumps(held)
        pending_names = {e["name"] for e in st["pending"]}
        cells = {}
        for e in man:
            mo = re.fullmatch(r"it3_([a-z_]+?)_(60m|160m|410m)_seed(\d)", e["name"])
            if not mo or e["stage"] != 3 or e["name"] in pending_names:
                continue
            m, size = mo.group(1), mo.group(2)
            if method_of(e) != m:
                continue
            cur = cell_lr(st, m, size)
            used = e.get("fallback", {}).get("new_lr", rq.frozen(1)["methods"][PARENT.get(m, m)]["lr"])
            if abs(used - cur) > 1e-12:
                continue                                    # superseded / not yet redone
            if diverged(rq.run_dir(e)):            # checked while running too (early)
                cells.setdefault((m, size), []).append(e["name"])
        for (m, size), trig in cells.items():
            if st["cells"].get(f"{m}@{size}", {}).get("exhausted"):
                continue
            man, held = apply(st, man, held, m, size, trig)
        man = process_pending(st, man)
        if json.dumps(held) != n_held:
            HELD.write_text(json.dumps(held, indent=2))
        write_manifest(man)
        # Guard: pools started 23:30-03:30 hold an OLDER copy of this module in memory whose DiLoCo
        # rule differs. Cells without "new_lr" make that copy raise (caught, no action), so only
        # this version acts. Real cells (with new_lr) overwrite their guard.
        for e in man:
            mo = re.fullmatch(r"it3_([a-z_]+?)_(60m|160m|410m)_seed(\d)", e["name"])
            if mo and not real(st["cells"].get(f"{mo.group(1)}@{mo.group(2)}")):
                st["cells"][f"{mo.group(1)}@{mo.group(2)}"] = {"guard": "v2"}
        save_state(st)
    finally:
        EDIT_LOCK.unlink(missing_ok=True)


def status():
    st = load_state()
    for k, c in st["cells"].items():
        if not real(c):
            continue
        print(k, "lr ->", c["new_lr"], "level", c.get("level"), "exhausted" if c.get("exhausted") else "")
    print("pending (waiting for paused runs):", [e["name"] for e in st["pending"]])


def watch():
    """Login-node loop: fallback tick + DiLoCo outer re-check tick every 10 minutes."""
    import recheck_outer
    while True:
        for f in (tick, recheck_outer.refreeze):
            try:
                f()
            except Exception as e:
                log(f"watch error in {f.__name__}: {e}")
        time.sleep(600)


if __name__ == "__main__":
    {"tick": tick, "status": status, "watch": watch}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
