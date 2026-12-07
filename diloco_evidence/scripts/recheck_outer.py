"""
Stage-2 edge re-check for DiLoCo's outer LR (added 2026-11-13, after the 3x3 grid froze).

The 3x3 outer grid selected DiLoCo outer_lr=0.7 / momentum=0.9, i.e. the UPPER EDGE of the
outer-LR grid. Before any DiLoCo-based stage-3 run starts we probe beyond the edge
(outer_lr 0.85 and 1.0 at momentum 0.9, same 1B-token tuning budget, same seed) and re-apply
the SAME predeclared selection rule (run_queue.select) over all 11 DiLoCo trials.

  add    : hold the 30 stage-3 runs that depend on {T2:diloco:*} (moved out of the manifest
           into runs/_queue/held_diloco.json) and insert the two probe runs as stage-2 entries.
  watch  : poll; once both probes are finished, re-freeze DiLoCo's outer setting
           (original 9-point freeze kept as frozen_s2_grid9.json) and restore the held runs.

Works with pools already running older code: they re-read manifest.json every loop.
SNOO is not re-checked: its stage-3 runs had already started (documented as a limitation).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_queue as rq                                     # noqa: E402

PROBES = [(0.85, 0.9), (1.0, 0.9)]
HELD = rq.Q / "held_diloco.json"
GRID9 = rq.Q / "frozen_s2_grid9.json"


def _write_manifest(m):
    tmp = rq.MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2))
    tmp.replace(rq.MANIFEST)


def probe_name(o, u):
    return f"t2_diloco_olr{o:g}_mom{u:g}"


def add():
    if HELD.exists():
        sys.exit("already added (held_diloco.json exists)")
    m = rq.load_manifest()
    dep = [r for r in m if r["stage"] == 3 and any("{T2:diloco:" in a for a in r["args"])]
    for r in dep:
        if rq.run_dir(r).exists() or (rq.LOCKS / f"{r['name']}.lock").exists():
            sys.exit(f"{r['name']} already started; aborting")
    rq.Q.joinpath("manifest_before_recheck.json").write_text(json.dumps(m, indent=2))
    HELD.write_text(json.dumps(dep, indent=2))
    keep = [r for r in m if r not in dep]
    probes = []
    for o, u in PROBES:
        name = probe_name(o, u)
        probes.append({"stage": 2, "exp": "TUNE-outer-edge", "name": name, "config": "configs/it3_160m_tune.yaml",
                       "tokens": 1_000_000_000, "model": "160m", "priority": 0, "kind": "train",
                       "args": ["--override", f"run_name={name}", "distribution.method=diloco",
                                "inner_optimizer.lr={T1:diloco:lr}", "runtime.seed=0",
                                f"outer_optimizer.outer_lr={o}", f"outer_optimizer.momentum={u}"]})
    first3 = next(i for i, r in enumerate(keep) if r["stage"] == 3)   # pools claim in file order
    _write_manifest(keep[:first3] + probes + keep[first3:])
    print(f"held {len(dep)} DiLoCo-dependent stage-3 runs; added {[p['name'] for p in probes]}")


def refreeze() -> bool:
    """Safe to call from several processes (watcher + pools): guarded by an exclusive lock."""
    if not HELD.exists():
        return False
    lock = rq.Q / "manifest_edit.lock"                  # shared with stability_fallback.py
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    try:
        return HELD.exists() and _refreeze()
    finally:
        lock.unlink(missing_ok=True)


def _refreeze() -> bool:
    m = rq.load_manifest()
    probes = [r for r in m if r["name"] in {probe_name(o, u) for o, u in PROBES}]
    if not probes or not all(rq.finished(r) for r in probes):
        return False
    fz = json.loads((rq.Q / "frozen_s2.json").read_text())
    if not GRID9.exists():
        GRID9.write_text(json.dumps(fz, indent=2))
    cands = [({"outer_lr": o, "momentum": u}, f"t2_diloco_olr{o:g}_mom{u:g}")
             for o in rq.OUTER_LRS for u in rq.OUTER_MOMS] + \
            [({"outer_lr": o, "momentum": u}, probe_name(o, u)) for o, u in PROBES]
    sel = rq.select(cands)
    old = fz["methods"]["diloco"]
    fz["methods"]["diloco"] = sel
    fz["diloco_edge_recheck"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "probes": [probe_name(*p) for p in PROBES],
                                 "grid9_choice": {"outer_lr": old["outer_lr"], "momentum": old["momentum"]},
                                 "changed": (sel["outer_lr"], sel["momentum"]) != (old["outer_lr"], old["momentum"])}
    tmp = rq.Q / "frozen_s2.json.tmp"
    tmp.write_text(json.dumps(fz, indent=2)); tmp.replace(rq.Q / "frozen_s2.json")
    held = json.loads(HELD.read_text())
    names = {r["name"] for r in m}
    m2 = m + [r for r in held if r["name"] not in names]
    m2.sort(key=lambda r: (r["stage"], r["priority"], -r["tokens"]))
    _write_manifest(m2)
    HELD.rename(HELD.with_suffix(".restored.json"))
    print(f"RE-FROZE diloco: outer_lr={sel['outer_lr']} momentum={sel['momentum']} "
          f"final={sel['final_val_loss']:.4f} (grid-9 choice was {old['outer_lr']}/{old['momentum']}); "
          f"restored {len(held)} runs", flush=True)
    return True


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "add":
        add()
    elif cmd == "tick":
        refreeze()
    elif cmd == "watch":
        while HELD.exists() and not refreeze():
            time.sleep(300)
    else:
        sys.exit(__doc__)
