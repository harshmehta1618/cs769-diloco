"""
Gradient-noise proxy (plan E4): variance of per-microbatch gradient L2 norms
at each saved snapshot (token milestones) of a run, plus the final model.
Uses a FIXED set of held-out microbatches, identical for every method.

  python scripts/grad_noise.py runs/<run> [...]   -> runs/<run>/grad_noise.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.train import build_model_from_cfg          # noqa: E402
from src.data.dataset import MemmapBatcher              # noqa: E402
from src.utils.config import load_config                # noqa: E402

N_MICRO = 16


def proxy(model, batches, device) -> dict:
    model.eval()   # pure cross-entropy gradient (no z-loss); no dropout in these models
    norms = []
    for b in batches:
        b = b.to(device)
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(b[:, :-1].contiguous(), b[:, 1:].contiguous())
        loss.backward()
        norms.append(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters()
                                    if p.grad is not None)).item())
    m = sum(norms) / len(norms)
    return {"grad_norm_mean": m, "grad_norm_var": sum((x - m) ** 2 for x in norms) / len(norms)}


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for rd in map(Path, sys.argv[1:]):
        if (rd / "grad_noise.json").exists() or not (rd / "final_model.pt").exists():
            continue
        cfg = load_config(rd / "config.yaml")
        ddir = ROOT / cfg.data.data_dir
        bat = MemmapBatcher(ddir / "val.bin", cfg.data.seq_len, cfg.distribution.local_batch_size,
                            shuffle=True, seed=123)
        batches = [next(bat) for _ in range(N_MICRO)]
        model = build_model_from_cfg(cfg).to(dev)
        out = []
        snaps = sorted((rd / "snapshots").glob("tok_*.pt")) + [rd / "final_model.pt"]
        for s in snaps:
            model.load_state_dict(torch.load(s, map_location="cpu"))
            tok = int(s.stem.split("_")[1]) if s.stem.startswith("tok_") else cfg.data.token_budget
            out.append({"tokens": tok, **proxy(model, batches, dev)})
        json.dump(out, open(rd / "grad_noise.json", "w"), indent=2)
        print(rd.name, out[-1], flush=True)


if __name__ == "__main__":
    main()
