"""
Main training entry point.

Usage::

    # Train with a config file
    python scripts/train.py --config configs/e2_attribution_snoo.yaml

    # Override individual fields
    python scripts/train.py --config configs/pilot_60m.yaml \\
        --distribution.method diloco \\
        --distribution.M_workers 4 \\
        --distribution.H_inner_steps 100 \\
        --runtime.seed 1

All overrides follow the dotted config path (e.g. model.n_layers, data.corpus).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
import io

# Force UTF-8 output on Windows
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import torch
import numpy as np

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import build_worker_datasets, make_dataloader
from src.models.gpt import build_model, GPTConfig, PRESET_CONFIGS
from src.trainers import build_trainer
from src.utils.config import RunConfig, load_config, save_config, normalize_method

EXIT_RESUMABLE = 3   # stopped early with a checkpoint; rerun the same command to continue
from src.utils.logging_utils import get_logger

logger = get_logger("train")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available — falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_str)


def build_model_from_cfg(cfg: RunConfig) -> torch.nn.Module:
    mc = cfg.model
    if mc.preset in PRESET_CONFIGS:
        base = copy.deepcopy(PRESET_CONFIGS[mc.preset])
    else:
        base = GPTConfig()

    # Apply per-field overrides
    for attr in ("n_layers", "d_model", "n_heads", "seq_len", "vocab_size"):
        val = getattr(mc, attr)
        if val > 0:
            setattr(base, attr, val)
    # Default model seq_len to data seq_len if not explicitly overridden
    if mc.seq_len == 0 and cfg.data.seq_len > 0:
        base.seq_len = cfg.data.seq_len
    base.dropout = mc.dropout
    base.bias    = mc.bias
    base.qk_norm = mc.qk_norm
    base.z_loss  = mc.z_loss
    base.__post_init__()

    model = build_model(base)
    logger.info(
        f"Model: {mc.preset} | "
        f"params={model.num_parameters():,} | "
        f"n_layers={base.n_layers} d_model={base.d_model} n_heads={base.n_heads}"
    )
    return model


def apply_overrides(cfg: RunConfig, overrides: list[str]) -> RunConfig:
    """
    Apply dotted-path key=value overrides to a RunConfig.
    Example:  ["distribution.M_workers=4", "runtime.seed=1"]
    """
    import yaml
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got: {ov!r}")
        key, val = ov.split("=", 1)
        parts = key.strip().split(".")
        obj = cfg
        for part in parts[:-1]:
            obj = getattr(obj, part)
        field = parts[-1]
        current = getattr(obj, field)
        # Cast to the same type as the current value
        try:
            casted = type(current)(yaml.safe_load(val))
        except Exception:
            casted = val
        setattr(obj, field, casted)
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="CS769 DiLoCo/SNOO Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--override", nargs="*", default=[],
        help="Config overrides in key=value format, e.g. distribution.M_workers=4"
    )
    parser.add_argument("--log_geometry", action="store_true",
                        help="Log worker-diversity geometry metrics (E3; slower)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Execute a minimal 1-2 step verification run to validate pipeline & memory")
    args = parser.parse_args()

    # Load + override config
    cfg = load_config(args.config)
    if args.override:
        cfg = apply_overrides(cfg, args.override)

    if args.dry_run:
        logger.info("[DRY-RUN] MODE ACTIVATED: executing 1-2 steps to verify pipeline, GPU memory, and checkpointing.")
        cfg.distribution.local_batch_size = min(cfg.distribution.local_batch_size, 4)
        cfg.data.seq_len = min(cfg.data.seq_len, 128)
        cfg.data.num_workers = 0
        step_tokens = max(cfg.distribution.local_batch_size * cfg.data.seq_len, 128)
        cfg.data.token_budget = step_tokens * max(cfg.distribution.M_workers, 1) * 2
        cfg.data.eval_token_budget = step_tokens
        cfg.eval.eval_every_tokens = 1
        cfg.eval.checkpoint_every_tokens = 1
        cfg.eval.use_wandb = False
        if cfg.distribution.H_inner_steps > 2:
            cfg.distribution.H_inner_steps = 2
        if cfg.distribution.M_workers > 2:
            cfg.distribution.M_workers = 2
        is_cpu = (cfg.runtime.device == "cpu") or not torch.cuda.is_available()
        if is_cpu and cfg.model.preset in ("160m", "410m", "1b"):
            logger.info("[DRY-RUN] Running on CPU: testing with '60m' architecture to match CPU memory constraints.")
            cfg.model.preset = "60m"
        try:
            import datasets  # type: ignore
        except ImportError:
            if cfg.data.corpus != "synthetic":
                logger.info("[DRY-RUN] 'datasets' package not found in current environment. Using synthetic tokens for dry-run verification.")
                cfg.data.corpus = "synthetic"

    normalize_method(cfg)
    out_dir = Path(cfg.output_dir) / cfg.run_name
    done_file = out_dir / "DONE.json"
    if done_file.exists() and not args.dry_run:
        logger.info(f"{cfg.run_name}: already complete ({done_file}); nothing to do.")
        return 0

    logger.info(f"Run: {cfg.run_name}  |  method: {cfg.distribution.method}  |  "
                f"M={cfg.distribution.M_workers} H={cfg.distribution.H_inner_steps} "
                f"outer={cfg.outer_optimizer.type}")
    logger.info(f"Token budget: {cfg.data.token_budget:,}")

    set_seed(cfg.runtime.seed)
    device = resolve_device(cfg.runtime.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info(f"Device: {device} ({torch.cuda.get_device_name(device)})")
    logger.info(f"Precision: {cfg.runtime.precision} (torch.autocast)")

    model = build_model_from_cfg(cfg)

    d = cfg.data
    method = cfg.distribution.method
    M = cfg.distribution.M_workers
    # Single-stream methods read the full corpus; multi-worker methods get M shards.
    n_streams = 1 if method in ("dp_adamw", "sw_adamw", "snoo") else M
    shard_mode = d.shard_mode            # normalize_method() sets "clone" for clone_* methods
    B = cfg.distribution.local_batch_size

    if d.corpus == "memmap":
        from src.data.dataset import MemmapBatcher, FixedEvalSet
        ddir = Path(d.data_dir)
        if not ddir.is_absolute():
            ddir = Path(__file__).parent.parent / ddir
        def _src(w):
            # "skew": worker w reads its own source-disjoint file (see scripts/prepare_skew.py)
            return ddir / (f"train_skew_w{w}.bin" if shard_mode == "skew" else "train.bin")
        train_iters = {
            w: MemmapBatcher(_src(w), d.seq_len, B, worker_idx=w, n_workers=n_streams,
                             shard_mode=shard_mode, seed=d.shard_seed + cfg.runtime.seed)
            for w in range(n_streams)
        }
        need = d.token_budget // max(n_streams, 1) if shard_mode != "clone" else d.token_budget
        have = len(train_iters[0]) * (d.seq_len + 1)
        if have < need:
            logger.warning(f"Shard has {have:,} tokens < {need:,} needed: data will repeat (epoch>1).")
        eval_iter = FixedEvalSet(ddir / "val.bin", d.seq_len, B, d.eval_token_budget)
    else:
        datasets = build_worker_datasets(
            corpus=d.corpus, tokenizer_name=d.tokenizer, seq_len=d.seq_len, M_workers=n_streams,
            shard_mode=shard_mode, shard_seed=d.shard_seed, vocab_size=50257, token_budget=d.token_budget,
        )
        train_iters = {w: iter(make_dataloader(datasets[w], B, d.num_workers)) for w in range(n_streams)}
        eval_ds = build_worker_datasets(
            corpus=d.corpus, tokenizer_name=d.tokenizer, seq_len=d.seq_len, M_workers=1,
            shard_mode="iid", shard_seed=d.shard_seed + 9999, vocab_size=50257,
            token_budget=d.eval_token_budget,
        )[0]
        eval_iter = iter(make_dataloader(eval_ds, B))

    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    trainer = build_trainer(cfg, model, train_iters, eval_iter, device, log_geometry=args.log_geometry)
    if not trainer.try_resume():
        trainer.logger.truncate_after(-1)      # fresh start: clear partial logs
    t_start, tok_start = time.time(), trainer.token_counter.total_tokens
    results = trainer.train()
    elapsed = time.time() - t_start
    tps = (trainer.token_counter.total_tokens - tok_start) / max(elapsed, 1e-9)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    logger.info(f"Session throughput: {tps:,.0f} tok/s  |  peak GPU mem: {peak:.1f} GiB  |  "
                f"{trainer.token_counter}")
    with open(out_dir / "throughput.jsonl", "a") as f:
        f.write(json.dumps({"time": time.time(), "tok_per_s": tps, "peak_gib": peak,
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                            "tokens": trainer.token_counter.total_tokens, "secs": elapsed}) + "\n")

    if results.get("status") == "stopped":
        logger.info("Stopped before the deadline with a resumable checkpoint; exiting with code 3.")
        return EXIT_RESUMABLE

    if cfg.eval.downstream_tasks:
        try:
            results.update(trainer.evaluator.evaluate_downstream(trainer.model, cfg.eval.downstream_tasks))
        except Exception as e:
            logger.warning(f"Downstream eval failed (non-fatal): {e}")

    if not args.dry_run:
        torch.save(trainer.model.state_dict(), out_dir / "final_model.pt")
        with open(done_file, "w") as f:
            json.dump({k: v for k, v in results.items() if not isinstance(v, dict)}, f, indent=2, default=str)
        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)   # resumable state no longer needed

    logger.info("=" * 60)
    logger.info("Training complete.")
    for k, v in results.items():
        if not isinstance(v, dict):
            logger.info(f"  {k}: {v}")
    logger.info("=" * 60)
    if args.dry_run:
        logger.info("[DRY-RUN] SUCCESSFUL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
