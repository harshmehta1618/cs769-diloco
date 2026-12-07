"""
Abstract base trainer.

All concrete trainers (DP-AdamW, SW-AdamW, SNOO, PeriodicAvg, DiLoCo)
inherit from this class and implement `train`.

Shared responsibilities:
  - token counter (single source of truth for LR and eval triggers)
  - inner optimizer construction
  - LR scheduling (cosine decay with linear warmup, keyed on tokens)
  - threshold-based eval / snapshot triggers (robust to large token jumps)
  - crash-safe full-state checkpoints + automatic resume
  - graceful stop before the Slurm deadline (TRAIN_DEADLINE) or on SIGUSR1/SIGTERM
  - optional micro-batching (memory only; identical math)
"""

from __future__ import annotations

import os
import signal
import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, Optional

import torch
import torch.nn as nn

from ..data.dataset import unpack_batch
from ..metrics.comm_tracker import CommunicationTracker
from ..metrics.evaluator import Evaluator
from ..optimizers.inner import build_inner_optimizer, update_lr
from ..utils.checkpoint import (
    capture_rng_state, restore_rng_state, save_training_state,
    latest_resumable_checkpoint, load_training_state,
)
from ..utils.config import RunConfig
from ..utils.logging_utils import TrainingLogger, get_logger
from ..utils.token_counter import TokenCounter

_log = get_logger("trainer")


class BaseTrainer(ABC):

    def __init__(
        self,
        cfg: RunConfig,
        model: nn.Module,
        train_iters: Dict[int, Iterator],   # {worker_idx: data_iterator}
        eval_iter,
        device: torch.device,
    ) -> None:
        self.cfg    = cfg
        self.model  = model.to(device)
        self.device = device

        self.train_iters = train_iters
        self.eval_iter   = eval_iter

        self.token_counter = TokenCounter(cfg.data.token_budget)

        io = cfg.inner_optimizer
        self.optimizer = build_inner_optimizer(
            model=self.model, lr=io.lr, betas=io.betas, eps=io.eps, weight_decay=io.weight_decay,
        )

        self.comm_tracker = CommunicationTracker()

        prec = cfg.runtime.precision.lower()
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec, torch.float32)
        self.use_amp = (prec in ("bf16", "fp16")) and (device.type == "cuda")
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16" and device.type == "cuda"))
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=(prec == "fp16" and device.type == "cuda"))

        self.evaluator = Evaluator(
            eval_data_iter=eval_iter,
            n_eval_tokens=cfg.data.eval_token_budget,
            device=device,
            use_amp=self.use_amp,
            amp_dtype=self.amp_dtype,
        )

        self.output_dir = Path(cfg.output_dir) / cfg.run_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = TrainingLogger(
            run_name=cfg.run_name,
            output_dir=self.output_dir,
            use_wandb=cfg.eval.use_wandb,
            wandb_project=cfg.eval.wandb_project,
            config_dict=asdict(cfg),
        )
        self.logger.set_log_every(cfg.eval.log_every_steps)

        self._global_step = 0

        # Threshold-based triggers (next token count at which to fire)
        self._next_eval_tok = cfg.eval.eval_every_tokens
        self._next_snap_tok = cfg.eval.checkpoint_every_tokens
        self._last_ckpt_time = time.time()

        # Graceful-stop machinery
        dl = os.environ.get("TRAIN_DEADLINE", "")
        self._deadline: Optional[float] = float(dl) if dl else None
        self._stop_requested = False
        self._install_signal_handlers()
        self.stopped_early = False

    # ------------------------------------------------------------------
    @abstractmethod
    def train(self) -> dict:
        """Run (or resume) training until the token budget is exhausted."""

    # ------------------------------------------------------------------
    # Signals / deadline
    # ------------------------------------------------------------------
    def _install_signal_handlers(self) -> None:
        def _handler(signum, _frame):
            _log.warning(f"Received signal {signum}: will checkpoint and exit at next step boundary.")
            self._stop_requested = True
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass   # not in main thread

    def _should_stop(self, last_step_seconds: float) -> bool:
        if self._stop_requested:
            return True
        if self._deadline is None:
            return False
        # need time for: one more step (+50% slack) + checkpoint write + margin
        return time.time() + 1.5 * last_step_seconds + 180 > self._deadline

    # ------------------------------------------------------------------
    # LR / stepping
    # ------------------------------------------------------------------
    def _update_lr(self, optimizer: Optional[torch.optim.Optimizer] = None) -> float:
        io = self.cfg.inner_optimizer
        return update_lr(
            optimizer=optimizer or self.optimizer,
            total_tokens=self.token_counter.total_tokens,
            token_budget=self.token_counter.token_budget,
            peak_lr=io.lr,
            warmup_tokens=io.warmup_tokens,
            min_lr_ratio=io.min_lr_ratio,
        )

    def _forward_backward(self, model: nn.Module, input_ids: torch.Tensor,
                          targets: torch.Tensor, loss_scale: float = 1.0) -> torch.Tensor:
        """
        Forward + backward of one batch, optionally split into micro-batches.
        Returns the (detached) mean loss of the batch. Gradients equal those
        of the unsplit batch (losses are mean-reduced and re-weighted).
        """
        mb = self.cfg.distribution.micro_batch_size
        B = input_ids.size(0)
        chunks = [(0, B)] if (mb <= 0 or mb >= B) else [(i, min(i + mb, B)) for i in range(0, B, mb)]
        total = torch.zeros((), device=input_ids.device)
        for s, e in chunks:
            w = (e - s) / B
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                _, loss = model(input_ids[s:e], targets[s:e])
            scaled = loss * (w * loss_scale)
            if self.scaler.is_enabled():
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total += loss.detach() * w
        return total

    def _clip_and_step(self, model: Optional[nn.Module] = None,
                       optimizer: Optional[torch.optim.Optimizer] = None) -> torch.Tensor:
        """Gradient clipping + optimizer step. Returns grad norm (tensor, no sync)."""
        model = model or self.model
        optimizer = optimizer or self.optimizer
        if self.scaler.is_enabled():
            self.scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), self.cfg.inner_optimizer.grad_clip)
        if self.scaler.is_enabled():
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return grad_norm

    # ------------------------------------------------------------------
    # Eval / snapshots (threshold based: fire once each time tokens cross a multiple)
    # ------------------------------------------------------------------
    def _maybe_evaluate(self) -> Optional[dict]:
        if self.token_counter.total_tokens >= self._next_eval_tok:
            freq = max(1, self.cfg.eval.eval_every_tokens)
            while self._next_eval_tok <= self.token_counter.total_tokens:
                self._next_eval_tok += freq
            m = self.evaluator.evaluate(self.model)
            try:
                m["max_attn_logit"] = self._attn_logit_diag()
            except Exception as e:                       # diagnostics must never break training
                _log.warning(f"attn-logit diag failed: {e}")
            return m
        return None

    def _attn_logit_diag(self, n_seq: int = 4) -> float:
        """Max causal attention logit over all layers/heads on a fixed held-out probe (diagnostic only)."""
        m = self.model
        was_training = m.training
        m.eval()
        attn = [mod for mod in m.modules() if hasattr(mod, "c_attn")]
        for mod in attn:
            mod._diag = True
        try:
            batch = next(iter(self.eval_iter))[:n_seq]
            x = batch[:, :-1].to(self.device)
            with torch.no_grad():
                m(x)
            return max(getattr(mod, "max_attn_logit", float("nan")) for mod in attn)
        finally:
            for mod in attn:
                mod._diag = False
            if was_training:
                m.train()

    def _maybe_snapshot(self) -> None:
        """Weights-only snapshots at fixed token milestones (for later analysis)."""
        if self.token_counter.total_tokens >= self._next_snap_tok:
            freq = max(1, self.cfg.eval.checkpoint_every_tokens)
            while self._next_snap_tok <= self.token_counter.total_tokens:
                self._next_snap_tok += freq
            snap_dir = self.output_dir / "snapshots"
            snap_dir.mkdir(exist_ok=True)
            tmp = snap_dir / ".tmp.pt"
            torch.save(self.model.state_dict(), tmp)
            tmp.rename(snap_dir / f"tok_{self.token_counter.total_tokens:013d}.pt")

    # ------------------------------------------------------------------
    # Full-state checkpoint / resume
    # ------------------------------------------------------------------
    def _extra_state(self) -> dict:
        """Subclasses add trainer-specific state."""
        return {}

    def _load_extra_state(self, st: dict) -> None:
        pass

    def _data_state(self) -> dict:
        return {w: it.state_dict() for w, it in self.train_iters.items() if hasattr(it, "state_dict")}

    def save_resume_checkpoint(self) -> Path:
        state = {
            "format": 2,
            "global_step": self._global_step,
            "model": self.model.state_dict(),
            "token_counter": self.token_counter.state_dict(),
            "data": self._data_state(),
            "rng": capture_rng_state(),
            "scaler": self.scaler.state_dict(),
            "comm_tracker": self.comm_tracker,
            "next_eval_tok": self._next_eval_tok,
            "next_snap_tok": self._next_snap_tok,
            "extra": self._extra_state(),
        }
        path = save_training_state(self.output_dir, self._global_step,
                                   self.token_counter.total_tokens, state,
                                   keep=self.cfg.eval.keep_checkpoints)
        self._last_ckpt_time = time.time()
        _log.info(f"Checkpoint saved -> {path}  ({self.token_counter})")
        return path

    def _maybe_time_checkpoint(self) -> None:
        mins = self.cfg.eval.checkpoint_every_minutes
        if mins > 0 and time.time() - self._last_ckpt_time >= mins * 60:
            self.save_resume_checkpoint()

    def try_resume(self) -> bool:
        ckpt = latest_resumable_checkpoint(self.output_dir)
        if ckpt is None:
            return False
        st = load_training_state(ckpt, self.device)
        self.model.load_state_dict(st["model"])
        self.token_counter.load_state_dict(st["token_counter"])
        for w, ds in st.get("data", {}).items():
            if w in self.train_iters and hasattr(self.train_iters[w], "load_state_dict"):
                self.train_iters[w].load_state_dict(ds)
        restore_rng_state(st["rng"])
        self.scaler.load_state_dict(st["scaler"])
        self.comm_tracker = st["comm_tracker"]
        self._next_eval_tok = st["next_eval_tok"]
        self._next_snap_tok = st["next_snap_tok"]
        self._global_step = st["global_step"]
        self._load_extra_state(st["extra"])
        # drop log rows written after this checkpoint (they will be re-done)
        self.logger.truncate_after(self.token_counter.total_tokens)
        _log.info(f"RESUMED from {ckpt}  step={self._global_step}  {self.token_counter}")
        return True

    # ------------------------------------------------------------------
    def _next_batch(self, worker_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        batch = next(self.train_iters[worker_idx])
        return unpack_batch(batch, self.device)

    def _count_tokens(self, targets: torch.Tensor) -> int:
        return targets.numel()

    def _maybe_compile(self, model: nn.Module) -> nn.Module:
        """torch.compile with an eager fallback if compilation fails on this node."""
        if not (self.cfg.runtime.compile and self.device.type == "cuda" and hasattr(torch, "compile")):
            return model
        try:
            cm = torch.compile(model)
            T = self.cfg.data.seq_len
            mb = self.cfg.distribution.micro_batch_size or self.cfg.distribution.local_batch_size
            x = torch.zeros((mb, T), dtype=torch.long, device=self.device)
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                _, loss = cm(x, x)
            loss.backward()
            model.zero_grad(set_to_none=True)
            _log.info("torch.compile enabled (warm-up succeeded).")
            return cm
        except Exception as e:  # pragma: no cover
            model.zero_grad(set_to_none=True)
            _log.warning(f"torch.compile failed ({type(e).__name__}: {e}); using eager mode.")
            return model
