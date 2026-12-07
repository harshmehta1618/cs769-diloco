"""
DP-AdamW / SW-AdamW trainer.

DP-AdamW : synchronous data-parallel AdamW, simulated on one device. The
           global batch is M_workers x local_batch_size (gradient accumulation
           over M micro-steps), i.e. the same tokens-per-optimizer-step that
           DiLoCo averages across its M workers.
SW-AdamW : single-worker AdamW with global batch = local_batch_size.

Every gradient step advances the shared token counter, which drives the LR
schedule and evaluation triggers — identical to all other trainers.
"""

from __future__ import annotations

import time
from typing import Dict, Iterator

import torch
import torch.nn as nn

from .base_trainer import BaseTrainer
from ..utils.config import RunConfig


class DPAdamWTrainer(BaseTrainer):

    def __init__(self, cfg: RunConfig, model: nn.Module, train_iters: Dict[int, Iterator],
                 eval_iter, device: torch.device) -> None:
        super().__init__(cfg, model, train_iters, eval_iter, device)
        acc = max(1, cfg.distribution.grad_accumulation)
        if cfg.distribution.method == "dp_adamw":
            acc *= max(1, cfg.distribution.M_workers)
        self.accum_steps = acc
        self.train_model = self._maybe_compile(self.model)

    def _extra_state(self) -> dict:
        return {"optimizer": self.optimizer.state_dict()}

    def _load_extra_state(self, st: dict) -> None:
        self.optimizer.load_state_dict(st["optimizer"])

    def train(self) -> dict:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        step = self._global_step
        log_every = max(1, self.cfg.eval.log_every_steps)
        step_time = 0.0

        while not self.token_counter.budget_exhausted:
            t0 = time.time()
            loss_accum = torch.zeros((), device=self.device)
            for _ in range(self.accum_steps):
                input_ids, targets = self._next_batch(worker_idx=0)
                loss_accum += self._forward_backward(self.train_model, input_ids, targets,
                                                     loss_scale=1.0 / self.accum_steps) / self.accum_steps
                self.token_counter.step(self._count_tokens(targets))

            lr = self._update_lr()
            grad_norm = self._clip_and_step(self.model, self.optimizer)

            step += 1
            self._global_step = step
            if step % log_every == 0:
                self.logger.log(step=step, total_tokens=self.token_counter.total_tokens,
                                train_loss=loss_accum.item(), lr=lr, grad_norm=float(grad_norm))

            eval_metrics = self._maybe_evaluate()
            if eval_metrics:
                self.logger.log(step=step, total_tokens=self.token_counter.total_tokens, **eval_metrics)
            self._maybe_snapshot()
            step_time = 0.9 * step_time + 0.1 * (time.time() - t0) if step > 1 else time.time() - t0

            if self.token_counter.budget_exhausted:
                break
            self._maybe_time_checkpoint()
            if self._should_stop(step_time):
                self.save_resume_checkpoint()
                self.stopped_early = True
                return {"status": "stopped", "total_tokens": self.token_counter.total_tokens}

        final_metrics = self.evaluator.evaluate(self.model)
        self.logger.log(step=step, total_tokens=self.token_counter.total_tokens,
                        **{f"final_{k}": v for k, v in final_metrics.items()})
        self.logger.finish()
        return {
            "status":       "done",
            "method":       self.cfg.distribution.method,
            "global_batch": self.accum_steps * self.cfg.distribution.local_batch_size,
            "total_tokens": self.token_counter.total_tokens,
            "comm_bytes":   self.comm_tracker.total_bytes,
            **{f"final_{k}": v for k, v in final_metrics.items()},
        }
