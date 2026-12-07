"""
Unified Two-Loop Trainer for DiLoCo / SNOO / PeriodicAvg / Clone-DiLoCo.

  method="snoo"        → M=1 worker, outer optimizer = Nesterov
  method="periodic_avg"→ M workers, outer optimizer = plain averaging
  method="diloco"      → M workers, outer optimizer = Nesterov
  method="clone_diloco"→ M workers (clone shard mode), outer = Nesterov

Algorithm (per outer step t):
  1.  θ_ref = current reference parameters (self.model)
  2.  For each worker w = 1..M  (run sequentially on one GPU):
        load θ_ref into the worker buffer, run H AdamW steps on shard w
        accumulate  Δ̄ += (θ_ref − θ_w) / M
  3.  θ_new = outer_opt.step(θ_ref, Δ̄); copy into self.model
  4.  inner-optimizer state is reset (reset_inner=True) or kept per worker

Memory: workers run one after another, so a SINGLE worker buffer model is
reused for all M workers. This is mathematically identical to keeping M
model copies (each worker starts from θ_ref and only Δ̄ is needed), but
peak GPU memory no longer grows with M. With reset_inner=False, M
optimizer states are kept (one per worker) on the shared buffer.

Checkpoints are written only at outer-step boundaries, where the complete
state is (θ_ref, outer momentum, [inner states], token counter, data pos).
"""

from __future__ import annotations

import copy
import time
from typing import Dict, Iterator, List, Optional

import torch
import torch.nn as nn

from .base_trainer import BaseTrainer
from ..metrics.comm_tracker import CommunicationTracker
from ..metrics.geometry import compute_all_geometry_metrics
from ..optimizers.inner import build_inner_optimizer
from ..optimizers.outer import build_outer_optimizer
from ..utils.config import RunConfig


class TwoLoopTrainer(BaseTrainer):

    def __init__(self, cfg: RunConfig, model: nn.Module, train_iters: Dict[int, Iterator],
                 eval_iter, device: torch.device, log_geometry: bool = False) -> None:
        super().__init__(cfg, model, train_iters, eval_iter, device)
        self.log_geometry = log_geometry
        M  = cfg.distribution.M_workers
        oo = cfg.outer_optimizer

        # Single reusable worker buffer (see module docstring)
        self.worker_model: nn.Module = copy.deepcopy(self.model).to(device)
        self.worker_train_model = self._maybe_compile(self.worker_model)
        self.worker_optimizers: List[torch.optim.Optimizer] = [
            self._new_inner_opt() for _ in range(1 if oo.reset_inner else M)
        ]

        self.outer_optimizer = build_outer_optimizer(
            outer_type=oo.type,
            ref_params_iter=iter(self.model.named_parameters()) if oo.type == "nesterov" else None,
            outer_lr=oo.outer_lr, momentum=oo.momentum, nesterov=oo.nesterov,
        )
        self.comm_tracker = CommunicationTracker()

    def _new_inner_opt(self) -> torch.optim.Optimizer:
        io = self.cfg.inner_optimizer
        return build_inner_optimizer(model=self.worker_model, lr=io.lr, betas=io.betas,
                                     eps=io.eps, weight_decay=io.weight_decay)

    # ------------------------------------------------------------------
    def _extra_state(self) -> dict:
        return {
            "outer": self.outer_optimizer.state_dict() if self.outer_optimizer is not None else None,
            "worker_opts": (None if self.cfg.outer_optimizer.reset_inner
                            else [o.state_dict() for o in self.worker_optimizers]),
        }

    def _load_extra_state(self, st: dict) -> None:
        if self.outer_optimizer is not None and st.get("outer") is not None:
            self.outer_optimizer.load_state_dict(st["outer"])
        if st.get("worker_opts"):
            for o, sd in zip(self.worker_optimizers, st["worker_opts"]):
                o.load_state_dict(sd)

    # ------------------------------------------------------------------
    def _run_inner_loop(self, worker_idx: int, opt: torch.optim.Optimizer) -> torch.Tensor:
        """H inner AdamW steps for worker `worker_idx` on the shared buffer. Returns mean loss."""
        H  = self.cfg.distribution.H_inner_steps
        wm = self.worker_model
        wm.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=self.device)
        n = 0
        acc = max(1, self.cfg.distribution.grad_accumulation)   # Protocol B: larger effective batch
        for _ in range(H):
            for _a in range(acc):
                input_ids, targets = self._next_batch(worker_idx)
                loss_sum += self._forward_backward(self.worker_train_model, input_ids, targets,
                                                   loss_scale=1.0 / acc) / acc
                self.token_counter.step(self._count_tokens(targets))
            n += 1
            self._update_lr(opt)
            if self.scaler.is_enabled():
                self.scaler.unscale_(opt)
            gn = nn.utils.clip_grad_norm_(wm.parameters(), self.cfg.inner_optimizer.grad_clip)
            d = self._inner_diag                                   # pre-clip grad norm statistics (no sync)
            d["sum"] += gn; d["max"] = torch.maximum(d["max"], gn)
            d["clipped"] += (gn > self.cfg.inner_optimizer.grad_clip).float(); d["n"] += 1
            if self.scaler.is_enabled():
                self.scaler.step(opt)
                self.scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        return loss_sum / max(n, 1)

    def _reference_gradient(self, n_batches: int = 4) -> Dict[str, torch.Tensor]:
        """
        Synchronous reference gradient at θ_ref (sync point), from a FIXED probe of
        held-out batches so it consumes no training data and is identical across methods.
        """
        m = self.model
        was_training = m.training
        m.eval()                                   # diagnostic gradient = pure cross-entropy (no z-loss, no dropout)
        m.zero_grad(set_to_none=True)
        it = iter(self.eval_iter)
        k = 0
        for batch in it:
            x, y = batch[:, :-1].to(self.device).contiguous(), batch[:, 1:].to(self.device).contiguous()
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                _, loss = m(x, y)
            (loss / n_batches).backward()
            k += 1
            if k >= n_batches:
                break
        g = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        m.train(was_training)
        return g

    # ------------------------------------------------------------------
    def train(self) -> dict:
        M = self.cfg.distribution.M_workers
        reset_inner = self.cfg.outer_optimizer.reset_inner
        outer_step = self._global_step
        step_time = 0.0
        ref_named = dict(self.model.named_parameters())
        buf_named = dict(self.worker_model.named_parameters())

        while not self.token_counter.budget_exhausted:
            t0 = time.time()
            outer_step += 1
            self._global_step = outer_step

            z = lambda: torch.zeros((), device=self.device)
            self._inner_diag = {"sum": z(), "max": z(), "clipped": z(), "n": 0}
            ref_grad = self._reference_gradient() if self.log_geometry else None
            avg_pg = {n: torch.zeros_like(p) for n, p in ref_named.items()}
            pseudo_grads = [] if self.log_geometry else None
            losses = []
            n_ran = 0

            for w in range(M):
                if self.token_counter.budget_exhausted:
                    break
                with torch.no_grad():
                    for n, p in buf_named.items():
                        p.copy_(ref_named[n])
                if reset_inner:
                    self.worker_optimizers[0] = self._new_inner_opt()
                    opt = self.worker_optimizers[0]
                else:
                    opt = self.worker_optimizers[w]
                losses.append(self._run_inner_loop(w, opt))
                n_ran += 1
                with torch.no_grad():
                    pg = {} if self.log_geometry else None
                    for n, p in buf_named.items():
                        diff = ref_named[n].data - p.data
                        avg_pg[n].add_(diff)
                        if pg is not None:
                            pg[n] = diff
                    if pg is not None:
                        pseudo_grads.append(pg)

            with torch.no_grad():
                for g in avg_pg.values():
                    g.div_(max(n_ran, 1))
                ref_params = {n: p.data for n, p in ref_named.items()}
                with self.comm_tracker.record(outer_step, self.token_counter.total_tokens) as rec:
                    rec.set_payload(self.model)
                    new_params = (self.outer_optimizer.step(ref_params, avg_pg)
                                  if self.outer_optimizer is not None else ref_params)

                geo_metrics = {}
                if self.log_geometry and pseudo_grads:
                    worker_params = [{n: ref_params[n] - pg[n] for n in pg} for pg in pseudo_grads]
                    velocity = getattr(self.outer_optimizer, "_velocity", None)
                    geo_metrics = compute_all_geometry_metrics(
                        pseudo_grads=pseudo_grads, worker_params=worker_params,
                        avg_pseudo_grad=avg_pg, reference_grad=ref_grad, velocity=velocity)

                upd_sq = sum(((new_params[n] - ref_params[n]).float() ** 2).sum() for n in ref_params)
                pg_sq = sum((g.float() ** 2).sum() for g in avg_pg.values())
                d = self._inner_diag
                diag = {"outer_update_norm": upd_sq.sqrt().item(), "avg_pg_norm": pg_sq.sqrt().item(),
                        "inner_gn_mean": (d["sum"] / max(d["n"], 1)).item(), "inner_gn_max": d["max"].item(),
                        "inner_clip_frac": (d["clipped"] / max(d["n"], 1)).item()}
                diag["outer_update_ratio"] = diag["outer_update_norm"] / max(diag["avg_pg_norm"], 1e-12)
                for n, p in ref_named.items():
                    p.data.copy_(new_params[n])
            del avg_pg, new_params, pseudo_grads

            train_loss = torch.stack(losses).mean().item() if losses else float("nan")
            self.logger.log(step=outer_step, total_tokens=self.token_counter.total_tokens,
                            train_loss=train_loss, comm_bytes_total=self.comm_tracker.total_bytes,
                            **diag, **geo_metrics)

            eval_metrics = self._maybe_evaluate()
            if eval_metrics:
                self.logger.log(step=outer_step, total_tokens=self.token_counter.total_tokens, **eval_metrics)
            self._maybe_snapshot()
            step_time = max(step_time * 0.7, time.time() - t0)   # conservative estimate

            if self.token_counter.budget_exhausted:
                break
            self._maybe_time_checkpoint()
            if self._should_stop(step_time):
                self.save_resume_checkpoint()
                self.stopped_early = True
                return {"status": "stopped", "total_tokens": self.token_counter.total_tokens}

        final_metrics = self.evaluator.evaluate(self.model)
        self.logger.log(step=outer_step, total_tokens=self.token_counter.total_tokens,
                        **{f"final_{k}": v for k, v in final_metrics.items()})
        self.logger.finish()
        return {
            "status":           "done",
            "method":           self.cfg.distribution.method,
            "M_workers":        M,
            "H_inner_steps":    self.cfg.distribution.H_inner_steps,
            "outer_opt_type":   self.cfg.outer_optimizer.type,
            "total_tokens":     self.token_counter.total_tokens,
            "comm_bytes":       self.comm_tracker.total_bytes,
            "comm_summary":     self.comm_tracker.summary(),
            **{f"final_{k}": v for k, v in final_metrics.items()},
        }
