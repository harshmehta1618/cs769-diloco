# DiLoCo "free lunch" project — evidence archive (17 Nov 2026)

`diloco_evidence.tar.gz` (24 MB) holds everything needed to audit and re-derive every number in the report,
without model weights. `final_report.md` is the report as of this archive; `environment.txt` records versions.

## Unpack and rebuild the report
    mkdir evidence && tar -xzf diloco_evidence.tar.gz -C evidence && cd evidence
    python analysis/make_report.py          # needs numpy, matplotlib; writes reports/final_report.md + figures
(Verified: rebuilding from this archive reproduces the report byte for byte, apart from the timestamp line.)

## Contents
- `src/ scripts/ analysis/ tests/ configs/` — training code, queue/orchestration, fallback rules, report generator.
- `runs/<name>/` — per run: `config.yaml`, `run_summary.jsonl` (loss curves + diagnostics), `train_*.log`,
  `DONE.json`, and where present `downstream.json`, `grad_noise.json`. No weights.
- `runs/_queue/` — manifest, frozen tuning choices (`frozen_s1.json`, `frozen_s2.json`, `frozen_s2_grid9.json`),
  `stability_fallback.json` and `fallback.log` (every divergence-triggered change), re-check logs.
- `runs/_fallback_archive/` — runs superseded by the stability fallback (kept as evidence; curves only).
- `data/*/meta.json`, `skew_meta.json` — exact file lists, token counts and shard statistics for the corpora.
- `reports/` — final report and figures.

## Run-name guide
- `e*_` iteration 2 (untuned outer step; SNOO/DiLoCo diverged). `t1_` inner-LR tuning, `t2_` outer-grid tuning (1B tokens).
- `it3_` **Recipe A** final runs (standard model; LRs after the predeclared stability fallback).
- `s1_` stabiliser probe (QK-norm+z-loss / no inner reset / outer momentum 0.8) on the configurations that diverged.
- `s2_` **Recipe B** final runs (QK-LayerNorm + z-loss in every method, each at its originally tuned LR).
- Suffixes: `_160m_/_410m_/_60m_` model size, `_seedN`, `_hNN` sync interval, `_gb128` global-batch-matched SNOO,
  `_skew/_shuffle` data partition, `_mom0` DiLoCo without outer momentum, `clone_*` all workers see identical data.

## Not included (recreate from scripts)
Model weights/snapshots (~540 GB on the cluster) and tokenised data (`scripts/prepare_data.py`, `prepare_skew.py`).

## Figures
- `figures/` — the 15 figures used by `final_report.md` (final recipes A and B, tuning, stability).
- `figures_iteration1/` — 5 earlier-iteration figures (11 Nov), not referenced by the final report.
- `diloco_free_lunch_paper_project_plan.pdf` — the original project plan.
