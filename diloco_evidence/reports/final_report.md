# Where Does the Free Lunch Come From? — Project Report

*Generated 2026-11-22 14:31 from logged run summaries by `analysis/make_report.py`. Values marked "pending" are not finished yet; rerun the script to refresh.*

## Summary

**Question.** DiLoCo trains on M = 4 workers that synchronise only every H = 100 steps (about 100× less communication than data-parallel training). It bundles several ingredients: local steps, an outer Nesterov step, several workers, different data per worker, and a larger effective batch. This project asks **which ingredient is responsible for its quality**, by comparing seven methods that each differ from the next by one ingredient, with everything else held fixed (model, data, tokens, schedule, evaluation, tuning budget).

**Setup.** GPT-style decoder (160M parameters for the main comparison; 60M and 410M as scale checks), C4 English (GPT-2 tokenizer), 2B training tokens per run (1B at 60M), sequence length 1024, 32 sequences per worker step, M = 4, H = 100, 3 seeds per configuration, final validation loss on a fixed 5M-token held-out set. Methods: DP-AdamW (batch 4 × 32 every step), SW-AdamW (one worker, batch 32), SNOO (one worker + outer Nesterov step every H), PeriodicAvg (4 workers, plain averaging every H), DiLoCo (4 workers + outer Nesterov), and the two *Clone* controls where all workers see identical data.

### How the project evolved

| Stage | What we did | What happened | What we changed next |
|---|---|---|---|
| Iteration 1 | Pipeline check on synthetic tokens | Harness worked; numbers meaningless | Moved to real C4 data |
| Iteration 2 | Real C4, every method at inner LR 3e-4, DiLoCo's published outer setting (LR 0.7, momentum 0.9), untuned | DP, SW, PeriodicAvg stable; SNOO and DiLoCo **diverged** after 0.6–1B tokens | Tune every method fairly before comparing |
| Iteration 3, **Recipe A** | Per-method tuning at 1B tokens (inner LR grid with edge extension; 3×3 outer grid for SNOO/DiLoCo), then 2B-token final runs, standard GPT-2 model | Tuned LRs diverged on the longer schedule; a predeclared fallback lowered LRs until runs were stable | Diagnose the instability; add standard stabilisers |
| Iteration 3, **Recipe B** | Same comparison, QK-LayerNorm + z-loss in **every** method, each back at its originally tuned LR | All runs stable, low seed variance | — (final results) |

### Recipe A — what we did and what went wrong

Tuning chose inner LRs of DP 0.0024, SW 0.0012, SNOO 0.0006, PeriodicAvg 0.0006, DiLoCo 0.0003; outer settings SNOO 0.3/0.9 and DiLoCo 1.0/0.9 (after an edge re-check beyond the 3×3 grid). These were selected on 1B-token runs; the final runs are 2B tokens, so the cosine schedule keeps the LR near its peak twice as long. On that schedule several methods diverged:

- SW-AdamW (1 of 3 seeds) and SNOO (2 of 3) at their tuned LRs; DiLoCo at outer LR 1.0, then again at 0.7; Clone-DiLoCo twice.
- A predeclared rule (a run diverges if its validation loss rises > 0.25 above its running minimum) then stepped the affected method down its own tuning grid and redid all its runs. Diverged runs were archived, not discarded.
- End state: SW at 0.0006, SNOO / DiLoCo / Clone-DiLoCo at 0.00015, while DP (0.0024) and PeriodicAvg (0.0006) kept their tuned LRs.

| Recipe A, 160M | DP-AdamW | SW-AdamW | SNOO | PeriodicAvg | DiLoCo | Clone-DiLoCo | Clone-PeriodicAvg |
|---|---|---|---|---|---|---|---|
| final val loss | 3.363 ± 0.002 | 3.524 ± 0.043 | 3.687 ± 0.006 | 3.848 ± 0.001 | 4.014 ± 0.136 | 4.457 ± 0.080 | 3.951 ± 0.003 |
| inner LR used | 0.0024 | 0.0006 | 0.00015 | 0.0006 | 0.00015 | 0.00015 | 0.0006 |

Taken at face value, Recipe A says DiLoCo is the *worst* multi-worker method apart from its clone, with a large seed spread (sd 0.136). But the methods were no longer at comparable distances from their tuned settings: the fallback had cut DiLoCo's and SNOO's LRs by 2–4×, so Recipe A mixes the effect of the method with the effect of an LR it was forced into. At 60M every DiLoCo seed diverged even after the fallback, and at 160M all H = 300 runs diverged.

### Diagnosis and the stabiliser probe

The failing runs did not spike; their loss crept up over ~30M tokens while the outer-momentum buffer grew, i.e. the outer step over-extrapolated. Contributing factors: a small per-worker batch (32 sequences, 16× smaller than the DiLoCo paper), a plain GPT-2 block with no QK-LayerNorm or z-loss (the two standard fixes for attention- and output-logit growth, Wortsman et al. 2023), and the 1B → 2B schedule change. We re-ran the diverged configurations (160M, seed 0, original LRs) with one stabiliser each:

| Configuration that diverged in Recipe A | + QK-norm + z-loss | + keep inner Adam state | + outer momentum 0.8 |
|---|---|---|---|
| SNOO, inner 6e-4, outer 0.3/0.9 | 3.650 (stable) | 5.945 (diverged) | 3.698 (stable) |
| DiLoCo, inner 3e-4, outer 0.7/0.9 | 3.737 (stable) | 6.772 (diverged) | 3.817 (stable) |

QK-norm + z-loss is the only fix that works for both methods and needs no change to the method itself, so it became Recipe B.

### Recipe B — what we changed

- Added **QK-LayerNorm and z-loss (coefficient 1e-4) to every method**, so the model is the same for all seven.
- Every method runs at the **inner LR tuning originally chose** for it (no fallback). Outer settings: SNOO 0.3/0.9; DiLoCo and Clone-DiLoCo 0.7/0.9 (the 3×3-grid choice; 1.0 sat on the grid edge next to an unstable trial and diverged in Recipe A).
- Everything else identical to Recipe A: data, order, tokens, schedule, seeds, evaluation.

| 160M, 3 seeds | DP-AdamW | SW-AdamW | SNOO | PeriodicAvg | DiLoCo | Clone-DiLoCo | Clone-PeriodicAvg |
|---|---|---|---|---|---|---|---|
| Recipe A | 3.363 | 3.524 | 3.687 | 3.848 | 4.014 | 4.457 | 3.951 |
| **Recipe B** | **3.338** ± 0.007 | **3.484** ± 0.007 | **3.662** ± 0.010 | **3.878** ± 0.004 | **3.731** ± 0.007 | **3.929** ± 0.003 | **4.006** ± 0.003 |
| change B − A | -0.025 | -0.039 | -0.025 | +0.030 | -0.283 | -0.528 | +0.055 |
| diverged seeds, A / B | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 3 / 0 | 0 / 0 |

Across the 21 finished Recipe-B core runs, no seed diverged and the seed standard deviation is at most 0.010 (Recipe A DiLoCo: 0.136). DiLoCo gains the most (-0.283), confirming that much of its Recipe-A deficit came from the forced LR cut, not from the method.

### What gives the "free lunch" (Recipe B, 160M, paired over 3 seeds)

1. **Communication is the lunch; loss is not free.** DiLoCo and PeriodicAvg communicate about 100× fewer bytes than DP-AdamW (one exchange per 100 steps), but at the same token budget DiLoCo is +0.393 behind DP-AdamW, +0.246 behind SW-AdamW and +0.068 behind SNOO.
2. **The outer Nesterov step only helps when there are several workers.** With one worker it hurts (SNOO − SW = +0.178); with four it helps (DiLoCo − PeriodicAvg = -0.148). The interaction (-0.325) is the largest effect in the factorial: the outer step's value lies in combining several trajectories.
3. **Momentum is the part of the outer step that matters.** DiLoCo with outer momentum 0 reaches 4.008 (n=3), worse even than plain averaging (3.878).
4. **Data diversity helps.** Giving workers different data improves DiLoCo by -0.198 and PeriodicAvg by -0.128 versus clones that see identical data.
5. **Effective batch size explains part of the DP advantage.** SNOO with DP's global batch (4 × 32) reaches 3.493 (n=3) versus 3.662 at batch 32.
6. **Scale (410M) keeps the same order.** DP 3.215, SNOO 3.504, DiLoCo 3.587, PeriodicAvg 3.723; DiLoCo's gap to DP is +0.372 at 410M versus +0.393 at 160M.
7. **A second corpus (FineWeb-Edu, 1 seed) under Recipe B gives the same ranking as C4:** DP-AdamW < SW-AdamW < SNOO < DiLoCo < PeriodicAvg. (Recipe A on FineWeb-Edu: DP-AdamW < SW-AdamW < SNOO < PeriodicAvg < DiLoCo.)

### Caveats

- Learning rates were tuned without the stabilisers and at 1B tokens. A one-seed check under Recipe B (§4R.2) found 2× inner LR worse for DP, SW and SNOO, neutral for PeriodicAvg, and better for DiLoCo (−0.02); DiLoCo at outer LR 1.0 improved by −0.05. DiLoCo is therefore slightly under-tuned in the main table, but no ranking changes. Lower LRs were not checked.
- Per-worker batch is 32 sequences (DiLoCo paper: 512). Small batches make the outer step noisier and may be why DiLoCo trails single-worker baselines here; the published result is not contradicted at its own batch size.
- Models up to 410M and a single 2B-token pass; 3 seeds give coarse bootstrap intervals.
- Some variants (DiLoCo shuffle, H = 300 under Recipe B, FineWeb-Edu) have a single seed.
- Recipe A's fallback rule was declared after the first divergences were seen, but before any DiLoCo-family final run.

## Discussion

### What the "free lunch" is, and what it is not

DiLoCo's claim is that a model trained on several loosely coupled workers can match data-parallel training while communicating orders of magnitude less. In our setting the first half of that claim does not hold, and the second half does.

At an equal token budget, DiLoCo ends 0.39 nats behind DP-AdamW at 160M (3.731 vs 3.338, Recipe B, 3 seeds, 95% CI [0.378, 0.401]) and 0.37 nats behind at 410M (3.587 vs 3.215). It is also behind the two single-worker baselines, SW-AdamW (+0.246) and SNOO (+0.068). A learning-rate check (§4R.2) shows DiLoCo's outer LR of 0.7 is slightly conservative. Outer LR 1.0 gains 0.05 on seed 0, which narrows these gaps without closing any of them. What DiLoCo does deliver is a ~100× reduction in traffic: 38 bytes per token against 3,804 for DP. Under a simulated ring all-reduce with no compute/communication overlap, that makes 2B tokens take 1.4 h on 4 workers at 1 Gbit/s, against 26.4 h for DP. At 25–100 Gbit/s the difference almost disappears (DP 2.1 h / 1.3 h vs DiLoCo 1.1 h). The lunch is therefore **communication, paid for in loss**, and it is only worth eating when the interconnect is slow.

This does not contradict the original DiLoCo result. Our per-worker batch is 32 sequences, 16× smaller than the paper's 512, and our models stop at 410M. Two trends in our own data point the same way as the published scaling studies: DiLoCo's gap to DP shrinks with model size (0.60 at 60M, 0.39 at 160M, 0.37 at 410M in Recipe B), and the batch-matched control (below) shows that per-step batch size accounts for a large part of the single-worker vs DP difference. We see a free lunch that is smaller than advertised at small scale and small batch, not an absent one.

### Where DiLoCo's quality comes from

The decomposition separates two questions: what makes DiLoCo better than plain averaging, and what makes all the low-communication methods worse than DP.

**1. Outer momentum fixes the step size of averaging.** Among methods that communicate equally rarely, DiLoCo beats PeriodicAvg by 0.148 nats. DiLoCo with outer momentum 0 (outer LR 0.7) is *worse* than plain averaging (4.008 vs 3.878). Without momentum, an outer LR below 1 just takes a shortened step towards the worker average. With momentum 0.9 the effective outer step is roughly 0.7 / (1 − 0.9) ≈ 7× the averaged update. When workers take different paths, their updates partially cancel, so the averaged update is shorter than any single worker's. Our reading is that outer momentum mainly restores the step length that averaging loses and keeps the component that workers agree on across rounds. It is not a different kind of optimiser.

**2. The outer step only helps when it combines several trajectories.** The 2×2 factorial (outer Nesterov × number of workers) has a large interaction (−0.325, CI [−0.336, −0.318]). Adding the outer Nesterov step to a single worker *hurts* (SNOO − SW = +0.178), and adding it to four workers *helps* (DiLoCo − PeriodicAvg = −0.148). Applied to one trajectory, the outer step extrapolates that worker's own noisy progress. Applied to an average of four, it extrapolates a lower-variance direction. The main effect of the outer step, averaged over both cases, is near zero (+0.015). Reporting only the main effect would hide the mechanism.

**3. More distinct data, not data heterogeneity, is what the workers contribute.** Clone controls, in which all workers read the identical stream, lose 0.198 (DiLoCo) and 0.128 (PeriodicAvg) against their IID versions. In the clone runs the four workers compute the same gradients, so the run sees a quarter of the distinct tokens. The logged geometry confirms this: clone workers' pseudo-gradients have cosine similarity 1.0 and the distance between them stays near zero (Fig. 5). The clone gap therefore measures the value of three extra workers' worth of data. How that data is split matters little: source-skewed shards (3.730, 3 seeds), independent full-corpus shuffles (3.727) and IID shards (3.731) are indistinguishable. Our skew is mild, though: shards split by website hash have near-identical token entropy, so strongly non-IID data remains untested.

**4. The gap to DP is mostly a batch and step-count effect.** At equal tokens, DP takes 15k steps at batch 128, SW-AdamW 61k steps at batch 32, and each DiLoCo worker 15k steps at batch 32. Giving SNOO DP's global batch of 128 through gradient accumulation moves it from 3.662 to 3.493 (3 seeds). That is level with SW-AdamW but still 0.155 behind DP. Larger, less noisy steps are the single biggest reason DP wins. DiLoCo's local steps are taken at the small per-worker batch, and the outer step recovers only about 27% of the PeriodicAvg-to-DP gap ((3.878 − 3.731) / (3.878 − 3.338)).

**5. A longer sync interval costs little once training is stable.** Under Recipe B, DiLoCo at H = 300 reaches 3.741 vs 3.737 at H = 100 (seed 0): 3× less communication for 0.004 nats. At 60M a longer H was slightly better for both SNOO and DiLoCo. Under Recipe A every 160M H = 300 seed diverged. H sensitivity in our earlier results was a stability effect, not an intrinsic cost of infrequent communication.

### The methodological lesson: stability decides the ranking

The most consequential finding of the project is not one of the effects above. It is that a stability failure can reverse them. Under Recipe A (standard GPT-2 block, 1B-token-tuned learning rates, predeclared fallback), DiLoCo was the worst method apart from Clone-DiLoCo, behind even Clone-PeriodicAvg (4.014 ± 0.136 vs 3.951). The outer-step interaction was zero (+0.002, CI spanning 0). Clone-DiLoCo diverged in every seed. A reader of Recipe A alone would conclude that DiLoCo's outer step contributes nothing and that the method is fragile.

That reading was wrong. Two things went wrong together. First, learning rates tuned on 1B tokens sat close to the stability edge, and on the 2B schedule the LR stays near its peak twice as long. The two-loop methods, whose outer momentum compounds any drift, crossed that edge first. Second, the fallback that kept runs alive cut SNOO's and DiLoCo's learning rates by 2–4× while DP kept its tuned value. The comparison then measured the methods at unequal distances from their optima. The failing runs crept upward over ~30M tokens rather than spiking, and the gradient-noise proxy for Recipe-A DiLoCo grew by five orders of magnitude (0.0017 → 855), while under Recipe B it stays below 0.01 for every method (§6). Both are signatures of slow logit growth amplified by the outer step, not of a single bad batch.

A one-variable probe isolated the cause. QK-LayerNorm plus z-loss (1e-4) stabilised both SNOO and DiLoCo at their original learning rates. Lowering outer momentum to 0.8 also worked but changes the method. Keeping the inner Adam state across syncs made both diverge. Recipe B applies the stabilisers to *every* method, so the architecture stays shared and each method runs at the LR its own tuning chose. All 21 core runs were stable, the largest seed standard deviation fell from 0.136 to 0.010, and DiLoCo improved by 0.283. The other methods moved by at most 0.055.

Three practical points follow for anyone comparing distributed optimisers:

- **Tune on the schedule you will report.** A 1B-token tuning run did not reveal instabilities that appeared at 2B.
- **Report divergences as results, with a rule fixed in advance.** Our Recipe-A table is only interpretable because every diverged run was archived and every LR change is logged.
- **Stabilise the architecture before comparing optimisers.** Otherwise the method with the smallest stability margin is penalised twice: once by divergence, and again by the LR cut that prevents it.

One counterpoint keeps this from being a clean "Recipe B is simply better" story. At 410M, where Recipe A needed no fallback, Recipe-A DiLoCo (outer LR 1.0) beat Recipe-B DiLoCo (outer LR 0.7) by 0.040, while DP, SNOO and PeriodicAvg moved by ≤ 0.011. The stabilisers are close to free when training is already stable. The larger outer LR that Recipe A could use at 410M was worth a few hundredths of a nat, so Recipe B's fixed outer LR is slightly conservative there. The 160M check in §4R.2 agrees: DiLoCo at outer LR 1.0 under Recipe B gains 0.05, still without diverging.

### Robustness of the conclusions

- **Ranking across corpora and scales.** On FineWeb-Edu under Recipe B (one seed) the order is the same as on C4: DP 3.187 < SW 3.332 < SNOO 3.510 < DiLoCo 3.582 < PeriodicAvg 3.691. DiLoCo again gains most from the stabilisers (−0.21 vs Recipe A on FineWeb-Edu) and moves ahead of PeriodicAvg, as on C4. At 60M, 160M and 410M under Recipe B, DP < SNOO < DiLoCo holds at every size. At 160M and 410M, DiLoCo beats PeriodicAvg.
- **Seed variance.** Under Recipe B, seed standard deviations are ≤ 0.011 at every scale, an order of magnitude smaller than the effects we interpret. Paired bootstrap intervals for all factorial effects exclude zero except where stated.
- **Downstream tasks.** Zero-shot HellaSwag, PIQA and ARC-Easy follow the loss ranking under both recipes: DP-AdamW leads on all three at every scale (160M, Recipe B: 0.303 / 0.638 / 0.376), and under Recipe B DiLoCo edges PeriodicAvg at 160M (0.275 / 0.599 / 0.328 vs 0.270 / 0.593 / 0.318). At ≤ 410M and 2B tokens all scores are within a few points of chance, so loss remains the primary endpoint.
- **Harness.** Multi-worker gradient sums match single-device training to 2e-4 in loss, and checkpoint/resume is bit-exact. Workers were simulated on one GPU, so communication time is modelled, not measured.

### Limitations and what we would do next

1. **Learning rates were checked, not re-tuned, for Recipe B.** They were tuned without the stabilisers at 1B tokens. Because QK-norm and z-loss mainly make higher LRs safe, we re-ran each core method once at 2× its inner LR (§4R.2). DP (+0.036), SW (+0.086) and SNOO (+0.077) got worse, PeriodicAvg was unchanged (−0.007, seed-noise level), and DiLoCo improved (−0.023). DiLoCo at outer LR 1.0 improved more (3.691 vs 3.737). DiLoCo is therefore slightly under-tuned in the main comparison, which narrows its seed-0 gap to DP from 0.40 to about 0.36, but it still trails SNOO (3.651) and no ranking changes. Lower LRs, the combination of both DiLoCo changes, and more seeds were not run, so a full re-tune at 2B tokens with the stabilisers remains the first follow-up.
2. **Per-worker batch.** 32 sequences per worker is far below DiLoCo's operating point. A batch sweep (32 → 512) at 160M would test directly whether the DP gap closes as the paper's setting is approached.
3. **Scale and horizon.** We stop at 410M and 2B tokens (about 5 tokens per parameter at 410M and 16 at 160M, below the ~20 that is compute-optimal), and 410M covers only four of the seven methods. The trend of a shrinking DiLoCo gap needs at least one larger model to be more than suggestive.
4. **Seed counts in variants.** The shuffle, H = 300 (Recipe B) and FineWeb-Edu results are single seeds, and the H sweep beyond H = 100 was run for one seed only.
5. **Heterogeneity.** Our skewed shards are only mildly non-IID. Topic- or language-disjoint shards would test whether data heterogeneity matters when it is strong.
6. **Wall-clock.** Communication costs are simulated from logged payloads and an analytic all-reduce model, not measured on a real multi-node network.

### Conclusion

In a controlled comparison at 60M–410M parameters, DiLoCo's benefit is a 100-fold cut in communication, not better loss. At equal tokens it trails data-parallel AdamW by about 0.4 nats, with the gap shrinking as models grow. Relative to plain parameter averaging, its advantage comes from outer momentum applied to the average of several workers trained on distinct data. Momentum restores the step length that averaging loses, and it helps only when there is more than one trajectory to combine. How the data is split between workers matters little, and a longer sync interval is nearly free once training is stable. The largest lesson is methodological: without standard logit stabilisers, the two-loop methods sit closest to the stability edge, and the resulting divergences and learning-rate cuts reversed the apparent ranking. Comparisons of communication-efficient optimisers should stabilise the shared architecture and tune on the reported schedule before attributing differences to the methods.

## 1. Iterations

| Iteration | What ran | Outcome | Status |
|---|---|---|---|
| 1 — harness & tuning on synthetic tokens | E0 harness, 16 outer + 12 inner LR tuning runs (60M) | final val loss 10.909 ≈ ln(50257)=10.825: uniform random tokens carry no signal, so the tuning heat-map is uninformative | superseded |
| 2 — first real-data campaign (C4) | E1 pilot (60M, 20M tok), E2 (5 methods × 3 seeds, 160M, 2B tok), H / M sweeps and Clone-DiLoCo at 100M tok; outer Nesterov at the untuned DiLoCo default (0.7, 0.9) | DP 3.497, SW 3.488, PeriodicAvg 3.937 stable; SNOO 5.670 ± 1.737 and DiLoCo 6.186 ± 0.721 diverge mid-training (Fig. I2) | kept as evidence of outer-HP sensitivity |
| 3 — tuned campaign | equal 3-point inner-LR grid for every method, 3×3 outer grid for SNOO/DiLoCo, frozen by a predeclared rule, then the full plan matrix | see §3–§9 | tuning frozen |

![iteration 2](figures/fig_iteration2_divergence.png)

*Fig. I2 — Iteration 2 learning curves. DP-AdamW and PeriodicAvg improve monotonically; every Nesterov-outer run reaches its best loss early and then degrades; one SNOO seed survives.*

## 1b. Plan coverage

| Plan item | What was run | Done / started | Deviation from plan |
|---|---|---|---|
| E0 harness parity, resume, throughput | 1/2/4-device gradient-sum parity; GPU resume test; tok/s & MFU | 3 / 3 | workers simulated on one GPU (gradient sum ≡ all-reduce); no physical multi-GPU DDP |
| E1 reproduce free lunch, H ∈ {30,100,300}, 3 seeds | DP vs DiLoCo at 160M, H 30/100/300 × 3 seeds | 6 / 6 | — |
| E2 attribution (DP, SW, SNOO, PeriodicAvg, DiLoCo) + μ=0 bridge | + Clone-DiLoCo, Clone-PeriodicAvg; 3 seeds | 44 / 44 | — |
| E2b 410M confirmation | DP, SNOO, PeriodicAvg, DiLoCo × 3 seeds | 16 / 16 | 2B tokens instead of 6–10B (compute) |
| E3 worker diversity clone / IID / skew (+ shuffle) | DiLoCo clone, IID, source-skew ×3 seeds, shuffle ×1; geometry + sync-gradient angle | 4 / 4 | skew = disjoint websites (C4 has no domain labels) |
| E4 global-batch matched + gradient-noise proxy | SNOO at 128 seq/step × 3 seeds; grad-norm variance at snapshots | 3 / 3 | — |
| E5 scale × H (60M/160M/410M) | DP/SNOO/DiLoCo 3 seeds at H=100; SNOO/DiLoCo H 30/300 1 seed | 13 / 13 | 60M at 1B tokens |
| E6 communication Pareto + bandwidth replay | logged payload bytes; analytic ring all-reduce replay at 1–100 Gbit/s | 3 / 3 | wall-clock is simulated |
| E7 seeds, outer-HP heat-map, LR fairness, 2nd corpus | 3 seeds; 3×3 outer grid at 160M; equal 3-point inner-LR grid; FineWeb-Edu | 5 / 5 | heat-map at 160M only (plan: also medium) |
| E8 1B (optional) | not run | 0 / 0 | skipped: plan prioritises seeds at 100–410M over 1B |
| Downstream HellaSwag / PIQA / ARC-Easy | own zero-shot scorer (lm-eval formats), all final models | 73 / 73 | lm-eval not usable offline |

## 2. Controls held constant (Table 1)

| Control | Value (all methods) |
|---|---|
| Model family | GPT-2-style pre-LN decoder, tied embeddings, GELU MLP; 60M / 160M / 410M presets |
| Tokenizer / corpus | GPT-2 BPE; C4-en (2.15B-token pool, official validation split held out); FineWeb-Edu sample-10BT for the second-corpus replication |
| Sequence length / local batch | 1024 tokens / 32 sequences per worker step |
| Workers / sync interval | M = 4, H = 100 (unless the factor under study) |
| Token budget | 2B (160M, 410M), 1B (60M and tuning); every method stops at the same token count |
| Schedule | linear warmup over 2% of the budget, cosine to 10% of peak, keyed on the global token counter |
| Optimizer | AdamW β=(0.9, 0.95), ε=1e-8, wd 0.1 on ≥2-D weights, clip 1.0, fused kernel; inner-optimizer state reset after each sync |
| Precision | bf16 autocast, fp32 master weights and outer state |
| Data order | seeded permutation shared by all methods with the same seed; worker w of M reads windows w::M (IID) |
| Evaluation | fixed 5M-token held-out set, every 100M tokens; primary endpoint = loss at the final budget |
| Tuning budget | 3 inner-LR trials per method family; SNOO/DiLoCo additionally a 3×3 outer grid (9) |
| Global batch (Protocol A) | DP-AdamW 128 seq/step = M×32; SW-AdamW and SNOO 32; PeriodicAvg/DiLoCo 4×32 averaged |
| Global batch (Protocol B) | SNOO with 4-step accumulation = 128 seq/step (matches DP) |

## 3. Hyper-parameter tuning (iteration 3, 160M, 1B tokens, seed 0)

Selection rule (declared before tuning): lowest final validation loss among *stable* trials (final ≤ best-seen + 0.02); otherwise lowest final.

Grid-edge rule (declared before freezing): if a method's best LR is on the edge of its grid, the grid is extended one factor-2 step outward (at most twice) and the rule re-applied.

| Method | 0.00015 | 0.0003 | 0.0006 | 0.0012 | 0.0024 | 0.0048 | selected inner LR |
|---|---|---|---|---|---|---|---|
| DP-AdamW | — | 3.696 | 3.581 | 3.499 | 3.473 | 3.818 (unstable) | **0.0024** |
| SW-AdamW | — | 3.641 | 3.601 | 3.595 | 3.760 | — | **0.0012** |
| SNOO | — | 3.850 | 3.801 | 3.850 | — | — | **0.0006** |
| PeriodicAvg | — | 4.189 | 4.169 | 4.219 | — | — | **0.0006** |
| DiLoCo | 4.229 | 4.101 | 4.224 | 4.348 | — | — | **0.0003** |

![snoo heatmap](figures/fig_heatmap_snoo.png)

*SNOO: selected outer LR 0.3, momentum 0.9 (final 3.772).*

![diloco heatmap](figures/fig_heatmap_diloco.png)

*DiLoCo: selected outer LR 1, momentum 0.9 (final 4.004).*

*Edge re-check (added after the 3×3 grid froze, before any dependent final run started): the 3×3 choice 0.7/0.9 was on the upper outer-LR edge, so t2_diloco_olr0.85_mom0.9, t2_diloco_olr1_mom0.9 were run and the same selection rule re-applied over all trials — the choice changed.*

*SNOO's selection (outer LR 0.3, lower edge) was not re-checked: its final runs had already started; its stable grid points span only ≈0.06 in final loss, so the sensitivity is small (limitation).*

### 3b. Stability fallback (declared after the first final runs, before any DiLoCo-family final run)

The inner LRs above were tuned on 1B-token runs (seed 0). On the 2B-token final schedule the LR stays near its peak for longer, and some single-worker runs diverged. Rule, applied identically to every method: a final run *diverged* if its val loss ever exceeded its running minimum by > 0.25 nats; if any canonical seed of a (method, size) cell diverged, that cell drops to the next-lower LR of the method's own tuning grid and **all** its runs at that size are redone. For DiLoCo and Clone-DiLoCo (outer LR 1.0 selected at the edge of the extended grid, next to an unstable 0.85 trial) the first step is instead a return to the 3×3-grid choice, outer LR 0.7, with the inner LR unchanged. A cell that reaches the bottom of its grid has the grid extended one factor-2 step downward (the stage-1 edge rule; applied to SNOO@160M). Superseded runs are kept (robustness finding below).

| Cell | LR change | triggered by |
|---|---|---|
| SW-AdamW @ 160m | inner LR 0.0012 → **0.0006** | it3_sw_adamw_160m_seed1 |
| SNOO @ 160m | inner LR 0.0006 → **0.0003** | it3_snoo_160m_seed0, it3_snoo_160m_seed2 |
| SNOO @ 160m | inner LR 0.0003 → **0.00015** | it3_snoo_160m_seed2 |
| DiLoCo @ 160m | outer LR 1 → **0.7** | it3_diloco_160m_seed2 |
| DiLoCo @ 160m | inner LR 0.0003 → **0.00015** | it3_diloco_160m_seed0, it3_diloco_160m_seed2 |
| Clone-DiLoCo @ 160m | outer LR 1 → **0.7** | it3_clone_diloco_160m_seed0 |
| Clone-DiLoCo @ 160m | inner LR 0.0003 → **0.00015** | it3_clone_diloco_160m_seed0 |
| SNOO @ 60m | inner LR 0.0006 → **0.0003** | it3_snoo_60m_seed0 |
| SNOO @ 60m | inner LR 0.0003 → **0.00015** | it3_snoo_60m_seed0, it3_snoo_60m_seed1, it3_snoo_60m_seed2 |
| DiLoCo @ 60m | outer LR 1 → **0.7** | it3_diloco_60m_seed0 |
| DiLoCo @ 60m | inner LR 0.0003 → **0.00015** | it3_diloco_60m_seed1 |

*Superseded runs (original tuned LR) — divergence at the 1B-tuned LR is itself a result: the stability margin of each method under a longer schedule.*

| Run (LR) | final val loss | min val loss | diverged |
|---|---|---|---|
| it3_clone_diloco_160m_seed0 (lr 0.0003) | 4.616 | 4.366 | yes |
| it3_clone_diloco_160m_seed0__olr1) | 5.381 | 4.973 | yes |
| it3_clone_diloco_160m_seed1__olr1) | 5.869 | 5.869 | no |
| it3_clone_diloco_160m_seed2__olr1) | 5.847 | 5.847 | no |
| it3_diloco_160m_seed0 (lr 0.0003) | 4.489 | 4.079 | yes |
| it3_diloco_160m_seed0__olr1) | 3.991 | 3.991 | no |
| it3_diloco_160m_seed1 (lr 0.0003) | 4.022 | 4.022 | no |
| it3_diloco_160m_seed1__olr1) | 4.223 | 4.223 | no |
| it3_diloco_160m_seed2 (lr 0.0003) | 4.688 | 4.086 | yes |
| it3_diloco_160m_seed2__olr1) | 4.866 | 4.336 | yes |
| it3_diloco_60m_seed0 (lr 0.0003) | 4.247 | 4.247 | no |
| it3_diloco_60m_seed0__olr1) | 5.512 | 4.602 | yes |
| it3_diloco_60m_seed1 (lr 0.0003) | 5.077 | 4.330 | yes |
| it3_diloco_60m_seed1__olr1) | 5.061 | 5.061 | no |
| it3_diloco_60m_seed2 (lr 0.0003) | 4.581 | 4.581 | no |
| it3_diloco_60m_seed2__olr1) | 5.069 | 5.069 | no |
| it3_diloco_h300_60m_seed0 (lr 0.0003) | 6.230 | 6.230 | no |
| it3_diloco_h30_60m_seed0 (lr 0.0003) | 5.075 | 5.075 | no |
| it3_diloco_h30_60m_seed0__olr1) | 5.737 | 5.737 | no |
| it3_diloco_mom0_160m_seed0 (lr 0.0003) | 4.184 | 4.184 | no |
| it3_diloco_mom0_160m_seed1 (lr 0.0003) | 4.285 | 4.285 | no |
| it3_snoo_160m_seed0 (lr 0.0003) | 3.677 | 3.677 | no |
| it3_snoo_160m_seed0 (lr 0.0006) | 5.468 | 4.301 | yes |
| it3_snoo_160m_seed1 (lr 0.0003) | 3.666 | 3.666 | no |
| it3_snoo_160m_seed1 (lr 0.0006) | 3.901 | 3.877 | no |
| it3_snoo_160m_seed2 (lr 0.0003) | 5.616 | 4.307 | yes |
| it3_snoo_160m_seed2 (lr 0.0006) | 5.165 | 4.298 | yes |
| it3_snoo_60m_seed0 (lr 0.0003) | 6.220 | 4.489 | yes |
| it3_snoo_60m_seed0 (lr 0.0006) | 5.010 | 4.467 | yes |
| it3_snoo_60m_seed1 (lr 0.0003) | 6.613 | 4.390 | yes |
| it3_snoo_60m_seed2 (lr 0.0003) | 5.967 | 4.278 | yes |
| it3_snoo_gb128_160m_seed0 (lr 0.0003) | 3.644 | 3.644 | no |
| it3_snoo_gb128_160m_seed0 (lr 0.0006) | 4.151 | 3.893 | yes |
| it3_snoo_gb128_160m_seed1 (lr 0.0006) | 4.229 | 4.229 | no |
| it3_snoo_h300_60m_seed0 (lr 0.0003) | 6.513 | 4.264 | yes |
| it3_snoo_h30_60m_seed0 (lr 0.0003) | 4.255 | 4.248 | no |
| it3_sw_adamw_160m_seed0 (lr 0.0012) | 3.516 | 3.516 | no |
| it3_sw_adamw_160m_seed1 (lr 0.0012) | 5.824 | 3.921 | yes |
| it3_sw_adamw_160m_seed2 (lr 0.0012) | 3.621 | 3.612 | no |

### 3c. Stability appendix: does a standard stabiliser rescue the diverged configurations?

The originally tuned configurations that diverged at 2B tokens (160M, seed 0) were re-run unchanged except for **one** stabiliser each. The 'baseline' rows are the archived diverged runs (same seed, same data order, no stabiliser). This is a side experiment: it does not feed the main comparison.

| Method | Configuration | Variant | Final val loss | Best val loss | Diverged (>0.25 above running min) |
|---|---|---|---|---|---|
| SNOO | inner LR 6e-4, outer 0.3 / 0.9 | baseline (no stabiliser; archived, may be partial) | 5.468 | 4.301 | yes |
| SNOO | inner LR 6e-4, outer 0.3 / 0.9 | QK-norm + z-loss 1e-4 | 3.650 | 3.650 | no |
| SNOO | inner LR 6e-4, outer 0.3 / 0.9 | inner Adam state kept across syncs | 5.945 | 4.113 | yes |
| SNOO | inner LR 6e-4, outer 0.3 / 0.9 | outer momentum 0.8 | 3.698 | 3.698 | no |
| DiLoCo | inner LR 3e-4, outer 0.7 / 0.9 | baseline (no stabiliser; archived, may be partial) | 4.489 | 4.079 | yes |
| DiLoCo | inner LR 3e-4, outer 0.7 / 0.9 | QK-norm + z-loss 1e-4 | 3.737 | 3.737 | no |
| DiLoCo | inner LR 3e-4, outer 0.7 / 0.9 | inner Adam state kept across syncs | 6.772 | 4.020 | yes |
| DiLoCo | inner LR 3e-4, outer 0.7 / 0.9 | outer momentum 0.8 | 3.817 | 3.817 | no |

![stability appendix](figures/fig_stability_appendix.png)

## 4. Main causal decomposition — E2 (160M, 2B tokens, 3 seeds) — Recipe A (standard GPT-2 recipe; LRs after the predeclared stability fallback)

| Method | Final val loss (mean ± sd) | Δ vs DP (paired mean) | 95% CI | comm. bytes | bytes / token | diverged seeds |
|---|---|---|---|---|---|---|
| DP-AdamW | 3.3632 ± 0.0022 (n=3) | — | — | 7.61e+12 | 3803.9 | 0 |
| SW-AdamW | 3.5238 ± 0.0432 (n=3) | 0.1606 | [0.1294, 0.2076] | 0 | — | 0 |
| SNOO | 3.6872 ± 0.0057 (n=3) | 0.3240 | [0.3179, 0.3282] | 0 | — | 0 |
| PeriodicAvg | 3.8485 ± 0.0008 (n=3) | 0.4853 | [0.4835, 0.4887] | 7.62e+10 | 38.1 | 0 |
| DiLoCo | 4.0140 ± 0.1362 (n=3) | 0.6508 | [0.5331, 0.7981] | 7.62e+10 | 38.1 | 1 |
| Clone-DiLoCo | 4.4568 ± 0.0804 (n=3) | 1.0937 | [1.0215, 1.1782] | 7.62e+10 | 38.1 | 3 |
| Clone-PeriodicAvg | 3.9506 ± 0.0034 (n=3) | 0.5875 | [0.5826, 0.5903] | 7.62e+10 | 38.1 | 0 |

*Communication = payload bytes logged at every synchronisation (fp32 parameters, per worker); DP-AdamW = one all-reduce of the same payload per optimizer step; SW-AdamW and SNOO need none.*

![curves](figures/fig2_curves.png)

![attribution](figures/fig3_attribution.png)

### 4.1 Factorial attribution (2 × 2: outer Nesterov × multi-worker), per-seed paired

| Effect | Definition | Mean | 95% CI |
|---|---|---|---|
| (A) outer Nesterov | ½[(SNOO−SW) + (DiLoCo−PeriodicAvg)] | 0.1644 | [0.1206, 0.2436] |
| (B) multi-worker trajectories | ½[(PeriodicAvg−SW) + (DiLoCo−SNOO)] | 0.3257 | [0.2832, 0.4096] |
| (C) interaction | (DiLoCo−PeriodicAvg) − (SNOO−SW) | 0.0020 | [-0.1523, 0.1413] |
| Data diversity under DiLoCo | DiLoCo − Clone-DiLoCo | -0.4429 | [-0.4884, -0.3801] |
| Data diversity under PeriodicAvg | PeriodicAvg − Clone-PeriodicAvg | -0.1021 | [-0.1065, -0.0991] |
| SNOO recovery fraction | (DP−SNOO)/(DP−DiLoCo); only if |DP−DiLoCo|>1e-3 | 0.5128 | [0.3983, 0.6117] |

Negative loss deltas mean the factor *helps*. With 3 seeds the bootstrap CI is coarse; differences whose CI spans 0 should not be described as effects (plan §8).

**Bridge (DiLoCo with outer momentum 0, tuned outer LR):** 4.2221 ± 0.0033 — between PeriodicAvg (3.8485) and DiLoCo (4.0140) isolates momentum from the outer step size.

## 4R. Recipe B — the same comparison with QK-LayerNorm + z-loss (1e-4) in every method, each at its originally tuned inner LR

Recipe A's fallback left the methods at unequal distances from their tuned LRs (SNOO/DiLoCo/Clone-DiLoCo at 1.5e-4 vs. DP-AdamW 2.4e-3, PeriodicAvg 6e-4). Recipe B adds the two standard stabilisers to **all** methods so each can run at the LR tuning chose for it. Outer settings: SNOO 0.3/0.9, DiLoCo 0.7/0.9 (3×3-grid choice). No fallback is applied in Recipe B; divergences are reported. LRs were tuned without the stabilisers (caveat).

| Method | inner LR (A) | Recipe A loss (mean ± sd) | inner LR (B) | Recipe B loss (mean ± sd) | B − A | diverged seeds (B) |
|---|---|---|---|---|---|---|
| DP-AdamW | 0.0024 | 3.3632 ± 0.0022 (n=3) | 0.0024 | 3.3379 ± 0.0071 (n=3) | -0.0252 | 0 |
| SW-AdamW | 0.0006 | 3.5238 ± 0.0432 (n=3) | 0.0012 | 3.4844 ± 0.0070 (n=3) | -0.0394 | 0 |
| SNOO | 0.00015 | 3.6872 ± 0.0057 (n=3) | 0.0006 | 3.6622 ± 0.0099 (n=3) | -0.0250 | 0 |
| PeriodicAvg | 0.0006 | 3.8485 ± 0.0008 (n=3) | 0.0006 | 3.8782 ± 0.0035 (n=3) | 0.0297 | 0 |
| DiLoCo | 0.00015 | 4.0140 ± 0.1362 (n=3) | 0.0003 | 3.7307 ± 0.0067 (n=3) | -0.2833 | 0 |
| Clone-DiLoCo | 0.00015 | 4.4568 ± 0.0804 (n=3) | 0.0003 | 3.9290 ± 0.0028 (n=3) | -0.5279 | 0 |
| Clone-PeriodicAvg | 0.0006 | 3.9506 ± 0.0034 (n=3) | 0.0006 | 4.0057 ± 0.0030 (n=3) | 0.0551 | 0 |

### 4R.1 Recipe B — full table, attribution and factorial decomposition

| Method | Final val loss (mean ± sd) | Δ vs DP (paired mean) | 95% CI | comm. bytes | bytes / token | diverged seeds |
|---|---|---|---|---|---|---|
| DP-AdamW | 3.3379 ± 0.0071 (n=3) | — | — | 7.61e+12 | 3804.0 | 0 |
| SW-AdamW | 3.4844 ± 0.0070 (n=3) | 0.1465 | [0.1409, 0.1541] | 0 | — | 0 |
| SNOO | 3.6622 ± 0.0099 (n=3) | 0.3243 | [0.3155, 0.3328] | 0 | — | 0 |
| PeriodicAvg | 3.8782 ± 0.0035 (n=3) | 0.5402 | [0.5339, 0.5448] | 7.62e+10 | 38.1 | 0 |
| DiLoCo | 3.7307 ± 0.0067 (n=3) | 0.3927 | [0.3779, 0.4014] | 7.62e+10 | 38.1 | 0 |
| Clone-DiLoCo | 3.9290 ± 0.0028 (n=3) | 0.5911 | [0.5847, 0.5985] | 7.62e+10 | 38.1 | 0 |
| Clone-PeriodicAvg | 4.0057 ± 0.0030 (n=3) | 0.6678 | [0.6577, 0.6733] | 7.62e+10 | 38.1 | 0 |

*Communication = payload bytes logged at every synchronisation (fp32 parameters, per worker); DP-AdamW = one all-reduce of the same payload per optimizer step; SW-AdamW and SNOO need none.*

![curves](figures/rb_fig2_curves.png)

![attribution](figures/rb_fig3_attribution.png)

### 4.1 Factorial attribution (2 × 2: outer Nesterov × multi-worker), per-seed paired

| Effect | Definition | Mean | 95% CI |
|---|---|---|---|
| (A) outer Nesterov | ½[(SNOO−SW) + (DiLoCo−PeriodicAvg)] | 0.0152 | [0.0121, 0.0178] |
| (B) multi-worker trajectories | ½[(PeriodicAvg−SW) + (DiLoCo−SNOO)] | 0.2311 | [0.2214, 0.2449] |
| (C) interaction | (DiLoCo−PeriodicAvg) − (SNOO−SW) | -0.3253 | [-0.3361, -0.3180] |
| Data diversity under DiLoCo | DiLoCo − Clone-DiLoCo | -0.1983 | [-0.2068, -0.1886] |
| Data diversity under PeriodicAvg | PeriodicAvg − Clone-PeriodicAvg | -0.1275 | [-0.1303, -0.1238] |
| SNOO recovery fraction | (DP−SNOO)/(DP−DiLoCo); only if |DP−DiLoCo|>1e-3 | 0.8264 | [0.7859, 0.8590] |

Negative loss deltas mean the factor *helps*. With 3 seeds the bootstrap CI is coarse; differences whose CI spans 0 should not be described as effects (plan §8).

**Bridge (DiLoCo with outer momentum 0, tuned outer LR):** 4.0076 ± 0.0014 — between PeriodicAvg (3.8782) and DiLoCo (3.7307) isolates momentum from the outer step size.

*Recipe B variants:* SNOO @ global batch 128: 3.4929 ± 0.0028; DiLoCo source-skew: 3.7301 ± 0.0023; DiLoCo shuffle: 3.7273; DiLoCo H=300: 3.7411.

| 410M, Recipe B | Final val loss (mean ± sd) | Recipe A (410M) |
|---|---|---|
| DP-AdamW | 3.2150 ± 0.0111 (n=3) | 3.2041 ± 0.0057 (n=3) |
| SNOO | 3.5039 ± 0.0029 (n=3) | 3.4975 ± 0.0061 (n=3) |
| PeriodicAvg | 3.7225 ± 0.0058 (n=3) | 3.7288 ± 0.0149 (n=3) |
| DiLoCo | 3.5866 ± 0.0056 (n=3) | 3.5469 ± 0.0031 (n=3) |

### 4R.2 Learning-rate sensitivity check (Recipe B, 160M, 2B tokens, seed 0)

Recipe B reuses inner LRs tuned *without* the stabilisers. Because QK-norm and z-loss mainly make higher LRs safe, each core method was re-run once at 2× its inner LR, and DiLoCo also at outer LR 1.0 (declared before the runs; one seed, so differences below ~0.01 are within seed noise).

| Method | setting used (inner LR / outer LR) | loss, seed 0 | variant | loss | change | diverged |
|---|---|---|---|---|---|---|
| DP-AdamW | 0.0024 | 3.3358 | 2× inner LR | 3.3713 | 0.0355 | no |
| SW-AdamW | 0.0012 | 3.4767 | 2× inner LR | 3.5622 | 0.0855 | no |
| SNOO | 0.0006 / 0.3 | 3.6512 | 2× inner LR | 3.7281 | 0.0768 | no |
| PeriodicAvg | 0.0006 | 3.8806 | 2× inner LR | 3.8735 | -0.0071 | no |
| DiLoCo | 0.0003 / 0.7 | 3.7372 | 2× inner LR | 3.7144 | -0.0228 | no |
| DiLoCo | 0.0003 / 0.7 | 3.7372 | outer LR 1.0 | 3.6907 | -0.0465 | no |

*Reading: positive change = the variant is worse, i.e. the setting used was the better one.*

## 5. Worker diversity — E3 (DiLoCo, 160M, 2B)

Clone workers read the identical stream, so a clone run sees a quarter of the distinct tokens of an IID run; the clone gap measures extra distinct data. IID, shuffle and skew all see the same amount of distinct data and differ only in how it is split.

| Data partition | Recipe A (mean ± sd, n) | Recipe B (mean ± sd, n) | Note |
|---|---|---|---|
| Clone (identical stream) | 4.4568 ± 0.0804 (n=3) | 3.9290 ± 0.0028 (n=3) | one stream, ¼ distinct tokens |
| IID disjoint shards | 4.0140 ± 0.1362 (n=3) | 3.7307 ± 0.0067 (n=3) | default |
| Shuffle (independent full-corpus shuffles) | 3.8392 ± 0.0000 (n=1) | 3.7273 ± 0.0000 (n=1) | plan's Shuffle-Control |
| Source-skewed (disjoint websites) | 3.9397 ± 0.1093 (n=3) | 3.7301 ± 0.0023 (n=3) | non-IID; see skew_meta.json |

Skew shards (md5(hostname) mod 4, same documents as the IID pool): w0: 534M tok, 484,263 hosts, H=11.75 nats; w1: 534M tok, 484,515 hosts, H=11.75 nats; w2: 534M tok, 484,844 hosts, H=11.78 nats; w3: 534M tok, 483,888 hosts, H=11.64 nats

![geometry](figures/fig5_geometry.png)

![geometry, Recipe B](figures/rb_fig5_geometry.png)

*Recipe B: the IID line is seed 1 (seed 0 reused the stabiliser-probe run, which did not log geometry).*

## 6. Batch / gradient-noise control — E4

Protocol A = every method at its own batch (token-matched); Protocol B = SNOO given DP's global batch of 128 sequences per step by 4-step gradient accumulation. Final val loss, mean over 3 seeds.

| Method (batch per step) | Recipe A | Recipe B |
|---|---|---|
| DP-AdamW (128) | 3.3632 | 3.3379 |
| SW-AdamW (32) | 3.5238 | 3.4844 |
| SNOO, Protocol A (32) | 3.6872 | 3.6622 |
| SNOO, Protocol B (128) | 3.7091 | 3.4929 |
| PeriodicAvg (4×32 averaged) | 3.8485 | 3.8782 |
| DiLoCo (4×32 averaged) | 4.0140 | 3.7307 |

Gradient-noise proxy, Recipe A (variance of per-microbatch gradient norms on a fixed held-out probe, seed 0):

| Method | 0.5B | 1.0B | 1.5B | 2.0B | final model |
|---|---|---|---|---|---|
| DP-AdamW | 6.46e-05 | 8.64e-05 | 6.13e-05 | 8.17e-05 | 8.11e-05 |
| SW-AdamW | 0.000353 | 0.000654 | 0.000503 | 0.00127 | 0.00128 |
| SNOO | 0.000613 | 0.00993 | 0.022 | 0.0105 | 0.0106 |
| PeriodicAvg | 0.000427 | 0.000201 | 0.000214 | 0.000981 | 0.000979 |
| DiLoCo | 0.0017 | 1.65 | 322 | 855 | 821 |
| Clone-DiLoCo | 0.00501 | 0.0436 | 140 | 7.47e+04 | 7.54e+04 |
| Clone-PeriodicAvg | 0.00166 | 0.000558 | 0.000571 | 0.000974 | 0.000979 |
| snoo_gb128 | 0.000209 | 0.000306 | 0.000962 | 0.00142 | 0.00142 |

Gradient-noise proxy, Recipe B (variance of per-microbatch gradient norms on a fixed held-out probe, seed 0):

| Method | 0.5B | 1.0B | 1.5B | 2.0B | final model |
|---|---|---|---|---|---|
| DP-AdamW | 4.45e-05 | 6.46e-05 | 7.44e-05 | 8.45e-05 | 8.47e-05 |
| SW-AdamW | 0.00048 | 0.000658 | 0.001 | 0.00224 | 0.00224 |
| SNOO | 0.00336 | 0.000623 | 0.00216 | 0.00501 | 0.00502 |
| PeriodicAvg | 0.000174 | 0.000296 | 0.000242 | 0.000482 | 0.000482 |
| DiLoCo | 0.000471 | 0.000388 | 0.00704 | 0.00295 | 0.00295 |
| Clone-DiLoCo | 0.00884 | 0.000707 | 0.000658 | 0.00237 | 0.00237 |
| Clone-PeriodicAvg | 0.000583 | 0.000232 | 0.000626 | 0.000533 | 0.000533 |
| snoo_gb128 | 0.000134 | 3.71e-05 | 0.000325 | 0.000172 | 0.000172 |

*Under Recipe A the proxy explodes for the two DiLoCo variants (runs that were drifting towards divergence); compare with Recipe B, where every method stays stable.*

## 7. Scale × H — E1/E5

Cells show final val loss (mean ± sd over seeds) and, in brackets, the number of seeds whose val loss rose > 0.25 above its running minimum (diverged). Recipe A LRs are the post-fallback ones; Recipe B = QK-norm + z-loss at the originally tuned LRs.

**Recipe A**

| Scale | DP-AdamW | SNOO | PeriodicAvg | DiLoCo |
|---|---|---|---|---|
| 60m | 3.6535 ± 0.003 (n=3, div 0) | 4.0916 ± 0.032 (n=3, div 0) | — | 4.8706 ± 0.271 (n=3, div 3) |
| 160m | 3.3632 ± 0.002 (n=3, div 0) | 3.6872 ± 0.006 (n=3, div 0) | 3.8485 ± 0.001 (n=3, div 0) | 4.0140 ± 0.136 (n=3, div 1) |
| 410m | 3.2041 ± 0.006 (n=3, div 0) | 3.4975 ± 0.006 (n=3, div 0) | 3.7288 ± 0.015 (n=3, div 0) | 3.5469 ± 0.003 (n=3, div 0) |

| Scale | Method | H=30 | H=100 | H=300 |
|---|---|---|---|---|
| 60m | SNOO | 4.3280 | 4.0948 | 4.0408 |
| 60m | DiLoCo | 4.6388 | 4.9956 (div) | 5.1214 (div) |
| 160m | SNOO | 3.9649 | 3.6817 | 6.5643 (div) |
| 160m | DiLoCo | 3.9272 | 4.1620 | 5.4168 (div) |
| 410m | SNOO | 3.7838 | 3.4993 | 3.4017 |
| 410m | DiLoCo | 3.6646 | 3.5504 | 3.6349 |

160M DiLoCo with 3 seeds (Recipe A): H=30 3.9829 ± 0.0964, H=100 4.0140, H=300 4.8367 ± 0.5034 (all three H=300 seeds diverged).

![](figures/fig4_h_sweep.png)

![](figures/fig_scale.png)

**Recipe B**

| Scale | DP-AdamW | SNOO | PeriodicAvg | DiLoCo |
|---|---|---|---|---|
| 60m | 3.6278 ± 0.003 (n=3, div 0) | 3.9424 ± 0.006 (n=3, div 0) | — | 4.2225 ± 0.007 (n=3, div 0) |
| 160m | 3.3379 ± 0.007 (n=3, div 0) | 3.6622 ± 0.010 (n=3, div 0) | 3.8782 ± 0.004 (n=3, div 0) | 3.7307 ± 0.007 (n=3, div 0) |
| 410m | 3.2150 ± 0.011 (n=3, div 0) | 3.5039 ± 0.003 (n=3, div 0) | 3.7225 ± 0.006 (n=3, div 0) | 3.5866 ± 0.006 (n=3, div 0) |

| Scale | Method | H=30 | H=100 | H=300 |
|---|---|---|---|---|
| 60m | SNOO | 4.1722 | 3.9482 | 3.8741 |
| 60m | DiLoCo | 4.3104 | 4.2193 | 4.1818 |
| 160m | SNOO | not run | 3.6512 | not run |
| 160m | DiLoCo | not run | 3.7372 | 3.7411 |
| 410m | SNOO | not run | 3.5023 | not run |
| 410m | DiLoCo | not run | 3.5923 | not run |

![](figures/rb_fig4_h_sweep.png)

![](figures/rb_fig_scale.png)

## 8. Communication–quality frontier — E6

![pareto](figures/fig7_pareto.png)

Simulated wall-clock for 2B tokens on **4 workers**, measured per-GPU compute throughput, ring all-reduce time 2(M−1)/M × payload / bandwidth, no compute/communication overlap (*simulation, not measured*):

| Method | compute (h) | 1 Gbit/s | 10 Gbit/s | 25 Gbit/s | 100 Gbit/s |
|---|---|---|---|---|---|
| DP-AdamW | 1.1 | 26.4 | 3.6 | 2.1 | 1.3 |
| PeriodicAvg | 0.8 | 1.0 | 0.8 | 0.8 | 0.8 |
| DiLoCo | 1.1 | 1.4 | 1.2 | 1.1 | 1.1 |
| Clone-DiLoCo | 0.8 | 1.0 | 0.8 | 0.8 | 0.8 |
| Clone-PeriodicAvg | 0.8 | 1.0 | 0.8 | 0.8 | 0.8 |

## 9. Robustness — second corpus (FineWeb-Edu, 160M, 2B, seed 0)

| Method | C4, Recipe A | FineWeb-Edu, Recipe A | C4, Recipe B | FineWeb-Edu, Recipe B |
|---|---|---|---|---|
| DP-AdamW | 3.3639 | 3.2068 | 3.3358 | 3.1872 |
| SW-AdamW | 3.5087 | 3.3468 | 3.4767 | 3.3319 |
| SNOO | 3.6817 | 3.5418 | 3.6512 | 3.5101 |
| PeriodicAvg | 3.8477 | 3.6987 | 3.8806 | 3.6908 |
| DiLoCo | 4.1620 | 3.7883 | 3.7372 | 3.5819 |

## 10. Downstream zero-shot (Table 4)

Zero-shot acc_norm, mean over the seeds that have been scored (n in brackets); per-run scores are in `runs/<run>/downstream.json`.

| Scale | Method | Recipe | HellaSwag | PIQA | ARC-Easy | n |
|---|---|---|---|---|---|---|
| 60m | DP-AdamW | A | 0.277 | 0.602 | 0.356 | 3 |
| 60m | DP-AdamW | B | 0.278 | 0.608 | 0.358 | 3 |
| 60m | SNOO | A | 0.265 | 0.579 | 0.312 | 3 |
| 60m | SNOO | B | 0.269 | 0.581 | 0.325 | 3 |
| 60m | DiLoCo | A | 0.260 | 0.538 | 0.297 | 3 |
| 60m | DiLoCo | B | 0.263 | 0.569 | 0.304 | 3 |
| 160m | DP-AdamW | A | 0.300 | 0.632 | 0.373 | 3 |
| 160m | DP-AdamW | B | 0.303 | 0.637 | 0.376 | 3 |
| 160m | SW-AdamW | A | 0.291 | 0.618 | 0.358 | 3 |
| 160m | SW-AdamW | B | 0.294 | 0.624 | 0.360 | 3 |
| 160m | SNOO | A | 0.281 | 0.612 | 0.330 | 3 |
| 160m | SNOO | B | 0.283 | 0.601 | 0.343 | 3 |
| 160m | PeriodicAvg | A | 0.272 | 0.599 | 0.334 | 3 |
| 160m | PeriodicAvg | B | 0.270 | 0.593 | 0.318 | 3 |
| 160m | DiLoCo | A | 0.268 | 0.577 | 0.316 | 3 |
| 160m | DiLoCo | B | 0.275 | 0.599 | 0.328 | 3 |
| 160m | Clone-DiLoCo | A | 0.264 | 0.557 | 0.296 | 3 |
| 160m | Clone-DiLoCo | B | 0.271 | 0.583 | 0.324 | 3 |
| 160m | Clone-PeriodicAvg | A | 0.267 | 0.592 | 0.318 | 3 |
| 160m | Clone-PeriodicAvg | B | 0.265 | 0.583 | 0.313 | 3 |
| 410m | DP-AdamW | A | 0.329 | 0.652 | 0.383 | 3 |
| 410m | DP-AdamW | B | 0.330 | 0.653 | 0.389 | 3 |
| 410m | SNOO | A | 0.303 | 0.622 | 0.344 | 3 |
| 410m | SNOO | B | 0.300 | 0.623 | 0.341 | 3 |
| 410m | PeriodicAvg | A | 0.276 | 0.598 | 0.328 | 3 |
| 410m | PeriodicAvg | B | 0.278 | 0.602 | 0.323 | 3 |
| 410m | DiLoCo | A | 0.289 | 0.616 | 0.337 | 3 |
| 410m | DiLoCo | B | 0.281 | 0.616 | 0.331 | 3 |
| 160m FineWeb-Edu | DP-AdamW | A | 0.308 | 0.617 | 0.457 | 1 |
| 160m FineWeb-Edu | SW-AdamW | A | 0.296 | 0.597 | 0.446 | 1 |
| 160m FineWeb-Edu | SNOO | A | 0.284 | 0.578 | 0.390 | 1 |
| 160m FineWeb-Edu | PeriodicAvg | A | 0.269 | 0.583 | 0.398 | 1 |
| 160m FineWeb-Edu | DiLoCo | A | 0.266 | 0.573 | 0.370 | 1 |
| 160m FineWeb-Edu | DP-AdamW | B | 0.311 | 0.618 | 0.469 | 1 |
| 160m FineWeb-Edu | SW-AdamW | B | 0.299 | 0.598 | 0.440 | 1 |
| 160m FineWeb-Edu | SNOO | B | 0.287 | 0.582 | 0.408 | 1 |
| 160m FineWeb-Edu | PeriodicAvg | B | 0.274 | 0.571 | 0.385 | 1 |
| 160m FineWeb-Edu | DiLoCo | B | 0.281 | 0.585 | 0.393 | 1 |

*Chance: HellaSwag 0.25, PIQA 0.50, ARC-Easy 0.25. At ≤410M / 2B tokens differences are small; loss remains the primary endpoint.*

## 11. Harness & systems — E0

Same global batch split over 1 / 2 / 4 devices (gradient sum = all-reduce), 200 steps, 160M: dev1_vs_dev2: max |Δloss| 0.0002, dev1_vs_dev4: max |Δloss| 0.0002 → **PASS**.

Checkpoint/resume equivalence (`tests/test_resume.py`, GPU): DiLoCo, DP-AdamW and PeriodicAvg stopped and resumed 4× give bit-identical final parameters (max |Δθ| = 0).

| GPU | model | method | tok/s | MFU |
|---|---|---|---|---|
| NVIDIA A100-SXM4-80GB | 60m | clone_diloco_160m | 183,420 | 20.9% |
| NVIDIA A40 | 60m | clone_diloco_160m | 75,702 | 18.0% |
| NVIDIA L40S | 60m | diloco_160m | 122,298 | 12.0% |
| NVIDIA A100-SXM4-80GB | 410m | diloco_410m | 61,180 | 47.6% |
| NVIDIA A40 | 60m | diloco_60m | 149,356 | 35.6% |
| NVIDIA A100-SXM4-80GB | 60m | diloco_60m | 364,755 | 41.7% |
| NVIDIA L40S | 410m | diloco_h300_410m | 48,939 | 32.8% |
| NVIDIA L40S | 60m | dp_adamw_160m | 128,284 | 12.6% |
| NVIDIA L40S | 410m | dp_adamw_410m | 51,454 | 34.5% |
| NVIDIA A100-SXM4-80GB | 60m | dp_adamw_60m | 360,117 | 41.1% |
| NVIDIA A100-SXM4-80GB | 60m | periodic_avg_160m | 179,943 | 20.6% |
| NVIDIA A100-SXM4-80GB | 410m | periodic_avg_410m | 64,798 | 50.4% |
| NVIDIA L40S | 410m | periodic_avg_410m | 49,268 | 33.0% |
| NVIDIA A40 | 410m | periodic_avg_410m | 26,967 | 43.7% |
| NVIDIA A40 | 60m | snoo_160m | 69,894 | 16.6% |
| NVIDIA A100-SXM4-80GB | 60m | snoo_160m | 174,319 | 19.9% |
| NVIDIA L40S | 410m | snoo_410m | 48,690 | 32.6% |
| NVIDIA A100-SXM4-80GB | 410m | snoo_410m | 64,551 | 50.2% |
| NVIDIA L40S | 60m | snoo_60m | 244,158 | 24.0% |
| NVIDIA A40 | 410m | snoo_h30_410m | 27,015 | 43.8% |
| NVIDIA A40 | 60m | sw_adamw_160m | 74,977 | 17.8% |
| NVIDIA A100-SXM4-80GB | 60m | sw_adamw_160m | 188,507 | 21.5% |

## Appendix C — every run (failed / diverged included)

| Run | final val loss | best val loss | diverged (final > best + 0.02) |
|---|---|---|---|
| e1_pilot_diloco_seed0 | 6.4577 | 6.4430 |  |
| e1_pilot_dp_adamw_seed0 | 5.3281 | 5.3281 |  |
| e1_pilot_snoo_seed0 | 6.3890 | 6.3890 |  |
| e2_diloco_160m_seed0 | 6.1389 | 4.1455 | **yes** |
| e2_diloco_160m_seed1 | 5.4898 | 4.1608 | **yes** |
| e2_diloco_160m_seed2 | 6.9293 | 4.1386 | **yes** |
| e2_dp_adamw_160m_seed0 | 3.4903 | 3.4903 |  |
| e2_dp_adamw_160m_seed1 | 3.4926 | 3.4926 |  |
| e2_dp_adamw_160m_seed2 | 3.5071 | 3.5071 |  |
| e2_periodic_avg_160m_seed0 | 3.9351 | 3.9351 |  |
| e2_periodic_avg_160m_seed1 | 3.9308 | 3.9308 |  |
| e2_periodic_avg_160m_seed2 | 3.9443 | 3.9443 |  |
| e2_snoo_160m_seed0 | 3.7121 | 3.7113 |  |
| e2_snoo_160m_seed1 | 7.0253 | 4.0285 | **yes** |
| e2_snoo_160m_seed2 | 6.2733 | 4.2978 | **yes** |
| e2_sw_adamw_160m_seed0 | 3.4820 | 3.4820 |  |
| e2_sw_adamw_160m_seed1 | 3.4729 | 3.4729 |  |
| e2_sw_adamw_160m_seed2 | 3.5077 | 3.5077 |  |
| e3_diloco_h100_seed0 | 6.0616 | 6.0616 |  |
| e3_diloco_h200_seed0 | 5.7718 | 5.7718 |  |
| e3_diloco_h500_seed0 | 5.5455 | 5.5455 |  |
| e3_diloco_h50_seed0 | 6.4125 | 6.4115 |  |
| e3_periodic_avg_h100_seed0 | 5.7404 | 5.7404 |  |
| e3_periodic_avg_h200_seed0 | 5.5975 | 5.5975 |  |
| e3_periodic_avg_h500_seed0 | 5.4769 | 5.4769 |  |
| e3_periodic_avg_h50_seed0 | 5.9488 | 5.9397 |  |
| e4_diloco_m1_seed0 | 6.3291 | 6.3087 | **yes** |
| e4_diloco_m2_seed0 | 6.1265 | 6.1265 |  |
| e4_diloco_m4_seed0 | 6.0297 | 6.0297 |  |
| e4_diloco_m8_seed0 | 6.2118 | 6.2118 |  |
| e4_periodic_avg_m1_seed0 | 4.9218 | 4.9218 |  |
| e4_periodic_avg_m2_seed0 | 5.2705 | 5.2624 |  |
| e4_periodic_avg_m4_seed0 | 5.7104 | 5.7104 |  |
| e4_periodic_avg_m8_seed0 | 6.1266 | 6.1266 |  |
| e5_clone_diloco_seed0 | 6.2802 | 6.2802 |  |
| it3_clone_diloco_160m_seed0 | 4.5420 | 4.2778 | **yes** |
| it3_clone_diloco_160m_seed1 | 4.3822 | 4.2084 | **yes** |
| it3_clone_diloco_160m_seed2 | 4.4463 | 4.2220 | **yes** |
| it3_clone_periodic_avg_160m_seed0 | 3.9542 | 3.9542 |  |
| it3_clone_periodic_avg_160m_seed1 | 3.9501 | 3.9501 |  |
| it3_clone_periodic_avg_160m_seed2 | 3.9475 | 3.9475 |  |
| it3_diloco_160m_seed0 | 4.1620 | 4.1059 | **yes** |
| it3_diloco_160m_seed1 | 3.8938 | 3.8938 |  |
| it3_diloco_160m_seed2 | 3.9861 | 3.9675 |  |
| it3_diloco_410m_seed0 | 3.5504 | 3.5504 |  |
| it3_diloco_410m_seed1 | 3.5459 | 3.5459 |  |
| it3_diloco_410m_seed2 | 3.5444 | 3.5444 |  |
| it3_diloco_60m_seed0 | 4.9956 | 4.6264 | **yes** |
| it3_diloco_60m_seed1 | 4.5595 | 4.4469 | **yes** |
| it3_diloco_60m_seed2 | 5.0568 | 4.5977 | **yes** |
| it3_diloco_fwedu_160m_seed0 | 3.7883 | 3.7845 |  |
| it3_diloco_h300_160m_seed0 | 5.4168 | 4.0173 | **yes** |
| it3_diloco_h300_160m_seed1 | 4.5788 | 3.8797 | **yes** |
| it3_diloco_h300_160m_seed2 | 4.5145 | 4.0447 | **yes** |
| it3_diloco_h300_410m_seed0 | 3.6349 | 3.6349 |  |
| it3_diloco_h300_60m_seed0 | 5.1214 | 4.5003 | **yes** |
| it3_diloco_h30_160m_seed0 | 3.9272 | 3.9272 |  |
| it3_diloco_h30_160m_seed1 | 3.9273 | 3.9271 |  |
| it3_diloco_h30_160m_seed2 | 4.0943 | 4.0600 | **yes** |
| it3_diloco_h30_410m_seed0 | 3.6646 | 3.6646 |  |
| it3_diloco_h30_60m_seed0 | 4.6388 | 4.4670 | **yes** |
| it3_diloco_mom0_160m_seed0 | 4.2258 | 4.2258 |  |
| it3_diloco_mom0_160m_seed1 | 4.2200 | 4.2200 |  |
| it3_diloco_mom0_160m_seed2 | 4.2204 | 4.2204 |  |
| it3_diloco_shuffle_160m_seed0 | 3.8392 | 3.8392 |  |
| it3_diloco_skew_160m_seed0 | 4.0404 | 3.8795 | **yes** |
| it3_diloco_skew_160m_seed1 | 3.8235 | 3.8235 |  |
| it3_diloco_skew_160m_seed2 | 3.9553 | 3.9270 | **yes** |
| it3_dp_adamw_160m_seed0 | 3.3639 | 3.3639 |  |
| it3_dp_adamw_160m_seed1 | 3.3607 | 3.3607 |  |
| it3_dp_adamw_160m_seed2 | 3.3650 | 3.3650 |  |
| it3_dp_adamw_410m_seed0 | 3.2106 | 3.2106 |  |
| it3_dp_adamw_410m_seed1 | 3.1999 | 3.1999 |  |
| it3_dp_adamw_410m_seed2 | 3.2019 | 3.2019 |  |
| it3_dp_adamw_60m_seed0 | 3.6560 | 3.6560 |  |
| it3_dp_adamw_60m_seed1 | 3.6550 | 3.6550 |  |
| it3_dp_adamw_60m_seed2 | 3.6496 | 3.6496 |  |
| it3_dp_adamw_fwedu_160m_seed0 | 3.2068 | 3.2068 |  |
| it3_periodic_avg_160m_seed0 | 3.8477 | 3.8477 |  |
| it3_periodic_avg_160m_seed1 | 3.8493 | 3.8493 |  |
| it3_periodic_avg_160m_seed2 | 3.8485 | 3.8485 |  |
| it3_periodic_avg_410m_seed0 | 3.7459 | 3.7459 |  |
| it3_periodic_avg_410m_seed1 | 3.7185 | 3.7185 |  |
| it3_periodic_avg_410m_seed2 | 3.7220 | 3.7220 |  |
| it3_periodic_avg_fwedu_160m_seed0 | 3.6987 | 3.6987 |  |
| it3_snoo_160m_seed0 | 3.6817 | 3.6817 |  |
| it3_snoo_160m_seed1 | 3.6868 | 3.6845 |  |
| it3_snoo_160m_seed2 | 3.6931 | 3.6931 |  |
| it3_snoo_410m_seed0 | 3.4993 | 3.4993 |  |
| it3_snoo_410m_seed1 | 3.4906 | 3.4906 |  |
| it3_snoo_410m_seed2 | 3.5025 | 3.5025 |  |
| it3_snoo_60m_seed0 | 4.0948 | 4.0948 |  |
| it3_snoo_60m_seed1 | 4.1215 | 4.0837 | **yes** |
| it3_snoo_60m_seed2 | 4.0586 | 4.0586 |  |
| it3_snoo_fwedu_160m_seed0 | 3.5418 | 3.5418 |  |
| it3_snoo_gb128_160m_seed0 | 3.6307 | 3.6307 |  |
| it3_snoo_gb128_160m_seed1 | 3.6301 | 3.6301 |  |
| it3_snoo_gb128_160m_seed2 | 3.8664 | 3.7842 | **yes** |
| it3_snoo_h300_160m_seed0 | 6.5643 | 3.9885 | **yes** |
| it3_snoo_h300_410m_seed0 | 3.4017 | 3.4017 |  |
| it3_snoo_h300_60m_seed0 | 4.0408 | 4.0218 |  |
| it3_snoo_h30_160m_seed0 | 3.9649 | 3.9610 |  |
| it3_snoo_h30_410m_seed0 | 3.7838 | 3.7821 |  |
| it3_snoo_h30_60m_seed0 | 4.3280 | 4.3276 |  |
| it3_sw_adamw_160m_seed0 | 3.5087 | 3.5087 |  |
| it3_sw_adamw_160m_seed1 | 3.4900 | 3.4900 |  |
| it3_sw_adamw_160m_seed2 | 3.5725 | 3.5572 |  |
| it3_sw_adamw_fwedu_160m_seed0 | 3.3468 | 3.3468 |  |
| s1_diloco_mom08_160m_seed0 | 3.8175 | 3.8175 |  |
| s1_diloco_noreset_160m_seed0 | 6.7721 | 4.0195 | **yes** |
| s1_diloco_qkz_160m_seed0 | 3.7372 | 3.7372 |  |
| s1_snoo_mom08_160m_seed0 | 3.6979 | 3.6979 |  |
| s1_snoo_noreset_160m_seed0 | 5.9451 | 4.1125 | **yes** |
| s1_snoo_qkz_160m_seed0 | 3.6504 | 3.6504 |  |
| s2_clone_diloco_160m_seed0 | 3.9258 | 3.9258 |  |
| s2_clone_diloco_160m_seed1 | 3.9306 | 3.9306 |  |
| s2_clone_diloco_160m_seed2 | 3.9306 | 3.9306 |  |
| s2_clone_periodic_avg_160m_seed0 | 4.0091 | 4.0091 |  |
| s2_clone_periodic_avg_160m_seed1 | 4.0044 | 4.0044 |  |
| s2_clone_periodic_avg_160m_seed2 | 4.0036 | 4.0036 |  |
| s2_diloco_160m_seed1 | 3.7310 | 3.7310 |  |
| s2_diloco_160m_seed2 | 3.7238 | 3.7238 |  |
| s2_diloco_410m_seed0 | 3.5923 | 3.5923 |  |
| s2_diloco_410m_seed1 | 3.5812 | 3.5812 |  |
| s2_diloco_410m_seed2 | 3.5864 | 3.5864 |  |
| s2_diloco_60m_seed0 | 4.2193 | 4.2193 |  |
| s2_diloco_60m_seed1 | 4.2180 | 4.2180 |  |
| s2_diloco_60m_seed2 | 4.2301 | 4.2301 |  |
| s2_diloco_fwedu_160m_seed0 | 3.5819 | 3.5819 |  |
| s2_diloco_h300_160m_seed0 | 3.7411 | 3.7411 |  |
| s2_diloco_h300_60m_seed0 | 4.1818 | 4.1818 |  |
| s2_diloco_h30_60m_seed0 | 4.3104 | 4.3104 |  |
| s2_diloco_lr2x_160m_seed0 | 3.7144 | 3.7144 |  |
| s2_diloco_mom0_160m_seed0 | 4.0073 | 4.0073 |  |
| s2_diloco_mom0_160m_seed1 | 4.0091 | 4.0091 |  |
| s2_diloco_mom0_160m_seed2 | 4.0064 | 4.0064 |  |
| s2_diloco_olr1_160m_seed0 | 3.6907 | 3.6907 |  |
| s2_diloco_shuffle_160m_seed0 | 3.7273 | 3.7273 |  |
| s2_diloco_skew_160m_seed0 | 3.7285 | 3.7285 |  |
| s2_diloco_skew_160m_seed1 | 3.7328 | 3.7328 |  |
| s2_diloco_skew_160m_seed2 | 3.7291 | 3.7291 |  |
| s2_dp_adamw_160m_seed0 | 3.3358 | 3.3358 |  |
| s2_dp_adamw_160m_seed1 | 3.3321 | 3.3321 |  |
| s2_dp_adamw_160m_seed2 | 3.3459 | 3.3459 |  |
| s2_dp_adamw_410m_seed0 | 3.2263 | 3.2263 |  |
| s2_dp_adamw_410m_seed1 | 3.2042 | 3.2042 |  |
| s2_dp_adamw_410m_seed2 | 3.2144 | 3.2144 |  |
| s2_dp_adamw_60m_seed0 | 3.6290 | 3.6290 |  |
| s2_dp_adamw_60m_seed1 | 3.6301 | 3.6301 |  |
| s2_dp_adamw_60m_seed2 | 3.6243 | 3.6243 |  |
| s2_dp_adamw_fwedu_160m_seed0 | 3.1872 | 3.1872 |  |
| s2_dp_adamw_lr2x_160m_seed0 | 3.3713 | 3.3713 |  |
| s2_periodic_avg_160m_seed0 | 3.8806 | 3.8806 |  |
| s2_periodic_avg_160m_seed1 | 3.8741 | 3.8741 |  |
| s2_periodic_avg_160m_seed2 | 3.8798 | 3.8798 |  |
| s2_periodic_avg_410m_seed0 | 3.7263 | 3.7263 |  |
| s2_periodic_avg_410m_seed1 | 3.7159 | 3.7159 |  |
| s2_periodic_avg_410m_seed2 | 3.7254 | 3.7254 |  |
| s2_periodic_avg_fwedu_160m_seed0 | 3.6908 | 3.6908 |  |
| s2_periodic_avg_lr2x_160m_seed0 | 3.8735 | 3.8735 |  |
| s2_snoo_160m_seed0 | 3.6512 | 3.6512 |  |
| s2_snoo_160m_seed1 | 3.6649 | 3.6649 |  |
| s2_snoo_160m_seed2 | 3.6705 | 3.6669 |  |
| s2_snoo_410m_seed0 | 3.5023 | 3.5023 |  |
| s2_snoo_410m_seed1 | 3.5021 | 3.5021 |  |
| s2_snoo_410m_seed2 | 3.5072 | 3.5072 |  |
| s2_snoo_60m_seed0 | 3.9482 | 3.9482 |  |
| s2_snoo_60m_seed1 | 3.9368 | 3.9368 |  |
| s2_snoo_60m_seed2 | 3.9421 | 3.9421 |  |
| s2_snoo_fwedu_160m_seed0 | 3.5101 | 3.5101 |  |
| s2_snoo_gb128_160m_seed0 | 3.4899 | 3.4899 |  |
| s2_snoo_gb128_160m_seed1 | 3.4934 | 3.4934 |  |
| s2_snoo_gb128_160m_seed2 | 3.4954 | 3.4954 |  |
| s2_snoo_h300_60m_seed0 | 3.8741 | 3.8741 |  |
| s2_snoo_h30_60m_seed0 | 4.1722 | 4.1706 |  |
| s2_snoo_lr2x_160m_seed0 | 3.7281 | 3.7281 |  |
| s2_sw_adamw_160m_seed0 | 3.4767 | 3.4767 |  |
| s2_sw_adamw_160m_seed1 | 3.4862 | 3.4862 |  |
| s2_sw_adamw_160m_seed2 | 3.4903 | 3.4903 |  |
| s2_sw_adamw_fwedu_160m_seed0 | 3.3319 | 3.3319 |  |
| s2_sw_adamw_lr2x_160m_seed0 | 3.5622 | 3.5621 |  |
| t1_diloco_lr0.00015 | 4.2290 | 4.2290 |  |
| t1_diloco_lr0.0003 | 4.1013 | 4.1013 |  |
| t1_diloco_lr0.0006 | 4.2237 | 4.2237 |  |
| t1_diloco_lr0.0012 | 4.3477 | 4.3477 |  |
| t1_dp_adamw_lr0.0003 | 3.6955 | 3.6955 |  |
| t1_dp_adamw_lr0.0006 | 3.5810 | 3.5810 |  |
| t1_dp_adamw_lr0.0012 | 3.4987 | 3.4987 |  |
| t1_dp_adamw_lr0.0024 | 3.4733 | 3.4733 |  |
| t1_dp_adamw_lr0.0048 | 3.8180 | 3.7705 | **yes** |
| t1_periodic_avg_lr0.0003 | 4.1887 | 4.1887 |  |
| t1_periodic_avg_lr0.0006 | 4.1691 | 4.1691 |  |
| t1_periodic_avg_lr0.0012 | 4.2193 | 4.2193 |  |
| t1_snoo_lr0.0003 | 3.8501 | 3.8444 |  |
| t1_snoo_lr0.0006 | 3.8013 | 3.8013 |  |
| t1_snoo_lr0.0012 | 3.8495 | 3.8495 |  |
| t1_sw_adamw_lr0.0003 | 3.6413 | 3.6413 |  |
| t1_sw_adamw_lr0.0006 | 3.6007 | 3.6007 |  |
| t1_sw_adamw_lr0.0012 | 3.5946 | 3.5946 |  |
| t1_sw_adamw_lr0.0024 | 3.7605 | 3.7469 |  |
| t2_diloco_olr0.3_mom0.6 | 4.3659 | 4.3659 |  |
| t2_diloco_olr0.3_mom0.8 | 4.2405 | 4.2405 |  |
| t2_diloco_olr0.3_mom0.9 | 4.2040 | 4.2040 |  |
| t2_diloco_olr0.5_mom0.6 | 4.1793 | 4.1793 |  |
| t2_diloco_olr0.5_mom0.9 | 4.0867 | 4.0867 |  |
| t2_diloco_olr0.7_mom0.6 | 4.0875 | 4.0875 |  |
| t2_diloco_olr0.7_mom0.8 | 4.0330 | 4.0330 |  |
| t2_diloco_olr0.7_mom0.9 | 4.0315 | 4.0315 |  |
| t2_diloco_olr0.85_mom0.9 | 4.2370 | 4.0765 | **yes** |
| t2_diloco_olr1_mom0.9 | 4.0045 | 4.0045 |  |
| t2_snoo_olr0.3_mom0.6 | 3.8370 | 3.8370 |  |
| t2_snoo_olr0.3_mom0.8 | 3.7976 | 3.7976 |  |
| t2_snoo_olr0.3_mom0.9 | 3.7718 | 3.7718 |  |
| t2_snoo_olr0.5_mom0.6 | 3.7958 | 3.7958 |  |
| t2_snoo_olr0.5_mom0.9 | 3.7807 | 3.7807 |  |
| t2_snoo_olr0.7_mom0.6 | 3.7901 | 3.7901 |  |
| t2_snoo_olr0.7_mom0.8 | 3.9087 | 3.9001 |  |
| t2_snoo_olr0.7_mom0.9 | 5.4932 | 4.6778 | **yes** |

Runs that crashed (retry counter in runs/_queue/failures): it3_diloco_mom0_160m_seed0