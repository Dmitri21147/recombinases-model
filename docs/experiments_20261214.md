# Experiments 2026-12-13/14: annealing ablation, rerank+pure-protein

All val, entry-level unless noted, seed 42, corrected data v20,
train_only library, dual-GPU, dual entry/enzyme reporting.
Test untouched. Baseline entering this chain: full-library region
rerank (epochs 50, early-stop patience 5, best epoch 26, stopped 31):
val hit@1/10/100 4.28/20.87/64.69%, MRR 0.100, enzyme hit@10/100
21.66/67.07%, role 75.70% — see
[experiments_20261213.md](experiments_20261213.md).

## Run1: annealing ablation — GO, new baseline

History analysis of the baseline run showed epochs 20-31 already on a
plateau (hit@100 mean 63.56%, sd 0.57pp), so best-epoch 64.69%
contained ~1.1pp selection noise and the cosine schedule never
finished annealing (alpha still growing at early stop). Instead of
lengthening training, Run1 set **epochs 32, early_stop_patience 0** so
annealing completes within the plateau length; judged by best epoch
and last-5-epoch mean. Kernel `recombinase-rerank-long` v2, best
epoch 26.

| metric | region rerank (50/5) | annealed (32/0) |
|---|---:|---:|
| hit@1 / 10 / 100 | 4.28 / 20.87 / 64.69 | **5.39 / 21.79 / 65.91** |
| MRR | 0.100 | **0.1121** |
| enzyme hit@10/100 | 21.66 / 67.07 | **23.50 / 68.97** |
| role | 75.70 | 77.78 |
| unseen-enzyme hit@100 | 57.43 | 56.65 |
| LSR / PASTE hit@100 | 71.78 / 53.41 | 74.28 / 52.61 |
| attP / attB hit@100 | 69.62 / 60.89 | 70.75 / 62.19 |
| last-5-epoch mean hit@100 | — | 65.14 |

Pre-registered criteria GO, guardrails 3/3. Completing annealing
helps beyond checkpoint-selection noise (last-5 mean 65.14% alone
beats the old best 64.69%). Best role>=78 checkpoint: epoch 22,
hit@100 65.06%, role 78.70%, enzyme hit@100 68.12% (saved as
`best_role78.pt` alongside best_primary/best_enz/best_mrr/best_unseen/
last).

User decision 2026-12-14: annealed region rerank (epochs 32,
patience 0) is the new baseline.

## Run2: region rerank + pure-protein aux — not adopted

Single factor vs the original region-rerank schedule (epochs 50,
patience 5, `pure_protein_aux_weight=0.2`), kernel
`recombinase-rerank-pure`, best epoch 27, stopped 32: val
hit@1/10/100 4.77/20.75/64.87%, MRR 0.1015, enzyme hit@100 68.05%,
role 77.66%, unseen 57.10%, PASTE 52.14%, last-5 mean 63.64%.
Roughly neutral vs the old 64.69% baseline and below the annealed
Run1 on headline metrics, so pure-protein stacking is not adopted.

## Ops note

Pushing a new Kaggle kernel version does **not** cancel a queued
older version: the superseded `recombinase-rerank-long` V1
(80-epoch design) ran invisibly (status API shows only the latest
version), consumed ~1.1h GPU quota and delayed Run2 ~5.6h in queue.
Verify/cancel superseded versions in the Kaggle web UI. Quota after
the chain: 6.85h remaining, refresh 2026-12-19.
