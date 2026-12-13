# Experiments 2026-12-12/13: single-factor chain, dual-GPU, region rerank

All val, entry-level unless noted, seed 42, corrected data v20, single
50-epoch cosine, train_only library, dual entry/enzyme reporting.
Test untouched (one-time eval 2026-12-11 only).

## Single-factor chain vs C1 (hit@100 48.90%)

| run | change | hit@1 | hit@10 | hit@100 | MRR | role | unseen | PASTE | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| C2 | w_uni=w_clu=0.1 | 3.61 | 11.63 | 46.82 | 0.067 | 72.4 | 34.1 | 19.2 | NO-GO: space constraints aid cross-source generalization |
| open-set | hard x2 -> same-cluster neg weight 0.25 | 3.43 | 12.97 | **50.18** | 0.071 | **80.05** | 37.03 | 25.99 | GO, sole winner; enzyme hit@100 54.65 |
| pseudo-unseen | rate 0.5 | 2.94 | 9.36 | 42.72 | 0.056 | 74.6 | 29.9 | 16.5 | NO-GO |
| pure-protein aux | weight 0.2, enzyme-level dedup | 4.22 | 13.10 | 49.45 | 0.076 | 71.42 | 34.81 | 21.87 | small +, visible/LSR up, unseen/PASTE/role down |

## Dual-GPU (`dual_gpu`, default off)

Partner attP/attB CNNs split across cuda:0/cuda:1. Equivalence passed
(loss trajectories overlap), 1.54x speedup, ~174 s/epoch. Later runs
default to dual-GPU. fp16 autocast + GradScaler on T4 (bf16 unusable).

## Full-library region rerank (`region_rerank`, default off) — new baseline

Five center-aligned regions [0-14]/[15-21]/[22-27 core]/[28-34]/[35-49],
per-role 64-dim region heads, alpha zero-init residual
`alpha * sum_i w_i cos(q_i, p_i)` added to full-library dual-role logits
and role 2x2; inherits exact-match masking and open-set 0.25 downweight;
partner-dropout rows get zero residual; no candidate truncation.
Single factor vs open-set anchor. Best epoch 26, early stop 31/50.

| metric | open-set anchor | region rerank |
|---|---:|---:|
| hit@1 / 10 / 100 | 3.43 / 12.97 / 50.18 | **4.28 / 20.87 / 64.69** |
| hit@500 / recall@100 | 71.79 / 36.93 | **83.84 / 46.82** |
| MRR / median | 0.071 / 99 | **0.100 / 51** |
| role | 80.05 | 75.70 |
| visible / unseen | 66.39 / 37.03 | **73.63 / 57.43** |
| LSR / PASTE | 65.40 / 25.99 | **71.78 / 53.41** |
| attP / attB | 58.09 / 44.10 | **69.62 / 60.89** |
| enzyme hit@10/100 | 15.12 / 54.65 | **21.66 / 67.07** |

Mechanism: alpha learned -0.406 (still growing at early stop), region
weights [1.10, 1.45, 1.81 core, 1.56, 1.16] — query-partner region
*dissimilarity* signals compatibility. Pre-registered criteria all
passed except role guardrail >=78 (75.70; epoch 22 had role 78.46 at
hit@100 63.16, epoch 28 role 77.97 / hit@100 64.08 / enzyme 23.81/67.07).
User decision 2026-12-13: role >=78 is a warning line, not a hard gate;
enzyme-level metrics already include wrong-role cost.

## w_role=2.0 — NO-GO

Single factor vs region rerank: hit@100 61.63, role 74.66, enzyme
21.05/64.38 — worse on retrieval and role. Guardrail is better handled
by checkpoint selection than loss weighting.

41 CPU tests pass; Kaggle CPU smoke before each GPU run.
