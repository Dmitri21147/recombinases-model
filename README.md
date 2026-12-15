# recombinases-model

SaProt-based recombinase-att retrieval model.

Goal: given a new, unlabeled DNA sequence (50 bp window), retrieve TopK candidate
recombinases from a known enzyme database, with the model itself judging whether
the query DNA is attP-like (donor) or attB-like (genomic target). Downstream use
scans a genome locus or plasmid with 50 bp windows at a 5 bp step.

Data: private Kaggle dataset `zldeng275132/recombinase` (`final_table.tsv.gz`,
36,528 rows: enzyme + attP/attB pair + provenance + split). Split is DNA-cluster
based (attP+attB pooled, reverse-complement normalised, 90% identity), 8:1:1,
all experimentally sourced rows in test. attP = donor/integrated site,
attB = genomic target site.

## Embedding quality test

Before designing the contrastive model, check how well off-the-shelf protein
language model embeddings represent the 29,016 recombinases:

- uniformity / collapse: pairwise cosine distribution, effective rank
- cluster boundaries: within- vs between-cluster cosine (MMseqs2 50% identity
  clusters in `data/enzyme_clusters_0.5.tsv`), silhouette, kNN cluster consistency
- PCA / t-SNE / UMAP visualisation coloured by cluster size / source

Run on Kaggle GPU (no local GPU): `scripts/embedding_test.py` does extraction
(mean-pooled SaProt 1.3B AA-only and ESM-2 650M embeddings) and analysis
(metrics + plots) in one script. Validated on Kaggle
(`zldeng275132/recombinase-embedding-test`, completed 2026-12-09) for all
29,016 enzymes / 2,825 clusters:

| metric | SaProt 1.3B | ESM-2 650M |
|---|---|---|
| pairwise cosine mean / std | 0.950 / 0.026 | 0.972 / 0.013 |
| uniformity | -0.194 | -0.109 |
| effective rank | 18.9 | 16.4 |
| top-10 PC variance | 0.776 | 0.802 |
| cosine within / between cluster | 0.993 / 0.950 | 0.996 / 0.972 |
| kNN-10 same-cluster fraction | 0.798 | 0.802 |
| silhouette (sample) | 0.428 | 0.429 |

## Retrieval model training

Formal training code is in `recombinase_model/` (config / data / model /
losses / metrics / train) with CLI entry `scripts/train.py`; see
[TRAINING.md](TRAINING.md) for launch instructions and the ablation
matrix mapped to config flags. CPU synthetic tests:
`python -m unittest discover -s tests -v`.

Baseline v1 (SaProt 1.3B+3Di full-mean, DNA CNN mean pooling, MLP partner
fusion, softplus main loss + role/uniformity/cluster losses, batch 1024,
fp16 on T4, 30 epochs) validated on Kaggle 2026-12-10
(`zldeng275132/recombinase-train-baseline`): val hit@100 29.41%,
hit@10 7.31%, MRR 0.051, role accuracy 67.8%. Stratified hit@100:
LSR-predicted rows 45.5% vs PASTE-predicted rows 4.7%. ESM-2 650M
control group tied SaProt (hit@100 29.77%), so the bottleneck is not
the protein encoder.

Diagnosis of the LSR/PASTE gap (evaluation-structure asymmetry: PASTE
val positives were mostly val entries trained only as negatives) led to
three fixes, validated on Kaggle 2026-12-10 (val only, no test eval;
full report in [docs/experiments_20261210.md](docs/experiments_20261210.md)):

| run | hit@10 | hit@100 | PASTE hit@100 | unseen-enzyme hit@100 | role acc |
|---|---|---|---|---|---|
| baseline (train+val library) | 7.31% | 29.41% | 4.75% | n/a | 67.8% |
| A: `train_library=train_only` | 9.12% | 41.12% | 11.94% | 26.74% | 65.6% |
| B phase1: A + curriculum + same-cluster hard negatives (w=2) | 10.08% | 45.83% | 18.53% | 32.28% | 72.0% |
| B cont: +20 epochs continue-training (lr peak 4e-4) | 14.43% | 52.36% | 29.40% | 40.65% | 74.5% |

Supporting Kaggle-validated scripts: `scripts/prostt5_3di.py` (ProstT5 3Di
prediction), `scripts/pfam_domains.py` (Pfam domain segmentation),
`scripts/extract_embeddings.py` (SaProt/ESM-2 pooled embeddings),
`scripts/benchmark_step.py` (training-step benchmark).

## C1, test evaluation, diagnostics (2026-12-11)

127 enzymes with attP/attB roles swapped between LSR/PASTE were corrected
(Kaggle dataset v20). C1 = B1 config on corrected data, single 50-epoch
run: val hit@100 48.90%, PASTE 23.93%, unseen 36.03%, role 73.8%
(best epoch 40) — below B1 two-stage 52.36%, confounded by data
correction and schedule; see
[docs/experiments_20261211_c1.md](docs/experiments_20261211_c1.md).
C2 (C1 with w_uni=w_clu=0.1) pending Kaggle quota refresh 2026-12-12.

One-time test evaluation (not for tuning): B1_cont hit@100 19.59%,
C1 20.25%; experimental rows only 7.33%, attB queries 12.51% vs attP
45.50%, cluster hit@100 51.5% — see
[docs/test_eval_2026-12-11.md](docs/test_eval_2026-12-11.md).

Val diagnostics: enzyme-level LogMeanExp aggregation raises B1_cont
hit@100 52.94% -> 59.91% (adopted for evaluation/deployment, dual
entry/enzyme reporting in code); partner fusion is real signal
(shuffled partners 34.70%); same-role site branch no-go; RC queries
collapse (12.36%), deferred. See
[docs/val_diagnostics_2026-12-11.md](docs/val_diagnostics_2026-12-11.md)
and [docs/old_repo_improvement_plan_2026-12-11.md](docs/old_repo_improvement_plan_2026-12-11.md).

Prepared switches (default off): `same_cluster_neg_weight` (open-set
negative downweighting), `pseudo_unseen_rate` (pseudo-unseen masking),
`pure_protein_aux_weight` (pure-protein auxiliary ranking loss, planned
0.2; ENZYME-level dedup per user decision 2026-12-11: one candidate per
unique library enzyme, positives = positive enzymes, same-cluster
weighting and loss form/averaging as main, no shortcut masking since the
pure protein vector contains no partner DNA, no role counterpart).
39 CPU tests pass; Kaggle CPU smoke validated.

## Update 2026-12-14: annealed region rerank is the new baseline

Annealing ablation (epochs 50->32, early-stop patience 0, so cosine
annealing completes within the epoch 20-31 plateau instead of being
cut by early stopping): val hit@1/10/100 **5.39/21.79/65.91%**,
MRR 0.1121, enzyme hit@10/100 23.50/68.97%, role 77.78%,
last-5-epoch mean hit@100 65.14% — GO vs the 64.69% region-rerank
baseline, not just selection noise. Region rerank + pure-protein
aux stacking: 64.87%, not adopted. See
[docs/experiments_20261214.md](docs/experiments_20261214.md).

## Update 2026-12-13: region rerank

Single-factor chain vs C1: C2 (w_uni=w_clu=0.1) NO-GO 46.82%;
open-set downweighting GO 50.18% (role 80.05%); pseudo-unseen NO-GO
42.72%; pure-protein aux small + 49.45% (visible up, unseen down).
Dual-GPU (`dual_gpu`) equivalence passed, 1.54x speedup.

Full-library five-region residual rerank (`region_rerank`, alpha
zero-init, on open-set config): val hit@1/10/100 4.28/20.87/**64.69%**,
MRR 0.100, enzyme hit@100 67.07%, unseen 57.43%, PASTE 53.41%;
role 75.70% (warning line, not hard gate). Alpha learned -0.406:
query-partner region dissimilarity signals compatibility.
w_role=2.0 NO-GO (61.63%). See
[docs/experiments_20261213.md](docs/experiments_20261213.md).
41 CPU tests pass.
