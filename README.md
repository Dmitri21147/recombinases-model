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
LSR-predicted rows 45.5% vs PASTE-predicted rows 4.7%.

Supporting Kaggle-validated scripts: `scripts/prostt5_3di.py` (ProstT5 3Di
prediction), `scripts/pfam_domains.py` (Pfam domain segmentation),
`scripts/extract_embeddings.py` (SaProt/ESM-2 pooled embeddings),
`scripts/benchmark_step.py` (training-step benchmark).
