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
- UMAP visualisation coloured by cluster size / source

Run on Kaggle GPU (no local GPU):

1. `scripts/embed_enzymes.py` - mean-pooled embeddings for SaProt 1.3B (AA-only)
   and ESM-2 650M, saved as `.npz`.
2. `scripts/analyze_embeddings.py` - metrics + plots from the `.npz` files.
