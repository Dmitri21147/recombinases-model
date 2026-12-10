# Training the recombinase retrieval model

Design: dual independent attP/attB CNNs, protein projected from frozen
SaProt+3Di / ESM-2 embeddings, single-partner MLP fusion, full-library
multi-positive ranking + 2x2 role loss + uniformity + cluster SupCon.
Full design summary lives with the project notes
(`design_summary_2026-12-09.md`).

## Layout

```
recombinase_model/
  config.py   TrainConfig dataclass; every ablation switch; --set overrides
  data.py     final_table / embeddings / clusters loading, library+queries
  model.py    DNACNN (mean/max/attention), Projection, FusionMLP,
              FusionGatedAttention, RetrievalModel
  losses.py   main ranking (softplus/infonce/hybrid), role 2x2,
              uniformity, cluster SupCon
  metrics.py  ranking / role / stratification / space / no-match metrics
  train.py    Trainer: step, evaluate, checkpoint, resume, fit
scripts/train.py   CLI entry
tests/test_model.py  CPU synthetic tests (unittest)
```

## Launch

Kaggle (mount `recombinase`, `recombinase-embeddings`,
`recombinase-clusters`; paths auto-discovered under `/kaggle/input`):

```bash
python scripts/train.py --set run_name=baseline
```

Local: pass explicit paths.

```bash
python scripts/train.py \
  --set final_table_path=/path/final_table.tsv.gz \
  --set embeddings_path=/path/saprot_embeddings.npz \
  --set clusters_path=data/enzyme_clusters_0.5.tsv \
  --set run_name=baseline
```

Outputs in `runs/<run_name>/`: `config.json`, `history.json`,
`best_primary.pt` (val-selected best model), `best_hit<K>.pt`, `last.pt`
(latest model, for resume with `--set resume=runs/<run_name>/last.pt`;
checkpoint includes RNG state so resumed runs replay identically),
`final_metrics.json`.

Training runs train/val only and never evaluates test. Test evaluation is
an explicit, separate step that loads the best checkpoint:

```bash
python scripts/train.py --eval-test --set run_name=baseline
# or: python scripts/train.py --eval-test --checkpoint runs/baseline/best_primary.pt
```

This writes `test_metrics.json` plus `test_nomatch_scores.npz` and
`val_nomatch_scores.npz`, all computed from the best-checkpoint weights
(so no-match threshold calibration matches the deployed model).

## Ablation matrix -> config flags

| # | Test | Flags |
|---|---|---|
| 1 | Protein encoder | `protein_group=saprot\|esm2` |
| 2 | Protein pooling | `protein_pooling=full_mean\|full_max\|seg_mean_concat\|seg_max_concat` |
| 3 | DNA pooling / distance channels | `dna_pooling=mean\|max\|attention`, `distance_channels=true\|false`, `distance_sigma=5\|10\|15` |
| 4 | Fusion / partner dropout | `fusion=mlp\|gated_attention\|none`, `partner_dropout=0\|0.2` |
| 5 | Main loss | `main_loss=softplus\|infonce\|hybrid`, `hybrid_alpha=0.5`, `loss_averaging=per_entry\|per_query` (both main+role; test both) |
| 6 | Space constraints | `w_uni=0`, `w_clu=0`, weights `w_main/w_role/w_uni/w_clu` |
| 7 | Shared dim / temperature | `shared_dim=256\|512`, `tau=0.07`, `role_tau`, `cluster_tau=0.1` |
| 8 | Final confirmation | `seed=<n>` multi-seed |

Other switches: `batch_size=1024`, `lr=8e-4` (**OneCycle peak** lr:
starts at lr/25, linear warmup over `warmup_ratio=0.05` of total steps,
then cosine anneal to ~0), `epochs=30` max with
`early_stop_patience=5` (epochs without primary-metric improvement;
0 disables), `weight_decay=0.01` (matrix weights only, see below),
`fusion_dropout=0.1` (independent of `proj_dropout`),
`eval_every_epochs=1`, `stratify_every_epochs=1`,
`space_every_epochs=1`, `grad_clip=1.0`, `amp=fp16` (T4; `bf16` only on Ampere+ —
bf16 on T4 measured 612 s/step vs 4 s/step fp16), `chunk_size=4096`,
`grad_checkpointing=true`, `shortcut_masking=true`,
`primary_metric=hit@100`, `cnn_channels`, `cnn_blocks`, `cnn_dropout`,
`proj_hidden`, `proj_dropout`, `uniformity_sample=1024`,
`cluster_sample_clusters=256`, `cluster_sample_per_cluster=4`,
`cluster_sample_singletons=64`.

## Semantics worth knowing

- Library = train+val entries whose enzyme is in the embedding file
  (overlong proteins excluded per group at extraction). Entry scores are
  never merged by enzyme.
- Query = DNA+role instance; train positives only from train relations,
  val entries negative unless enzyme-positive (positive wins).
- Shortcut masking: entries whose partner sequence exactly equals the
  query are masked in the main loss and in the matching role-2x2 cell.
- Role loss: 4 scores per positive entry, only the correctly paired cell
  positive. Loss averaging (`loss_averaging`, default `per_entry`) applies
  to BOTH main and role losses: `per_entry` weights every positive
  relation equally (InfoNCE query term weighted by its positive count);
  `per_query` weights every query equally. Both schemes are to be tested.
- Weight decay applies only to matrix weights (Conv/Linear weight);
  norm weights, biases and scalars (fusion alpha) are not decayed.
- RNG streams are independent per purpose (shuffle / partner dropout /
  uniformity / cluster), so toggling a component does not shift other
  random sequences; ablations stay single-factor. All stream states are
  saved/restored in checkpoints.
- Partner features recomputed every step with gradients (unique sequences,
  chunked, gradient checkpointing); `fusion=none` skips the partner CNN
  path entirely (pure protein entries). Partner dropout resampled per step
  with a whole-row mask: a row either fuses both roles or uses the pure
  protein vector on both sides.
- Space constraints sample TRAIN enzymes only (val enzymes receive no
  gradient from uniformity/cluster losses). Uniformity samples 1024
  distinct train enzymes without replacement. Cluster SupCon samples 256
  non-singleton clusters (within the train-enzyme population), taking
  min(4, cluster size) distinct enzymes per cluster (small clusters
  contribute all members, never duplicates), plus 64 singleton enzymes as
  negative-only rows (no pull-together term; pushed away from other
  clusters through anchors' denominators).
- Evaluation: during training, val queries vs train+val library select
  checkpoints. Test queries vs train+val library are evaluated only via
  the explicit `--eval-test` path from the best checkpoint, with
  positive-in-library coverage reported (metrics denominator
  = queries with a positive in library). Hit/Recall/NDCG@K for
  K=1,5,10,20,50,100,200,500,1000, MRR, MAP, rank stats, role
  accuracy/macro-F1/role_hit@100 (same denominator as ranking: queries
  with a positive in library; all-query versions as `*_all` secondary
  keys), TopK enzyme-repeat occupancy,
  stratification (source/role/central dinucleotide/N-padding/enzyme pair
  count/cluster size/nearest-train identity), train/val space metrics.
- No-match: per-query max score + role margin saved to npz for threshold
  calibration (post-hoc; not part of training losses).
- 2026-12-10 experiments (LSR/PASTE gap diagnosis): `train_library=
  train_only` excludes val entries from the TRAINING candidate library
  (evaluation library stays train+val); `hard_negative_weight=w` counts
  same-cluster negative entries w times in the main-loss negative LSE
  (logit shift tau*log w; softplus/InfoNCE/hybrid alike); `curriculum=
  true` gates train queries by difficulty = 1 - nearest other-train DNA
  identity (same role): epochs 1-10 mixed sampling with replacement
  (`curriculum_easy_mix=0.5` of each epoch from the easiest
  `curriculum_easy_quantile=0.5` pool, rest from all queries, step count
  unchanged), epochs 11-20 linearly relax to all queries, then plain
  shuffle (independent RNG stream, per-query exposure counts logged);
  `init_from=<ckpt>` loads weights only with fresh
  optimizer/LR schedule for continue-training (distinct from `resume`).
  Val evaluation also reports `hit@100_visible` (positive enzyme has a
  train entry; deployment-like subset), `hit@100_unseen`,
  `cluster_hit@100`, and exports `val_per_query_epoch<N>.npz` /
  `val_per_query_best.npz` (best rank, hit, source, role, visibility,
  nearest identity, cluster size, scores).

## Tests

```bash
python -m unittest discover -s tests -v
```

CPU synthetic tests (35) cover data positive/masking logic, loss shapes
and masking, hand-computed ranking metrics, space metrics, config
overrides, a full train step + eval + fit on a tiny library, construction
of every model variant (fusion x pooling x shared_dim), regression tests
for the 2026-12-09 audit fixes (cluster/uniformity sampling without
duplicates, singleton negative-only SupCon, whole-row partner dropout,
fit() not evaluating test, --eval-test loading the best checkpoint,
RNG-restoring resume, empty cluster-label guard), and the 2026-12-09 user
decisions (loss averaging both modes hand-computed, early stopping +
eval-frequency, train-only space sampling, matrix-only weight decay,
independent RNG streams, fusion=none skipping the partner CNN,
fusion_dropout switch, unified role-metric denominator), and the
2026-12-10 experiment switches (train_only library, hard-negative
weighting, curriculum easy pool/relaxation, nearest-identity
self-exclusion, init_from weights-only continue-training).
