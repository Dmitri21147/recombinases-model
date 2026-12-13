"""Configuration for the recombinase retrieval model.

Every ablation switch from the design summary is a field here. Override from
the CLI with ``--set key=value`` (repeatable) or a JSON file with ``--config``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from typing import Any

POOLING_PROTEIN = ("full_mean", "full_max", "seg_mean_concat", "seg_max_concat")
POOLING_DNA = ("mean", "max", "attention")
FUSIONS = ("mlp", "gated_attention", "none")
MAIN_LOSSES = ("softplus", "infonce", "hybrid")
LOSS_AVERAGING = ("per_entry", "per_query")
PROTEIN_GROUPS = ("saprot", "esm2")
AMP_MODES = ("fp16", "bf16", "none")
TRAIN_LIBRARIES = ("train_val", "train_only")


@dataclass
class TrainConfig:
    """All training / model / ablation settings. Defaults = baseline v1."""

    # --- data paths (empty = auto-discover under /kaggle/input, then local) ---
    final_table_path: str = ""
    embeddings_path: str = ""          # explicit npz; else by protein_group
    clusters_path: str = ""
    output_dir: str = "runs"
    run_name: str = "baseline"

    # --- protein side ---
    protein_group: str = "saprot"      # saprot | esm2
    protein_pooling: str = "full_mean"  # see POOLING_PROTEIN

    # --- DNA CNN ---
    dna_pooling: str = "mean"          # mean | max | attention
    distance_channels: bool = True     # signed distance + Gaussian centre weight
    distance_sigma: float = 10.0       # Gaussian sigma in bp
    cnn_channels: int = 128
    cnn_blocks: int = 4                # dilations 1,2,4,8,...
    cnn_dropout: float = 0.1

    # --- shared space / fusion ---
    shared_dim: int = 256              # 256 | 512
    proj_hidden: int = 512
    proj_dropout: float = 0.1
    fusion: str = "mlp"                # mlp | gated_attention | none
    fusion_heads: int = 4              # gated_attention only
    fusion_dropout: float = 0.1        # independent of proj_dropout
    partner_dropout: float = 0.2       # per-step resampled, whole-row mask (both roles)
    shortcut_masking: bool = True      # mask entries whose partner == query

    # --- losses ---
    main_loss: str = "softplus"        # softplus | infonce | hybrid
    hybrid_alpha: float = 0.5          # hybrid: alpha*softplus+(1-alpha)*infonce
    # Averaging scheme for BOTH main and role losses (user wants both
    # schemes tested, 2026-12-09): per_entry = every positive relation
    # equal weight; per_query = every query equal weight.
    loss_averaging: str = "per_entry"  # per_entry | per_query
    tau: float = 0.07                  # main-loss temperature (fixed)
    role_tau: float = 0.07             # role 2x2 softmax temperature
    cluster_tau: float = 0.1           # SupCon temperature
    w_main: float = 1.0
    w_role: float = 1.0
    w_uni: float = 1.0
    w_clu: float = 1.0
    uniformity_sample: int = 1024      # enzymes sampled per step, no replacement
    cluster_sample_clusters: int = 256  # non-singleton clusters per step
    cluster_sample_per_cluster: int = 4  # cap; small clusters take all members
    cluster_sample_singletons: int = 64  # singleton enzymes, negative-only
    # Training candidate library (2026-12-10 diagnosis): train_val = baseline
    # (val entries are training negatives unless enzyme-positive);
    # train_only excludes val entries from training entirely. Evaluation
    # library is always train+val (deployment library).
    train_library: str = "train_val"   # train_val | train_only
    # Same-cluster hard-negative multiplier in main loss negative LSE
    # (weighted logsumexp: hard negatives get +tau*log(weight) logit).
    hard_negative_weight: float = 1.0
    # Open-set negative weighting (old V3 evidence 2026-12-11: same-cluster
    # unlabeled entries contain false negatives, downweighting them to 0.25
    # gave net gain; opposite direction to hard_negative_weight x2).
    # Multiplier on same-cluster negative entries in main-loss LSE, applied
    # IN ADDITION to hard_negative_weight (total shift tau*log(product)).
    # 1.0 = off. Planned experiment: hard_negative_weight=1.0,
    # same_cluster_neg_weight=0.25 (vs B1/C hard x2), single-factor.
    same_cluster_neg_weight: float = 1.0
    # Pseudo-unseen masking (old V2: 50% of queries had the candidate
    # profile containing the query DNA masked, hit@100 +0.28pp, unseen
    # +0.42pp; 75% destructive collapsed). Adaptation: per training step,
    # each query with prob. pseudo_unseen_rate has its POSITIVE entries
    # scored with the pure protein vector (partner fusion removed) in the
    # main loss only, simulating an unseen enzyme with no known partner.
    # Negatives stay fused; role loss unchanged. 0.0 = off; planned 0.5.
    pseudo_unseen_rate: float = 0.0
    # Pure-protein auxiliary loss (old V3 evidence 2026-12-11: full-library
    # pure-protein ranking aux at weight 0.2, unseen hit@100 +0.23pp; the
    # old library held one vector per enzyme). ENZYME-LEVEL dedup (user
    # decision 2026-12-11): correct-role query scored against the
    # pre-fusion protein vector of each UNIQUE enzyme in the training
    # library (one candidate per enzyme, however many entries it has), so
    # multi-partner enzymes are not weighted by partner count and the aux
    # matches enzyme-level deployment ranking. Positives = positive
    # enzyme(s); same-cluster negatives keep the hard/open-set weighting;
    # same main-loss form and averaging (per_entry now = per positive
    # enzyme). Shortcut masking does NOT apply: the pure protein vector
    # contains no partner DNA, so an exact-identical partner cannot leak
    # the query into the candidate (unlike fused entries); no candidate
    # is masked. No role-loss counterpart.
    # 0.0 = off; planned experiment 0.2 vs C2-chosen baseline.
    pure_protein_aux_weight: float = 0.0
    # Full-library region rerank residual (design 2026-12-12, user
    # approved 2026-12-13): query and partner DNA per-base CNN tokens are
    # mean-pooled over 5 center-aligned regions
    # [0-14]/[15-21]/[22-27 core]/[28-34]/[35-49], each region projected
    # by its own role-specific head to region_dim and L2-normalized.
    # Residual = alpha * sum_i w_i * cos(q_i, p_i), alpha zero-init so
    # the branch starts as an exact no-op on the anchor config; w_i
    # learnable (init 1). The residual is added to the FULL-library
    # cosine scores of both role hypotheses (main loss, same masks and
    # open-set weighting) and to all four role-loss cells (wrong-partner
    # cells included). Partner-dropout entries get zero residual (no
    # partner information, symmetric with pure-protein fusion). No
    # candidate truncation anywhere. False = off (anchor behavior,
    # bit-identical module construction order for existing weights).
    region_rerank: bool = False
    region_dim: int = 64
    # Curriculum by query difficulty (1 - nearest other-train DNA identity,
    # same role): epochs 1..easy_epochs sample (with replacement, same
    # steps/epoch) from easiest easy_quantile fraction; next relax_epochs
    # linearly relax quantile to 1.0; then all queries.
    curriculum: bool = False
    curriculum_easy_epochs: int = 10
    curriculum_relax_epochs: int = 10
    curriculum_easy_quantile: float = 0.5
    curriculum_easy_mix: float = 1.0   # fraction sampled from easy pool; rest from all queries (mixed sampling)

    # --- optimisation ---
    batch_size: int = 1024
    # lr is the OneCycle PEAK learning rate (user decision 2026-12-09:
    # warmup+cosine). Actual lr starts at lr/25, warms up linearly to lr
    # over warmup_ratio of total steps, then cosine-anneals to ~0.
    lr: float = 8e-4
    # Weight decay applies ONLY to matrix weights (Conv/Linear weight);
    # norm weights, biases and scalars (e.g. fusion alpha) are not decayed.
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05         # fraction of total steps warming up
    epochs: int = 30                   # max epochs (early stopping may cut)
    early_stop_patience: int = 5       # epochs w/o primary improvement; 0=off
    seed: int = 42
    grad_clip: float = 1.0
    amp: str = "fp16"                  # fp16 (T4) | bf16 (Ampere+) | none
    chunk_size: int = 4096             # partner CNN chunk
    grad_checkpointing: bool = True

    # --- evaluation / checkpointing ---
    eval_every_epochs: int = 1         # val ranking evaluation frequency
    # Enzyme-level aggregation reported alongside entry-level (user
    # approved 2026-12-11): lme = LogMeanExp tau=0.07 over an enzyme's
    # entries; max also available. primary_metric may be "enz_hit@100"
    # etc., but default stays entry-level hit@100 so C2 (scheduled
    # 2026-12-12) checkpoint selection stays comparable to C1; switch
    # primary to enz_* after C2.
    enzyme_aggregation: str = "lme"    # lme | max
    enzyme_agg_tau: float = 0.07
    primary_metric: str = "hit@100"    # val metric for best checkpoint
    ks: tuple = (1, 5, 10, 20, 50, 100, 200, 500, 1000)
    stratify: bool = True              # val stratification breakdowns
    stratify_every_epochs: int = 1     # stratification frequency (epochs)
    space_metrics: bool = True         # train/val vector-space metrics
    space_every_epochs: int = 1        # space-metrics frequency (epochs)
    # Test is never evaluated during fit(); use the explicit --eval-test
    # CLI path, which loads the best_primary checkpoint.
    log_every_steps: int = 10
    grad_norm_every_steps: int = 10
    resume: str = ""                   # full resume (opt/sched/RNG) from last.pt
    init_from: str = ""                # weights-only init; fresh opt/schedule
    export_per_query: bool = True      # val per-query npz each eval
    device: str = ""                   # empty = cuda if available else cpu
    dual_gpu: bool = False             # split attP/attB CNNs across cuda:0/cuda:1

    def validate(self) -> "TrainConfig":
        checks = [
            ("protein_group", PROTEIN_GROUPS), ("protein_pooling", POOLING_PROTEIN),
            ("dna_pooling", POOLING_DNA), ("fusion", FUSIONS),
            ("main_loss", MAIN_LOSSES), ("amp", AMP_MODES),
            ("loss_averaging", LOSS_AVERAGING),
            ("train_library", TRAIN_LIBRARIES),
        ]
        for name, allowed in checks:
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r} not in {allowed}")
        if not 0.0 <= self.partner_dropout < 1.0:
            raise ValueError("partner_dropout must be in [0,1)")
        if self.shared_dim not in (256, 512):
            raise ValueError("shared_dim must be 256 or 512")
        for name in ("uniformity_sample", "cluster_sample_clusters",
                     "cluster_sample_per_cluster",
                     "cluster_sample_singletons",
                     "early_stop_patience"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("eval_every_epochs", "stratify_every_epochs",
                     "space_every_epochs", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.hard_negative_weight < 1.0:
            raise ValueError("hard_negative_weight must be >= 1.0")
        if self.same_cluster_neg_weight <= 0:
            raise ValueError("same_cluster_neg_weight must be > 0")
        if not 0.0 <= self.pseudo_unseen_rate < 1.0:
            raise ValueError("pseudo_unseen_rate must be in [0,1)")
        if self.pure_protein_aux_weight < 0.0:
            raise ValueError("pure_protein_aux_weight must be >= 0")
        if self.region_dim < 1:
            raise ValueError("region_dim must be >= 1")
        if self.enzyme_aggregation not in ("lme", "max"):
            raise ValueError("enzyme_aggregation must be lme or max")
        if self.enzyme_agg_tau <= 0:
            raise ValueError("enzyme_agg_tau must be > 0")
        import re
        if not re.fullmatch(r"(enz_)?hit@\d+", self.primary_metric):
            raise ValueError(
                f"primary_metric={self.primary_metric!r} must look like "
                "hit@100 or enz_hit@100")
        if not 0.0 < self.curriculum_easy_quantile <= 1.0:
            raise ValueError("curriculum_easy_quantile must be in (0,1]")
        if not 0.0 <= self.curriculum_easy_mix <= 1.0:
            raise ValueError("curriculum_easy_mix must be in [0,1]")
        if self.curriculum_easy_epochs < 0 or self.curriculum_relax_epochs < 0:
            raise ValueError("curriculum stage epochs must be >= 0")
        if self.resume and self.init_from:
            raise ValueError("resume and init_from are mutually exclusive")
        return self

    @property
    def protein_input_dim(self) -> int:
        return 3840 if self.protein_pooling.startswith("seg_") else 1280

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["ks"] = list(self.ks)
        return d


def _coerce(raw: str, current: Any) -> Any:
    """Coerce a CLI string to the type of the existing field value."""
    if isinstance(current, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"cannot parse bool from {raw!r}")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, tuple):
        return tuple(int(x) for x in raw.split(",") if x.strip())
    return raw


def apply_overrides(cfg: TrainConfig, overrides: list[str]) -> TrainConfig:
    """Apply ``key=value`` strings onto a config, with type coercion."""
    names = {f.name for f in fields(cfg)}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not key=value")
        key, raw = item.split("=", 1)
        key = key.strip()
        if key not in names:
            raise ValueError(f"unknown config key {key!r}; valid: {sorted(names)}")
        setattr(cfg, key, _coerce(raw.strip(), getattr(cfg, key)))
    return cfg.validate()


def load_config(config_path: str = "", overrides: list[str] | None = None) -> TrainConfig:
    cfg = TrainConfig()
    if config_path:
        with open(config_path) as fh:
            data = json.load(fh)
        names = {f.name for f in fields(cfg)}
        for key, value in data.items():
            if key not in names:
                raise ValueError(f"unknown config key {key!r} in {config_path}")
            if key == "ks":
                value = tuple(value)
            setattr(cfg, key, value)
    if overrides:
        apply_overrides(cfg, overrides)
    return cfg.validate()
