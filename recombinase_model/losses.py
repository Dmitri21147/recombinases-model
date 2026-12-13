"""Losses: main ranking, role 2x2, uniformity, cluster SupCon.

All weights default to 1 (design decision 2026-12-09, no evidence yet);
per-term values and gradient norms are logged so weights can be set from data.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import TrainConfig
from .data import ROLE_P


def main_ranking_loss(scores: torch.Tensor, pos_mask: torch.Tensor,
                      masked: torch.Tensor, cfg: TrainConfig,
                      hard_neg_mask: torch.Tensor | None = None
                      ) -> torch.Tensor:
    """Full-library multi-positive ranking on correct-role scores.

    scores [B, n_entries] cosine; pos_mask marks positive entries; masked
    marks shortcut entries (partner == query) excluded from both sets.
    Queries with no unmasked positive are skipped.

    Averaging (cfg.loss_averaging, applies to main and role losses alike;
    user wants both schemes tested): per_entry weights every positive
    relation equally (softplus terms summed over all positives / total
    positives; the per-query InfoNCE term weighted by its positive count);
    per_query weights every query equally (mean over positives within a
    query first, then mean over queries).
    """
    valid_pos = pos_mask & ~masked
    has_pos = valid_pos.any(dim=1)
    if not has_pos.any():
        return scores.sum() * 0.0
    scores = scores[has_pos]
    valid_pos = valid_pos[has_pos]
    neg = scores.masked_fill(valid_pos | masked[has_pos], float("-inf"))
    tau = cfg.tau
    # hard_neg_mask marks same-cluster negative entries. Their total LSE
    # weight is hard_negative_weight * same_cluster_neg_weight: >1 upweights
    # (hard-negative mining, B1/C), <1 downweights (open-set false-negative
    # protection, planned experiment). Logit shift tau*log(product).
    # Applies to softplus and InfoNCE alike via shared lse_neg.
    same_cluster_weight = cfg.hard_negative_weight \
        * cfg.same_cluster_neg_weight
    if hard_neg_mask is not None and same_cluster_weight != 1.0:
        import math
        shift = tau * math.log(same_cluster_weight)
        neg = neg + hard_neg_mask[has_pos].float() * shift
        neg = neg.masked_fill(valid_pos | masked[has_pos], float("-inf"))
    lse_neg = tau * torch.logsumexp(neg / tau, dim=1)          # [B]
    pos_scores = scores.masked_fill(~valid_pos, float("-inf"))

    n_pos = valid_pos.sum(dim=1).float()                      # [B]

    def softplus_term() -> torch.Tensor:
        # Per-positive: softplus((LSE_neg - s_pos)/tau).
        per = F.softplus((lse_neg[:, None] - pos_scores) / tau)
        per = per.masked_fill(~valid_pos, 0.0)
        if cfg.loss_averaging == "per_entry":
            return per.sum() / n_pos.sum()
        return (per.sum(dim=1) / n_pos).mean()

    def infonce_term() -> torch.Tensor:
        # Multi-positive InfoNCE: -log sum_pos exp(s/tau) / sum_all exp(s/tau).
        # One term per query; per_entry weights it by the positive count so
        # each positive relation carries equal total weight.
        log_pos = torch.logsumexp(pos_scores / tau, dim=1)
        log_all = torch.logsumexp(
            torch.stack([lse_neg / tau, log_pos], dim=1), dim=1)
        per_query = log_all - log_pos
        if cfg.loss_averaging == "per_entry":
            return (per_query * n_pos).sum() / n_pos.sum()
        return per_query.mean()

    if cfg.main_loss == "softplus":
        return softplus_term()
    if cfg.main_loss == "infonce":
        return infonce_term()
    return cfg.hybrid_alpha * softplus_term() \
        + (1 - cfg.hybrid_alpha) * infonce_term()


def role_loss(q_p: torch.Tensor, q_b: torch.Tensor,
              e_p: torch.Tensor, e_b: torch.Tensor,
              pair_query: torch.Tensor, pair_entry: torch.Tensor,
              pair_role: torch.Tensor, cell_mask: torch.Tensor,
              cfg: TrainConfig,
              residual_four: torch.Tensor | None = None) -> torch.Tensor:
    """2x2 role loss over positive (query, entry) pairs.

    Four scores per pair, cell order:
      0: qP . E^P (partner attB)   1: qP . E^B (partner attP)
      2: qB . E^P (partner attB)   3: qB . E^B (partner attP)
    Only the correctly paired cell is positive: attP query -> cell 0,
    attB query -> cell 3. cell_mask [n_pairs, 4] marks shortcut cells
    (partner sequence == query sequence), set to -inf before softmax.
    Pairs whose correct cell is masked are skipped. Averaging follows
    cfg.loss_averaging: per_entry = mean over positive rows; per_query =
    mean within each query first, then mean over queries.
    residual_four [n_pairs, 4] (region rerank): per-cell residual added
    to the four scores before masking/softmax, wrong-partner cells
    included, so the role decision sees the same score definition as
    the main ranking.
    """
    if len(pair_query) == 0:
        return q_p.sum() * 0.0
    qp, qb = q_p[pair_query], q_b[pair_query]
    ep, eb = e_p[pair_entry], e_b[pair_entry]
    four = torch.stack([
        (qp * ep).sum(-1), (qp * eb).sum(-1),
        (qb * ep).sum(-1), (qb * eb).sum(-1),
    ], dim=-1).float()
    if residual_four is not None:
        four = four + residual_four.float()
    target = torch.where(pair_role == ROLE_P, 0, 3)
    correct_masked = cell_mask.gather(1, target[:, None]).squeeze(1)
    keep = ~correct_masked
    if not keep.any():
        return q_p.sum() * 0.0
    four = four.masked_fill(cell_mask, float("-inf"))[keep]
    per_pair = F.cross_entropy(four / cfg.role_tau, target[keep],
                               reduction="none")
    if cfg.loss_averaging == "per_entry":
        # Every positive relation carries equal weight.
        return per_pair.mean()
    # Per-query average: mean within each query, then mean over queries.
    kept_query = pair_query[keep]
    # pair_query values are batch row indices; size the accumulator by max.
    n_queries = int(kept_query.max()) + 1
    sums = per_pair.new_zeros(n_queries).index_add_(0, kept_query, per_pair)
    counts = per_pair.new_zeros(n_queries).index_add_(
        0, kept_query, torch.ones_like(per_pair))
    present = counts > 0
    return (sums[present] / counts[present]).mean()


def uniformity_loss(u: torch.Tensor) -> torch.Tensor:
    """Wang-Isola uniformity on sampled pre-fusion protein vectors."""
    sq = torch.cdist(u.float(), u.float()) ** 2
    n = len(u)
    mask = ~torch.eye(n, dtype=torch.bool, device=u.device)
    return torch.log(torch.exp(-2 * sq[mask]).mean())


def cluster_supcon_loss(u: torch.Tensor, labels: torch.Tensor,
                        tau_c: float,
                        anchor_mask: torch.Tensor | None = None
                        ) -> torch.Tensor:
    """Supervised contrastive loss; same-cluster = positives.

    Sampling is done by the caller. ``anchor_mask`` marks rows that carry
    an anchor loss term (non-singleton cluster members). Rows with
    ``anchor_mask=False`` are singleton enzymes: they have no same-cluster
    partner to pull toward, so they contribute no anchor term, but they
    remain in every anchor's denominator as negatives and are pushed away
    from other clusters. Singleton rows must carry unique labels so they
    are never counted as another row's positive. Anchors with no
    same-cluster partner in the sample are skipped.
    """
    sim = (u.float() @ u.float().T) / tau_c
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    n = len(u)
    self_mask = torch.eye(n, dtype=torch.bool, device=u.device)
    same = (labels[:, None] == labels[None, :]) & ~self_mask
    exp_sim = torch.exp(sim).masked_fill(self_mask, 0.0)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
    pos_count = same.sum(dim=1)
    valid = pos_count > 0
    if anchor_mask is not None:
        valid = valid & anchor_mask
    if not valid.any():
        return u.sum() * 0.0
    per_anchor = -(log_prob * same).sum(dim=1)[valid] / pos_count[valid]
    return per_anchor.mean()
