"""Evaluation metrics: ranking, role, stratification, vector space, no-match.

Ranking convention: BOTH entry-level (scores not merged by enzyme) and
enzyme-level (per-enzyme LogMeanExp over its entries, tau=0.07; user
approved 2026-12-11 after val diagnostics showed same-enzyme entries
diluting TopK: hit@100 52.94 -> 59.91%). Deployment delivers enzyme TopK,
so enzyme-level is the deployment口径; entry-level is kept for continuity
with past experiments. Masked (shortcut) entries are excluded from both;
an enzyme is excluded only when ALL its entries are masked. Queries with
no unmasked positive in the library are excluded from ranking denominators
and reported as coverage.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import torch


def ranking_metrics(scores: torch.Tensor, pos_mask: torch.Tensor,
                    masked: torch.Tensor, ks: tuple) -> dict:
    """Hit@K / Recall@K / MRR / MAP / NDCG@K / rank stats for one batch set.

    scores [n, n_entries]; pos_mask / masked bool same shape. Returns sums
    and counts so batches can be aggregated exactly (see RankingAccumulator).
    """
    valid_pos = pos_mask & ~masked
    has_pos = valid_pos.any(dim=1)
    out: dict = {"n_queries": int(len(scores)),
                 "n_with_positive": int(has_pos.sum())}
    if not has_pos.any():
        return out
    s = scores[has_pos].masked_fill(masked[has_pos], float("-inf"))
    vp = valid_pos[has_pos]
    order = torch.argsort(s, dim=1, descending=True, stable=True)
    ranked_pos = torch.gather(vp, 1, order)                    # [n, entries]
    n_pos = vp.sum(dim=1).float()
    # Rank (1-based) of each positive; best positive rank per query.
    positions = torch.arange(1, s.shape[1] + 1, device=s.device)
    pos_ranks = torch.where(ranked_pos, positions[None, :],
                            torch.full_like(positions[None, :], 10 ** 9))
    best_rank = pos_ranks.min(dim=1).values.float()
    out["rr_sum"] = float((1.0 / best_rank).sum())
    out["rank_sum"] = float(best_rank.sum())
    out["best_ranks"] = best_rank.cpu().numpy()
    # Average precision: sum over positive positions of precision@pos / n_pos.
    cum_pos = ranked_pos.float().cumsum(dim=1)
    precision = cum_pos / positions[None, :].float()
    ap = (precision * ranked_pos).sum(dim=1) / n_pos
    out["ap_sum"] = float(ap.sum())
    discounts = 1.0 / torch.log2(positions.float() + 1)
    for k in ks:
        kk = min(k, s.shape[1])
        hits = ranked_pos[:, :kk].any(dim=1)
        out[f"hit@{k}_sum"] = float(hits.sum())
        out[f"recall@{k}_sum"] = float(
            (ranked_pos[:, :kk].sum(dim=1).float() / n_pos).sum())
        dcg = (ranked_pos[:, :kk].float() * discounts[:kk]).sum(dim=1)
        ideal = torch.stack([
            discounts[:min(int(c), kk)].sum() for c in n_pos.tolist()])
        out[f"ndcg@{k}_sum"] = float((dcg / ideal).sum())
    return out


class RankingAccumulator:
    """Aggregate ranking_metrics partials across query batches.

    ``prefix`` namespaces summary keys ("" entry-level, "enz_" enzyme-level)
    so both can live in one result dict.
    """

    def __init__(self, ks: tuple, prefix: str = ""):
        self.ks = ks
        self.prefix = prefix
        self.sums: Counter = Counter()
        self.best_ranks: list[np.ndarray] = []

    def add(self, partial: dict) -> None:
        for key, value in partial.items():
            if key == "best_ranks":
                self.best_ranks.append(value)
            else:
                self.sums[key] += value

    def summary(self) -> dict:
        p = self.prefix
        n = self.sums["n_with_positive"]
        out = {f"{p}n_queries": self.sums["n_queries"],
               f"{p}n_with_positive": n,
               f"{p}positive_coverage": n / max(self.sums["n_queries"], 1)}
        if n == 0:
            return out
        out[f"{p}mrr"] = self.sums["rr_sum"] / n
        out[f"{p}map"] = self.sums["ap_sum"] / n
        out[f"{p}mean_rank"] = self.sums["rank_sum"] / n
        ranks = np.concatenate(self.best_ranks)
        out[f"{p}median_rank"] = float(np.median(ranks))
        for k in self.ks:
            out[f"{p}hit@{k}"] = self.sums[f"hit@{k}_sum"] / n
            out[f"{p}recall@{k}"] = self.sums[f"recall@{k}_sum"] / n
            out[f"{p}ndcg@{k}"] = self.sums[f"ndcg@{k}_sum"] / n
        return out


def enzyme_aggregate_scores(scores: torch.Tensor, entry_enzyme: torch.Tensor,
                            n_enzymes: int, masked: torch.Tensor,
                            tau: float = 0.07, method: str = "lme"
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate entry scores [n, entries] to enzyme scores [n, n_enzymes].

    method="lme": tau * log(mean(exp(s/tau))) over the enzyme's unmasked
    entries (LogMeanExp, matches 2026-12-11 val diagnostics, tau=0.07 best).
    method="max": max over unmasked entries.
    Returns (enzyme_scores, enzyme_masked); enzymes with no unmasked entry
    (or no entry at all) get score -inf and masked=True.
    """
    entry_enzyme = entry_enzyme.to(scores.device)
    idx = entry_enzyme[None, :].expand_as(scores)
    if method == "max":
        agg = scores.new_full((len(scores), n_enzymes), float("-inf"))
        agg.scatter_reduce_(
            1, idx, scores.masked_fill(masked, float("-inf")),
            reduce="amax", include_self=True)
        return agg, ~torch.isfinite(agg)
    if method != "lme":
        raise ValueError(f"enzyme aggregation method {method!r} not lme/max")
    # Shift by per-query max for numerical stability.
    shift = scores.masked_fill(masked, float("-inf")).max(
        dim=1, keepdim=True).values
    shift = torch.where(torch.isfinite(shift), shift,
                        torch.zeros_like(shift))
    exp_s = torch.exp((scores - shift) / tau).masked_fill(masked, 0.0)
    sum_exp = scores.new_zeros((len(scores), n_enzymes)).index_add(
        1, entry_enzyme, exp_s)
    count = scores.new_zeros((len(scores), n_enzymes)).index_add(
        1, entry_enzyme, (~masked).float())
    has = count > 0
    agg = torch.full_like(sum_exp, float("-inf"))
    agg[has] = shift.expand_as(agg)[has] + tau * (
        torch.log(sum_exp[has]) - torch.log(count[has]))
    return agg, ~has


def enzyme_ranking_metrics(scores: torch.Tensor, pos_mask: torch.Tensor,
                           masked: torch.Tensor,
                           entry_enzyme: torch.Tensor, n_enzymes: int,
                           ks: tuple, tau: float = 0.07,
                           method: str = "lme") -> dict:
    """ranking_metrics on enzyme-aggregated scores.

    A positive enzyme is one owning >=1 positive entry (even if that entry
    itself is shortcut-masked) with >=1 unmasked entry to score from.
    """
    agg, enz_masked = enzyme_aggregate_scores(
        scores, entry_enzyme, n_enzymes, masked, tau=tau, method=method)
    entry_enzyme = entry_enzyme.to(scores.device)
    pos_enz = torch.zeros((len(scores), n_enzymes), dtype=torch.bool,
                          device=scores.device)
    pos_enz.scatter_(1, entry_enzyme[None, :].expand_as(scores), pos_mask)
    return ranking_metrics(agg, pos_enz, enz_masked, ks)


def role_metrics(true_role: np.ndarray, max_score_p: np.ndarray,
                 max_score_b: np.ndarray) -> dict:
    """Role accuracy / macro-F1 from per-hypothesis max scores."""
    pred = (max_score_b > max_score_p).astype(int)   # 1 = attB-like
    acc = float((pred == true_role).mean()) if len(true_role) else 0.0
    f1s = []
    for cls in (0, 1):
        tp = int(((pred == cls) & (true_role == cls)).sum())
        fp = int(((pred == cls) & (true_role != cls)).sum())
        fn = int(((pred != cls) & (true_role == cls)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"role_accuracy": acc, "role_macro_f1": float(np.mean(f1s)),
            "role_acc_attP": float((pred[true_role == 0] == 0).mean())
            if (true_role == 0).any() else None,
            "role_acc_attB": float((pred[true_role == 1] == 1).mean())
            if (true_role == 1).any() else None}


def topk_enzyme_occupancy(topk_entry_enzyme: np.ndarray) -> dict:
    """How much TopK slots repeat the same enzyme (entry-level ranking).

    topk_entry_enzyme [n_queries, K] enzyme index per slot.
    """
    if topk_entry_enzyme.size == 0:
        return {}
    n, k = topk_entry_enzyme.shape
    unique_frac, max_repeat = [], []
    for row in topk_entry_enzyme:
        counts = Counter(row.tolist())
        unique_frac.append(len(counts) / k)
        max_repeat.append(max(counts.values()))
    return {"topk_unique_enzyme_frac": float(np.mean(unique_frac)),
            "topk_max_same_enzyme_mean": float(np.mean(max_repeat))}


def stratify(hit: np.ndarray, groups: list[str]) -> dict:
    """Mean of a per-query 0/1 (or float) value within each group."""
    agg: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(hit.tolist(), groups):
        agg[group].append(value)
    return {g: {"n": len(v), "mean": float(np.mean(v))}
            for g, v in sorted(agg.items())}


def nearest_train_identity(query_seqs: list[str], train_seqs: list[str],
                           chunk: int = 512) -> np.ndarray:
    """Max sequence identity of each query to any train DNA (50 bp, aligned)."""
    def to_arr(seqs):
        return np.frombuffer("".join(seqs).encode(), dtype=np.uint8) \
            .reshape(len(seqs), 50)
    train = to_arr(sorted(set(train_seqs)))
    out = np.zeros(len(query_seqs), dtype=np.float32)
    for i in range(0, len(query_seqs), chunk):
        q = to_arr(query_seqs[i:i + chunk])
        best = np.zeros(len(q), dtype=np.float32)
        for j in range(0, len(train), 4096):
            matches = (q[:, None, :] == train[None, j:j + 4096, :]).mean(axis=2)
            best = np.maximum(best, matches.max(axis=1))
        out[i:i + chunk] = best
    return out


def identity_bin(identity: float) -> str:
    for edge in (0.7, 0.8, 0.9, 0.95, 1.0):
        if identity <= edge:
            return f"<={edge:.2f}"
    return ">1.00"


# --------------------------------------------------------------------------
# Vector-space (cluster separation) metrics on pre-fusion protein vectors.
# --------------------------------------------------------------------------

def space_metrics(u: torch.Tensor, cluster_labels: list[str],
                  seed: int = 42, pair_sample: int = 200_000,
                  silhouette_sample: int = 2000) -> dict:
    """Cluster separation + uniformity for projected protein vectors u [n, d].

    Singletons are excluded from within-cluster / silhouette computations and
    reported; kNN ceiling and random baseline account for them.
    """
    rng = np.random.default_rng(seed)
    labels = np.array(cluster_labels)
    # Empty label = enzyme missing from the cluster file. It is NOT a
    # cluster: exclude it from every same-cluster computation instead of
    # silently treating all unlabeled enzymes as one giant cluster.
    labeled = labels != ""
    sizes = Counter(labels[labeled].tolist())
    n = len(u)
    u_np = torch.nn.functional.normalize(u.float(), dim=-1).cpu().numpy()
    out: dict = {"n_enzymes": n, "n_clusters": len(sizes),
                 "n_singletons": sum(1 for s in sizes.values() if s == 1),
                 "n_unlabeled": int((~labeled).sum())}

    # Sampled pairs: within/between cosine (per-pair and per-cluster means),
    # same-cluster AUC.
    i = rng.integers(0, n, pair_sample)
    j = rng.integers(0, n, pair_sample)
    keep = i != j
    i, j = i[keep], j[keep]
    cos = np.einsum("ij,ij->i", u_np[i], u_np[j])
    same = (labels[i] == labels[j]) & labeled[i] & labeled[j]
    if same.any() and (~same).any():
        out["cos_within"] = float(cos[same].mean())
        out["cos_between"] = float(cos[~same].mean())
        out["cos_gap"] = out["cos_within"] - out["cos_between"]
        # AUC via rank statistic on sampled pairs.
        order = np.argsort(cos)
        ranks = np.empty(len(cos)); ranks[order] = np.arange(len(cos))
        n_pos, n_neg = int(same.sum()), int((~same).sum())
        out["same_cluster_auc"] = float(
            (ranks[same].sum() - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg))
    # Per-cluster within cosine (each non-singleton cluster equal weight).
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for idx, lab in enumerate(labels.tolist()):
        if lab:
            by_cluster[lab].append(idx)
    per_cluster = []
    for members in by_cluster.values():
        if len(members) < 2:
            continue
        m = members if len(members) <= 64 else \
            rng.choice(members, 64, replace=False).tolist()
        sims = u_np[m] @ u_np[m].T
        iu = np.triu_indices(len(m), k=1)
        per_cluster.append(float(sims[iu].mean()))
    if per_cluster:
        out["cos_within_per_cluster_mean"] = float(np.mean(per_cluster))

    # Uniformity (Wang-Isola) on sampled pairs.
    out["uniformity"] = float(np.log(np.exp(-2 * (2 - 2 * cos)).mean()))

    # Effective rank from singular values of centred vectors (subsample).
    sub = u_np if n <= 8000 else u_np[rng.choice(n, 8000, replace=False)]
    sv = np.linalg.svd(sub - sub.mean(axis=0), compute_uv=False)
    p = sv ** 2 / max((sv ** 2).sum(), 1e-12)
    out["effective_rank"] = float(np.exp(-(p * np.log(p + 1e-12)).sum()))

    # kNN-10 same-cluster fraction (exact, chunked) + ceiling + random base.
    k = 10
    sims_all = torch.from_numpy(u_np)
    same_frac, ceilings = [], []
    for s in range(0, n, 1024):
        sim = sims_all[s:s + 1024] @ sims_all.T
        sim[torch.arange(len(sim)), torch.arange(s, s + len(sim))] = -2
        nn_idx = sim.topk(k, dim=1).indices.numpy()
        for r, idx in enumerate(nn_idx):
            if labeled[s + r]:
                same_frac.append(float(
                    ((labels[idx] == labels[s + r]) & labeled[idx]).mean()))
                ceilings.append(min(k, sizes[labels[s + r]] - 1) / k)
            else:
                same_frac.append(0.0)
                ceilings.append(0.0)
    out["knn10_same_cluster"] = float(np.mean(same_frac))
    out["knn10_ceiling"] = float(np.mean(ceilings))
    out["knn10_random_baseline"] = float(
        sum((s / n) ** 2 for s in sizes.values()))

    # Silhouette on a subsample of non-singleton enzymes (cosine distance).
    pool = np.array([idx for idx, lab in enumerate(labels.tolist())
                     if lab and sizes[lab] > 1])
    if len(pool) > 10:
        sample = pool if len(pool) <= silhouette_sample else \
            rng.choice(pool, silhouette_sample, replace=False)
        dist = 1.0 - u_np[sample] @ u_np[sample].T
        lab = labels[sample]
        sils = []
        for r in range(len(sample)):
            same_mask = lab == lab[r]
            same_mask[r] = False
            if not same_mask.any():
                continue
            a = dist[r][same_mask].mean()
            b = min(dist[r][lab == other].mean()
                    for other in set(lab.tolist()) if other != lab[r])
            sils.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
        if sils:
            out["silhouette_mean"] = float(np.mean(sils))

    # Nearest-centroid accuracy.
    centroids, cent_labels = [], []
    for lab, members in by_cluster.items():
        if len(members) > 1:
            centroids.append(u_np[members].mean(axis=0))
            cent_labels.append(lab)
    if centroids:
        cent = np.stack(centroids)
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12
        cent_labels_arr = np.array(cent_labels)
        correct = 0
        eval_idx = pool
        for s in range(0, len(eval_idx), 1024):
            idx = eval_idx[s:s + 1024]
            pred = cent_labels_arr[(u_np[idx] @ cent.T).argmax(axis=1)]
            correct += int((pred == labels[idx]).sum())
        out["nearest_centroid_acc"] = correct / max(len(eval_idx), 1)
    return out


def nomatch_scores(max_score_p: np.ndarray, max_score_b: np.ndarray) -> dict:
    """Per-query no-match criterion quantities for threshold calibration."""
    best = np.maximum(max_score_p, max_score_b)
    margin = np.abs(max_score_p - max_score_b)
    return {"max_score": best, "role_margin": margin,
            "pred_role": (max_score_b > max_score_p).astype(int)}
