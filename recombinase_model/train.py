"""Training loop, evaluation, checkpointing.

One step: partner unique sequences recomputed through the CNNs with
gradients (chunked + gradient checkpointing), gathered to library entries,
fused with protein vectors, scored against the full library for both role
hypotheses. Losses: main ranking (correct role) + role 2x2 + uniformity +
cluster SupCon, weights from config (default all 1).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from .config import TrainConfig
from .data import ROLE_P, DataBundle, QuerySet, load_dataset
from .losses import (cluster_supcon_loss, main_ranking_loss, role_loss,
                     uniformity_loss)
from .metrics import (RankingAccumulator, enzyme_ranking_metrics,
                      identity_bin, nearest_train_identity,
                      nomatch_scores, ranking_metrics, role_metrics,
                      space_metrics, stratify, topk_enzyme_occupancy)
from .model import RetrievalModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, cfg: TrainConfig, bundle: DataBundle):
        self.cfg = cfg
        self.bundle = bundle
        self.device = torch.device(
            cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        set_seed(cfg.seed)
        # Independent RNG streams per purpose, so toggling one component
        # (e.g. w_clu=0) does not shift the shuffle / dropout / other
        # sampling sequences: ablations stay single-factor.
        self.shuffle_gen = torch.Generator().manual_seed(cfg.seed + 101)
        self.cluster_gen = torch.Generator().manual_seed(cfg.seed + 202)
        self.dropout_gen = torch.Generator(
            device=self.device).manual_seed(cfg.seed + 303)
        self.uniformity_gen = torch.Generator(
            device=self.device).manual_seed(cfg.seed + 404)
        self.curriculum_gen = torch.Generator().manual_seed(cfg.seed + 505)
        # Backwards-compatible aliases (shuffle / dropout streams).
        self.cpu_gen = self.shuffle_gen
        self.gen = self.dropout_gen

        b = bundle
        self.protein_emb = b.protein_emb.to(self.device)
        self.encoded_dna = b.encoded_dna.to(self.device)
        self.entry_enzyme = b.entry_enzyme.to(self.device)
        self.entry_attp_pos = b.entry_attp_pos.to(self.device)
        self.entry_attb_pos = b.entry_attb_pos.to(self.device)
        self.partner_attp_enc = self.encoded_dna[b.partner_attp_uniq.to(self.device)]
        self.partner_attb_enc = self.encoded_dna[b.partner_attb_uniq.to(self.device)]
        self.entry_attp_idx_dev = b.entry_attp_idx.to(self.device)
        self.entry_attb_idx_dev = b.entry_attb_idx.to(self.device)
        self._step_count = 0
        # Training-library subset (train_only excludes val entries from
        # training; evaluation always uses the full train+val library).
        self.train_entry_idx = [i for i, s in enumerate(b.entry_split)
                                if s == "train"]
        self._train_entry_pos = {e: i for i, e in
                                 enumerate(self.train_entry_idx)}
        # Integer cluster id per enzyme / entry for hard-negative masking.
        cluster_ids = {c: i for i, c in enumerate(sorted(
            {c for c in b.cluster_of_enzyme if c}))}
        self.enzyme_cluster = [cluster_ids.get(c, -1)
                               for c in b.cluster_of_enzyme]
        self.entry_cluster = torch.tensor(
            [self.enzyme_cluster[int(e)] for e in b.entry_enzyme.tolist()],
            dtype=torch.long, device=self.device)
        self.n_clusters = len(cluster_ids)
        _te = torch.tensor(self.train_entry_idx, dtype=torch.long)
        self.entry_enzyme_train = b.entry_enzyme[_te].to(self.device)
        self.entry_attp_pos_train = b.entry_attp_pos[_te].to(self.device)
        self.entry_attb_pos_train = b.entry_attb_pos[_te].to(self.device)
        # Pure-protein aux candidates (enzyme-level dedup, user decision
        # 2026-12-11): unique enzymes of the training library (train_only)
        # or full library, one column per enzyme. Precompute column maps
        # and same-cluster column lists for mask construction.
        self._pure_candidates = {}
        for key, enz_list in (
                ("train", sorted(set(self.entry_enzyme_train.tolist()))),
                ("full", sorted(set(b.entry_enzyme.tolist())))):
            col = {e: i for i, e in enumerate(enz_list)}
            by_cluster: dict[int, list[int]] = defaultdict(list)
            for e, c in zip(enz_list,
                            (self.enzyme_cluster[e] for e in enz_list)):
                if c >= 0:
                    by_cluster[c].append(col[e])
            self._pure_candidates[key] = (
                torch.tensor(enz_list, dtype=torch.long, device=self.device),
                col, dict(by_cluster))

        self.model = RetrievalModel(cfg).to(self.device)
        if cfg.dual_gpu and self.device.type == "cuda" \
                and torch.cuda.device_count() >= 2:
            # attB CNN+projection on cuda:1, everything else cuda:0.
            # Partner encoding (~94% step) splits across both T4s.
            self.model.cnn_b.to("cuda:1")
            self.model.proj_b.to("cuda:1")
            if self.model.region_b is not None:
                self.model.region_b.to("cuda:1")
        # Weight decay only on matrix weights (Conv/Linear weight, ndim>=2);
        # norm weights, biases and scalars (fusion alpha) are not decayed,
        # so their semantics are not pulled toward zero.
        decay, no_decay = [], []
        for _name, p in self.model.named_parameters():
            (decay if p.ndim >= 2 else no_decay).append(p)
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=cfg.lr)
        steps_per_epoch = math.ceil(len(b.queries["train"]) / cfg.batch_size)
        self.total_steps = steps_per_epoch * cfg.epochs
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=cfg.lr, total_steps=self.total_steps,
            pct_start=cfg.warmup_ratio, anneal_strategy="cos")
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(cfg.amp == "fp16" and self.device.type == "cuda"))
        self.epoch = 0
        self.history: list[dict] = []
        self.best: dict[str, float] = {}
        self.best_epoch = 0
        self.epochs_since_improvement = 0

        # Space-constraint sampling population: TRAIN enzymes only (user
        # decision 2026-12-09). Val enzymes must not receive gradient from
        # uniformity/cluster losses; they appear only as library negatives
        # and evaluation queries.
        lib_enzymes = sorted(set(b.entry_enzyme.tolist()))
        self.lib_enzymes = lib_enzymes
        self.train_enzymes = sorted(
            set(b.split_enzymes.get("train", [])) & set(lib_enzymes))
        by_cluster: dict[str, list[int]] = defaultdict(list)
        unlabeled: list[int] = []
        for enz in self.train_enzymes:
            lab = b.cluster_of_enzyme[enz]
            if lab:
                by_cluster[lab].append(enz)
            else:
                unlabeled.append(enz)
        self.cluster_members = [m for m in by_cluster.values() if len(m) > 1]
        # Singleton-cluster enzymes (plus any unlabeled enzyme) have no
        # same-cluster partner to pull toward; they enter the cluster loss
        # as negative-only rows so they are pushed away from other clusters.
        self.singleton_enzymes = [m[0] for m in by_cluster.values()
                                  if len(m) == 1] + unlabeled
        self.run_dir = os.path.join(cfg.output_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)

    # ------------------------------------------------------------------ util
    def _autocast(self):
        if self.device.type != "cuda" or self.cfg.amp == "none":
            return torch.autocast("cpu", enabled=False)
        dtype = torch.float16 if self.cfg.amp == "fp16" else torch.bfloat16
        return torch.autocast("cuda", dtype=dtype)

    def _batch_tensors(self, qs: QuerySet, idx: list[int],
                       entry_subset: list[int] | None = None):
        """Pos/masked/hard-neg masks and role pairs for a query batch.

        entry_subset=None uses the full train+val library (evaluation);
        a list restricts to those entry indices with remapping (training
        with train_library=train_only). Returns pos, masked, hard_neg,
        pair_q, pair_e, pair_role, cell_mask.
        """
        cfg, b = self.cfg, self.bundle
        if entry_subset is None:
            remap = None
            n_entries = b.n_entries
        else:
            remap = {e: i for i, e in enumerate(entry_subset)}
            n_entries = len(entry_subset)
        pos_mask = torch.zeros(len(idx), n_entries, dtype=torch.bool)
        masked = torch.zeros(len(idx), n_entries, dtype=torch.bool)
        pair_q, pair_e, pair_role, cell_mask = [], [], [], []
        for row, qi in enumerate(idx):
            pos_all = qs.pos_entries[qi]
            pos = pos_all if remap is None else \
                [remap[e] for e in pos_all if e in remap]
            if pos:
                pos_mask[row, pos] = True
            masked_all = qs.masked_entries[qi] if cfg.shortcut_masking else []
            masked_sub = masked_all if remap is None else \
                [remap[e] for e in masked_all if e in remap]
            if masked_sub:
                masked[row, masked_sub] = True
            # Role pairs iterate original entries; pair_e is remapped.
            pos_pairs = [(remap[e] if remap is not None else e, e)
                         for e in pos_all
                         if remap is None or e in remap]
            role = int(qs.role[qi])
            query_seq_idx = int(qs.seq_idx[qi])
            for entry_sub, entry in pos_pairs:
                pair_q.append(row)
                pair_e.append(entry_sub)
                pair_role.append(role)
                attb_eq = int(b.entry_attb_idx[entry]) == query_seq_idx
                attp_eq = int(b.entry_attp_idx[entry]) == query_seq_idx
                cell_mask.append([attb_eq, attp_eq, attb_eq, attp_eq]
                                 if cfg.shortcut_masking
                                 else [False] * 4)
        # Same-cluster negatives: entry enzyme shares a cluster with any
        # positive enzyme of the query, and entry is not itself positive.
        # Used for hard-negative upweighting (weight>1) and open-set
        # downweighting (same_cluster_neg_weight<1) alike.
        hard_neg = torch.zeros(len(idx), n_entries, dtype=torch.bool)
        if (cfg.hard_negative_weight * cfg.same_cluster_neg_weight != 1.0
                and self.n_clusters):
            entry_cluster = self.entry_cluster.cpu()
            if entry_subset is not None:
                entry_cluster = entry_cluster[entry_subset]
            pos_cluster = torch.zeros(len(idx), self.n_clusters,
                                      dtype=torch.bool)
            for row, qi in enumerate(idx):
                for enz in qs.pos_enzymes[qi]:
                    c = self.enzyme_cluster[enz]
                    if c >= 0:
                        pos_cluster[row, c] = True
            valid_cluster = entry_cluster >= 0
            hard_neg[:, valid_cluster] = pos_cluster[
                :, entry_cluster[valid_cluster]]
            hard_neg &= ~pos_mask
        return (pos_mask.to(self.device), masked.to(self.device),
                hard_neg.to(self.device),
                torch.tensor(pair_q, dtype=torch.long, device=self.device),
                torch.tensor(pair_e, dtype=torch.long, device=self.device),
                torch.tensor(pair_role, dtype=torch.long, device=self.device),
                torch.tensor(cell_mask, dtype=torch.bool, device=self.device)
                if cell_mask else torch.zeros(0, 4, dtype=torch.bool,
                                               device=self.device))

    def _pure_batch_tensors(self, qs: QuerySet, idx: list[int],
                            train_only: bool):
        """Enzyme-level masks for the pure-protein auxiliary loss.

        Candidates are the unique enzymes of the training library
        (train_only) or full library, one column per enzyme (dedup: an
        enzyme with k entries appears once). Positives are the query's
        positive enzymes present among candidates. No shortcut masking:
        the pure protein vector carries no partner DNA, so an
        exact-identical partner cannot leak the query into a candidate
        (the fused-entry shortcut does not exist here); masked is all
        False. Same-cluster negatives (cluster of any positive enzyme,
        excluding positives) keep the hard/open-set weighting of the
        main loss. Returns (candidate_enzymes, pos, masked, hard_neg).
        """
        cfg = self.cfg
        cand_enz, col, by_cluster = self._pure_candidates[
            "train" if train_only else "full"]
        n_cand = len(cand_enz)
        pos_mask = torch.zeros(len(idx), n_cand, dtype=torch.bool)
        hard_neg = torch.zeros(len(idx), n_cand, dtype=torch.bool)
        weight_same_cluster = (cfg.hard_negative_weight
                               * cfg.same_cluster_neg_weight != 1.0)
        for row, qi in enumerate(idx):
            pos_cols = [col[e] for e in qs.pos_enzymes[qi] if e in col]
            if pos_cols:
                pos_mask[row, pos_cols] = True
            if weight_same_cluster and self.n_clusters:
                for e in qs.pos_enzymes[qi]:
                    c = self.enzyme_cluster[e]
                    if c >= 0 and c in by_cluster:
                        hard_neg[row, by_cluster[c]] = True
                hard_neg[row] &= ~pos_mask[row]
        masked = torch.zeros(len(idx), n_cand, dtype=torch.bool)
        return (cand_enz, pos_mask.to(self.device),
                masked.to(self.device), hard_neg.to(self.device))

    def _sample_uniformity(self, u_enz: torch.Tensor) -> torch.Tensor:
        """Uniformity sample: distinct enzymes, sampled WITHOUT replacement.

        With-replacement sampling would create duplicate pairs at distance
        0 whose exp(0)=1 term dominates the Wang-Isola log-mean-exp.
        """
        # Train enzymes only (see __init__): val enzymes get no gradient.
        n = min(self.cfg.uniformity_sample, len(self.train_enzymes))
        pick = torch.randperm(len(self.train_enzymes), device=self.device,
                              generator=self.uniformity_gen)[:n]
        enz = torch.tensor(self.train_enzymes, device=self.device)[pick]
        return u_enz[enz]

    def _sample_cluster(self, u_enz: torch.Tensor):
        """Cluster-balanced SupCon sample.

        Draw ``cluster_sample_clusters`` non-singleton clusters; from each
        take min(cluster_sample_per_cluster, cluster_size) DISTINCT
        enzymes (small clusters contribute all their members, never
        with-replacement duplicates). Then draw
        ``cluster_sample_singletons`` singleton enzymes as negative-only
        rows: unique negative labels, anchor_mask=False, so they appear in
        anchors' denominators (pushed away from other clusters) but carry
        no anchor term of their own.

        Returns (vectors, labels, anchor_mask).
        """
        cfg = self.cfg
        n_clu = min(cfg.cluster_sample_clusters, len(self.cluster_members))
        chosen = torch.randperm(len(self.cluster_members),
                                generator=self.cluster_gen)[:n_clu].tolist()
        enz_idx, labels, anchor = [], [], []
        for label, ci in enumerate(chosen):
            members = self.cluster_members[ci]
            take_n = min(cfg.cluster_sample_per_cluster, len(members))
            take = torch.randperm(len(members), generator=self.cluster_gen)[
                :take_n].tolist()
            enz_idx.extend(members[t] for t in take)
            labels.extend([label] * len(take))
            anchor.extend([True] * len(take))
        n_sing = min(cfg.cluster_sample_singletons,
                     len(self.singleton_enzymes))
        if n_sing > 0:
            sing_pick = torch.randperm(len(self.singleton_enzymes),
                                       generator=self.cluster_gen)[:n_sing]
            for j, t in enumerate(sing_pick.tolist()):
                enz_idx.append(self.singleton_enzymes[t])
                labels.append(-1 - j)      # unique: never a positive
                anchor.append(False)       # negative-only
        enz = torch.tensor(enz_idx, dtype=torch.long, device=self.device)
        return (u_enz[enz],
                torch.tensor(labels, dtype=torch.long, device=self.device),
                torch.tensor(anchor, dtype=torch.bool, device=self.device))

    # ------------------------------------------------------------------ step
    def train_step(self, qs: QuerySet, idx: list[int]) -> dict:
        cfg = self.cfg
        self.model.train()
        subset = self.train_entry_idx if cfg.train_library == "train_only" \
            else None
        pos_mask, masked, hard_neg, pair_q, pair_e, pair_role, cell_mask = \
            self._batch_tensors(qs, idx, entry_subset=subset)
        query_enc = self.encoded_dna[qs.seq_idx[idx].to(self.device)]
        roles = qs.role[idx].to(self.device)
        if subset is None:
            entry_enzyme, attp_pos, attb_pos = (
                self.entry_enzyme, self.entry_attp_pos, self.entry_attb_pos)
        else:
            entry_enzyme, attp_pos, attb_pos = (
                self.entry_enzyme_train, self.entry_attp_pos_train,
                self.entry_attb_pos_train)
        with self._autocast():
            if cfg.region_rerank:
                u_enz, e_p, e_b, rp_entry, rb_entry, drop = \
                    self.model.encode_library(
                        self.protein_emb, entry_enzyme,
                        self.partner_attp_enc, self.partner_attb_enc,
                        attp_pos, attb_pos,
                        partner_dropout=cfg.partner_dropout,
                        generator=self.dropout_gen)
                q_p, q_b, qr_p, qr_b = self.model.encode_queries(query_enc)
            else:
                u_enz, e_p, e_b = self.model.encode_library(
                    self.protein_emb, entry_enzyme,
                    self.partner_attp_enc, self.partner_attb_enc,
                    attp_pos, attb_pos,
                    partner_dropout=cfg.partner_dropout,
                    generator=self.dropout_gen)
                q_p, q_b = self.model.encode_queries(query_enc)
            s_p = (q_p @ e_p.T).float()
            s_b = (q_b @ e_b.T).float()
            residual_four = None
            if cfg.region_rerank:
                # Full-library region residual on both role hypotheses:
                # attP query vs attB partner regions, attB query vs attP
                # partner regions. Partner-dropout entries: zero residual
                # (pure-protein rows carry no partner information).
                keep = (~drop).float()[None, :]
                s_p = s_p + self.model.region_residual(qr_p, rb_entry) * keep
                s_b = s_b + self.model.region_residual(qr_b, rp_entry) * keep
                if len(pair_q):
                    pair_keep = (~drop[pair_e]).float()
                    residual_four = torch.stack([
                        self.model.region_residual_pairs(
                            qr_p[pair_q], rb_entry[pair_e]),
                        self.model.region_residual_pairs(
                            qr_p[pair_q], rp_entry[pair_e]),
                        self.model.region_residual_pairs(
                            qr_b[pair_q], rb_entry[pair_e]),
                        self.model.region_residual_pairs(
                            qr_b[pair_q], rp_entry[pair_e]),
                    ], dim=-1) * pair_keep[:, None]
            s_correct = torch.where((roles == ROLE_P)[:, None], s_p, s_b)
            if cfg.pseudo_unseen_rate > 0:
                # Pseudo-unseen masking: selected queries score their
                # positive entries with the pure protein vector (partner
                # removed), simulating an unseen enzyme. Main loss only.
                q_correct = torch.where((roles == ROLE_P)[:, None],
                                        q_p, q_b)
                s_pure = (q_correct @ u_enz[entry_enzyme].T).float()
                pseudo = torch.rand(len(idx), device=self.device,
                                    generator=self.dropout_gen) \
                    < cfg.pseudo_unseen_rate
                s_correct = torch.where(
                    pos_mask & pseudo[:, None], s_pure, s_correct)
            losses = {}
            losses["main"] = main_ranking_loss(
                s_correct, pos_mask, masked, cfg, hard_neg_mask=hard_neg)
            if cfg.pure_protein_aux_weight > 0:
                # Pure-protein aux, ENZYME-level dedup (user decision
                # 2026-12-11): correct-role query vs pre-fusion protein
                # vector of each unique library enzyme (one candidate
                # per enzyme). Same loss form/averaging and same-cluster
                # weighting as main; no shortcut masking (no partner in
                # the candidate vector, so nothing can leak). See
                # _pure_batch_tensors and config.
                cand_enz, pos_pure, masked_pure, hard_pure = \
                    self._pure_batch_tensors(
                        qs, idx, train_only=subset is not None)
                q_correct = torch.where((roles == ROLE_P)[:, None],
                                        q_p, q_b)
                s_pure = (q_correct @ u_enz[cand_enz].T).float()
                losses["pure"] = main_ranking_loss(
                    s_pure, pos_pure, masked_pure, cfg,
                    hard_neg_mask=hard_pure)
            else:
                losses["pure"] = u_enz.sum() * 0.0
            losses["role"] = role_loss(q_p, q_b, e_p, e_b, pair_q, pair_e,
                                       pair_role, cell_mask, cfg,
                                       residual_four=residual_four)
            losses["uni"] = uniformity_loss(self._sample_uniformity(u_enz)) \
                if cfg.w_uni > 0 else u_enz.sum() * 0.0
            if cfg.w_clu > 0:
                cu, labels, anchor_mask = self._sample_cluster(u_enz)
                losses["clu"] = cluster_supcon_loss(
                    cu, labels, cfg.cluster_tau, anchor_mask=anchor_mask)
            else:
                losses["clu"] = u_enz.sum() * 0.0
            total = (cfg.w_main * losses["main"] + cfg.w_role * losses["role"]
                     + cfg.w_uni * losses["uni"] + cfg.w_clu * losses["clu"]
                     + cfg.pure_protein_aux_weight * losses["pure"])
        # Per-loss gradient share on logging steps (hard-negative weighting
        # has no normalization, so monitor main-loss gradient share).
        next_step = self._step_count + 1
        grad_shares = {}
        if next_step % cfg.log_every_steps == 0:
            weights = {"main": cfg.w_main, "role": cfg.w_role,
                       "uni": cfg.w_uni, "clu": cfg.w_clu,
                       "pure": cfg.pure_protein_aux_weight}
            params = [p for p in self.model.parameters() if p.requires_grad]
            norms = {}
            for name, loss in losses.items():
                if weights[name] == 0:
                    norms[name] = 0.0
                    continue
                grads = torch.autograd.grad(
                    weights[name] * loss, params, retain_graph=True,
                    allow_unused=True)
                norms[name] = math.sqrt(sum(
                    float(g.float().pow(2).sum())
                    for g in grads if g is not None))
            denom = sum(norms.values()) or 1.0
            grad_shares = {k: v / denom for k, v in norms.items()}
            grad_shares.update({f"norm_{k}": v for k, v in norms.items()})
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(total).backward()
        grad_norms = {}
        if (next_step % cfg.grad_norm_every_steps == 0
                or next_step % cfg.log_every_steps == 0):
            for name, params in self.model.module_groups().items():
                sq = sum(float(p.grad.float().pow(2).sum())
                         for p in params if p.grad is not None)
                # Gradients are still scaler-multiplied here; divide by the
                # actual scale (which can drop below 1 after fp16 overflow).
                grad_norms[name] = math.sqrt(sq) / self.scaler.get_scale()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self._step_count < self.total_steps:
            self.scheduler.step()
        self._step_count += 1
        out = {"loss_total": float(total.detach()),
               **{f"loss_{k}": float(v.detach()) for k, v in losses.items()},
               "grad_norms": grad_norms, "grad_shares": grad_shares,
               "lr": self.scheduler.get_last_lr()[0]}
        if cfg.region_rerank:
            out["region_alpha"] = float(self.model.region_alpha.detach())
            out["region_w"] = [float(x) for x in
                               self.model.region_w.detach().cpu()]
        return out

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, split: str, stratify_on: bool = False,
                 space_on: bool | None = None) -> dict:
        if space_on is None:
            space_on = self.cfg.space_metrics
        cfg, b = self.cfg, self.bundle
        self.model.eval()
        qs = b.queries[split]
        with self._autocast():
            if cfg.region_rerank:
                u_enz, e_p, e_b, rp_entry, rb_entry, _drop = \
                    self.model.encode_library(
                        self.protein_emb, self.entry_enzyme,
                        self.partner_attp_enc, self.partner_attb_enc,
                        self.entry_attp_pos, self.entry_attb_pos,
                        partner_dropout=0.0)
            else:
                u_enz, e_p, e_b = self.model.encode_library(
                    self.protein_emb, self.entry_enzyme,
                    self.partner_attp_enc, self.partner_attb_enc,
                    self.entry_attp_pos, self.entry_attb_pos,
                    partner_dropout=0.0)
        acc = RankingAccumulator(cfg.ks)
        enz_acc = RankingAccumulator(cfg.ks, prefix="enz_")
        max_p_all, max_b_all, hit100, topk_enz, has_pos_all = [], [], [], [], []
        best_rank_all, cluster_hit100, top1_score = [], [], []
        entry_enzyme_np = b.entry_enzyme.numpy()
        for start in range(0, len(qs), cfg.batch_size):
            idx = list(range(start, min(start + cfg.batch_size, len(qs))))
            pos_mask, masked, *_ = self._batch_tensors(qs, idx)
            query_enc = self.encoded_dna[qs.seq_idx[idx].to(self.device)]
            with self._autocast():
                if cfg.region_rerank:
                    q_p, q_b, qr_p, qr_b = \
                        self.model.encode_queries(query_enc)
                else:
                    q_p, q_b = self.model.encode_queries(query_enc)
                s_p = (q_p @ e_p.T).float()
                s_b = (q_b @ e_b.T).float()
                if cfg.region_rerank:
                    s_p = s_p + self.model.region_residual(qr_p, rb_entry)
                    s_b = s_b + self.model.region_residual(qr_b, rp_entry)
            roles = qs.role[idx].to(self.device)
            s_correct = torch.where((roles == ROLE_P)[:, None], s_p, s_b)
            acc.add(ranking_metrics(s_correct, pos_mask, masked, cfg.ks))
            enz_acc.add(enzyme_ranking_metrics(
                s_correct, pos_mask, masked, self.entry_enzyme,
                b.n_enzymes, cfg.ks, tau=cfg.enzyme_agg_tau,
                method=cfg.enzyme_aggregation))
            # Per-hypothesis max with shortcut masking for role / no-match.
            # Mask for hypothesis P: attB partner == query; hypothesis B:
            # attP partner == query. masked[] already holds correct-role
            # masking; recompute both explicitly:
            mask_p = torch.zeros_like(masked)
            mask_b = torch.zeros_like(masked)
            if cfg.shortcut_masking:
                for row, qi in enumerate(idx):
                    seq_idx = int(qs.seq_idx[qi])
                    # entries_by partner maps are implicit in masked for the
                    # correct role; derive the other role from entry indices.
                    mask_p[row] = (self.entry_attb_idx_dev == seq_idx)
                    mask_b[row] = (self.entry_attp_idx_dev == seq_idx)
            max_p_all.append(s_p.masked_fill(mask_p, float("-inf"))
                             .max(dim=1).values.cpu().numpy())
            max_b_all.append(s_b.masked_fill(mask_b, float("-inf"))
                             .max(dim=1).values.cpu().numpy())
            ranked = torch.argsort(
                s_correct.masked_fill(masked, float("-inf")),
                dim=1, descending=True, stable=True)
            valid_pos = pos_mask & ~masked
            has_pos_all.append(valid_pos.any(dim=1).cpu().numpy())
            hit100.append(torch.gather(valid_pos, 1, ranked[:, :100])
                          .any(dim=1).cpu().numpy())
            topk_enz.append(entry_enzyme_np[ranked[:, :100].cpu().numpy()])
            # Per-query best positive rank (0 = no unmasked positive).
            ranked_pos = torch.gather(valid_pos, 1, ranked)
            positions = torch.arange(1, ranked.shape[1] + 1,
                                     device=ranked.device)
            ranks = torch.where(ranked_pos, positions[None, :],
                                torch.full_like(positions[None, :], 10 ** 9))
            br = ranks.min(dim=1).values.cpu().numpy()
            best_rank_all.append(np.where(br >= 10 ** 9, 0, br))
            top1_score.append(torch.gather(
                s_correct.masked_fill(masked, float("-inf")), 1,
                ranked[:, :1]).squeeze(1).cpu().numpy())
            # Cluster-level hit@100: any Top100 entry enzyme shares a
            # cluster with a positive enzyme.
            entry_cluster_np = self.entry_cluster.cpu().numpy()
            top100_cluster = entry_cluster_np[ranked[:, :100].cpu().numpy()]
            ch = np.zeros(len(idx), dtype=bool)
            for row, qi in enumerate(idx):
                pos_clusters = {self.enzyme_cluster[e]
                                for e in qs.pos_enzymes[qi]} - {-1}
                ch[row] = bool(pos_clusters & set(
                    top100_cluster[row].tolist()))
            cluster_hit100.append(ch)
        result = acc.summary()
        result.update(enz_acc.summary())
        max_p = np.concatenate(max_p_all) if max_p_all else np.zeros(0)
        max_b = np.concatenate(max_b_all) if max_b_all else np.zeros(0)
        true_role = qs.role.numpy()
        # Role metrics use the SAME denominator as ranking metrics: only
        # queries with an unmasked positive in the library. All-query
        # versions are reported as secondary *_all keys.
        has_pos = (np.concatenate(has_pos_all) if has_pos_all
                   else np.zeros(0, dtype=bool))
        if has_pos.any():
            result.update(role_metrics(true_role[has_pos], max_p[has_pos],
                                       max_b[has_pos]))
        else:
            result.update({"role_accuracy": None, "role_macro_f1": None,
                           "role_acc_attP": None, "role_acc_attB": None})
        for key, value in role_metrics(true_role, max_p, max_b).items():
            result[f"{key}_all"] = value
        # role_hit@K: predicted role correct AND hit@K in correct-role ranking.
        pred_correct = ((max_b > max_p).astype(int) == true_role)
        if hit100:
            hit = np.concatenate(hit100)
            result["role_hit@100"] = float(
                (pred_correct & hit)[has_pos].mean()) if has_pos.any() else None
            result["role_hit@100_all"] = float((pred_correct & hit).mean())
            result.update(topk_enzyme_occupancy(np.concatenate(topk_enz)))
        result["nomatch"] = nomatch_scores(max_p, max_b)
        result["true_role"] = true_role
        # Subset / cluster metrics + per-query export arrays (2026-12-10).
        if hit100:
            hit = np.concatenate(hit100)
            visible = qs.enzyme_visible if qs.enzyme_visible is not None \
                else np.zeros(len(qs), dtype=bool)
            for name, sel in (("visible", visible & has_pos),
                              ("unseen", ~visible & has_pos)):
                result[f"hit@100_{name}"] = float(hit[sel].mean()) \
                    if sel.any() else None
                result[f"n_{name}"] = int(sel.sum())
            chit = np.concatenate(cluster_hit100)
            result["cluster_hit@100"] = float(chit[has_pos].mean()) \
                if has_pos.any() else None
            result["per_query"] = {
                "best_rank": np.concatenate(best_rank_all),
                "hit100": hit, "cluster_hit100": chit,
                "has_positive": has_pos, "enzyme_visible": visible,
                "nearest_identity": qs.nearest_identity,
                "cluster_size": qs.cluster_size,
                "role": true_role,
                "source": np.array(qs.sources),
                "max_score_p": max_p, "max_score_b": max_b,
                "top1_score": np.concatenate(top1_score),
            }
        if stratify_on and hit100:
            result["stratified_hit@100"] = self._stratify(
                qs, np.concatenate(hit100).astype(float))
        if space_on:
            for sp in ("train", "val"):
                enz = b.split_enzymes[sp]
                if enz:
                    result[f"space_{sp}"] = space_metrics(
                        u_enz[torch.tensor(enz, device=self.device)].cpu(),
                        [b.cluster_of_enzyme[e] for e in enz], seed=cfg.seed)
        return result

    def _stratify(self, qs: QuerySet, hit: np.ndarray) -> dict:
        b = self.bundle
        out = {}
        out["source"] = stratify(hit, qs.sources)
        out["role"] = stratify(hit, ["attP" if r == ROLE_P else "attB"
                                     for r in qs.role.tolist()])
        out["central_dinucleotide"] = stratify(
            hit, [s[24:26] for s in qs.seqs])
        out["n_padding"] = stratify(hit, [
            "0" if s.count("N") == 0 else "1-5" if s.count("N") <= 5 else ">5"
            for s in qs.seqs])
        entry_counts = Counter(b.entry_enzyme.tolist())
        cluster_sizes = Counter(b.cluster_of_enzyme)
        def bucket(v, edges):
            for e in edges:
                if v <= e:
                    return f"<={e}"
            return f">{edges[-1]}"
        out["enzyme_pair_count"] = stratify(hit, [
            bucket(max((entry_counts[e] for e in pos), default=0),
                   (1, 2, 5, 20)) for pos in qs.pos_enzymes])
        out["cluster_size"] = stratify(hit, [
            bucket(max((cluster_sizes[b.cluster_of_enzyme[e]]
                        for e in pos), default=0), (1, 5, 50, 500))
            for pos in qs.pos_enzymes])
        train_seqs = self.bundle.queries["train"].seqs
        identity = nearest_train_identity(qs.seqs, train_seqs)
        out["nearest_train_identity"] = stratify(
            hit, [identity_bin(float(x)) for x in identity])
        return out

    # ------------------------------------------------------------ checkpoint
    def _rng_state(self) -> dict:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
            "gen": self.gen.get_state(),
            "cpu_gen": self.cpu_gen.get_state(),
            "shuffle_gen": self.shuffle_gen.get_state(),
            "cluster_gen": self.cluster_gen.get_state(),
            "dropout_gen": self.dropout_gen.get_state(),
            "uniformity_gen": self.uniformity_gen.get_state(),
            "curriculum_gen": self.curriculum_gen.get_state(),
        }

    def _restore_rng_state(self, state: dict | None) -> None:
        if not state:
            return
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [s.cpu() for s in state["cuda"]])
        # Independent streams; fall back to legacy gen/cpu_gen keys.
        self.shuffle_gen.set_state(
            state.get("shuffle_gen", state["cpu_gen"]).cpu())
        self.dropout_gen.set_state(
            state.get("dropout_gen", state["gen"]).cpu())
        if "cluster_gen" in state:
            self.cluster_gen.set_state(state["cluster_gen"].cpu())
        if "uniformity_gen" in state:
            self.uniformity_gen.set_state(state["uniformity_gen"].cpu())
        if "curriculum_gen" in state:
            self.curriculum_gen.set_state(state["curriculum_gen"].cpu())

    def save_checkpoint(self, name: str, metrics: dict | None = None) -> str:
        path = os.path.join(self.run_dir, name)
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch, "step": self._step_count,
            "config": self.cfg.to_dict(), "history": self.history,
            "best": self.best, "metrics": metrics,
            "best_epoch": self.best_epoch,
            "epochs_since_improvement": self.epochs_since_improvement,
            "rng_state": self._rng_state(),
        }, path)
        return path

    def load_checkpoint(self, path: str) -> None:
        """Full resume: model + optimizer + scheduler + scaler + RNG."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch = ckpt["epoch"]
        self._step_count = ckpt["step"]
        self.history = ckpt.get("history", [])
        self.best = ckpt.get("best", {})
        self.best_epoch = ckpt.get("best_epoch", 0)
        self.epochs_since_improvement = ckpt.get(
            "epochs_since_improvement", 0)
        self._restore_rng_state(ckpt.get("rng_state"))
        print(f"[resume] {path} epoch={self.epoch} step={self._step_count}",
              flush=True)

    def load_model_weights(self, path: str) -> dict:
        """Load only model weights (for test evaluation of best checkpoint)."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        print(f"[load-weights] {path} epoch={ckpt.get('epoch')} "
              f"step={ckpt.get('step')}", flush=True)
        return ckpt

    # ---------------------------------------------------------- test (explicit)
    def evaluate_test(self, checkpoint_path: str | None = None) -> dict:
        """Explicit final test evaluation from the BEST checkpoint.

        Never called from fit(): training selects checkpoints on val only,
        and test is evaluated once, on demand, with best_primary weights
        (not the last epoch). Writes test_metrics.json plus no-match score
        files (test and val) computed from those same best weights, so
        threshold calibration matches the deployed checkpoint.
        """
        path = checkpoint_path or os.path.join(self.run_dir,
                                               "best_primary.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"best checkpoint not found: {path} "
                "(train first, or pass an explicit checkpoint path)")
        self.load_model_weights(path)
        test = self.evaluate("test", stratify_on=False)
        result = {k: v for k, v in test.items()
                  if k not in ("nomatch", "true_role", "per_query")}
        result["checkpoint"] = path
        np.savez(os.path.join(self.run_dir, "test_nomatch_scores.npz"),
                 **test["nomatch"], true_role=test["true_role"])
        # Val no-match scores from the same best weights, for threshold
        # calibration (space metrics skipped: scores only).
        val = self.evaluate("val", stratify_on=False, space_on=False)
        np.savez(os.path.join(self.run_dir, "val_nomatch_scores.npz"),
                 **val["nomatch"], true_role=val["true_role"])
        with open(os.path.join(self.run_dir, "test_metrics.json"), "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        print(f"[test] checkpoint={path} "
              f"coverage={test.get('positive_coverage')} "
              f"hit@100={test.get('hit@100')} mrr={test.get('mrr')}",
              flush=True)
        return result

    def curriculum_order(self, qs: QuerySet, epoch: int):
        """Query order for an epoch, with curriculum difficulty gating.

        Difficulty = 1 - nearest other-train DNA identity (same role).
        Epochs 1..easy_epochs: sample with replacement (same count/steps
        as a full epoch) from the easiest easy_quantile fraction.
        Next relax_epochs: quantile linearly relaxes to 1.0. After that,
        plain shuffle. Independent curriculum RNG stream.
        Returns (order, stats dict).
        """
        cfg = self.cfg
        n = len(qs)
        if not cfg.curriculum or qs.nearest_identity is None:
            return (torch.randperm(n, generator=self.shuffle_gen).tolist(),
                    {"curriculum": False, "eligible": n})
        easy, relax = cfg.curriculum_easy_epochs, cfg.curriculum_relax_epochs
        if epoch <= easy:
            quantile = cfg.curriculum_easy_quantile
        elif epoch <= easy + relax:
            frac = (epoch - easy) / max(relax, 1)
            quantile = cfg.curriculum_easy_quantile + \
                (1.0 - cfg.curriculum_easy_quantile) * frac
        else:
            return (torch.randperm(n, generator=self.shuffle_gen).tolist(),
                    {"curriculum": True, "eligible": n, "quantile": 1.0})
        difficulty = 1.0 - qs.nearest_identity
        threshold = float(np.quantile(difficulty, quantile))
        eligible = np.nonzero(difficulty <= threshold)[0]
        # Mixed sampling: easy_mix fraction from easy pool, rest from all
        # queries (user-confirmed B1: easy_mix=0.5, quantile=0.5).
        n_easy = int(round(n * cfg.curriculum_easy_mix))
        pick_easy = torch.randint(len(eligible), (n_easy,),
                                  generator=self.curriculum_gen).numpy()
        pick_all = torch.randint(n, (n - n_easy,),
                                 generator=self.curriculum_gen).numpy()
        order = np.concatenate([eligible[pick_easy], pick_all])
        perm = torch.randperm(n, generator=self.curriculum_gen).numpy()
        order = order[perm].tolist()
        stats = {"curriculum": True, "eligible": int(len(eligible)),
                 "quantile": float(quantile),
                 "easy_mix": float(cfg.curriculum_easy_mix),
                 "difficulty_threshold": threshold,
                 "mean_identity_sampled": float(
                     qs.nearest_identity[order].mean()),
                 "mean_identity_all": float(qs.nearest_identity.mean())}
        return order, stats

    # ------------------------------------------------------------------ loop
    def fit(self) -> dict:
        cfg = self.cfg
        with open(os.path.join(self.run_dir, "config.json"), "w") as fh:
            json.dump(cfg.to_dict(), fh, indent=2)
        if cfg.resume:
            self.load_checkpoint(cfg.resume)
        elif cfg.init_from:
            # Weights-only init for continue-training: fresh optimizer,
            # fresh LR schedule (peak = cfg.lr), epoch resets to 0.
            self.load_model_weights(cfg.init_from)
            print(f"[init-from] {cfg.init_from} fresh optimizer/schedule "
                  f"lr_peak={cfg.lr} epochs={cfg.epochs}", flush=True)
        qs = self.bundle.queries["train"]
        print(f"[library] train_library={cfg.train_library} "
              f"train_entries={len(self.train_entry_idx)} "
              f"full_entries={self.bundle.n_entries} "
              f"hard_negative_weight={cfg.hard_negative_weight} "
              f"curriculum={cfg.curriculum}", flush=True)
        exposure = np.zeros(len(qs), dtype=np.int64)
        while self.epoch < cfg.epochs:
            self.epoch += 1
            order, curr_stats = self.curriculum_order(qs, self.epoch)
            epoch_counts = np.bincount(order, minlength=len(qs))
            exposure += epoch_counts
            curr_stats = {**curr_stats,
                          "epoch_unique_queries": int((epoch_counts > 0).sum()),
                          "epoch_max_exposure": int(epoch_counts.max()),
                          "cum_unique_queries": int((exposure > 0).sum()),
                          "cum_max_exposure": int(exposure.max()),
                          "cum_mean_exposure": float(exposure.mean())}
            np.savez(os.path.join(self.run_dir, "exposure_counts.npz"),
                     exposure=exposure, epoch=self.epoch)
            if curr_stats.get("curriculum"):
                print(f"[curriculum epoch {self.epoch}] {curr_stats}",
                      flush=True)
            epoch_logs, t0 = [], time.time()
            for start in range(0, len(order), cfg.batch_size):
                idx = order[start:start + cfg.batch_size]
                log = self.train_step(qs, idx)
                epoch_logs.append(log)
                if self._step_count % cfg.log_every_steps == 0:
                    print(f"[epoch {self.epoch} step {self._step_count}] "
                          f"loss={log['loss_total']:.4f} "
                          f"main={log['loss_main']:.4f} "
                          f"role={log['loss_role']:.4f} "
                          f"uni={log['loss_uni']:.4f} "
                          f"clu={log['loss_clu']:.4f} lr={log['lr']:.2e} "
                          f"grad={ {k: round(v, 3) for k, v in log['grad_norms'].items()} }",
                          flush=True)
            record = {"epoch": self.epoch,
                      "train_loss": float(np.mean(
                          [l["loss_total"] for l in epoch_logs])),
                      "epoch_seconds": time.time() - t0,
                      **({"region_alpha": epoch_logs[-1]["region_alpha"],
                          "region_w": epoch_logs[-1]["region_w"]}
                         if cfg.region_rerank and epoch_logs else {}),
                      "curriculum": curr_stats,
                      "grad_shares_mean": {
                          k: float(np.mean([l["grad_shares"][k]
                                            for l in epoch_logs
                                            if l.get("grad_shares")]))
                          for k in ("main", "role", "uni", "clu")
                          if any(l.get("grad_shares") for l in epoch_logs)}}
            if self.epoch % cfg.eval_every_epochs == 0 or \
                    self.epoch == cfg.epochs:
                # Val ranking every eval; stratification / space metrics
                # only every N epochs (they are comparatively expensive).
                val = self.evaluate(
                    "val",
                    stratify_on=(cfg.stratify and self.epoch
                                 % cfg.stratify_every_epochs == 0),
                    space_on=(cfg.space_metrics and self.epoch
                              % cfg.space_every_epochs == 0))
                record["val"] = {k: v for k, v in val.items()
                                 if k not in ("nomatch", "true_role", "per_query")}
                if cfg.export_per_query and "per_query" in val:
                    np.savez(os.path.join(
                        self.run_dir,
                        f"val_per_query_epoch{self.epoch}.npz"),
                        **val["per_query"])
                primary = val.get(cfg.primary_metric)
                print(f"[epoch {self.epoch}] val {cfg.primary_metric}="
                      f"{primary} hit@10={val.get('hit@10')} "
                      f"enz_hit@10={val.get('enz_hit@10')} "
                      f"enz_hit@100={val.get('enz_hit@100')} "
                      f"mrr={val.get('mrr')} role_acc="
                      f"{val.get('role_accuracy')}", flush=True)
                if primary is not None and \
                        primary > self.best.get(cfg.primary_metric, -1):
                    self.best[cfg.primary_metric] = primary
                    self.best_epoch = self.epoch
                    self.epochs_since_improvement = 0
                    self.save_checkpoint("best_primary.pt", record["val"])
                    if cfg.export_per_query and "per_query" in val:
                        np.savez(os.path.join(
                            self.run_dir, "val_per_query_best.npz"),
                            **val["per_query"])
                elif primary is not None:
                    self.epochs_since_improvement = \
                        self.epoch - self.best_epoch
                # Dual checkpoint: best by unseen-enzyme subset too
                # (preregistered A/B success criterion 2026-12-10).
                unseen = val.get("hit@100_unseen")
                if unseen is not None and \
                        unseen > self.best.get("hit@100_unseen", -1):
                    self.best["hit@100_unseen"] = unseen
                    self.save_checkpoint("best_unseen.pt", record["val"])
                    if cfg.export_per_query and "per_query" in val:
                        np.savez(os.path.join(
                            self.run_dir, "val_per_query_best_unseen.npz"),
                            **val["per_query"])
                for k in cfg.ks:
                    key = f"hit@{k}"
                    if val.get(key) is not None and \
                            val[key] > self.best.get(key, -1):
                        self.best[key] = val[key]
                        self.save_checkpoint(f"best_hit{k}.pt", record["val"])
            record["epochs_since_improvement"] = \
                self.epochs_since_improvement
            self.history.append(record)
            with open(os.path.join(self.run_dir, "history.json"), "w") as fh:
                json.dump(self.history, fh, indent=2, default=str)
            self.save_checkpoint("last.pt")
            # Early stopping: max cfg.epochs, stop after
            # cfg.early_stop_patience epochs without primary-metric
            # improvement (0 disables). Best checkpoint is kept.
            if cfg.early_stop_patience > 0 and self.best_epoch > 0 and \
                    self.epochs_since_improvement >= cfg.early_stop_patience:
                print(f"[early-stop] epoch {self.epoch}: "
                      f"{cfg.primary_metric} best={self.best.get(cfg.primary_metric)} "
                      f"at epoch {self.best_epoch}, patience "
                      f"{cfg.early_stop_patience} exhausted", flush=True)
                break
        # Train/val only. Test is evaluated explicitly via evaluate_test()
        # (CLI --eval-test), loading best_primary; never automatically here,
        # so ablations cannot select on test and test/no-match numbers
        # always come from the val-selected checkpoint.
        final = {"best": self.best, "best_epoch": self.best_epoch,
                 "stopped_epoch": self.epoch, "history": self.history}
        with open(os.path.join(self.run_dir, "final_metrics.json"), "w") as fh:
            json.dump(final, fh, indent=2, default=str)
        return final


def main(cfg: TrainConfig) -> dict:
    bundle = load_dataset(cfg)
    trainer = Trainer(cfg, bundle)
    print(f"[train] device={trainer.device} entries={bundle.n_entries} "
          f"enzymes={bundle.n_enzymes} train_queries="
          f"{len(bundle.queries['train'])} total_steps={trainer.total_steps}",
          flush=True)
    return trainer.fit()


def main_test(cfg: TrainConfig, checkpoint_path: str = "") -> dict:
    """Explicit test evaluation: load best_primary, evaluate test once."""
    bundle = load_dataset(cfg)
    trainer = Trainer(cfg, bundle)
    return trainer.evaluate_test(checkpoint_path or None)
