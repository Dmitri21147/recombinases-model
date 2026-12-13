"""Model modules: dual DNA CNNs, projection heads, partner fusion.

Reuses the benchmark-validated modules (scripts/benchmark_step.py), extended
with DNA pooling variants and gated-attention fusion. Note single-partner
cross-attention degenerates (softmax over one partner = 1, delta independent
of protein), so the attention variant uses per-head sigmoid gating instead.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import TrainConfig

# Center-aligned 5 regions over the 50 bp window (design 2026-12-12):
# left-far / left-near / core (incl. centre dinucleotide 24-25) /
# right-near / right-far. Half-open [start, end) bounds, covering 0..50.
REGION_BOUNDS = ((0, 15), (15, 22), (22, 28), (28, 35), (35, 50))


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        pad = 2 * dilation
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, 5, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.gn1(self.conv1(x))))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class DNACNN(nn.Module):
    """Dilated residual CNN over 50 bp, pooling to shared_dim."""

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.pooling = cfg.dna_pooling
        in_ch = 6 if cfg.distance_channels else 4
        ch = cfg.cnn_channels
        self.stem = nn.Conv1d(in_ch, ch, 11, padding=5)
        self.stem_gn = nn.GroupNorm(8, ch)
        self.blocks = nn.ModuleList(
            ResBlock(ch, 2 ** i, cfg.cnn_dropout) for i in range(cfg.cnn_blocks))
        self.out = nn.Conv1d(ch, cfg.shared_dim, 1)
        if self.pooling == "attention":
            self.attn = nn.Linear(cfg.shared_dim, 1)

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem_gn(self.stem(x.float())))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)                           # [n, dim, 50]

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return h.mean(dim=-1)
        if self.pooling == "max":
            return h.amax(dim=-1)
        weights = self.attn(h.transpose(1, 2)).softmax(dim=1)   # [n, 50, 1]
        return (h.transpose(1, 2) * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._pool(self._tokens(x))

    def forward_with_regions(self, x: torch.Tensor):
        """(pooled [n, dim], region token means [n, 5, dim]).

        Region means are computed inside the (checkpointed) CNN call so
        the full [n, dim, 50] token tensor is never retained for the
        partner library; only the small region means leave the chunk.
        """
        h = self._tokens(x)
        regions = torch.stack(
            [h[:, :, a:b].mean(dim=-1) for a, b in REGION_BOUNDS], dim=1)
        return self._pool(h), regions


class Projection(nn.Module):
    """LN -> hidden -> GELU -> Dropout -> shared_dim -> L2."""

    def __init__(self, in_dim: int, cfg: TrainConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, cfg.proj_hidden), nn.GELU(),
            nn.Dropout(cfg.proj_dropout), nn.Linear(cfg.proj_hidden, cfg.shared_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x.float()), dim=-1)


class FusionMLP(nn.Module):
    """Old-code MLP fusion: [u, v, u*v, |u-v|] with residual strength 0.1 init."""

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        w = cfg.shared_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(4 * w), nn.Linear(4 * w, 2 * w), nn.GELU(),
            nn.Dropout(cfg.fusion_dropout), nn.Linear(2 * w, w))
        self.alpha = nn.Parameter(torch.tensor(-2.1972246))  # sigmoid = 0.1

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        terms = torch.cat((u, v, u * v, (u - v).abs()), dim=-1)
        delta = self.mlp(terms.float())
        return F.normalize(u + torch.sigmoid(self.alpha) * delta, dim=-1)


class FusionGatedAttention(nn.Module):
    """Per-head sigmoid(q.k/sqrt(d)) gating of the single partner value."""

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        w = cfg.shared_dim
        self.heads = cfg.fusion_heads
        if w % self.heads:
            raise ValueError("shared_dim must divide by fusion_heads")
        self.query = nn.Linear(w, w)
        self.key = nn.Linear(w, w)
        self.value = nn.Linear(w, w)
        self.output = nn.Linear(w, w, bias=False)
        self.drop = nn.Dropout(cfg.fusion_dropout)
        self.alpha = nn.Parameter(torch.tensor(-2.1972246))  # sigmoid = 0.1

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        w, heads = u.shape[-1], self.heads
        depth = w // heads
        q = self.query(u.float()).reshape(-1, heads, depth)
        k = self.key(v.float()).reshape(-1, heads, depth)
        val = self.value(v.float()).reshape(-1, heads, depth)
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) / math.sqrt(depth))
        delta = self.drop(self.output((gate * val).reshape(-1, w)))
        return F.normalize(u + torch.sigmoid(self.alpha) * delta, dim=-1)


def make_fusion(cfg: TrainConfig) -> nn.Module | None:
    if cfg.fusion == "mlp":
        return FusionMLP(cfg)
    if cfg.fusion == "gated_attention":
        return FusionGatedAttention(cfg)
    return None  # "none": pure protein vector


class RegionHead(nn.Module):
    """Per-region projection of region token means to region_dim, L2.

    One independent Linear per region; no dropout (keeps the training
    RNG stream identical to the anchor config). Role-specific instances
    live on RetrievalModel (region_p / region_b).
    """

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Linear(cfg.shared_dim, cfg.region_dim)
            for _ in REGION_BOUNDS)

    def forward(self, region_means: torch.Tensor) -> torch.Tensor:
        """[n, 5, shared_dim] -> [n, 5, region_dim], L2 per region."""
        outs = [F.normalize(head(region_means[:, i].float()), dim=-1)
                for i, head in enumerate(self.heads)]
        return torch.stack(outs, dim=1)


class RetrievalModel(nn.Module):
    """Dual CNNs + 3 projection heads + 2 role-specific fusions."""

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.cnn_p = DNACNN(cfg)
        self.cnn_b = DNACNN(cfg)
        self.proj_protein = Projection(cfg.protein_input_dim, cfg)
        self.proj_p = Projection(cfg.shared_dim, cfg)
        self.proj_b = Projection(cfg.shared_dim, cfg)
        self.fuse_p = make_fusion(cfg)   # query attP: protein + attB partner
        self.fuse_b = make_fusion(cfg)   # query attB: protein + attP partner
        # Region rerank branch, constructed AFTER all anchor modules so
        # toggling it does not shift existing modules' initialization.
        if cfg.region_rerank:
            self.region_p = RegionHead(cfg)
            self.region_b = RegionHead(cfg)
            # alpha zero-init: residual starts as an exact no-op.
            self.region_alpha = nn.Parameter(torch.zeros(()))
            self.region_w = nn.Parameter(torch.ones(len(REGION_BOUNDS)))
        else:
            self.region_p = self.region_b = None
            self.region_alpha = self.region_w = None

    def _cnn_chunked(self, cnn: DNACNN, x: torch.Tensor,
                     regions: bool = False):
        """Run a CNN over encoded DNA in chunks, gradients retained.

        regions=True also returns per-region token means [n, 5, dim],
        pooled inside each chunk (see DNACNN.forward_with_regions).
        """
        outs, region_outs = [], []
        for i in range(0, len(x), self.cfg.chunk_size):
            chunk = x[i:i + self.cfg.chunk_size]
            fn = cnn.forward_with_regions if regions else cnn
            if self.cfg.grad_checkpointing and torch.is_grad_enabled() \
                    and self.training:
                out = checkpoint(fn, chunk, use_reentrant=False)
            else:
                out = fn(chunk)
            if regions:
                outs.append(out[0])
                region_outs.append(out[1])
            else:
                outs.append(out)
        if not outs:
            pooled = x.new_zeros((0, self.cfg.shared_dim))
            if regions:
                return pooled, x.new_zeros(
                    (0, len(REGION_BOUNDS), self.cfg.shared_dim))
            return pooled
        if regions:
            return torch.cat(outs), torch.cat(region_outs)
        return torch.cat(outs)

    def _encode_role(self, cnn, proj, encoded, region_head=None):
        # Move input to the CNN's device (cuda:1 for attB under dual_gpu);
        # CUDA kernels on different devices run concurrently, sync on gather.
        dev = next(cnn.parameters()).device
        encoded = encoded.to(dev, non_blocking=True)
        if region_head is None:
            return proj(self._cnn_chunked(cnn, encoded))
        pooled, region_means = self._cnn_chunked(cnn, encoded, regions=True)
        return proj(pooled), region_head(region_means)

    def encode_queries(self, encoded: torch.Tensor):
        """Same query DNA through both encoders -> (qP, qB), each [n, dim].

        With region_rerank, also returns (qrP, qrB) region vectors
        [n, 5, region_dim] from the same CNN pass.
        """
        if self.region_p is None:
            q_p = self._encode_role(self.cnn_p, self.proj_p, encoded)
            q_b = self._encode_role(self.cnn_b, self.proj_b, encoded)
            return q_p, q_b.to(q_p.device)
        q_p, qr_p = self._encode_role(self.cnn_p, self.proj_p, encoded,
                                      self.region_p)
        q_b, qr_b = self._encode_role(self.cnn_b, self.proj_b, encoded,
                                      self.region_b)
        return q_p, q_b.to(q_p.device), qr_p, qr_b.to(q_p.device)

    def region_residual(self, q_regions: torch.Tensor,
                        p_regions: torch.Tensor) -> torch.Tensor:
        """alpha * sum_i w_i cos(q_i, p_i) for all query x entry pairs.

        q_regions [B, 5, d], p_regions [E, 5, d], both L2 per region.
        Returns [B, E]; computed as 5 small matmuls, never materializing
        a [B, E, 5, d] broadcast.
        """
        total = None
        for i in range(len(REGION_BOUNDS)):
            term = self.region_w[i] * (q_regions[:, i] @ p_regions[:, i].T)
            total = term if total is None else total + term
        return (self.region_alpha * total).float()

    def region_residual_pairs(self, q_regions: torch.Tensor,
                              p_regions: torch.Tensor) -> torch.Tensor:
        """Pairwise version for role-loss cells: [n, 5, d] x [n, 5, d] -> [n]."""
        cos = (q_regions * p_regions).sum(dim=-1)          # [n, 5]
        return (self.region_alpha * (cos * self.region_w).sum(dim=-1)).float()

    def encode_library(
        self, protein_emb: torch.Tensor, entry_enzyme: torch.Tensor,
        partner_attp_enc: torch.Tensor, partner_attb_enc: torch.Tensor,
        entry_attp_pos: torch.Tensor, entry_attb_pos: torch.Tensor,
        partner_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ):
        """Return (u_enzymes, E^P entries, E^B entries).

        E^P = protein fused with attB partner (for attP queries);
        E^B = protein fused with attP partner (for attB queries).
        Partner features are recomputed with gradients every call.

        With region_rerank, additionally returns (rp_entry, rb_entry,
        drop_mask): per-entry partner region vectors [E, 5, region_dim]
        for the attP / attB partner, and the partner-dropout row mask
        (all False when dropout is off) so dropped entries can receive
        zero region residual, symmetric with pure-protein fusion.
        """
        u_enz = self.proj_protein(protein_emb)
        u = u_enz[entry_enzyme]
        if self.fuse_p is None and self.fuse_b is None \
                and self.region_p is None:
            # fusion=none: pure protein entries; skip the partner CNN path
            # entirely (it is ~94% of step time and would get no gradient
            # from the library scores anyway).
            return u_enz, u, u
        if self.region_p is None:
            v_p = self._encode_role(self.cnn_p, self.proj_p, partner_attp_enc)
            v_b = self._encode_role(self.cnn_b, self.proj_b,
                                    partner_attb_enc).to(u.device)
            rp_entry = rb_entry = None
        else:
            v_p, rp = self._encode_role(self.cnn_p, self.proj_p,
                                        partner_attp_enc, self.region_p)
            v_b, rb = self._encode_role(self.cnn_b, self.proj_b,
                                        partner_attb_enc, self.region_b)
            v_b = v_b.to(u.device)
            rp_entry = rp[entry_attp_pos]
            rb_entry = rb.to(u.device)[entry_attb_pos]
        v_p_entry = v_p[entry_attp_pos]
        v_b_entry = v_b[entry_attb_pos]
        e_p = self.fuse_p(u, v_b_entry) if self.fuse_p is not None else u
        e_b = self.fuse_b(u, v_p_entry) if self.fuse_b is not None else u
        drop = torch.zeros(len(u), dtype=torch.bool, device=u.device)
        if partner_dropout > 0 and self.training:
            # Whole-row mask (user decision 2026-12-09): a row either fuses
            # both sides or uses the pure protein vector on both sides, so
            # the role 2x2 cells always carry symmetric partner information.
            drop = torch.rand(len(u), device=u.device,
                              generator=generator) < partner_dropout
            e_p = torch.where(drop[:, None], u, e_p)
            e_b = torch.where(drop[:, None], u, e_b)
        if self.region_p is None:
            return u_enz, e_p, e_b
        return u_enz, e_p, e_b, rp_entry, rb_entry, drop

    def module_groups(self) -> dict[str, list[nn.Parameter]]:
        """Parameter groups for gradient-norm logging."""
        groups: dict[str, list[nn.Parameter]] = {
            "cnn_p": list(self.cnn_p.parameters()),
            "cnn_b": list(self.cnn_b.parameters()),
            "proj": (list(self.proj_protein.parameters())
                     + list(self.proj_p.parameters())
                     + list(self.proj_b.parameters())),
            "fusion": [],
        }
        for fuse in (self.fuse_p, self.fuse_b):
            if fuse is not None:
                groups["fusion"] += list(fuse.parameters())
        if self.region_p is not None:
            groups["region"] = (list(self.region_p.parameters())
                                + list(self.region_b.parameters())
                                + [self.region_alpha, self.region_w])
        return groups
