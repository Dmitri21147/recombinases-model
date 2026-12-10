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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem_gn(self.stem(x.float())))
        for blk in self.blocks:
            h = blk(h)
        h = self.out(h)                              # [n, dim, 50]
        if self.pooling == "mean":
            return h.mean(dim=-1)
        if self.pooling == "max":
            return h.amax(dim=-1)
        weights = self.attn(h.transpose(1, 2)).softmax(dim=1)   # [n, 50, 1]
        return (h.transpose(1, 2) * weights).sum(dim=1)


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

    def _cnn_chunked(self, cnn: DNACNN, x: torch.Tensor) -> torch.Tensor:
        """Run a CNN over encoded DNA in chunks, gradients retained."""
        outs = []
        for i in range(0, len(x), self.cfg.chunk_size):
            chunk = x[i:i + self.cfg.chunk_size]
            if self.cfg.grad_checkpointing and torch.is_grad_enabled() \
                    and self.training:
                outs.append(checkpoint(cnn, chunk, use_reentrant=False))
            else:
                outs.append(cnn(chunk))
        return torch.cat(outs) if outs else x.new_zeros((0, self.cfg.shared_dim))

    def encode_queries(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Same query DNA through both encoders -> (qP, qB), each [n, dim]."""
        q_p = self.proj_p(self._cnn_chunked(self.cnn_p, encoded))
        q_b = self.proj_b(self._cnn_chunked(self.cnn_b, encoded))
        return q_p, q_b

    def encode_library(
        self, protein_emb: torch.Tensor, entry_enzyme: torch.Tensor,
        partner_attp_enc: torch.Tensor, partner_attb_enc: torch.Tensor,
        entry_attp_pos: torch.Tensor, entry_attb_pos: torch.Tensor,
        partner_dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (u_enzymes, E^P entries, E^B entries).

        E^P = protein fused with attB partner (for attP queries);
        E^B = protein fused with attP partner (for attB queries).
        Partner features are recomputed with gradients every call.
        """
        u_enz = self.proj_protein(protein_emb)
        u = u_enz[entry_enzyme]
        if self.fuse_p is None and self.fuse_b is None:
            # fusion=none: pure protein entries; skip the partner CNN path
            # entirely (it is ~94% of step time and would get no gradient
            # from the library scores anyway).
            return u_enz, u, u
        v_p = self.proj_p(self._cnn_chunked(self.cnn_p, partner_attp_enc))
        v_b = self.proj_b(self._cnn_chunked(self.cnn_b, partner_attb_enc))
        v_p_entry = v_p[entry_attp_pos]
        v_b_entry = v_b[entry_attb_pos]
        e_p = self.fuse_p(u, v_b_entry) if self.fuse_p is not None else u
        e_b = self.fuse_b(u, v_p_entry) if self.fuse_b is not None else u
        if partner_dropout > 0 and self.training:
            # Whole-row mask (user decision 2026-12-09): a row either fuses
            # both sides or uses the pure protein vector on both sides, so
            # the role 2x2 cells always carry symmetric partner information.
            n = len(u)
            drop = torch.rand(n, device=u.device,
                              generator=generator) < partner_dropout
            e_p = torch.where(drop[:, None], u, e_p)
            e_b = torch.where(drop[:, None], u, e_b)
        return u_enz, e_p, e_b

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
        return groups
