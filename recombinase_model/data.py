"""Data loading and dataset construction.

Semantics (design summary 2026-12-09):
- Candidate library = train+val entries (one entry per final_table row),
  restricted to enzymes present in the protein embedding file (overlong
  proteins were excluded at extraction time, per protein group).
- Query instance = (DNA sequence, role). The same DNA in both roles is two
  instances. Train queries cover all unique train DNA+role instances/epoch.
- Positive entries for a query = library entries whose enzyme is a positive
  enzyme for that query. Train positives come only from train relations;
  val entries are negatives unless their enzyme is positive (positive wins).
  Val/test positives come from val/test relations respectively.
- Shortcut masking: an entry whose partner sequence exactly equals the
  query sequence is masked (main loss and the matching role-2x2 cell).
"""
from __future__ import annotations

import csv
import glob
import gzip
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import TrainConfig

# IUPAC fractional encoding; U treated as T (never occurs in this data).
BASE_FRAC = {
    "A": (1, 0, 0, 0), "C": (0, 1, 0, 0), "G": (0, 0, 1, 0),
    "T": (0, 0, 0, 1), "U": (0, 0, 0, 1),
    "R": (.5, 0, .5, 0), "Y": (0, .5, 0, .5), "S": (0, .5, .5, 0),
    "W": (.5, 0, 0, .5), "K": (0, 0, .5, .5), "M": (.5, .5, 0, 0),
    "B": (0, 1 / 3, 1 / 3, 1 / 3), "D": (1 / 3, 0, 1 / 3, 1 / 3),
    "H": (1 / 3, 1 / 3, 0, 1 / 3), "V": (1 / 3, 1 / 3, 1 / 3, 0),
    "N": (.25, .25, .25, .25),
}
ROLE_P, ROLE_B = 0, 1  # query hypothesised attP / attB


def encode_dna(seqs: list[str], distance_channels: bool = True,
               sigma: float = 10.0) -> torch.Tensor:
    """Vectorised encoding -> float16 tensor [n, C, 50], C = 6 or 4."""
    n, length = len(seqs), 50
    lut = np.full((256, 4), 0.25, dtype=np.float32)
    for base, frac in BASE_FRAC.items():
        lut[ord(base)] = frac
        lut[ord(base.lower())] = frac
    raw = np.frombuffer("".join(s[:length].ljust(length, "N") for s in seqs)
                        .encode("ascii", "replace"), dtype=np.uint8)
    x = lut[raw.reshape(n, length)]                     # [n, 50, 4]
    x = np.transpose(x, (0, 2, 1))                      # [n, 4, 50]
    if distance_channels:
        pos = np.arange(length, dtype=np.float32)
        signed = (pos - 24.5) / 24.5
        gauss = np.exp(-((pos - 24.5) ** 2) / (2 * sigma ** 2))
        extra = np.stack([np.broadcast_to(signed, (n, length)),
                          np.broadcast_to(gauss, (n, length))], axis=1)
        x = np.concatenate([x, extra], axis=1)
    return torch.from_numpy(np.ascontiguousarray(x)).half()


def _open_text(path: str):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def read_final_table(path: str) -> list[dict]:
    with _open_text(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_clusters(path: str) -> dict[str, str]:
    """enzyme_id -> cluster id (MMseqs2 50% identity)."""
    out = {}
    with _open_text(path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            out[row["enzyme_id"]] = row["cluster_0.5"]
    return out


def nearest_identity(query_seqs: list[str], ref_seqs: list[str],
                     exclude_identical: bool = False) -> np.ndarray:
    """Max aligned identity of each query to reference seqs (50 bp).

    One-hot matmul (BLAS): exact for ACGT; ambiguous/N positions match
    nothing. With exclude_identical, a query present verbatim in the
    reference gets its nearest *other* sequence (curriculum difficulty
    must not be trivially 1.0 for every train query).
    """
    ref = sorted(set(ref_seqs))
    if not query_seqs:
        return np.zeros(0, dtype=np.float32)
    if not ref:
        return np.zeros(len(query_seqs), dtype=np.float32)
    base_idx = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}

    def onehot(seqs):
        arr = np.frombuffer("".join(s[:50].ljust(50, "N") for s in seqs)
                            .encode("ascii", "replace"),
                            dtype=np.uint8).reshape(len(seqs), 50)
        out = np.zeros((len(seqs), 200), dtype=np.float32)
        for base, bi in base_idx.items():
            mask = arr == ord(base)
            rows, cols = np.nonzero(mask)
            out[rows, cols * 4 + bi] = 1.0
        return out

    ref_oh = onehot(ref)
    ref_set = set(ref)
    out = np.zeros(len(query_seqs), dtype=np.float32)
    for i in range(0, len(query_seqs), 512):
        chunk = query_seqs[i:i + 512]
        sim = onehot(chunk) @ ref_oh.T / 50.0
        if exclude_identical:
            for r, s in enumerate(chunk):
                if s in ref_set:
                    sim[r, sim[r] >= 0.999] = -1.0
        out[i:i + len(chunk)] = sim.max(axis=1)
    return np.clip(out, 0.0, 1.0)


def load_embeddings(path: str, pooling: str) -> tuple[list[str], torch.Tensor]:
    """Return (enzyme_ids, fp16 tensor [n_enzymes, input_dim])."""
    z = np.load(path)
    enzyme_ids = [str(e) for e in z["enzyme_id"]]
    if pooling == "full_mean":
        arr = z["full_mean"]
    elif pooling == "full_max":
        arr = z["full_max"]
    elif pooling == "seg_mean_concat":
        arr = np.concatenate([z["seg1_mean"], z["seg2_mean"], z["seg3_mean"]], axis=1)
    elif pooling == "seg_max_concat":
        arr = np.concatenate([z["seg1_max"], z["seg2_max"], z["seg3_max"]], axis=1)
    else:
        raise ValueError(pooling)
    return enzyme_ids, torch.from_numpy(np.ascontiguousarray(arr)).half()


def discover_path(explicit: str, patterns: list[str], what: str) -> str:
    if explicit:
        if not os.path.exists(explicit):
            raise FileNotFoundError(f"{what}: {explicit} does not exist")
        return explicit
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{what}: not found; tried {patterns}")


@dataclass
class QuerySet:
    """Query instances for one split, with precomputed positive/masked entries."""
    seq_idx: torch.Tensor          # [n] index into global unique DNA list
    role: torch.Tensor             # [n] ROLE_P / ROLE_B
    seqs: list[str]
    pos_entries: list[list[int]]   # library entry indices (enzyme-positive)
    masked_entries: list[list[int]]  # correct-role entries with partner == query
    sources: list[str]             # primary source category per query
    pos_enzymes: list[list[int]]   # embedding-enzyme indices of positives
    # Diagnosis/curriculum metadata (2026-12-10), filled by build_dataset:
    nearest_identity: np.ndarray = None   # max identity to train DNA, same role
    enzyme_visible: np.ndarray = None     # any positive enzyme has train entry
    cluster_size: np.ndarray = None       # max pos-enzyme cluster size (global)

    def __len__(self) -> int:
        return len(self.seqs)


@dataclass
class DataBundle:
    cfg: TrainConfig
    enzyme_ids: list[str]                 # embedding order
    protein_emb: torch.Tensor             # [n_enzymes, input_dim] fp16 (CPU)
    encoded_dna: torch.Tensor             # [n_unique_dna, C, 50] fp16 (CPU)
    # library entries (train+val rows with embedding present)
    entry_enzyme: torch.Tensor            # [n_entries] enzyme index
    entry_attp_idx: torch.Tensor          # [n_entries] unique-DNA idx of attP
    entry_attb_idx: torch.Tensor          # [n_entries] unique-DNA idx of attB
    entry_source: list[str]
    entry_split: list[str]
    partner_attp_uniq: torch.Tensor       # unique attP DNA idx among entries
    partner_attb_uniq: torch.Tensor       # unique attB DNA idx among entries
    entry_attp_pos: torch.Tensor          # entry -> position in partner_attp_uniq
    entry_attb_pos: torch.Tensor
    queries: dict[str, QuerySet]          # train / val / test
    cluster_of_enzyme: list[str]          # per embedding enzyme ("" if unknown)
    split_enzymes: dict[str, list[int]]   # enzyme indices seen per split
    stats: dict = field(default_factory=dict)

    @property
    def n_entries(self) -> int:
        return len(self.entry_source)

    @property
    def n_enzymes(self) -> int:
        return len(self.enzyme_ids)


_SOURCE_PRIORITY = ("experimental", "LSR_characterized", "LSR_predicted",
                    "PASTE_predicted")


def _source_category(sources: set[str]) -> str:
    for cat in _SOURCE_PRIORITY:
        if any(s.startswith(cat) for s in sources):
            return cat
    return sorted(sources)[0] if sources else "unknown"


def build_dataset(rows: list[dict], enzyme_ids: list[str],
                  protein_emb: torch.Tensor, clusters: dict[str, str],
                  cfg: TrainConfig) -> DataBundle:
    """Build library + query sets from final_table rows. Pure / testable."""
    enz_idx = {e: i for i, e in enumerate(enzyme_ids)}

    # Global unique DNA sequences (attP + attB pooled; identity by string).
    uniq_dna: dict[str, int] = {}
    for r in rows:
        for key in ("attP_seq_50", "attB_seq_50"):
            if r[key] not in uniq_dna:
                uniq_dna[r[key]] = len(uniq_dna)
    dna_list = [None] * len(uniq_dna)
    for seq, i in uniq_dna.items():
        dna_list[i] = seq

    # Library: train+val rows whose enzyme has an embedding.
    lib_rows = [r for r in rows if r["split"] in ("train", "val")
                and r["enzyme_id"] in enz_idx]
    entry_enzyme = torch.tensor([enz_idx[r["enzyme_id"]] for r in lib_rows],
                                dtype=torch.long)
    entry_attp = torch.tensor([uniq_dna[r["attP_seq_50"]] for r in lib_rows],
                              dtype=torch.long)
    entry_attb = torch.tensor([uniq_dna[r["attB_seq_50"]] for r in lib_rows],
                              dtype=torch.long)
    entries_by_enzyme: dict[int, list[int]] = defaultdict(list)
    for i, e in enumerate(entry_enzyme.tolist()):
        entries_by_enzyme[e].append(i)
    # Entries whose attP / attB partner equals a given DNA (shortcut masking).
    entries_by_attp: dict[int, list[int]] = defaultdict(list)
    entries_by_attb: dict[int, list[int]] = defaultdict(list)
    for i in range(len(lib_rows)):
        entries_by_attp[int(entry_attp[i])].append(i)
        entries_by_attb[int(entry_attb[i])].append(i)

    def partner_positions(entry_idx: torch.Tensor):
        uniq, pos = torch.unique(entry_idx, return_inverse=True)
        return uniq, pos

    partner_attp_uniq, entry_attp_pos = partner_positions(entry_attp)
    partner_attb_uniq, entry_attb_pos = partner_positions(entry_attb)

    # Query instances per split: (seq, role) -> positive enzymes + sources.
    queries: dict[str, QuerySet] = {}
    stats: dict = {"library_entries": len(lib_rows)}
    for split in ("train", "val", "test"):
        agg: dict[tuple[str, int], dict] = {}
        for r in rows:
            if r["split"] != split:
                continue
            for role, key in ((ROLE_P, "attP_seq_50"), (ROLE_B, "attB_seq_50")):
                slot = agg.setdefault((r[key], role),
                                      {"enzymes": set(), "sources": set()})
                if r["enzyme_id"] in enz_idx:
                    slot["enzymes"].add(enz_idx[r["enzyme_id"]])
                slot["sources"].update(s for s in r["source"].split(";") if s)
        seqs, roles, pos_entries, masked, sources, pos_enz = [], [], [], [], [], []
        dropped = 0
        for (seq, role), slot in sorted(agg.items()):
            entries = sorted({e for enz in slot["enzymes"]
                              for e in entries_by_enzyme.get(enz, [])})
            if split == "train" and not entries:
                dropped += 1      # positive enzyme excluded (overlong): no signal
                continue
            # Correct-role library: query attP -> entries fused with attB
            # partner; mask those whose attB partner == query (and vice versa).
            mask_map = entries_by_attb if role == ROLE_P else entries_by_attp
            seqs.append(seq)
            roles.append(role)
            pos_entries.append(entries)
            masked.append(sorted(mask_map.get(uniq_dna[seq], [])))
            sources.append(_source_category(slot["sources"]))
            pos_enz.append(sorted(slot["enzymes"]))
        queries[split] = QuerySet(
            seq_idx=torch.tensor([uniq_dna[s] for s in seqs], dtype=torch.long),
            role=torch.tensor(roles, dtype=torch.long), seqs=seqs,
            pos_entries=pos_entries, masked_entries=masked, sources=sources,
            pos_enzymes=pos_enz)
        stats[f"{split}_queries"] = len(seqs)
        stats[f"{split}_queries_dropped_no_positive"] = dropped
        if split in ("val", "test"):
            covered = sum(1 for e in pos_entries if e)
            stats[f"{split}_positive_in_library_frac"] = (
                covered / len(seqs) if seqs else 0.0)

    # Per-query diagnosis/curriculum metadata.
    train_ref = {ROLE_P: [r["attP_seq_50"] for r in rows
                          if r["split"] == "train"],
                 ROLE_B: [r["attB_seq_50"] for r in rows
                          if r["split"] == "train"]}
    train_entry_enzymes = {int(e) for e, r in zip(
        entry_enzyme.tolist(), lib_rows) if r["split"] == "train"}
    from collections import Counter as _Counter
    cluster_sizes = _Counter(clusters.get(e, "") for e in enzyme_ids)
    for split, qs in queries.items():
        ident = np.zeros(len(qs), dtype=np.float32)
        for role in (ROLE_P, ROLE_B):
            idx = [i for i, r in enumerate(qs.role.tolist()) if r == role]
            if idx:
                ident[idx] = nearest_identity(
                    [qs.seqs[i] for i in idx], train_ref[role],
                    exclude_identical=(split == "train"))
        qs.nearest_identity = ident
        qs.enzyme_visible = np.array(
            [any(e in train_entry_enzymes for e in pos)
             for pos in qs.pos_enzymes], dtype=bool)
        qs.cluster_size = np.array(
            [max((cluster_sizes[clusters.get(enzyme_ids[e], "")]
                  for e in pos), default=0) for pos in qs.pos_enzymes],
            dtype=np.int64)
    stats["train_library_entries"] = sum(
        1 for r in lib_rows if r["split"] == "train")

    split_enzymes = {
        split: sorted({enz_idx[r["enzyme_id"]] for r in rows
                       if r["split"] == split and r["enzyme_id"] in enz_idx})
        for split in ("train", "val", "test")}

    return DataBundle(
        cfg=cfg, enzyme_ids=enzyme_ids, protein_emb=protein_emb,
        encoded_dna=encode_dna(dna_list, cfg.distance_channels,
                               cfg.distance_sigma),
        entry_enzyme=entry_enzyme, entry_attp_idx=entry_attp,
        entry_attb_idx=entry_attb,
        entry_source=[r["source"] for r in lib_rows],
        entry_split=[r["split"] for r in lib_rows],
        partner_attp_uniq=partner_attp_uniq, partner_attb_uniq=partner_attb_uniq,
        entry_attp_pos=entry_attp_pos, entry_attb_pos=entry_attb_pos,
        queries=queries,
        cluster_of_enzyme=[clusters.get(e, "") for e in enzyme_ids],
        split_enzymes=split_enzymes, stats=stats)


def load_dataset(cfg: TrainConfig) -> DataBundle:
    """Resolve paths (explicit / Kaggle / local) and build the bundle."""
    table = discover_path(cfg.final_table_path, [
        "/kaggle/input/**/final_table.tsv*",
        "data/final_table.tsv.gz",
        os.path.expanduser(
            "~/workspace/recombinase-saprot/data/processed/final_table.tsv.gz"),
    ], "final_table")
    emb = discover_path(cfg.embeddings_path, [
        f"/kaggle/input/**/{cfg.protein_group}_embeddings.npz",
        f"data/{cfg.protein_group}_embeddings.npz",
        os.path.expanduser(
            f"~/workspace/recombinase-saprot/data/processed/"
            f"{cfg.protein_group}_embeddings.npz"),
    ], "embeddings")
    clu = discover_path(cfg.clusters_path, [
        "/kaggle/input/**/enzyme_clusters_0.5.tsv",
        "data/enzyme_clusters_0.5.tsv",
    ], "clusters")
    print(f"[data] final_table={table}\n[data] embeddings={emb}\n"
          f"[data] clusters={clu}", flush=True)
    enzyme_ids, protein_emb = load_embeddings(emb, cfg.protein_pooling)
    bundle = build_dataset(read_final_table(table), enzyme_ids, protein_emb,
                           read_clusters(clu), cfg)
    print(f"[data] stats={bundle.stats}", flush=True)
    return bundle
