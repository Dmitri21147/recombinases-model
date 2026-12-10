"""Benchmark one exact training step of the recombinase retrieval model.

Synthetic protein embeddings / positives / cluster labels; real DNA
sequences from final_table (train+val library). Measures step time and
peak GPU memory for query batch 256/512/1024/2048.

Env BENCH_SMOKE=1: tiny CPU run to verify end-to-end execution.
"""
import csv
import glob
import json
import math
import os
import statistics
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

SMOKE = os.environ.get("BENCH_SMOKE") == "1"
WIDTH = 256
TAU = 0.07
TAU_C = 0.1
CHUNK = 512 if SMOKE else 4096

BASE_FRAC = {
    "A": (1, 0, 0, 0), "C": (0, 1, 0, 0), "G": (0, 0, 1, 0),
    "T": (0, 0, 0, 1), "U": (0, 0, 0, 1),
    "R": (.5, 0, .5, 0), "Y": (0, .5, 0, .5), "S": (0, .5, .5, 0),
    "W": (.5, 0, 0, .5), "K": (0, 0, .5, .5), "M": (.5, .5, 0, 0),
    "B": (0, 1/3, 1/3, 1/3), "D": (1/3, 0, 1/3, 1/3),
    "H": (1/3, 1/3, 0, 1/3), "V": (1/3, 1/3, 1/3, 0),
    "N": (.25, .25, .25, .25),
}


_LUT = torch.full((256, 4), 0.25)
for _b, _v in BASE_FRAC.items():
    _LUT[ord(_b)] = torch.tensor(_v, dtype=torch.float32)


def encode(seqs):
    # vectorized: byte codes -> LUT lookup [n, 50, 4] -> [n, 6, 50]
    L = 50
    codes = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        b = s[:L].encode("ascii", "replace")
        codes[i, :len(b)] = torch.frombuffer(bytearray(b), dtype=torch.uint8).long()
    x = torch.zeros(len(seqs), 6, L)
    x[:, :4, :] = _LUT[codes].permute(0, 2, 1)
    pos = torch.arange(L, dtype=torch.float32)
    x[:, 4, :] = (pos - 24.5) / 24.5
    x[:, 5, :] = torch.exp(-((pos - 24.5) ** 2) / (2 * 10.0 ** 2))
    return x


class ResBlock(nn.Module):
    def __init__(self, ch, dilation, dropout=0.1):
        super().__init__()
        pad = 2 * dilation
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, 5, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.gelu(self.gn1(self.conv1(x))))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class DNACNN(nn.Module):
    def __init__(self, width=WIDTH, dropout=0.1):
        super().__init__()
        self.stem = nn.Conv1d(6, 128, 11, padding=5)
        self.stem_gn = nn.GroupNorm(8, 128)
        self.blocks = nn.ModuleList(
            ResBlock(128, d, dropout) for d in (1, 2, 4, 8))
        self.out = nn.Conv1d(128, width, 1)

    def forward(self, x):
        h = F.gelu(self.stem_gn(self.stem(x)))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).mean(dim=-1)  # mean pooling -> [n, width]


class Projection(nn.Module):
    def __init__(self, in_dim, width=WIDTH, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, 512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, width))

    def forward(self, x):
        return F.normalize(self.net(x.float()), dim=-1)


class Fusion(nn.Module):
    def __init__(self, width=WIDTH, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(4 * width), nn.Linear(4 * width, 512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, width))
        self.alpha = nn.Parameter(torch.tensor(-2.1972246))  # sigmoid=0.1

    def forward(self, u, v):
        terms = torch.cat((u, v, u * v, (u - v).abs()), dim=-1)
        delta = self.mlp(terms.float())
        return F.normalize(u + torch.sigmoid(self.alpha) * delta, dim=-1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_p = DNACNN()
        self.cnn_b = DNACNN()
        self.proj_protein = Projection(1280)
        self.proj_p = Projection(WIDTH)
        self.proj_b = Projection(WIDTH)
        self.fuse_p = Fusion()  # query attP: protein + attB partner
        self.fuse_b = Fusion()  # query attB: protein + attP partner


def load_data(device):
    paths = sorted(glob.glob("/kaggle/input/**/final_table.tsv*",
                             recursive=True))
    if not paths:
        paths = [os.path.expanduser(
            "~/workspace/recombinase-saprot/data/processed/final_table.tsv.gz")]
    path = paths[0]
    print("final_table:", path, flush=True)
    opener = open
    if path.endswith(".gz"):
        import gzip
        opener = gzip.open
    rows = []
    with opener(path, "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["split"] in ("train", "val"):
                rows.append(r)
    if SMOKE:
        rows = rows[:2000]
    enzymes = sorted({r["enzyme_id"] for r in rows})
    enz_idx = {e: i for i, e in enumerate(enzymes)}
    entry_enz = torch.tensor([enz_idx[r["enzyme_id"]] for r in rows],
                             dtype=torch.long)
    uniq_p = sorted({r["attP_seq_50"] for r in rows})
    uniq_b = sorted({r["attB_seq_50"] for r in rows})
    p_idx = {s: i for i, s in enumerate(uniq_p)}
    b_idx = {s: i for i, s in enumerate(uniq_b)}
    entry_p = torch.tensor([p_idx[r["attP_seq_50"]] for r in rows],
                           dtype=torch.long)
    entry_b = torch.tensor([b_idx[r["attB_seq_50"]] for r in rows],
                           dtype=torch.long)
    print(f"entries={len(rows)} enzymes={len(enzymes)} "
          f"unique attP={len(uniq_p)} unique attB={len(uniq_b)}",
          flush=True)
    return {
        "n_entries": len(rows), "n_enzymes": len(enzymes),
        "entry_enz": entry_enz.to(device),
        "entry_p": entry_p.to(device), "entry_b": entry_b.to(device),
        "x_p": encode(uniq_p).half().to(device),
        "x_b": encode(uniq_b).half().to(device),
    }


def cnn_chunked(cnn, x, use_ckpt=True):
    outs = []
    for i in range(0, len(x), CHUNK):
        chunk = x[i:i + CHUNK].float()
        if use_ckpt and torch.is_grad_enabled():
            outs.append(checkpoint(cnn, chunk, use_reentrant=False))
        else:
            outs.append(cnn(chunk))
    return torch.cat(outs)


def train_step(model, opt, scaler, data, prot_emb, batch, gen, device,
               use_ckpt=True):
    n_entries = data["n_entries"]
    amp = (torch.autocast("cuda", dtype=torch.float16)
           if device.type == "cuda" else nullcontext())
    with amp:
        # protein vectors: project unique enzymes, gather to entries
        u_enz = model.proj_protein(prot_emb)
        u = u_enz[data["entry_enz"]]
        # partner features recomputed with gradients, unique seqs chunked
        v_p = model.proj_p(cnn_chunked(model.cnn_p, data["x_p"], use_ckpt))
        v_b = model.proj_b(cnn_chunked(model.cnn_b, data["x_b"], use_ckpt))
        v_p_entry = v_p[data["entry_p"]]
        v_b_entry = v_b[data["entry_b"]]
        # fusion; partner dropout 0.2 per entry per role
        e_p = model.fuse_p(u, v_b_entry)
        e_b = model.fuse_b(u, v_p_entry)
        drop_p = torch.rand(n_entries, device=device, generator=gen) < 0.2
        drop_b = torch.rand(n_entries, device=device, generator=gen) < 0.2
        e_p = torch.where(drop_p[:, None], u, e_p)
        e_b = torch.where(drop_b[:, None], u, e_b)
        # synthetic queries: random partner seqs as query DNA, random role
        q_src_p = torch.randint(len(data["x_p"]), (batch,),
                                device=device, generator=gen)
        q_src_b = torch.randint(len(data["x_b"]), (batch,),
                                device=device, generator=gen)
        q_p = model.proj_p(model.cnn_p(data["x_p"][q_src_p].float()))
        q_b = model.proj_b(model.cnn_b(data["x_b"][q_src_b].float()))
        role = torch.randint(2, (batch,), device=device, generator=gen)
        # scores both roles
        s_p = (q_p @ e_p.T).float()
        s_b = (q_b @ e_b.T).float()
        s_correct = torch.where(role[:, None] == 0, s_p, s_b)
        # synthetic positives: 2 random entries per query
        pos = torch.randint(n_entries, (batch, 2), device=device,
                            generator=gen)
        pos_mask = torch.zeros_like(s_correct, dtype=torch.bool)
        pos_mask.scatter_(1, pos, True)
        neg = s_correct.masked_fill(pos_mask, float("-inf"))
        lse_neg = TAU * torch.logsumexp(neg / TAU, dim=1)
        pos_scores = s_correct.gather(1, pos)
        main_loss = F.softplus((lse_neg[:, None] - pos_scores) / TAU).mean()
        # role 2x2 on positive rows: [qP.Ep, qP.Eb, qB.Ep, qB.Eb]
        ep_pos = e_p[pos]  # [batch, 2, width]
        eb_pos = e_b[pos]
        four = torch.stack([
            (q_p[:, None] * ep_pos).sum(-1),
            (q_p[:, None] * eb_pos).sum(-1),
            (q_b[:, None] * ep_pos).sum(-1),
            (q_b[:, None] * eb_pos).sum(-1),
        ], dim=-1).float()  # [batch, 2, 4]
        # correct cell: role 0 (attP query) -> 0 ; role 1 -> 3
        target = torch.where(role == 0, 0, 3)
        role_loss = F.cross_entropy(
            (four / TAU).reshape(-1, 4),
            target.repeat_interleave(2))
        # uniformity: sample 1024 enzymes
        n_uni = min(1024, data["n_enzymes"])
        uni_idx = torch.randint(data["n_enzymes"], (n_uni,),
                                device=device, generator=gen)
        uu = u_enz[uni_idx]
        sq = torch.cdist(uu, uu) ** 2
        mask = ~torch.eye(n_uni, dtype=torch.bool, device=device)
        uni_loss = torch.log(torch.exp(-2 * sq[mask]).mean())
        # cluster SupCon: 256 clusters x 4 (synthetic labels)
        n_clu = min(1024, data["n_enzymes"])
        clu_idx = torch.randint(data["n_enzymes"], (n_clu,),
                                device=device, generator=gen)
        cu = u_enz[clu_idx]
        labels = (torch.arange(n_clu, device=device) // 4)
        labels = labels[torch.randperm(n_clu, device=device, generator=gen)]
        sim = (cu @ cu.T) / TAU_C
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        same = labels[:, None] == labels[None, :]
        self_mask = torch.eye(n_clu, dtype=torch.bool, device=device)
        exp_sim = torch.exp(sim).masked_fill(self_mask, 0)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
        pos_count = (same & ~self_mask).sum(dim=1).clamp_min(1)
        clu_loss = -((log_prob * (same & ~self_mask)).sum(dim=1)
                     / pos_count).mean()
        loss = main_loss + role_loss + uni_loss + clu_loss
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    return {k: float(v.detach()) for k, v in
            dict(main=main_loss, role=role_loss, uni=uni_loss,
                 clu=clu_loss, total=loss).items()}


def main():
    torch.manual_seed(42)
    device = torch.device("cpu" if SMOKE or not torch.cuda.is_available()
                          else "cuda")
    print("device:", device,
          torch.cuda.get_device_name(0) if device.type == "cuda" else "",
          flush=True)
    data = load_data(device)
    model = Model().to(device)
    prot_emb = torch.randn(data["n_enzymes"], 1280,
                           dtype=torch.float16, device=device) * 0.1
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    gen = torch.Generator(device=device).manual_seed(42)

    batches = [32] if SMOKE else [256, 512, 1024, 2048]
    warmup = 1 if SMOKE else 2
    measured = 2 if SMOKE else 5
    results = {}
    for batch in batches:
        for _ in range(warmup):
            losses = train_step(model, opt, scaler, data, prot_emb, batch, gen,
                                device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(measured):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            losses = train_step(model, opt, scaler, data, prot_emb, batch, gen,
                                device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        peak = (torch.cuda.max_memory_allocated() / 2**30
                if device.type == "cuda" else float("nan"))
        med = statistics.median(times)
        steps_epoch = math.ceil(50522 / batch)
        results[str(batch)] = {"median_step_s": med, "times_s": times,
                               "peak_mem_gib": peak,
                               "steps_per_epoch": steps_epoch,
                               "epoch_est_min": med * steps_epoch / 60,
                               "losses": losses}
        out_path = ("/kaggle/working/benchmark_results.json"
                    if os.path.isdir("/kaggle/working")
                    else "benchmark_results.json")
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)
        print("partial results written:", out_path, flush=True)
        print(f"batch={batch} median_step={med:.3f}s "
              f"times={[round(t, 3) for t in times]} "
              f"peak_mem={peak:.2f}GiB steps/epoch={steps_epoch} "
              f"epoch_est={med * steps_epoch / 60:.1f}min "
              f"losses={ {k: round(v, 3) for k, v in losses.items()} }",
              flush=True)

    if device.type == "cuda" and not SMOKE:
        # partner CNN share: forward+backward of partner path alone
        model.zero_grad(set_to_none=True)
        for trial in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                v_p = model.proj_p(cnn_chunked(model.cnn_p, data["x_p"]))
                v_b = model.proj_b(cnn_chunked(model.cnn_b, data["x_b"]))
                loss = v_p.float().pow(2).mean() + v_b.float().pow(2).mean()
            loss.backward()
            torch.cuda.synchronize()
            print(f"partner-only fwd+bwd trial{trial}: "
                  f"{time.perf_counter() - t0:.3f}s", flush=True)
            model.zero_grad(set_to_none=True)
    print("BENCHMARK DONE", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
