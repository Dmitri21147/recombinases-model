"""Extract pooled protein embeddings for recombinase enzymes.

Groups (env GROUP):
  saprot: SaProt 1.3B + ProstT5 3Di (saprot_input), exclude >1538 aa
  esm2:   ESM-2 650M AA only, exclude >1026 aa

Per enzyme, 8 pooled vectors (1280-dim fp16) from last hidden layer,
CLS/EOS excluded: full_mean, full_max, seg1/2/3_mean, seg1/2/3_max.
Segments from enzyme_domains.tsv; if any segment <20 aa, fall back to
fixed-proportion cuts (33.3%/57.3%) for that enzyme and record it.

Env SMOKE=1: CPU, download+load model, run 3 shortest proteins only.
fp16 inference on GPU (T4 has no native bf16). Length-descending dynamic
batching with batch_size x max_len^2 cap; OOM auto-halve retry.
Partial checkpoint npz overwritten every 5000 enzymes.
"""
import csv
import glob
import gzip
import json
import os
import time

import numpy as np

GROUP = os.environ.get("GROUP", "saprot")
SMOKE = os.environ.get("SMOKE") == "1"
CONFIG = {
    "saprot": dict(model="westlake-repl/SaProt_1.3B_AFDB_OMG_NCBI",
                   max_len=1538, out="saprot_embeddings.npz",
                   attn_cap=4_000_000, residue_cap=16384),
    "esm2": dict(model="facebook/esm2_t33_650M_UR50D",
                 max_len=1026, out="esm2_embeddings.npz",
                 attn_cap=8_000_000, residue_cap=32768),
}
POOL_KEYS = ["full_mean", "full_max", "seg1_mean", "seg2_mean", "seg3_mean",
             "seg1_max", "seg2_max", "seg3_max"]
OUTDIR = os.environ.get("OUTDIR", "/kaggle/working")


def find_file(pattern, local):
    hits = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    if hits:
        return hits[0]
    return os.path.expanduser(local)


def read_tsv(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_enzymes():
    table = find_file("final_table.tsv*",
                      "~/workspace/recombinase-saprot/data/processed/final_table.tsv.gz")
    domains = find_file("enzyme_domains.tsv",
                        "~/workspace/recombinase-saprot/data/processed/enzyme_domains.tsv")
    print("table:", table, "\ndomains:", domains, flush=True)
    enz = {}
    for r in read_tsv(table):
        enz[r["enzyme_id"]] = r["protein_seq"]
    dom = {r["enzyme_id"]: r for r in read_tsv(domains)}
    saprot_input = {}
    if GROUP == "saprot":
        p3 = find_file("enzyme_3di.tsv*",
                       "~/workspace/recombinase-saprot/data/processed/enzyme_3di.tsv.gz")
        print("3di:", p3, flush=True)
        for r in read_tsv(p3):
            saprot_input[r["enzyme_id"]] = r["saprot_input"]
    cfg = CONFIG[GROUP]
    kept, excluded = [], []
    for eid in sorted(enz):
        (kept if len(enz[eid]) <= cfg["max_len"] else excluded).append(eid)
    records = []
    n_fallback = 0
    for eid in kept:
        seq = enz[eid]
        L = len(seq)
        d = dom[eid]
        segs = [(int(d[f"seg{i}_start"]) - 1, int(d[f"seg{i}_end"]))
                for i in (1, 2, 3)]  # 0-based half-open
        fallback = min(b - a for a, b in segs) < 20
        if fallback:
            c1, c2 = round(0.333 * L), round(0.573 * L)
            segs = [(0, c1), (c1, c2), (c2, L)]
            n_fallback += 1
        records.append(dict(
            enzyme_id=eid, seq=seq, length=L, segs=segs, fallback=fallback,
            model_input=saprot_input[eid] if GROUP == "saprot" else seq))
    print(f"group={GROUP} kept={len(kept)} excluded={len(excluded)} "
          f"excluded_ids={excluded} seg_fallback={n_fallback}", flush=True)
    return records, excluded, n_fallback


def pool_all(hidden, records):
    """hidden: list of [L,1280] float32 arrays aligned with records."""
    out = {k: np.empty((len(records), hidden[0].shape[1]), dtype=np.float16)
           for k in POOL_KEYS}
    for i, (h, rec) in enumerate(zip(hidden, records)):
        assert h.shape[0] == rec["length"], (h.shape, rec["length"])
        out["full_mean"][i] = h.mean(0)
        out["full_max"][i] = h.max(0)
        for s, (a, b) in enumerate(rec["segs"], 1):
            out[f"seg{s}_mean"][i] = h[a:b].mean(0)
            out[f"seg{s}_max"][i] = h[a:b].max(0)
    return out


def make_batches(records, cfg):
    order = sorted(range(len(records)),
                   key=lambda i: -records[i]["length"])
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = records[i]["length"]
        new_max = max(cur_max, L)
        if cur and ((len(cur) + 1) * new_max ** 2 > cfg["attn_cap"]
                    or (len(cur) + 1) * new_max > cfg["residue_cap"]
                    or len(cur) >= 64):
            batches.append(cur)
            cur, cur_max = [], 0
            new_max = L
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer
    cfg = CONFIG[GROUP]
    t_start = time.time()
    records, excluded, n_fallback = load_enzymes()
    if SMOKE:
        records = sorted(records, key=lambda r: r["length"])[:3]
        x_rec = [r for r in records if "X" in r["seq"]]
        if not x_rec:  # include an X-containing enzyme (tokenizer edge case)
            all_recs, _, _ = load_enzymes()
            x_rec = [r for r in all_recs if "X" in r["seq"]][:1]
            records = records + x_rec
        print("SMOKE records:", [(r["enzyme_id"], r["length"])
                                 for r in records], flush=True)
    device = "cuda" if (torch.cuda.is_available() and not SMOKE) else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("device:", device, "dtype:", dtype, "model:", cfg["model"],
          flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModel.from_pretrained(cfg["model"], torch_dtype=dtype)
    model = model.to(device).eval()
    print(f"model loaded in {time.time() - t_start:.0f}s "
          f"params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B",
          flush=True)

    n = len(records)
    dim = model.config.hidden_size
    arrays = {k: np.zeros((n, dim), dtype=np.float16) for k in POOL_KEYS}
    done = np.zeros(n, dtype=bool)
    batches = [[i] for i in range(n)] if SMOKE else make_batches(records, cfg)
    print(f"batches={len(batches)} max_batch={max(len(b) for b in batches)}",
          flush=True)
    out_path = os.path.join(OUTDIR, cfg["out"])
    ckpt_path = os.path.join(OUTDIR, cfg["out"].replace(".npz", "_partial.npz"))

    def save(path):
        np.savez(path,
                 enzyme_id=np.array([r["enzyme_id"] for r in records]),
                 protein_length=np.array([r["length"] for r in records]),
                 seg_fallback=np.array([r["fallback"] for r in records]),
                 done=done, **arrays)

    vocab = tok.get_vocab()
    unk_id = tok.unk_token_id

    def encode_batch(idxs):
        if GROUP != "saprot":
            seqs = [records[i]["model_input"] for i in idxs]
            return tok(seqs, return_tensors="pt", padding=True).to(device)
        # Manual pair encoding: HF tokenizer merges unknown AA-3Di pairs
        # (e.g. X residues), breaking residue alignment. Map each pair
        # to vocab id, unknown pair -> unk, one token per residue.
        rows = []
        for i in idxs:
            s = records[i]["model_input"]
            pairs = [s[j:j + 2] for j in range(0, len(s), 2)]
            assert len(pairs) == records[i]["length"]
            rows.append([tok.cls_token_id]
                        + [vocab.get(p, unk_id) for p in pairs]
                        + [tok.eos_token_id])
        maxlen = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), maxlen), tok.pad_token_id,
                               dtype=torch.long)
        attn = torch.zeros((len(rows), maxlen), dtype=torch.long)
        for j, r in enumerate(rows):
            input_ids[j, :len(r)] = torch.tensor(r)
            attn[j, :len(r)] = 1
        return {"input_ids": input_ids.to(device),
                "attention_mask": attn.to(device)}

    def run_batch(idxs):
        enc = encode_batch(idxs)
        with torch.no_grad():
            h = model(**enc).last_hidden_state.float().cpu().numpy()
        hidden = []
        for j, i in enumerate(idxs):
            L = records[i]["length"]
            ntok = int(enc["attention_mask"][j].sum())
            assert ntok == L + 2, (records[i]["enzyme_id"], ntok, L)
            hidden.append(h[j, 1:L + 1])
        pooled = pool_all(hidden, [records[i] for i in idxs])
        for k in POOL_KEYS:
            arrays[k][idxs] = pooled[k]
        done[idxs] = True

    n_done, last_ckpt = 0, 0
    for bi, idxs in enumerate(batches):
        cur = idxs
        while True:
            try:
                run_batch(cur)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(cur) == 1:
                    raise
                half = len(cur) // 2
                print(f"OOM batch {bi} size {len(cur)} -> halve", flush=True)
                run_batch(cur[:half])
                cur = cur[half:]
        n_done += len(idxs)
        if n_done - last_ckpt >= 5000 and not SMOKE:
            save(ckpt_path)
            last_ckpt = n_done
        if bi % 50 == 0 or n_done == n:
            el = time.time() - t_start
            eta = el / max(n_done, 1) * (n - n_done)
            print(f"progress {n_done}/{n} elapsed={el:.0f}s eta={eta:.0f}s",
                  flush=True)

    assert done.all()
    # validation
    stats = {}
    for k in POOL_KEYS:
        a = arrays[k].astype(np.float32)
        assert np.isfinite(a).all(), k
        norms = np.linalg.norm(a, axis=1)
        stats[k] = dict(norm_mean=float(norms.mean()),
                        norm_min=float(norms.min()),
                        norm_max=float(norms.max()))
    rng = np.random.default_rng(42)
    idx = rng.choice(n, size=min(2000, n), replace=False)
    x = arrays["full_mean"][idx].astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cos = (x @ x.T)[np.triu_indices(len(idx), 1)]
    stats["full_mean_pairwise_cosine"] = dict(
        mean=float(cos.mean()), std=float(cos.std()),
        p5=float(np.percentile(cos, 5)), p50=float(np.percentile(cos, 50)),
        p95=float(np.percentile(cos, 95)))
    meta = dict(group=GROUP, model=cfg["model"], n_kept=n,
                n_excluded=len(excluded), excluded_ids=excluded,
                max_len=cfg["max_len"], seg_fallback_count=n_fallback,
                runtime_s=time.time() - t_start, stats=stats)
    print(json.dumps(meta, indent=2), flush=True)
    save(out_path)
    with open(os.path.join(OUTDIR, f"{GROUP}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print("saved", out_path, os.path.getsize(out_path), "bytes", flush=True)
    print("SMOKE OK" if SMOKE else "EXTRACT DONE", flush=True)


if __name__ == "__main__":
    main()
