#!/usr/bin/env python3
"""Predict Foldseek 3Di sequences for all unique recombinase enzymes with ProstT5.

Method (encoder-only, no autoregressive decoder):
  Rostlab/ProstT5_fp16 encoder + official two-layer CNN prediction head
  (mheinzinger/ProstT5 repo, cnn_chkpnt/model.pt, "CNN weights for translating
  from AA to 3Di ... using only the ProstT5-encoder"). This is the same
  approach phold/pholdlib uses.

Input format per ProstT5: "<AA2fold>" prefix, space-separated uppercase AA,
rare/ambiguous AA (U/Z/O/B) replaced by X.

Output: enzyme_3di.tsv.gz with enzyme_id, protein_length, aa_seq,
threedi_seq (lowercase, same length as aa_seq), saprot_input (interleaved
AA uppercase + 3Di lowercase, e.g. MdKv...), mean_prob (mean per-residue
softmax probability of the predicted 3Di state, 0-1).
"""
import csv
import glob
import gzip
import json
import os
import re
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import T5EncoderModel, T5Tokenizer

CNN_URL = ("https://raw.githubusercontent.com/mheinzinger/ProstT5/"
           "3f6c0666ac61d1025ce9473e34d3f67fc893a589/cnn_chkpnt/model.pt")
CNN_EXPECTED_BYTES = 3749041
MODEL_NAME = "Rostlab/ProstT5_fp16"
SS_MAPPING = {0: "a", 1: "c", 2: "d", 3: "e", 4: "f", 5: "g", 6: "h",
              7: "i", 8: "k", 9: "l", 10: "m", 11: "n", 12: "p", 13: "q",
              14: "r", 15: "s", 16: "t", 17: "v", 18: "w", 19: "y"}
MAX_RESIDUES = 20000  # per batch, sequences sorted by length descending
MAX_ATTN = 4_000_000  # cap on batch_size * max_len^2 (attention memory)


class CNN(nn.Module):
    """Two-layer Conv2d head: (B, L, 1024) embeddings -> (B, 20, L) logits."""

    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(1024, 32, kernel_size=(7, 1), padding=(3, 0)),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Conv2d(32, 20, kernel_size=(7, 1), padding=(3, 0)),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1).unsqueeze(dim=-1)
        return self.classifier(x).squeeze(dim=-1)


def find_final_table():
    hits = sorted(glob.glob("/kaggle/input/**/final_table.tsv*", recursive=True))
    if not hits:
        raise FileNotFoundError("final_table.tsv* not found under /kaggle/input")
    print("final table:", hits[0], flush=True)
    return hits[0]


def load_enzymes(path):
    opener = gzip.open if path.endswith(".gz") else open
    enzymes = {}
    with opener(path, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            enzymes[row["enzyme_id"]] = row["protein_seq"].strip().upper()
    print(f"unique enzymes: {len(enzymes)}", flush=True)
    return enzymes


def download_cnn(path="cnn_model.pt"):
    if not os.path.exists(path):
        print("downloading CNN head from", CNN_URL, flush=True)
        urllib.request.urlretrieve(CNN_URL, path)
    size = os.path.getsize(path)
    print(f"CNN checkpoint bytes: {size} (expected {CNN_EXPECTED_BYTES})", flush=True)
    assert size == CNN_EXPECTED_BYTES, "CNN checkpoint size mismatch"
    return path


def predict_batch(model, vocab, predictor, device, batch):
    """batch: list of (enzyme_id, clean_seq). Returns {id: (threedi, mean_prob)}."""
    seqs = ["<AA2fold> " + " ".join(list(s)) for _, s in batch]
    enc = vocab(seqs, add_special_tokens=True, padding="longest",
                truncation=False, return_tensors="pt").to(device)
    with torch.no_grad():
        hidden = model(enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
        mask = enc.attention_mask.clone()
        for i, (_, s) in enumerate(batch):
            mask[i, len(s) + 1] = 0  # EOS after prefix + residues
        emb = hidden * mask.unsqueeze(dim=-1)
        emb = emb[:, 1:]  # drop <AA2fold> prefix position
        logits = predictor(emb.float())
        probs, pred = torch.max(F.softmax(logits, dim=1), dim=1)
    probs = probs.cpu().numpy()
    pred = pred.cpu().numpy()
    out = {}
    for i, (eid, s) in enumerate(batch):
        L = len(s)
        threedi = "".join(SS_MAPPING[int(c)] for c in pred[i, :L])
        out[eid] = (threedi, float(np.mean(probs[i, :L])))
    return out


def predict_all(model, vocab, predictor, device, items):
    """items sorted by length descending; batch by total residues, OOM-safe."""
    results = {}
    batch, batch_res = [], 0
    t0 = time.time()

    def flush(batch):
        if not batch:
            return
        try:
            results.update(predict_batch(model, vocab, predictor, device, batch))
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            mid = len(batch) // 2
            print(f"OOM, splitting batch {len(batch)} -> {mid}+{len(batch)-mid}", flush=True)
            flush(batch[:mid])
            flush(batch[mid:])

    for eid, seq in items:
        max_len = len(batch[0][1]) if batch else len(seq)
        if batch and (batch_res + len(seq) > MAX_RESIDUES
                      or (len(batch) + 1) * max_len ** 2 > MAX_ATTN):
            flush(batch)
            batch, batch_res = [], 0
            if len(results) % 2000 < 200:
                print(f"{len(results)}/{len(items)} done, {time.time()-t0:.0f}s", flush=True)
        batch.append((eid, seq))
        batch_res += len(seq)
    flush(batch)
    print(f"predicted {len(results)} in {time.time()-t0:.0f}s", flush=True)
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device,
          torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    enzymes = load_enzymes(find_final_table())

    cnn_path = download_cnn()
    print("loading", MODEL_NAME, flush=True)
    model = T5EncoderModel.from_pretrained(MODEL_NAME).to(device).eval()
    if device.type == "cuda":
        model = model.half()
    vocab = T5Tokenizer.from_pretrained(MODEL_NAME, do_lower_case=False, use_fast=False)
    predictor = CNN()
    state = torch.load(cnn_path, map_location=device)
    predictor.load_state_dict(state["state_dict"] if isinstance(state, dict)
                              and "state_dict" in state else state)
    predictor = predictor.eval().to(device)

    clean = {eid: re.sub(r"[UZOB]", "X", seq) for eid, seq in enzymes.items()}
    items = sorted(clean.items(), key=lambda kv: -len(kv[1]))
    print("longest:", len(items[0][1]), "shortest:", len(items[-1][1]),
          "total residues:", sum(len(s) for _, s in items), flush=True)
    results = predict_all(model, vocab, predictor, device, items)

    # ---- validation + write ----
    alphabet = set(SS_MAPPING.values())
    n_len_mismatch = n_bad_alpha = 0
    probs = []
    out_path = "/kaggle/working/enzyme_3di.tsv.gz"
    with gzip.open(out_path, "wt") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["enzyme_id", "protein_length", "aa_seq", "threedi_seq",
                    "saprot_input", "mean_prob"])
        for eid in sorted(enzymes):
            aa = enzymes[eid]
            threedi, mean_prob = results[eid]
            if len(threedi) != len(aa):
                n_len_mismatch += 1
            if not set(threedi) <= alphabet:
                n_bad_alpha += 1
            probs.append(mean_prob)
            saprot_input = "".join(a + t for a, t in zip(aa, threedi))
            w.writerow([eid, len(aa), aa, threedi, saprot_input, f"{mean_prob:.4f}"])
    summary = {
        "n_enzymes": len(enzymes),
        "n_predicted": len(results),
        "length_mismatches": n_len_mismatch,
        "bad_alphabet_rows": n_bad_alpha,
        "mean_prob_overall": float(np.mean(probs)),
        "mean_prob_min": float(np.min(probs)),
        "mean_prob_max": float(np.max(probs)),
        "model": MODEL_NAME,
        "cnn_head": CNN_URL,
    }
    with open("/kaggle/working/enzyme_3di_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    assert len(results) == len(enzymes) == 29016
    assert n_len_mismatch == 0 and n_bad_alpha == 0
    print("OK", out_path, os.path.getsize(out_path), "bytes", flush=True)


if __name__ == "__main__":
    main()
