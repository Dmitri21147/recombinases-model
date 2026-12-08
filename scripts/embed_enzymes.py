"""Embed all unique recombinases with SaProt (AA-only) and ESM-2.

Designed for Kaggle GPU. Reads final_table.tsv.gz from the attached private
dataset (or --table path), deduplicates by enzyme_id, mean-pools residue
embeddings, saves one .npz per model with enzyme_id + embedding matrix.
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {
    "saprot1.3b": "westlake-repl/SaProt_1.3B_AFDB_OMG_NCBI",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
}

def encode_batch(model, tokenizer, seqs, device, saprot=False):
    if saprot:
        # AA-only mode: structure token masked as '#' for every residue
        seqs = ["".join(a + "#" for a in s) for s in seqs]
    enc = tokenizer(seqs, return_tensors="pt", padding=True,
                    truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        out = model(**enc).last_hidden_state  # [B, L, D]
    mask = enc["attention_mask"].unsqueeze(-1).float()
    # drop BOS/EOS positions from pooling
    mask[:, 0] = 0
    lengths = enc["attention_mask"].sum(1)
    for i, L in enumerate(lengths):
        mask[i, L - 1] = 0
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    return pooled.float().cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/kaggle/input/recombinase/final_table.tsv.gz")
    ap.add_argument("--outdir", default="/kaggle/working/embeddings")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.table, sep="\t", dtype=str)
    enz = df.drop_duplicates("enzyme_id")[["enzyme_id", "protein_seq"]].reset_index(drop=True)
    enz["len"] = enz.protein_seq.str.len()
    enz = enz.sort_values("len").reset_index(drop=True)  # length-grouped batches
    print(f"{len(enz)} unique enzymes, len median {enz.len.median()}, max {enz.len.max()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device)
    for name in args.models:
        path = MODELS[name]
        print("loading", name, path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path, torch_dtype=torch.float16).to(device).eval()
        embs = []
        for i in range(0, len(enz), args.batch):
            batch = enz.protein_seq[i:i + args.batch].tolist()
            embs.append(encode_batch(model, tokenizer, batch, device,
                                     saprot=name.startswith("saprot")))
            if i % (args.batch * 100) == 0:
                print(name, i, "/", len(enz))
        X = np.concatenate(embs).astype(np.float32)
        np.savez_compressed(os.path.join(args.outdir, f"{name}.npz"),
                            enzyme_id=enz.enzyme_id.to_numpy(), embedding=X)
        print(name, X.shape, "saved")
        del model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
