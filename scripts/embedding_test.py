"""Recombinase embedding quality test: extraction + geometry analysis in one run.

For SaProt 1.3B (AA-only) and ESM-2 650M:
  1. mean-pooled embeddings for all unique recombinases
  2. uniformity / collapse metrics (pairwise cosine, effective rank)
  3. cluster-boundary metrics vs MMseqs2 50% identity clusters
     (within/between cosine, silhouette, kNN same-cluster fraction)
  4. dimensionality-reduction plots: PCA, t-SNE, UMAP

Designed for Kaggle GPU with datasets `recombinase` (final_table.tsv*) and
`recombinase-clusters` (enzyme_clusters_0.5.tsv) attached. Outputs go to
/kaggle/working/embedding_test/<model>/ (metrics.json, *.png, embedding.npz).
"""
import argparse, json, os
import numpy as np
import pandas as pd

MODELS = {
    "saprot1.3b": "westlake-repl/SaProt_1.3B_AFDB_OMG_NCBI",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
}

# ---------------- extraction ----------------
def extract(model_name, seqs, batch=16):
    import torch
    from transformers import AutoModel, AutoTokenizer
    path = MODELS[model_name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(model_name, path, device, flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, torch_dtype=torch.float16).to(device).eval()
    saprot = model_name.startswith("saprot")
    embs = []
    for i in range(0, len(seqs), batch):
        b = seqs[i:i + batch]
        if saprot:  # AA-only: structure token masked as '#'
            b = ["".join(a + "#" for a in s) for s in b]
        enc = tok(b, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        mask[:, 0] = 0  # BOS
        for j, L in enumerate(enc["attention_mask"].sum(1)):
            mask[j, L - 1] = 0  # EOS
        embs.append(((out * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy())
        if i % (batch * 100) == 0:
            print(model_name, i, "/", len(seqs), flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(embs).astype(np.float32)

# ---------------- analysis ----------------
def l2norm(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)

def analyse(X, labels, outdir, seed=42):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    Xn = l2norm(X.astype(np.float64))
    m = {"n": int(len(X)), "dim": int(X.shape[1])}
    idx = rng.choice(len(X), size=min(4000, len(X)), replace=False)
    S = Xn[idx] @ Xn[idx].T
    iu = np.triu_indices(len(idx), k=1)
    cos = S[iu]
    m["pairwise_cosine"] = {"mean": float(cos.mean()), "std": float(cos.std()),
                            "p5": float(np.percentile(cos, 5)),
                            "p50": float(np.percentile(cos, 50)),
                            "p95": float(np.percentile(cos, 95))}
    m["uniformity"] = float(np.log(np.exp(-2 * (2 - 2 * cos)).mean()))
    sv = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = sv ** 2 / (sv ** 2).sum()
    m["effective_rank"] = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    m["top10_pc_variance"] = float(p[:10].sum())
    lab = labels[idx]
    same = (lab[:, None] == lab[None, :])[iu]
    m["cosine_within_cluster"] = float(cos[same].mean()) if same.any() else None
    m["cosine_between_cluster"] = float(cos[~same].mean())
    k, hits, tot = 10, 0, 0
    for i in range(0, len(Xn), 2000):
        sims = Xn[i:i + 2000] @ Xn.T
        for j in range(sims.shape[0]):
            sims[j, i + j] = -np.inf
        nn = np.argpartition(-sims, k, axis=1)[:, :k]
        hits += (labels[nn] == labels[i:i + 2000, None]).sum()
        tot += nn.size
    m[f"knn{k}_same_cluster_frac"] = float(hits / tot)
    try:
        from sklearn.metrics import silhouette_score
        counts = pd.Series(lab).value_counts()
        keep = pd.Series(lab).map(counts).to_numpy() >= 5
        if keep.sum() > 100 and len(set(lab[keep])) > 1:
            m["silhouette_sample"] = float(silhouette_score(
                Xn[idx][keep], lab[keep], metric="cosine"))
    except Exception as e:
        print("silhouette skipped:", e)
    print(json.dumps(m, indent=2), flush=True)
    json.dump(m, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    return m

def plot_dr(X, labels, outdir, seed=42):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(X), size=min(8000, len(X)), replace=False)
    Xn = l2norm(X[sub].astype(np.float64))
    sizes = pd.Series(labels).value_counts()
    big = set(sizes[sizes >= 200].index)
    colour = np.array([l if l in big else "other" for l in labels[sub]])
    coords = {}
    from sklearn.decomposition import PCA
    coords["pca"] = PCA(n_components=2, random_state=seed).fit_transform(Xn)
    from sklearn.manifold import TSNE
    coords["tsne"] = TSNE(n_components=2, perplexity=30, metric="cosine",
                          init="random", random_state=seed).fit_transform(Xn)
    try:
        import umap
        coords["umap"] = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                                   random_state=seed).fit_transform(Xn)
    except Exception as e:
        print("umap skipped:", e)
    for name, xy in coords.items():
        plt.figure(figsize=(8, 8))
        for c in pd.unique(colour):
            sel = colour == c
            plt.scatter(xy[sel, 0], xy[sel, 1], s=2, alpha=0.6,
                        label=f"{c} ({sel.sum()})")
        plt.legend(markerscale=4, fontsize=7)
        plt.title(f"{os.path.basename(outdir)} - {name}")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{name}.png"), dpi=200)
        plt.close()
        print(name, "saved", flush=True)
    np.savez(os.path.join(outdir, "dr_coords.npz"),
             **{k: v for k, v in coords.items()}, index=sub)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="")
    ap.add_argument("--clusters", default="")
    ap.add_argument("--outdir", default="/kaggle/working/embedding_test")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--limit", type=int, default=0, help="debug: first N enzymes")
    args = ap.parse_args()
    import glob
    table = args.table or glob.glob("/kaggle/input/**/final_table.tsv*", recursive=True)[0]
    clusters = args.clusters or glob.glob("/kaggle/input/**/enzyme_clusters_0.5.tsv", recursive=True)[0]
    print("table", table, "clusters", clusters, flush=True)
    df = pd.read_csv(table, sep="\t", dtype=str)
    enz = df.drop_duplicates("enzyme_id")[["enzyme_id", "protein_seq"]].copy()
    enz["len"] = enz.protein_seq.str.len()
    enz = enz.sort_values("len").reset_index(drop=True)
    if args.limit:
        enz = enz.head(args.limit)
    cl = pd.read_csv(clusters, sep="\t", dtype=str)
    cmap = dict(zip(cl.enzyme_id, cl["cluster_0.5"]))
    labels = enz.enzyme_id.map(cmap).fillna("NA").to_numpy()
    print(len(enz), "enzymes;", len(set(labels)), "clusters", flush=True)
    for name in args.models:
        outdir = os.path.join(args.outdir, name)
        os.makedirs(outdir, exist_ok=True)
        X = extract(name, enz.protein_seq.tolist())
        np.savez_compressed(os.path.join(outdir, "embedding.npz"),
                            enzyme_id=enz.enzyme_id.to_numpy(), embedding=X)
        analyse(X, labels, outdir)
        plot_dr(X, labels, outdir)
    print("DONE")

if __name__ == "__main__":
    main()
