"""Analyse recombinase embedding geometry: uniformity, collapse, cluster boundaries.

Usage: python analyze_embeddings.py --emb embeddings/saprot1.3b.npz \
           --clusters data/enzyme_clusters_0.5.tsv --outdir results/saprot1.3b
"""
import argparse, json, os
import numpy as np
import pandas as pd

def l2norm(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--clusters", default="data/enzyme_clusters_0.5.tsv")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    d = np.load(args.emb, allow_pickle=True)
    ids, X = d["enzyme_id"].astype(str), d["embedding"].astype(np.float64)
    cl = pd.read_csv(args.clusters, sep="\t", dtype=str)
    cmap = dict(zip(cl.enzyme_id, cl.cluster_0.5 if "cluster_0.5" in cl else cl.iloc[:, 0]))
    labels = np.array([cmap.get(i, "NA") for i in ids])
    Xn = l2norm(X)
    metrics = {"n": len(X), "dim": X.shape[1]}

    # --- uniformity / collapse ---
    idx = rng.choice(len(X), size=min(4000, len(X)), replace=False)
    S = Xn[idx] @ Xn[idx].T
    iu = np.triu_indices(len(idx), k=1)
    metrics["pairwise_cosine"] = {
        "mean": float(S[iu].mean()), "std": float(S[iu].std()),
        "p5": float(np.percentile(S[iu], 5)), "p50": float(np.percentile(S[iu], 50)),
        "p95": float(np.percentile(S[iu], 95))}
    # Wang & Isola uniformity on unit sphere
    metrics["uniformity"] = float(np.log(np.exp(-2 * (2 - 2 * S[iu])).mean()))
    # effective rank from singular values of centred embeddings
    sv = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = sv ** 2 / (sv ** 2).sum()
    metrics["effective_rank"] = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    metrics["top10_pc_variance"] = float(p[:10].sum())
    metrics["dim_std_mean"] = float(X.std(0).mean())

    # --- cluster boundaries ---
    lab = labels[idx]
    same = lab[:, None] == lab[None, :]
    metrics["cosine_within_cluster"] = float(S[iu][same[iu]].mean()) if same[iu].any() else None
    metrics["cosine_between_cluster"] = float(S[iu][~same[iu]].mean())
    # kNN cluster consistency on full set (chunked)
    k = 10
    hits, tot = 0, 0
    for i in range(0, len(Xn), 2000):
        sims = Xn[i:i + 2000] @ Xn.T
        for j in range(sims.shape[0]):
            sims[j, i + j] = -np.inf
        nn = np.argpartition(-sims, k, axis=1)[:, :k]
        hits += (labels[nn] == labels[i:i + 2000, None]).sum()
        tot += nn.size
    metrics[f"knn{k}_same_cluster_frac"] = float(hits / tot)
    # silhouette on sample, clusters with >=5 members in sample only
    from sklearn.metrics import silhouette_score
    keep = pd.Series(lab).map(pd.Series(lab).value_counts()) >= 5
    if keep.sum() > 100 and len(set(lab[keep])) > 1:
        metrics["silhouette_sample"] = float(
            silhouette_score(Xn[idx][keep.to_numpy()], lab[keep.to_numpy()], metric="cosine"))
    print(json.dumps(metrics, indent=2))
    json.dump(metrics, open(os.path.join(args.outdir, "metrics.json"), "w"), indent=2)

    # --- UMAP plot ---
    try:
        import umap, matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = rng.choice(len(X), size=min(8000, len(X)), replace=False)
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                       random_state=args.seed).fit_transform(Xn[sub])
        sizes = pd.Series(labels).value_counts()
        big = sizes[sizes >= 200].index
        colour = np.array([l if l in big else "other" for l in labels[sub]])
        plt.figure(figsize=(8, 8))
        for c in pd.unique(colour):
            m = colour == c
            plt.scatter(xy[m, 0], xy[m, 1], s=2, alpha=0.6, label=f"{c} ({m.sum()})")
        plt.legend(markerscale=4, fontsize=7)
        plt.title(os.path.basename(args.emb))
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "umap.png"), dpi=200)
        np.savez(os.path.join(args.outdir, "umap_xy.npz"), xy=xy, enzyme_id=ids[sub])
        print("umap saved")
    except Exception as e:
        print("umap skipped:", e)

if __name__ == "__main__":
    main()
