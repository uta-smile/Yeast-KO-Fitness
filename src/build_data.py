import argparse
import os
import re

import numpy as np
import pandas as pd


def build_target(a):
    Y = pd.read_csv(a.phenome, sep="\t", index_col=0)
    Y.columns = Y.columns.astype(str)
    S = pd.read_csv(a.screens, sep="\t")
    S["id"] = S["id"].astype(str)
    genes = Y.index[Y.isna().mean(1) <= 0.9]
    growth = S.loc[S["phenotype"].str.startswith("growth (", na=False), "id"]
    Y = Y.loc[genes, [c for c in growth if c in Y.columns]]
    Y = Y.loc[:, Y.isna().mean(0) <= 0.9]
    np.savez_compressed(f"{a.out}/target.npz", Y=Y.values.astype(np.float32), conds=np.array(Y.columns))
    S.set_index("id").loc[Y.columns, ["pmid", "paper", "phenotype", "name"]].to_csv(f"{a.out}/conditions.csv")
    with open(f"{a.out}/genes.txt", "w") as f:
        f.write("\n".join(genes))
    return list(genes)


def build_go(a, genes):
    F = pd.read_csv(a.sgd_features, sep="\t", header=None)
    F = F[F[3].notna()]
    sgd2orf = dict(zip(F[0], F[3]))
    gset = set(genes)
    rows = []
    with open(a.gaf) as f:
        for line in f:
            if line.startswith("!"):
                continue
            t = line.rstrip("\n").split("\t")
            orf = sgd2orf.get(t[1])
            if "NOT" not in t[3] and orf in gset:
                rows.append((orf, t[4], t[8]))
    df = pd.DataFrame(rows, columns=["gene", "go", "aspect"]).drop_duplicates()
    terms = sorted(df["go"].unique())
    tidx = {t: i for i, t in enumerate(terms)}
    gidx = {g: i for i, g in enumerate(genes)}
    X = np.zeros((len(genes), len(terms)), dtype=np.float32)
    X[df["gene"].map(gidx).values, df["go"].map(tidx).values] = 1.0
    aspect = df.drop_duplicates("go").set_index("go").loc[terms, "aspect"].values
    np.savez_compressed(f"{a.out}/feat_go.npz", X=X, terms=np.array(terms), aspect=aspect)


def build_gi(a, genes):
    G = pd.read_csv(a.gi, sep="\t", index_col=0)
    G = G.groupby([re.sub(r"_[A-Za-z]+\d+$", "", s) for s in G.index]).mean().reindex(genes)
    eps = G.values.astype(np.float32)
    m = ~np.isnan(eps)
    X = np.concatenate([np.nan_to_num(eps), m.astype(np.float32)], 1)
    np.savez_compressed(f"{a.out}/feat_gi.npz", X=X, has_gi=m.any(1), array_strains=np.array(G.columns))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--phenome", required=True, help="KO fitness z-score matrix (genes x screens)")
    ap.add_argument("--screens", required=True, help="screen metadata")
    ap.add_argument("--gaf", required=True, help="GO annotations")
    ap.add_argument("--sgd-features", required=True, help="SGD ID to systematic gene name mapping")
    ap.add_argument("--gi", required=True, help="genetic interaction scores (query strains x array strains)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    genes = build_target(a)
    build_go(a, genes)
    build_gi(a, genes)
