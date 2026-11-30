import argparse
import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from train import make_split

COLORS = ["#b4b4b4", "#5e88d4", "#97b8f1", "#e3a35b", "#7bb88f", "#c47aa8"]


def gene_r(P, Y):
    out = []
    for p, y in zip(P, Y):
        m = ~np.isnan(y)
        ok = m.sum() > 2 and np.std(p[m]) > 0 and np.std(y[m]) > 0
        out.append(pearsonr(p[m], y[m])[0] if ok else np.nan)
    return np.array(out)


def source_table(a, models):
    Y = np.load(f"{a.data}/target.npz", allow_pickle=True)["Y"]
    paper = pd.read_csv(f"{a.data}/conditions.csv")["paper"].values
    Yte = Y[make_split(len(Y), a.split_seed)[2]]
    sources = pd.Series(paper).value_counts().index[:a.top]
    rows = []
    for name, _ in models:
        for f in sorted(glob.glob(f"{a.runs}/{name}/seed*/pred_test.npy")):
            P = np.load(f).astype(np.float32)
            seed = f.split("/seed")[-1].split("/")[0]
            for src in sources:
                cols = np.where(paper == src)[0]
                r = gene_r(P[:, cols], Yte[:, cols])
                rows.append(dict(model=name, seed=seed, paper=src, n_conds=len(cols), pearson_gene=np.nanmean(r)))
    return pd.DataFrame(rows)


def plot(ss, models, out):
    papers = ss.drop_duplicates("paper").sort_values("n_conds", ascending=False)[["paper", "n_conds"]].values
    labels = [f"{p.split()[0]} {p.split(', ')[1][:4]} ({n:,})" for p, n in papers]
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = np.arange(len(papers))
    w = 0.8 / len(models)
    for i, (name, label) in enumerate(models):
        g = ss[ss.model == name].groupby("paper").pearson_gene
        m, s = g.mean().loc[papers[:, 0]], g.std().loc[papers[:, 0]].fillna(0)
        ax.bar(x + (i - (len(models) - 1) / 2) * w, m, w * 0.9, yerr=s, color=COLORS[i % len(COLORS)], label=label,
               error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": "#333333"})
    ax.set_xticks(x, labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", labelsize=6, length=0)
    ax.set_xlabel("Source publication (number of conditions)", fontsize=7)
    ax.set_ylabel("Per-gene Pearson $r$", fontsize=7)
    ax.set_xlim(-0.5, len(papers) - 0.5)
    ax.set_ylim(0, ss.groupby(["model", "paper"]).pearson_gene.mean().max() * 1.25)
    ax.yaxis.grid(True, linewidth=0.4, color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.2)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="data directory")
    ap.add_argument("--runs", default="runs", help="directory of trained runs")
    ap.add_argument("--models", nargs="+", required=True, help="run names, optionally name:label")
    ap.add_argument("--split-seed", type=int, default=3, help="gene split seed used in training")
    ap.add_argument("--top", type=int, default=8, help="number of source publications")
    ap.add_argument("--out", default="source_strat", help="output prefix")
    a = ap.parse_args()
    models = [tuple(m.split(":", 1)) if ":" in m else (m, m) for m in a.models]
    ss = source_table(a, models)
    ss.to_csv(f"{a.out}.csv", index=False)
    plot(ss, models, a.out)
