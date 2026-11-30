# Yeast-KO-Fitness: Held-Out-Gene Yeast KO Fitness Prediction with Genetic Interaction and Molecular Features

This repository contains the PyTorch implementation of **"Held-Out-Gene Yeast KO Fitness Prediction with Genetic Interaction and Molecular Features"**.

## 📖 Overview

We predict the condition-specific fitness profile of an unseen *S. cerevisiae* gene knockout across 7,682 chemogenomic growth conditions. Test genes are held out from training entirely, so the model sees only gene-level features for them:

1. **Gene Ontology (GO) annotations**, as a multi-hot vector
2. **Protein sequence**, as an ESM2-650M mean embedding
3. **Genetic interaction (GI) profile**, from genome-scale double-mutant screens

An MLP encodes the concatenated features of a gene, and a **FiLM-conditioned residual scoring head** combines the gene embedding with a learned embedding of each condition to output one fitness score per condition. Training uses a masked MSE loss plus a per-gene Pearson correlation loss.

## 📂 Repository Structure

```text
Yeast-KO-Fitness/
├── src/
│   ├── build_data.py         # Target matrix, GO and GI features from the source files
│   ├── embed_esm.py          # ESM2 protein embeddings
│   ├── models.py             # Gene encoder, dot-product / FiLM heads, losses
│   ├── train.py              # Train on a gene-wise split and evaluate on test genes
│   └── plot_source_strat.py  # Per-source-publication evaluation and bar chart
└── README.md
```

## 💾 Data

| Data | Source |
|---|---|
| KO fitness matrix | [Yeast Phenome](http://www.yeastphenome.org/downloads/) ([`yp_haphom_20221025.tar.gz`](https://storage.googleapis.com/yeastphenome-downloads/yp_haphom_20221025.tar.gz)); Turco et al., *Sci. Adv.* 2023 |
| Genetic interaction scores | [TheCellMap](https://thecellmap.org/), [Costanzo 2016 supplement](https://boonelab.ccbr.utoronto.ca/supplement/costanzo2016/); Costanzo et al., *Science* 2016 |
| GO annotations | [SGD GAF](https://current.geneontology.org/annotations/sgd.gaf.gz), [SGD_features.tab](https://downloads.yeastgenome.org/curation/chromosomal_feature/SGD_features.tab) |
| Protein sequences | [SGD orf_trans_all.fasta](https://downloads.yeastgenome.org/sequence/S288C_reference/orf_protein/orf_trans_all.fasta.gz) |
| ESM2 model | [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) |

The GI input is a query-strain × array-strain matrix of ε scores (row and column names like `YAL001C_tsa508`), built from the Costanzo 2016 pairwise score lists.

Build the inputs into `data/`:

```bash
cd src
python build_data.py --out ../data \
  --phenome yp_matrix_z_haphom_20221025.txt --screens yp_screens_haphom_20221025.txt \
  --gaf gene_association.sgd --sgd-features SGD_features.tab --gi Genetic.interaction.score.tsv
python embed_esm.py --out ../data --fasta orf_trans_all.fasta
```

This gives 4,487 genes × 7,682 growth conditions (genes and conditions with > 90% missing values are removed), with 5,311 GO terms, 1,280-dim ESM2 features and 9,368-dim GI features (4,684 scores + observation mask).

## 🚀 Usage

Train and evaluate one model. The genes are split 3,591 / 448 / 448 (train / validation / test) with `--split-seed 3`:

```bash
cd src
python train.py --data ../data --out ../runs/full_film/seed42 --feats go esm gi --head film --lam 0.2 --seed 42
python train.py --data ../data --out ../runs/gi_dot/seed42 --feats gi --head dot --lam 0 --seed 42
```

`--feats` selects any of `go`, `esm`, `gi`; `--head` is `film` or `dot`; `--lam` is the weight of the Pearson loss. Each run writes `metrics.json` (per-gene Pearson, overall Pearson, Spearman, RMSE on the test genes) and `pred_test.npy`.

Plot per-gene Pearson within each of the 8 largest source publications, averaged over all seeds found under each run name:

```bash
python plot_source_strat.py --data ../data --runs ../runs --out ../runs/source_strat \
  --models gi_dot:"GI profile only" full_film:"GO+ESM2+GI + FiLM"
```

Requirements: Python 3, PyTorch, NumPy, SciPy, pandas, matplotlib, and `transformers` for `embed_esm.py`.
