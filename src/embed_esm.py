import argparse
import gzip

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

MODEL = "facebook/esm2_t33_650M_UR50D"
MAX_LEN = 1022


def load_fasta(path):
    seqs, gene = {}, None
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                gene = line[1:].split()[0]
                seqs[gene] = ""
            else:
                seqs[gene] += line
    return {g: s.rstrip("*") for g, s in seqs.items()}


def main(a):
    genes = open(f"{a.out}/genes.txt").read().split("\n")
    seqs = load_fasta(a.fasta)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = EsmModel.from_pretrained(MODEL).to(dev).eval()

    X = np.zeros((len(genes), model.config.hidden_size), dtype=np.float32)
    idx = [i for i, g in enumerate(genes) if g in seqs]
    with torch.no_grad():
        for s in range(0, len(idx), a.batch):
            b = idx[s:s + a.batch]
            enc = tok([seqs[genes[i]][:MAX_LEN] for i in b], return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN + 2).to(dev)
            m = enc["attention_mask"].unsqueeze(-1).float()
            X[b] = ((model(**enc).last_hidden_state * m).sum(1) / m.sum(1)).cpu().numpy()
    mask = np.zeros(len(genes), dtype=bool)
    mask[idx] = True
    np.savez_compressed(f"{a.out}/feat_esm.npz", X=X, mask=mask)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="data directory")
    ap.add_argument("--fasta", required=True, help="yeast protein sequences (FASTA)")
    ap.add_argument("--batch", type=int, default=8)
    main(ap.parse_args())
