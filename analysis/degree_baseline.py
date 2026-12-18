"""Baseline bậc (không học): điểm cặp (a, b) = số cặp SL dương của a + của b trong tập train.
Chạy trên dữ liệu Horlbeck (K562, Jurkat) với cùng cách chia như repo MVGCNiSL_AUG (seed 5959, 70/10/20).
Baseline trên dataset KG4SL nằm trong stats_kg4sl.py."""
import os, numpy as np, pandas as pd
from collections import Counter
from sklearn.metrics import roc_auc_score, average_precision_score
D = os.environ.get("MVGCN_DATA", "../MVGCNiSL_AUG/MVGCNiSL/data") + "/"
for cell in ["K562", "Jurkat"]:
    df = pd.read_csv(D + f"{cell}_GI_scores.csv"); y = (df.GI_scores <= -3).values
    np.random.seed(5959); idx = list(range(len(df))); np.random.shuffle(idx)
    n = len(idx); tr = idx[:int(n * .7)]; te = idx[int(n * .8):]
    t = df.iloc[tr][y[tr]]; dc = Counter(list(t.gene1) + list(t.gene2))
    s = np.array([dc.get(a, 0) + dc.get(b, 0) for a, b in zip(df.gene1.values[te], df.gene2.values[te])])
    yt = y[te]; rng = np.random.default_rng(0)
    pi = np.where(yt)[0]; ni = rng.choice(np.where(~yt)[0], len(pi), replace=False); b = np.r_[pi, ni]
    print(cell, "AUC", round(roc_auc_score(yt, s), 4), "| AP (test cân bằng 1:1)", round(average_precision_score(yt[b], s[b]), 4))
