"""Builds manuscript_rev/tab_r2.tex from results_rev/r2_eval.csv (mean PR-AUC, 95% t-CI over 10 seeds, retention)."""
import os; os.makedirs("manuscript_rev", exist_ok=True)
import pandas as pd, numpy as np
from scipy import stats
d = pd.read_csv("results_rev/r2_eval.csv")
name = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geometric median", "normclip": "Norm bounding"}
def ci(x):
    x = np.asarray(x, float); return x.mean(), stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
L = [r"\setlength{\tabcolsep}{3pt}%", r"\begin{tabular}{llccc}", r"\hline", r"\shortstack{Learning\\rate} & Aggregator & Clean & \shortstack{Model replacement\\(retention)} & \shortstack{ALIE\\(retention)} \\", r"\hline"]
for lr in sorted(d.lr.unique()):
    for i, agg in enumerate(name):
        g = lambda a: d[(d.lr == lr) & (d["agg"] == agg) & (d.attack == a)].sort_values("seed").ap.values
        c, b, a = g("clean"), g("boost"), g("alie")
        cm, ch = ci(c); bm, bh = ci(b); am, ah = ci(a)
        L.append(f"{lr:g} & {name[agg]} & ${cm:.3f}\\pm{ch:.3f}$ & ${bm:.3f}\\pm{bh:.3f}$ ({np.mean(b/c):.3f}) & ${am:.3f}\\pm{ah:.3f}$ ({np.mean(a/c):.3f}) \\\\" if i == 0 else
                 f" & {name[agg]} & ${cm:.3f}\\pm{ch:.3f}$ & ${bm:.3f}\\pm{bh:.3f}$ ({np.mean(b/c):.3f}) & ${am:.3f}\\pm{ah:.3f}$ ({np.mean(a/c):.3f}) \\\\")
    L.append(r"\hline")
L.append(r"\end{tabular}")
open("manuscript_rev/tab_r2.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
