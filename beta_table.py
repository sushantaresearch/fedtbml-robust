"""Builds tab_beta.tex: trimmed-mean retention vs trim fraction beta (K=8, 2 malicious), from results_rev/phase1_rerun/beta.csv."""
import os; os.makedirs("manuscript_rev", exist_ok=True)
import pandas as pd, numpy as np
from scipy import stats
d = pd.read_csv("results_rev/phase1_rerun/beta.csv")
clean = d[d.attack == "clean"][["beta", "seed", "ap"]].rename(columns={"ap": "clean"})
def ci(x):
    x = np.asarray(x, float); return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
rows = []
for beta in sorted(d.beta.unique()):
    k = int(np.floor(beta * 8 + 1e-9)); cells = []
    for atk in ("boost", "alie"):
        a = d[(d.attack == atk) & (d.beta == beta)].merge(clean[clean.beta == beta], on=["beta", "seed"])
        m, h = ci(a.ap / a.clean); cells.append(f"${m:.3f} \\pm {h:.3f}$")
    rows.append(f"{beta:g} & {k} & " + " & ".join(cells) + " \\\\")
t = ("\\begin{tabular}{cccc}\n\\toprule\n$\\beta$ & Values trimmed per tail $k$ & Retention, naive attack & Retention, ALIE \\\\\n\\midrule\n"
     + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
open("manuscript_rev/tab_beta.tex", "w", encoding="utf8").write(t); print(t)

# Absolute attack-induced loss (clean minus ALIE PR-AUC, means over 10 seeds), from results_rev/frontier_ext.csv
f = pd.read_csv("results_rev/frontier_ext.csv")
g = f.groupby(["agg", "attack"]).ap.mean().unstack()
print("ALIE loss (clean - ALIE):"); print((g["clean"] - g["alie"]).round(3).sort_values(ascending=False))
