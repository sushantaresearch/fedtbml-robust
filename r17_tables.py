"""Round 17 (no training). Writes two Supplement tables from stored result files:
manuscript_rev/tab_r17_selectivity.tex: the 20 post hoc target-minus-other recall contrasts of Section V-G
    (from results_rev/r6_selectivity.csv, written by r6_selectivity.py);
manuscript_rev/tab_r17_plotted.tex: the values plotted in Figs. 2 and 3: PR-AUC by ALIE strength z
    (results/zsweep.csv) and the GCN and logistic regression by relational strength and entity overlap
    (results_rev/graph_eval.csv, random transductive split).
python r17_tables.py
"""
import os
import numpy as np, pandas as pd
from scipy import stats
os.makedirs("manuscript_rev", exist_ok=True)
NAME = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geom.\\ median"}
ORDER = ["fedavg", "trimmed", "krum", "median", "geomed"]


def num(x):
    return f"${x:+.3f}$".replace("+-", "-")


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


s = pd.read_csv("results_rev/r6_selectivity.csv")
L = [r"\begin{tabular}{lllccc}", r"\toprule",
     r"Target set & Aggregator & $\gamma$ & Contrast & 95\% CI & $p$ \\", r"\midrule"]
for ts, tl in (("broad", "Original"), ("narrow", "Narrow")):
    first = True
    for a in ORDER:
        for g, gl in (("gamma1", "1"), ("gamma4", "4")):
            r = s[(s.target_set == ts) & (s["agg"] == a) & (s["mode"] == g)].iloc[0]
            L.append(f"{tl if first else ''} & {NAME[a]} & {gl} & {num(r.mean_D)} & [{num(r.lo)}, {num(r.hi)}] & {fp(r.p_unadj)} \\\\")
            first = False
    L.append(r"\midrule" if ts == "broad" else r"\bottomrule")
L.append(r"\end{tabular}")
inc = int(((s.lo <= 0) & (s.hi >= 0)).sum())
open("manuscript_rev/tab_r17_selectivity.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L)); print("intervals including zero:", inc, "of", len(s))


def mci(v):
    v = np.asarray(v, float); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return f"${v.mean():.3f}\\pm{h:.3f}$"


z = pd.read_csv("results/zsweep.csv")
P = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r"\multicolumn{7}{l}{\emph{Fig.~2 (PR-AUC, not retention): ALIE strength $z$, two of eight clients malicious}} \\",
     r"Aggregator & $z{=}0$ & $0.5$ & $1$ & $1.5$ & $2$ & $3$ \\", r"\midrule"]
for a in ("fedavg", "trimmed", "krum"):
    P.append(NAME[a] + " & " + " & ".join(mci(z[(z["agg"] == a) & (z.z == zz)].sort_values("seed").ap) for zz in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)) + r" \\")
g = pd.read_csv("results_rev/graph_eval.csv"); g = g[g.protocol == "random_trans"]
P += [r"\midrule", r"\multicolumn{7}{l}{\emph{Fig.~3 (random transductive split): left, relational strength $\rho$ at overlap $o{=}0.5$; right, overlap $o$ at $\rho{=}1$}} \\",
      r"Model & $\rho{=}0$ & $\rho{=}0.5$ & $\rho{=}1$ & $o{=}0$ & $o{=}0.5$ & $o{=}1$ \\", r"\midrule"]
for m, ml in (("lr", "Logistic regression"), ("gcn", "GCN")):
    cells = [mci(g[(g.model == m) & (g.rs == r) & (g.ov == 0.5)].sort_values("seed").ap) for r in (0.0, 0.5, 1.0)]
    cells += [mci(g[(g.model == m) & (g.rs == 1.0) & (g.ov == o)].sort_values("seed").ap) for o in (0.0, 0.5, 1.0)]
    P.append(ml + " & " + " & ".join(cells) + r" \\")
P += [r"\bottomrule", r"\end{tabular}"]
open("manuscript_rev/tab_r17_plotted.tex", "w", encoding="utf-8", newline="\n").write("\n".join(P) + "\n")
print("\n".join(P))
