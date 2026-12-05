import os, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
HERE = os.getcwd(); RES = os.path.join(HERE, "results"); OUT = os.path.join(HERE, "manuscript_rev", "results")
AGGS = ("fedavg", "trimmed", "krum")
def mean_ci(vals, conf=0.95):
    a = np.asarray(vals, float); a = a[~np.isnan(a)]
    m = float(a.mean()) if len(a) else float("nan")
    if len(a) < 2: return m, 0.0
    sem = a.std(ddof=1) / np.sqrt(len(a))
    return m, float(sem * stats.t.ppf(0.5 + conf / 2, len(a) - 1))
plt.rcParams.update({"font.size": 11, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
C = {"fedavg": "#444444", "trimmed": "#1f77b4", "krum": "#d62728"}
M = {"fedavg": ("o", "-"), "trimmed": ("s", "--"), "krum": ("^", ":")}   # marker + line style so it reads in greyscale
d = pd.read_csv(os.path.join(RES, "zsweep.csv"))
clean = pd.read_csv(os.path.join(RES, "frontier.csv"))
clean = clean[clean.attack == "clean"][["agg", "seed", "ap"]].rename(columns={"ap": "clean"})
atk = d.merge(clean, on=["agg", "seed"]); atk["retention"] = atk["ap"] / atk["clean"]
fig, ax = plt.subplots(figsize=(6, 4))
rows = []
for agg in AGGS:
    xs, ys, es = [], [], []
    for z in sorted(atk.z.unique()):
        g = atk[(atk["agg"] == agg) & (atk.z == z)]
        m, h = mean_ci(g["retention"].values)
        xs.append(z); ys.append(m); es.append(h); rows.append((agg, z, round(m, 4), round(h, 4), len(g)))
    ax.errorbar(xs, ys, yerr=es, marker=M[agg][0], ls=M[agg][1], capsize=3, color=C[agg], label=agg)
ax.set_xlabel("ALIE attack strength z"); ax.set_ylabel("retention (PR-AUC attacked / clean)")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_zsweep.pdf")); plt.close(fig)
print("wrote", os.path.join(OUT, "fig_zsweep.pdf"))
for r in rows[:6]: print(r)
