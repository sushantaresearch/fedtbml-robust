"""Redraw Fig. 1 (retention vs Byzantine fraction) with marker and line styles that read in greyscale; data: results/fraction.csv"""
import os, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42
HERE = os.getcwd(); RES = os.path.join(HERE, "results"); OUT = os.path.join(HERE, "manuscript_rev", "results")
AGGS = ("fedavg", "trimmed", "krum")
def mean_ci(vals, conf=0.95):
    a = np.asarray(vals, float); a = a[~np.isnan(a)]; m = float(a.mean())
    return m, (float(a.std(ddof=1) / np.sqrt(len(a)) * stats.t.ppf(0.5 + conf / 2, len(a) - 1)) if len(a) > 1 else 0.0)
plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
C = {"fedavg": "#444444", "trimmed": "#1f77b4", "krum": "#d62728"}; M = {"fedavg": ("o", "-"), "trimmed": ("s", "--"), "krum": ("^", ":")}
d = pd.read_csv(os.path.join(RES, "fraction.csv"))
clean = d[d.attack == "clean"][["agg", "seed", "ap"]].rename(columns={"ap": "clean"})
atk = d[d.attack != "clean"].merge(clean, on=["agg", "seed"]); atk["retention"] = atk["ap"] / atk["clean"]
fig, axes = plt.subplots(1, 2, figsize=(5.17, 2.6), sharey=True)
for ax, attack in zip(axes, ("boost", "alie")):
    for agg in AGGS:
        xs, ys, es = [], [], []
        for f in (1, 2, 3):
            m, h = mean_ci(atk[(atk["agg"] == agg) & (atk.frac == f) & (atk.attack == attack)]["retention"].values); xs.append(f / 8); ys.append(m); es.append(h)
        ax.errorbar(xs, ys, yerr=es, marker=M[agg][0], ls=M[agg][1], capsize=2, color=C[agg], label=agg)
    ax.axhline(1.0, ls=":", c="#999"); ax.set_title("naive (boost)" if attack == "boost" else "adaptive (ALIE)"); ax.set_xlabel("Byzantine fraction")
axes[0].set_ylabel("retention (PR-AUC attacked / clean)"); axes[1].legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_fraction.pdf")); plt.close(fig); print("wrote fig_fraction.pdf")
