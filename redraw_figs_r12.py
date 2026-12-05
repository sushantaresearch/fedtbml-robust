"""Round 12: redraw Figs. 1-4 at the printed column width (3.4 in), type >= 6.5 pt, distinct luminance, names as in the text.
Data: results/fraction.csv, results/zsweep.csv, results/frontier.csv, results_rev/dp_clip.csv, results_rev/dp_sampler.csv, results_rev/graph_eval.csv"""
import os, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
HERE = os.getcwd(); RES = os.path.join(HERE, "results"); RR = os.path.join(HERE, "results_rev"); OUT = os.path.join(HERE, "manuscript_rev", "results")
os.makedirs(OUT, exist_ok=True)
def mean_ci(vals, conf=0.95):
    a = np.asarray(vals, float); a = a[~np.isnan(a)]; m = float(a.mean())
    return m, (float(a.std(ddof=1) / np.sqrt(len(a)) * stats.t.ppf(0.5 + conf / 2, len(a) - 1)) if len(a) > 1 else 0.0)
plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.titlesize": 6.5, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.1})
AGGS = ("fedavg", "trimmed", "krum")
NAME = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum"}
C = {"fedavg": "#000000", "trimmed": "#0072B2", "krum": "#D55E00"}
M = {"fedavg": ("o", "-"), "trimmed": ("s", "--"), "krum": ("^", ":")}
# ---- Fig. 1
d = pd.read_csv(os.path.join(RES, "fraction.csv"))
clean = d[d.attack == "clean"][["agg", "seed", "ap"]].rename(columns={"ap": "clean"})
atk = d[d.attack != "clean"].merge(clean, on=["agg", "seed"]); atk["retention"] = atk["ap"] / atk["clean"]
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85), sharey=True)
for ax, attack in zip(axes, ("boost", "alie")):
    for agg in AGGS:
        xs, ys, es = [], [], []
        for f in (1, 2, 3):
            m, h = mean_ci(atk[(atk["agg"] == agg) & (atk.frac == f) & (atk.attack == attack)]["retention"].values); xs.append(f / 8); ys.append(m); es.append(h)
        ax.errorbar(xs, ys, yerr=es, marker=M[agg][0], ms=3.5, ls=M[agg][1], capsize=1.5, elinewidth=0.7, color=C[agg], label=NAME[agg])
    ax.axhline(1.0, ls=":", c="#777", lw=0.7); ax.set_title("naive (model replacement)" if attack == "boost" else "adaptive (ALIE)")
    ax.set_xlabel("Byzantine fraction"); ax.set_xticks([1/8, 2/8, 3/8]); ax.set_xticklabels(["1/8", "2/8", "3/8"]); ax.set_xlim(0.09, 0.405)
axes[0].set_ylabel("retention (attacked / clean PR-AUC)"); axes[1].legend(frameon=False, loc="lower left", handlelength=2.2)
fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(OUT, "fig_fraction.pdf")); plt.close(fig)
# ---- Fig. 2
d = pd.read_csv(os.path.join(RES, "zsweep.csv")); fr = pd.read_csv(os.path.join(RES, "frontier.csv"))
fr = fr[fr.attack == "clean"][["agg", "seed", "ap"]].rename(columns={"ap": "clean"})
atk = d.merge(fr, on=["agg", "seed"]); atk["retention"] = atk["ap"] / atk["clean"]
fig, ax = plt.subplots(figsize=(3.4, 1.8))
for agg in AGGS:
    xs, ys, es = [], [], []
    for z in sorted(atk.z.unique()):
        m, h = mean_ci(atk[(atk["agg"] == agg) & (atk.z == z)]["retention"].values); xs.append(z); ys.append(m); es.append(h)
    ax.errorbar(xs, ys, yerr=es, marker=M[agg][0], ms=3.5, ls=M[agg][1], capsize=1.5, elinewidth=0.7, color=C[agg], label=NAME[agg])
ax.set_xlabel("ALIE attack strength $z$"); ax.set_ylabel("retention (attacked / clean)"); ax.set_ylim(0.38, 1.25); ax.legend(frameon=False, loc="lower left", ncol=3, columnspacing=1.0, handlelength=2.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_zsweep.pdf")); plt.close(fig)
# ---- Fig. 3
ge = pd.read_csv(os.path.join(RR, "graph_eval.csv"))
sel = lambda dd, **kw: dd[np.logical_and.reduce([(dd[k] == v).values for k, v in kw.items()])].sort_values("seed")
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.6), sharey=True)
def ln(a, xs, mdl, rs=None, ov=None, **st):
    mm = [mean_ci(sel(ge, protocol="random_trans", rs=(x if rs is None else rs), ov=(x if ov is None else ov), model=mdl).ap.values) for x in xs]
    a.errorbar(xs, [m[0] for m in mm], yerr=[m[1] for m in mm], capsize=1.5, elinewidth=0.7, ms=3.5, **st)
for a, xs, kw, xl in ((ax[0], [0.0, 0.5, 1.0], dict(ov=0.5), "relational strength $\\rho$"), (ax[1], [0.0, 0.5, 1.0], dict(rs=1.0), "entity overlap $o$")):
    ln(a, xs, "lr", marker="o", ls="--", color="0.55", label="LR", **kw)
    ln(a, xs, "gcn", marker="s", ls="-", color="0.0", label="GCN", **kw)
    a.set_xlabel(xl); a.set_ylim(0, 1.05); a.set_xticks([0, 0.5, 1.0])
ax[0].set_ylabel("PR-AUC"); ax[0].legend(frameon=False, loc="lower left")
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(OUT, "fig_gnn.pdf")); plt.close(fig)
# ---- Fig. 4
dc = pd.read_csv(os.path.join(RR, "dp_clip.csv")); ds = pd.read_csv(os.path.join(RR, "dp_sampler.csv"))
import dp_accountant as dpa
steps, q = dpa.steps_from_config(2100, 256, 3, 8); SIG = [0.0, 0.5, 1.0, 2.0, 4.0]; CL = [0.5, 1.0, 5.0, 25.0, 100.0]
EPS = {s: dpa.compute_epsilon(s, q, steps) for s in SIG if s > 0}
nodp = float(ds[ds.sigma == 0.0].ap.mean())
sty = {0.5: ("o", ":", "0.6"), 1.0: ("s", "-", "0.0"), 5.0: ("^", "--", "0.2"), 25.0: ("D", "-.", "0.38"), 100.0: ("v", (0, (1, 1)), "0.5")}
fig, ax = plt.subplots(figsize=(3.4, 2.05)); xs = np.arange(len(SIG))
for Cc in CL:
    mm = [mean_ci(dc[(dc["clip"] == Cc) & (dc["sigma"] == s)].ap.values) for s in SIG]
    mk, ls, col = sty[Cc]; ax.errorbar(xs, [m[0] for m in mm], yerr=[m[1] for m in mm], marker=mk, ls=ls, color=col, capsize=1.5, elinewidth=0.7, lw=1.1, ms=3.5, label=f"$C={Cc:g}$")
ax.axhline(nodp, color="k", lw=0.6, ls=(0, (5, 3)), label=f"no DP ({nodp:.3f})")
ax.set_xticks(xs); ax.set_xticklabels(["no noise\n($\\varepsilon=\\infty$)"] + [f"$\\varepsilon\\approx${EPS[s]:.2f}" for s in SIG[1:]])
ax.set_ylabel("PR-AUC (clean FedAvg)"); ax.set_xlabel("Noise condition and per-run $\\varepsilon$")
ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.legend(ncol=3, frameon=False, loc="upper center", columnspacing=1.2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_dp.pdf")); plt.close(fig)
print("wrote 4 figures; no-DP reference", round(nodp, 3), "eps", {k: round(v, 2) for k, v in EPS.items()})
