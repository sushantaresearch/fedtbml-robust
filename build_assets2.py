"""Second asset pass: ablation table, federated GCN numbers, numbers parsed from saved logs, regenerated GNN figure."""
import os, re, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci
OUT = "manuscript_rev/"; R = "results_rev/"
N = json.load(open(OUT + "numbers.json"))
def readtxt(p):
    b = open(p, "rb").read()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"): return b.decode("utf-16", errors="ignore")
    return b.decode("utf-8-sig", errors="ignore")

f3 = lambda x: f"{x:.3f}"
pm = lambda a: "${:.3f} \\pm {:.3f}$".format(*mean_ci(np.asarray(a, float)))
sel = lambda d, **kw: d[np.logical_and.reduce([(d[k] == v).values for k, v in kw.items()])].sort_values("seed")

ge = pd.read_csv(R + "graph_eval.csv")
# ablation table (random split, overlap 0.5) -- the paper's original ablation, re-run in this environment
rows = []
for lab, rs in (("Individually anomalous ($\\rho=0$)", 0.0), ("Relational, rings ($\\rho=1$)", 1.0)):
    lr = sel(ge, protocol="random_trans", rs=rs, ov=0.5, model="lr").ap.values; gc = sel(ge, protocol="random_trans", rs=rs, ov=0.5, model="gcn").ap.values
    rows.append(f"{lab} & {pm(lr)} & {pm(gc)} \\\\")
    N[f"abl_lr_{int(rs)}"] = f3(lr.mean()); N[f"abl_gcn_{int(rs)}"] = f3(gc.mean())
N["abl_gcn_1_pm"] = pm(sel(ge, protocol="random_trans", rs=1.0, ov=0.5, model="gcn").ap.values)
open(OUT + "tab_ablation.tex", "w").write("\\begin{tabular}{lcc}\n\\toprule\nLaundering regime & Logistic regression & GCN reference system \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# federated GCN
fg = pd.read_csv(R + "fedgnn_rev.csv")
for key, c in (("clean", "clean"), ("pois", "poisoned"), ("trim", "trimmed"), ("l30", "local_only_30"), ("l150", "local_only_150")):
    v = sel(fg, cond=c).ap.values; N[f"fg_{key}"] = f3(v.mean()); N[f"fg_{key}_pm"] = pm(v); N[f"fg_{key}_lo"] = f3(v.min()); N[f"fg_{key}_hi"] = f3(v.max())
fc = sel(fg, cond="clean").ap.values; l30 = sel(fg, cond="local_only_30").ap.values
N["fg_d30"] = f"{(fc - l30).mean():+.3f}"; N["fg_p30"] = f"{stats.ttest_rel(fc, l30).pvalue:.2f}"
N["fg_cen_pm"] = N["abl_gcn_1_pm"]

# numbers parsed from saved logs
t = readtxt(R + "dp_check_log.txt")
m = re.search(r"Poisson sampler\s*:\s*(\d+) steps, batch size mean ([\d.]+) \(target (\d+)\), var ([\d.]+) \(target n\*q\*\(1-q\) = ([\d.]+)\), min (\d+), max (\d+)", t)
N["pc_steps"], N["pc_mean"], N["pc_target"], N["pc_var"], N["pc_tvar"], N["pc_min"], N["pc_max"] = m.groups()
t = readtxt(R + "dp_clip_log.txt")
m = re.search(r"median ([\d.]+); positives ([\d.]+), negatives ([\d.]+); share above C=1: ([\d.]+)%", t)
N["gn_med"], N["gn_pos"], N["gn_neg"], N["gn_share"] = m.groups()
for k, key in (("scale_abs", "abs_dev_from_hs6_median"), ("scale_logq", "log_quantity"), ("scale_logw", "log_weight")):
    N[k] = re.search(key + r"': np\.float64\(([\d.]+)\)", t).group(1)

# regenerated GNN figure (left: regime at overlap 0.5; right: overlap sweep at relational strength 1) -- from graph_eval.csv
import matplotlib; matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"] = 42; import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(5.17, 2.4))
def ln(a, xs, mdl, rs=None, ov=None, **st):
    mm = []
    for x in xs:
        v = sel(ge, protocol="random_trans", rs=(x if rs is None else rs), ov=(x if ov is None else ov), model=mdl).ap.values; mm.append(mean_ci(v))
    a.errorbar(xs, [m[0] for m in mm], yerr=[m[1] for m in mm], capsize=2, lw=1.4, ms=5, **st)
for a, xs, kw, xl in ((ax[0], [0.0, 0.5, 1.0], dict(ov=0.5), "relational strength $\\rho$"), (ax[1], [0.0, 0.5, 1.0], dict(rs=1.0), "entity overlap $o$")):
    ln(a, xs, "lr", marker="o", ls="--", color="0.45", label="Logistic regression", **kw)
    ln(a, xs, "gcn", marker="s", ls="-", color="0.0", label="GCN", **kw)
    a.set_xlabel(xl, fontsize=9); a.set_ylabel("PR-AUC", fontsize=9); a.set_ylim(0, 1.05); a.tick_params(labelsize=8)
ax[0].legend(fontsize=8, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(OUT + "results/fig_gnn.pdf"); plt.close(fig)


import importlib.metadata as md, platform, matplotlib, scipy, sklearn, torch
N["ver_python"] = platform.python_version(); N["ver_numpy"] = np.__version__; N["ver_pandas"] = pd.__version__
N["ver_scipy"] = scipy.__version__; N["ver_sklearn"] = sklearn.__version__; N["ver_torch"] = torch.__version__.split("+")[0]
N["ver_mpl"] = matplotlib.__version__; N["ver_dpacc"] = md.version("dp-accounting")
tt = readtxt(R + "rerun_log.txt")
rows = [int(x) for x in re.findall(r"matched (\d+), max", tt)]; mx = [float(x) for x in re.findall(r"max \|diff\| = ([\d.e+-]+)", tt)]
N["rr_rows"] = str(sum(rows)); N["rr_max"] = "$0$" if max(mx) == 0 else f"${max(mx):.1e}$"
json.dump(N, open(OUT + "numbers.json", "w"), indent=1)
print("assets pass 2 done;", len(N), "numbers; Poisson check:", N["pc_mean"], N["pc_var"], "| gradient norm median", N["gn_med"])
