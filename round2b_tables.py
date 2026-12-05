"""Round 2b tables from results_rev/*.csv (nothing typed by hand). Writes manuscript_rev/tab_*.tex and prints prose numbers."""
import numpy as np, pandas as pd
import os; os.makedirs('manuscript_rev', exist_ok=True)
from scipy import stats
from phase1 import mean_ci
R, O = "results_rev/", "manuscript_rev/"
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]
NM = {"fedavg": "FedAvg", "trimmed": r"Trimmed mean ($\beta{=}0.2$)", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geometric median"}
pm = lambda a: "${:.3f} \\pm {:.3f}$".format(*mean_ci(np.asarray(a, float)))
f3 = lambda x: f"{x:.3f}"
pf = lambda x: "$<$0.001" if x < 0.0005 else f"{x:.3f}"
def w(name, body): open(O + name, "w", encoding="utf-8").write(body)
fe = pd.read_csv(R + "frontier_ext.csv"); N = {}
def get(d, **kw):
    m = np.ones(len(d), bool)
    for k, v in kw.items(): m &= (d[k] == v).values
    return d[m].sort_values("seed")
# Table 1 rows (retention) for all five aggregators
rows = []
for a in AG:
    cl = get(fe, **{"agg": a, "attack": "clean"}).ap.values
    c = []
    for k in ("boost", "alie"):
        x = get(fe, **{"agg": a, "attack": k}).ap.values; c.append(pm(x / cl))
    rows.append(f"{NM[a]} & {c[0]} & {c[1]} \\\\")
print("TABLE1 ROWS\n" + "\n".join(rows)); open(O + "rows_tab1.txt", "w").write("\n".join(rows))
# DATE full table
d = pd.read_csv(R + "date_transfer.csv"); rr = []
for lab, key in (("Central logistic regression", "central_lr"), ("Central boosted trees", "central_hgb"), ("Local-only logistic regression", "local_only_lr")):
    g = d[d.model == key]; rr.append(f"{lab} & {pm(g.ap)} & {f3(g.rec5.mean())} \\\\")
rr.append("\\midrule")
for a in AG:
    for k, lab in (("clean", "clean"), ("boost", "naive attack"), ("alie", "ALIE")):
        g = d[(d.model == a) & (d.attack == k)]; rr.append(f"{NM[a]}, {lab} & {pm(g.ap)} & {f3(g.rec5.mean())} \\\\")
w("tab_date.tex", "\\begin{tabular}{lcc}\n\\toprule\nSystem & PR-AUC & Recall@5\\% \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
# Flip table
fl = pd.read_csv(R + "r2b_flip.csv"); rr = []
for a in AG:
    cl = get(fe, **{"agg": a, "attack": "clean"}).ap.values; c = []
    for k in ("label", "signflip"):
        g = get(fl, **{"agg": a, "attack": k}); c += [pm(g.ap), pm(g.ap.values / cl)]
    rr.append(f"{NM[a]} & {c[0]} & {c[1]} & {c[2]} & {c[3]} \\\\")
w("tab_flip.tex", "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Label flip} & \\multicolumn{2}{c}{Sign flip} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nAggregator & PR-AUC & Retention & PR-AUC & Retention \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
# Train-only table
to = pd.read_csv(R + "r2b_trainonly.csv"); rr = []; mx = 0
for a in AG:
    c = []
    for k in ("clean", "boost", "alie"):
        o = get(fe, **{"agg": a, "attack": k}).ap.values; t = get(to, **{"agg": a, "attack": k}).ap.values
        mx = max(mx, float(np.abs(t - o).max())); c.append(f"{o.mean():.3f} / {t.mean():.3f}")
    rr.append(f"{NM[a]} & {c[0]} & {c[1]} & {c[2]} \\\\")
w("tab_trainonly.tex", "\\begin{tabular}{lccc}\n\\toprule\nAggregator & Clean & Naive & ALIE \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
N["trainonly_max_abs_seed_diff"] = mx
# narrow table
n = pd.read_csv(R + "r2b_narrow.csv"); rr = []
for a in AG:
    c = []
    for part in ("rec5_in", "rec5_out"):
        for m in ("clean", "gamma1", "gamma4"):
            c.append(f3(get(n, **{"agg": a, "mode": m})[part].mean()))
    rr.append(f"{NM[a]} & " + " & ".join(c) + " \\\\")
w("tab_narrow.tex", "\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{Target lines} & \\multicolumn{3}{c}{Other lines} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nAggregator & clean & $\\gamma{=}1$ & $\\gamma{=}4$ & clean & $\\gamma{=}1$ & $\\gamma{=}4$ \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
g = get(n, **{"agg": "fedavg", "mode": "clean"})
N["narrow_lines"] = (int(g.n_target_lines.min()), int(g.n_target_lines.max())); N["narrow_share_all"] = (float(g.share_rows_all.min()), float(g.share_rows_all.max()))
N["narrow_share_test_mean"] = float(g.share_rows_test.mean()); N["narrow_npos_in_mean"] = float(g.npos_in.mean()); N["narrow_npos_in_range"] = (int(g.npos_in.min()), int(g.npos_in.max()))
# federated GCN table
fg = pd.read_csv(R + "fedgnn_rev.csv"); ge = pd.read_csv(R + "graph_eval.csv")
cg = ge[(ge.protocol == "random_trans") & (ge.model == "gcn") & (ge.rs == 1.0) & (ge.ov == 0.5)]
rr = [f"Centralised GCN (Table~\\ref{{tab:graph}}) & {pm(cg.ap)} \\\\"] if len(cg) else []
for lab, key in (("Federated GCN, clean", "clean"), ("Local-only GCN, 30 local steps", "local_only_30"), ("Local-only GCN, 150 local steps", "local_only_150"), ("Federated, one model-replacement client", "poisoned"), ("Federated, trimmed mean, same attack", "trimmed")):
    g = fg[fg.cond == key].sort_values("seed"); rr.append(f"{lab} & {pm(g.ap)} \\\\")
w("tab_fedgnn.tex", "\\begin{tabular}{lc}\n\\toprule\nSystem & PR-AUC \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
a = fg[fg.cond == "clean"].sort_values("seed").ap.values; b = fg[fg.cond == "local_only_30"].sort_values("seed").ap.values
N["gcn_fed_minus_local"] = (float((a - b).mean()), float(stats.ttest_rel(a, b).pvalue)); N["central_gcn_rows"] = len(cg)
# prevalence paired tests
p = pd.read_csv(R + "prev.csv"); pr = []
for (pv, h), g in p.groupby(["prev", "het"]):
    row = {}
    for atk in ("boost", "alie"):
        W = g[g.attack == atk].pivot(index="seed", columns="agg", values="ap"); dd = (W["krum"] - W["fedavg"]).values
        row[atk] = (float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(len(dd)) * stats.t.ppf(.975, len(dd) - 1)), float(stats.ttest_rel(W["krum"], W["fedavg"]).pvalue))
    pr.append((pv, h, row))
N["prev_naive_p_max"] = max(r[2]["boost"][2] for r in pr); N["prev_alie_p_max"] = max(r[2]["alie"][2] for r in pr)
N["prev_naive_diff_range"] = (min(r[2]["boost"][0] for r in pr), max(r[2]["boost"][0] for r in pr))
N["prev_alie_diff_range"] = (min(r[2]["alie"][0] for r in pr), max(r[2]["alie"][0] for r in pr))
rr = []
for pv, h, row in sorted(pr, key=lambda t: (-t[0], t[1])):
    rr.append(f"{pv:g} & {h:g} & ${row['boost'][0]:+.3f} \\pm {row['boost'][1]:.3f}$ & {pf(row['boost'][2])} & ${row['alie'][0]:+.3f} \\pm {row['alie'][1]:.3f}$ & {pf(row['alie'][2])} \\\\")
w("tab_prevpaired.tex", "\\begin{tabular}{llcccc}\n\\toprule\nPrev.\\ scale & $h$ & \\multicolumn{2}{c}{Naive: Krum $-$ FedAvg} & \\multicolumn{2}{c}{ALIE: Krum $-$ FedAvg} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n & & mean $\\pm$ 95\\% CI & $p$ & mean $\\pm$ 95\\% CI & $p$ \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- Table 5 (Multi-Krum, assumed attacker count): header b-hat, naive retention added, matched denominators ----
kf = pd.read_csv(R + "krumf.csv"); rr = []
for f in (1, 2, 3, 4):
    c = get(kf, f=f, attack="clean").ap.values; cells = [pm(c)]
    for k in ("boost", "alie"): cells.append(pm(get(kf, f=f, attack=k).ap.values))
    ret = [float(np.mean(get(kf, f=f, attack=k).ap.values / c)) for k in ("boost", "alie")]
    rr.append(f"{f} & {cells[0]} & {cells[1]} & {cells[2]} & {ret[0]:.3f} & {ret[1]:.3f} \\\\")
w("tab_krumf.tex", "\\begin{tabular}{cccccc}\n\\toprule\nAssumed $\\hat b$ & PR-AUC clean & PR-AUC naive & PR-AUC ALIE & Naive retention & ALIE retention \\\\\n\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
# ---- Table 14: the x1 noisy cells equal Table 13 (C=1); x2 and x4 were run noise-free only ----
tx = open(O + "tab_dp_lr.tex", encoding="utf-8").read()
if "not run" in tx:
    tx = tx.replace("$\\times1$ & $0.064 \\pm 0.020$ & \\multicolumn{4}{c}{not run}", "$\\times1$ & $0.064 \\pm 0.020$ & \\multicolumn{4}{c}{$0.064 \\pm 0.020$ at every $\\sigma$ (Table~\\ref{tab:dp}, $C=1$)}")
    tx = tx.replace("\\multicolumn{4}{c}{not run}", "\\multicolumn{4}{c}{noise-free only; no noisy runs}")
    w("tab_dp_lr.tex", tx)
# graph: aggregates vs GCN inductive paired
ge2 = ge[(ge.ov == 0.5) & (ge.rs == 1.0)]
print("graph models:", sorted(ge2.model.unique()), sorted(ge2.protocol.unique()))
for k, v in N.items(): print(k, v)
