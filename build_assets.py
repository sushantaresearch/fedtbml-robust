"""Builds every revision table (LaTeX) and every prose number from results_rev/*.csv. Nothing is typed by hand."""
import os, json, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci
import dp_accountant as dpa

R, OUT = "results_rev/", "manuscript_rev/"
os.makedirs(OUT, exist_ok=True)
N = {}                                   # prose numbers
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]
NAME = {"fedavg": "FedAvg", "trimmed": r"Trimmed mean ($\beta{=}0.2$)", "krum": "Multi-Krum",
        "median": "Coord.\\ median", "geomed": "Geometric median"}
f3 = lambda x: f"{x:.3f}"
pm = lambda a: "${:.3f} \\pm {:.3f}$".format(*mean_ci(np.asarray(a, float)))
def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj
def pfmt(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
SHORT = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geometric median"}
def tab(name, body): open(OUT + name, "w", encoding="utf-8").write(body)

# ------------------------------------------------------------------ frontier (absolute) + baselines
fe = pd.read_csv(R + "frontier_ext.csv"); bl = pd.read_csv(R + "baselines.csv")
def sel(d, **kw):
    m = np.ones(len(d), bool)
    for k, v in kw.items(): m &= (d[k] == v).values
    return d[m].sort_values("seed")
for a in AG:
    cl = sel(fe, agg=a, attack="clean").ap.values
    for k in ("clean", "boost", "alie"):
        g = sel(fe, agg=a, attack=k)
        m, h = mean_ci(g.ap.values); N[f"ap_{a}_{k}"] = f3(m); N[f"apci_{a}_{k}"] = f3(h)
        N[f"rec_{a}_{k}"] = f3(g.rec5.mean()); N[f"fn_{a}_{k}"] = f"{g.fn5.mean():.0f}"; N[f"npos"] = f"{g.npos.mean():.0f}"
        N[f"ret_{a}_{k}"] = f3(mean_ci(g.ap.values / cl)[0])
rows = []
for a in AG:
    c, b, l = (sel(fe, agg=a, attack=k) for k in ("clean", "boost", "alie"))
    rows.append(f"{NAME[a]} & {pm(c.ap)} & {pm(b.ap)} & {pm(l.ap)} & {f3(c.rec5.mean())} & {f3(l.rec5.mean())} & {l.fn5.mean():.0f} \\\\")
for lab, key in (("Central logistic regression (pooled data)", "central_lr"), ("Central boosted trees (pooled data)", "central_hgb"),
                 ("Local-only logistic regression (mean of 8 clients)", "local_only_lr")):
    g = bl[bl["model"] == key]; N[f"bl_{key}"] = f3(g.ap.mean()); N[f"blrec_{key}"] = f3(g.rec5.mean())
    rows.append(f"{lab} & {pm(g.ap)} & -- & -- & {f3(g.rec5.mean())} & -- & -- \\\\")
tab("tab_frontier_abs.tex", "\\begin{tabular}{lcccccc}\n\\toprule\n"
    "System & PR-AUC clean & PR-AUC naive & PR-AUC ALIE & Recall@5\\% clean & Recall@5\\% ALIE & Missed (ALIE) \\\\\n\\midrule\n"
    + "\n".join(rows[:5]) + "\n\\midrule\n" + "\n".join(rows[5:]) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ paired comparisons
lines = []
for a, b in itertools.combinations(AG, 2):
    cells = []
    for atk in ("boost", "alie"):
        W = fe[fe.attack == atk].pivot(index="seed", columns="agg", values="ap")
        cells.append((atk, W[a].values, W[b].values))
    lines.append((a, b, cells))
res = {}
for atk in ("boost", "alie"):
    W = fe[fe.attack == atk].pivot(index="seed", columns="agg", values="ap")
    rr = []
    for a, b in itertools.combinations(AG, 2):
        d = (W[a] - W[b]).values; n = len(d)
        h = d.std(ddof=1) / np.sqrt(n) * stats.t.ppf(0.975, n - 1)
        pv = stats.ttest_rel(W[a], W[b]).pvalue
        if not np.isfinite(pv): pv = 1.0   # identical in every seed (zero differences): no evidence of a difference
        rr.append((a, b, d.mean(), h, pv))
    adj = holm([r[4] for r in rr])
    for r, ah in zip(rr, adj):
        res[(atk, r[0], r[1])] = (r[2], r[3], ah)
        N[f"d_{atk}_{r[0]}_{r[1]}"] = f"{r[2]:+.3f}"; N[f"dci_{atk}_{r[0]}_{r[1]}"] = f3(r[3]); N[f"dp_{atk}_{r[0]}_{r[1]}"] = pfmt(ah)
rows = []
for a, b in itertools.combinations(AG, 2):
    c = []
    for atk in ("boost", "alie"):
        m, h, ah = res[(atk, a, b)]; c.append(f"${m:+.3f}\\ [\\pm{h:.3f}]$ & {pfmt(ah)}")
    rows.append(SHORT[a] + ' $-$ ' + SHORT[b] + f" & {c[0]} & {c[1]} \\\\")
tab("tab_paired.tex", "\\begin{tabular}{lcccc}\n\\toprule\n& \\multicolumn{2}{c}{Naive (model replacement)} & \\multicolumn{2}{c}{Adaptive (ALIE)} \\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nPair (A $-$ B) & Mean diff.\\ [95\\% CI] & Holm $p$ & Mean diff.\\ [95\\% CI] & Holm $p$ \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Multi-Krum f
kf = pd.read_csv(R + "krumf.csv"); rows = []
for f in (1, 2, 3, 4):
    cl = sel(kf, f=f, attack="clean"); b = sel(kf, f=f, attack="boost"); l = sel(kf, f=f, attack="alie")
    N[f"kf_ret_alie_{f}"] = f3((l.ap.values / cl.ap.values).mean()); N[f"kf_ap_alie_{f}"] = f3(l.ap.mean()); N[f"kf_ap_clean_{f}"] = f3(cl.ap.mean())
    N[f"kf_ret_boost_{f}"] = f3((b.ap.values / cl.ap.values).mean())
    rows.append(f"{f} & {pm(cl.ap)} & {pm(b.ap)} & {pm(l.ap)} & {f3((l.ap.values / cl.ap.values).mean())} \\\\")
tab("tab_krumf.tex", "\\begin{tabular}{ccccc}\n\\toprule\nAssumed $f$ & PR-AUC clean & PR-AUC naive & PR-AUC ALIE & ALIE retention \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ attack scale, one attacker
bs = pd.read_csv(R + "boost_scale.csv"); SC = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]; rows = []
for a in ("fedavg", "trimmed", "krum", "median"):
    cl = bs[(bs["agg"] == a) & (bs.scale == 0.0)].ap
    cells = [f3(bs[(bs["agg"] == a) & (bs.scale == s)].ap.mean()) for s in SC]
    for s in SC: N[f"bs_{a}_{s}"] = f3(bs[(bs["agg"] == a) & (bs.scale == s)].ap.mean())
    N[f"bs_{a}_clean"] = f3(cl.mean())
    rows.append(f"{NAME[a]} & {f3(cl.mean())} & " + " & ".join(cells) + " \\\\")
tab("tab_scale.tex", "\\begin{tabular}{lccccccc}\n\\toprule\nAggregator & No attack & " + " & ".join(f"${8*s:g}\\times$" for s in SC) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ targeted corridor
tg = pd.read_csv(R + "targeted.csv"); rows = []
N["tg_lines"] = f"{tg.n_target_lines.mean():.0f}"; N["tg_share"] = f"{100*tg.share_rows_in_corridor.mean():.0f}"
for a in AG:
    cl = sel(tg, agg=a, mode="clean"); g1 = sel(tg, agg=a, mode="gamma1"); g4 = sel(tg, agg=a, mode="gamma4")
    for nm, g in (("clean", cl), ("g1", g1), ("g4", g4)):
        N[f"tg_in_{a}_{nm}"] = f3(g.rec5_in.mean()); N[f"tg_out_{a}_{nm}"] = f3(g.rec5_out.mean())
    for nm, g in (("g1", g1), ("g4", g4)):
        d = cl.rec5_in.values - g.rec5_in.values; n = len(d)
        N[f"tg_loss_{a}_{nm}"] = f3(d.mean()); N[f"tg_losp_{a}_{nm}"] = pfmt(stats.ttest_rel(cl.rec5_in.values, g.rec5_in.values).pvalue)
    rows.append(f"{NAME[a]} & {f3(cl.rec5_in.mean())} & {f3(g1.rec5_in.mean())} & {f3(g4.rec5_in.mean())} & {f3(cl.rec5_out.mean())} & {f3(g1.rec5_out.mean())} & {f3(g4.rec5_out.mean())} \\\\")
tab("tab_targeted.tex", "\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{3}{c}{Recall@5\\%, target lines} & \\multicolumn{3}{c}{Recall@5\\%, other lines} \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nAggregator & Clean & $\\gamma{=}1$ & $\\gamma{=}4$ & Clean & $\\gamma{=}1$ & $\\gamma{=}4$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ prevalence x heterogeneity
pv = pd.read_csv(R + "prev.csv"); rows = []; gaps = []; krum_ahead = 0; fed_ahead = 0
for (prev, het), g in pv.groupby(["prev", "het"], sort=False):
    c = lambda a, k: sel(g, agg=a, attack=k).ap.values
    kb, fb = c("krum", "boost"), c("fedavg", "boost")
    d = kb - fb; p = stats.ttest_rel(kb, fb).pvalue; gaps.append((d.mean(), p))
    fed_ahead += int(c("fedavg", "alie").mean() > c("krum", "alie").mean())
    rows.append(f"{100*g.realised_prev.mean():.2f}\\% & {het:g} & {f3(c('fedavg','clean').mean())} & {f3(c('fedavg','alie').mean())} & "
                f"{f3(c('krum','clean').mean())} & {f3(c('krum','alie').mean())} & {d.mean():+.3f} \\\\")
    N[f"pv_{prev:g}_{het:g}_fedavg_clean"] = f3(c('fedavg','clean').mean())
    N[f"pv_{prev:g}_{het:g}_fedavg_alie"] = f3(c('fedavg','alie').mean()); N[f"pv_{prev:g}_{het:g}_krum_alie"] = f3(c('krum','alie').mean())
    N[f"pv_{prev:g}_{het:g}_real"] = f"{100*g.realised_prev.mean():.2f}"
N["pv_gap_min"] = f"{min(x[0] for x in gaps):+.3f}"; N["pv_gap_max"] = f"{max(x[0] for x in gaps):+.3f}"; N["pv_gap_pmax"] = pfmt(max(x[1] for x in gaps))
N["pv_fed_ahead"] = str(fed_ahead); N["pv_cells"] = str(len(rows))
tab("tab_prev.tex", "\\begin{tabular}{ccccccc}\n\\toprule\nPrevalence & $h$ & FedAvg clean & FedAvg ALIE & Multi-Krum clean & Multi-Krum ALIE & Multi-Krum $-$ FedAvg, naive \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ public synthetic data (DATE)
dt = pd.read_csv(R + "date_transfer.csv"); rows = []
N["date_prev"] = f"{100*dt.prev.mean():.1f}"
def dsel(m, k): return sel(dt, model=m, attack=k)
for lab, m, k in (("Central logistic regression", "central_lr", "none"), ("Central boosted trees", "central_hgb", "none"),
                  ("Local-only logistic regression", "local_only_lr", "none"), ("FedAvg, clean", "fedavg", "clean"),
                  ("FedAvg, naive attack", "fedavg", "boost"), ("Trimmed mean, naive attack", "trimmed", "boost"),
                  ("Multi-Krum, naive attack", "krum", "boost"), ("FedAvg, ALIE", "fedavg", "alie"), ("Multi-Krum, ALIE", "krum", "alie")):
    g = dsel(m, k); rows.append(f"{lab} & {pm(g.ap)} & {f3(g.rec5.mean())} \\\\")
    N[f"dt_{m}_{k}"] = f3(g.ap.mean())
tab("tab_date.tex", "\\begin{tabular}{lcc}\n\\toprule\nSystem & PR-AUC & Recall@5\\% \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ graph evaluation
ge = pd.read_csv(R + "graph_eval.csv"); ga = pd.read_csv(R + "graph_ablation.csv"); gall = pd.concat([ge, ga])
PR = ["random_trans", "ring_trans", "ring_induc"]
MODELS = [("lr", "Logistic regression"), ("hgb", "Boosted trees (declaration features)"), ("sgc", "Linear graph smoothing ($\\hat A^2X$)"),
          ("count_only", "Boosted trees, entity counts only"), ("ent_no_count", "Boosted trees, entity aggregates, no counts"),
          ("entity_hgb", "Boosted trees, entity aggregates and counts"), ("gcn", "GCN reference system")]
blocks = []
for ov in (0.5, 0.0):
    rows = []
    for key, lab in MODELS:
        c = []
        for pr in PR:
            v = sel(gall, protocol=pr, rs=1.0, ov=ov, model=key).ap.values
            c.append(pm(v)); N[f"gr_{pr}_{ov:g}_{key}"] = f3(v.mean())
        rows.append(f"{lab} & " + " & ".join(c) + " \\\\")
    blocks.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{Entity overlap $o={ov:g}$}}}} \\\\\n" + "\n".join(rows))
tab("tab_graph.tex", "\\begin{tabular}{lccc}\n\\toprule\nModel & Random split (transductive) & Ring-disjoint (transductive) & Ring-disjoint (inductive) \\\\\n\\midrule\n"
    + blocks[0] + "\n\\midrule\n" + blocks[1] + "\n\\bottomrule\n\\end{tabular}\n")
for pr in PR:
    W = ge[(ge.protocol == pr) & (ge.rs == 1.0) & (ge.ov == 0.5)].pivot(index="seed", columns="model", values="ap")
    d = (W["gcn"] - W["lr"]).values; N[f"gd_lr_{pr}"] = f"{d.mean():+.3f}"; N[f"gdp_lr_{pr}"] = pfmt(stats.ttest_rel(W["gcn"], W["lr"]).pvalue)
N["g_npos"] = f"{ge.npos.mean():.0f}"; N["g_ntest"] = f"{ge.n_test.mean():.0f}"
N["g_rs0_lr"] = f3(sel(ge, protocol="random_trans", rs=0.0, ov=0.5, model="lr").ap.mean()); N["g_rs0_gcn"] = f3(sel(ge, protocol="random_trans", rs=0.0, ov=0.5, model="gcn").ap.mean())
N["g_ov1_gcn"] = f3(sel(ge, protocol="random_trans", rs=1.0, ov=1.0, model="gcn").ap.mean()); N["g_ov1_lr"] = f3(sel(ge, protocol="random_trans", rs=1.0, ov=1.0, model="lr").ap.mean())
N["g_ov1_ent"] = f3(sel(ge, protocol="random_trans", rs=1.0, ov=1.0, model="entity_hgb").ap.mean())

# ------------------------------------------------------------------ differential privacy
dc = pd.read_csv(R + "dp_clip.csv"); ds = pd.read_csv(R + "dp_sampler.csv")
steps, q = dpa.steps_from_config(2100, 256, 3, 8); SIG = [0.0, 0.5, 1.0, 2.0, 4.0]; CL = [0.5, 1.0, 5.0, 25.0, 100.0]
EPS = {s: dpa.compute_epsilon(s, q, steps) for s in SIG if s > 0}
for s, e in EPS.items(): N[f"eps_{s:g}"] = f"{e:.2f}"
N["dp_steps"] = str(steps); N["dp_q"] = f"{q:.3f}"
rows = []
for C in CL:
    c = []
    for s in SIG:
        v = dc[(dc["clip"] == C) & (dc["sigma"] == s)].ap.values; c.append(pm(v)); N[f"dp_{C:g}_{s:g}"] = f3(v.mean())
    rows.append(f"{C:g} & " + " & ".join(c) + " \\\\")
tab("tab_dp.tex", "\\begin{tabular}{cccccc}\n\\toprule\nClip $C$ & No noise ($\\sigma{=}0$) & $\\varepsilon\\approx" + N["eps_0.5"] + "$ & $\\varepsilon\\approx" + N["eps_1"] + "$ & $\\varepsilon\\approx" + N["eps_2"] + "$ & $\\varepsilon\\approx" + N["eps_4"] + "$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
N["dp_nodp"] = f3(ds[ds.sigma == 0.0].ap.mean())
for smp in ("poisson", "shuffle"):
    N[f"dps_{smp}"] = f3(ds[(ds.sampler == smp) & (ds.sigma > 0)].ap.mean())
# figure (greyscale-safe: markers and line styles differ)
import matplotlib; matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"] = 42; import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.17, 3.1)); xs = np.arange(len(SIG))
sty = {0.5: ("o", ":", "0.6"), 1.0: ("s", "-", "0.0"), 5.0: ("^", "--", "0.3"), 25.0: ("D", "-.", "0.45"), 100.0: ("v", (0, (1, 1)), "0.75")}
for C in CL:
    mm = [mean_ci(dc[(dc["clip"] == C) & (dc["sigma"] == s)].ap.values) for s in SIG]
    mk, ls, col = sty[C]; ax.errorbar(xs, [m[0] for m in mm], yerr=[m[1] for m in mm], marker=mk, ls=ls, color=col, capsize=2, lw=1.4, ms=5, label=f"$C={C:g}$")
ax.axhline(float(N["dp_nodp"]), color="k", lw=0.8, ls=(0, (5, 3))); ax.text(0.02, float(N["dp_nodp"]) + 0.015, "no DP", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(["no noise\n(non-private)"] + [f"$\\varepsilon\\approx${N[f'eps_{s:g}']}" for s in SIG[1:]], fontsize=8)
ax.set_ylabel("PR-AUC (clean FedAvg)", fontsize=9); ax.set_xlabel("Noise condition and per-run $\\varepsilon$ (noise multiplier increases to the right)", fontsize=9)
ax.set_ylim(0, 0.88); ax.legend(fontsize=8, ncol=5, frameon=False, loc="upper center"); ax.tick_params(labelsize=8)
fig.tight_layout(); os.makedirs(OUT + "results", exist_ok=True); fig.savefig(OUT + "results/fig_dp.pdf"); plt.close(fig)

json.dump(N, open(OUT + "numbers.json", "w"), indent=1)
print("wrote", len([f for f in os.listdir(OUT) if f.startswith("tab_")]), "tables,", len(N), "numbers, results/fig_dp.pdf")
