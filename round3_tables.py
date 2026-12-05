"""Round 3 tables from results_rev/r3_*.csv (nothing typed by hand). Writes manuscript_rev/tab_r3_*.tex and r3_numbers.json."""
import json, itertools, numpy as np, pandas as pd
import os; os.makedirs('manuscript_rev', exist_ok=True)
from scipy import stats
from phase1 import mean_ci
R, O = "results_rev/", "manuscript_rev/"
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]
NM = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geom.\\ median"}
pm = lambda a: "${:.3f} \\pm {:.3f}$".format(*mean_ci(np.asarray(a, float)))
f3 = lambda x: f"{x:.3f}"
def w(name, body): open(O + name, "w", encoding="utf-8").write(body)
N = {}
def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj

# ---- A: Multi-Krum selection log
a = pd.read_csv(R + "r3_krum_select.csv"); lab = {("alie", 1.0): "ALIE $z{=}1$", ("alie", 1.5): "ALIE $z{=}1.5$", ("alie", 3.0): "ALIE $z{=}3$", ("boost", 0.0): "Model replacement", ("label", 0.0): "Label flip", ("signflip", 0.0): "Sign flip"}
rows = []
for (att, z), nm in lab.items():
    g = a[(a.attack == att) & (a.z == z)]; tot = g.rounds.sum()
    s2, s1, s0 = g.r_mal2.sum() / tot, g.r_mal1.sum() / tot, g.r_mal0.sum() / tot
    rows.append(f"{nm} & {g.ap.mean():.3f} & {100*s2:.1f} & {100*s1:.1f} & {100*s0:.1f} \\\\")
    k = {"alie": f"alie{str(z).replace('.', '')}", "boost": "boost", "label": "label", "signflip": "sign"}[att]
    N[f"sel_{k}_2"], N[f"sel_{k}_1"], N[f"sel_{k}_0"], N[f"sel_{k}_ap"] = round(100*s2, 1), round(100*s1, 1), round(100*s0, 1), round(g.ap.mean(), 3)
w("tab_r3_select.tex", "\\begin{tabular}{lcccc}\n\\toprule\nAttack & PR-AUC & \\shortstack{Both selected\\\\are malicious (\\%)} & \\shortstack{One selected\\\\is malicious (\\%)} & \\shortstack{No malicious\\\\selected (\\%)} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# label flip equals model replacement in every seed?
lf = a[a.attack == "label"].sort_values("seed").ap.values; br = a[a.attack == "boost"].sort_values("seed").ap.values
N["label_eq_boost_maxdiff"] = float(np.max(np.abs(lf - br)))

# ---- B: Multi-Krum m sensitivity
b = pd.read_csv(R + "r3_krum_m.csv"); rows = []
for m in (1, 2, 4, 6):
    c = []
    for lr in (0.2, 4.0):
        for att in ("clean", "boost", "alie"):
            g = b[(b.lr == lr) & (b.m == m) & (b.attack == att)].sort_values("seed").ap.values; c.append(pm(g)); N[f"m{m}_lr{lr}_{att}"] = round(float(g.mean()), 3)
    rows.append(f"{m} & " + " & ".join(c) + " \\\\")
w("tab_r3_krum_m.tex", "\\begin{tabular}{ccccccc}\n\\toprule\n & \\multicolumn{3}{c}{Local learning rate $0.2$} & \\multicolumn{3}{c}{Local learning rate $4.0$} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n$m$ & Clean & Naive & ALIE & Clean & Naive & ALIE \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
fe = pd.read_csv(R + "frontier_ext.csv")
def col(d, **kw):
    m = np.ones(len(d), bool)
    for k, v in kw.items(): m &= (d[k] == v).values
    return d[m].sort_values("seed").ap.values
for att in ("clean", "boost", "alie"):
    x6, x2 = col(b, lr=0.2, m=6, attack=att), col(b, lr=0.2, m=2, attack=att); t = stats.ttest_rel(x6, x2)
    N[f"m6_minus_m2_{att}"] = round(float((x6 - x2).mean()), 3); N[f"m6_minus_m2_{att}_p"] = round(float(t.pvalue), 3)
for ag in ("fedavg", "median", "geomed", "trimmed"):
    x6 = col(b, lr=0.2, m=6, attack="alie"); o = col(fe, **{"agg": ag, "attack": "alie"}); t = stats.ttest_rel(o, x6)
    N[f"alie_{ag}_minus_m6"] = round(float((o - x6).mean()), 3); N[f"alie_{ag}_minus_m6_p"] = round(float(t.pvalue), 3)
cl6 = col(b, lr=0.2, m=6, attack="clean"); N["m6_alie_retention"] = round(float((col(b, lr=0.2, m=6, attack="alie") / cl6).mean()), 3); N["m6_boost_retention"] = round(float((col(b, lr=0.2, m=6, attack="boost") / cl6).mean()), 3)

# ---- C: converged regime
c = pd.read_csv(R + "r3_converged.csv"); rows = []
for bb in (2, 3):
    for z in (1.0, 2.0, 3.0):
        g = c[(c.b == bb) & (c.z == z)]; cells = []
        for ag in AG:
            v = g[g["agg"] == ag].sort_values("seed").ap.values; cells.append(pm(v)); N[f"conv_b{bb}_z{str(z).replace('.0','')}_{ag}"] = round(float(v.mean()), 3)
        rows.append(f"{bb} & {z:g} & " + " & ".join(cells) + " \\\\")
    if bb == 2: rows.append("\\midrule")
w("tab_r3_converged.tex", "\\begin{tabular}{cc" + "c" * 5 + "}\n\\toprule\n$b$ & $z$ & " + " & ".join(NM[x] for x in AG) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
g = c[(c.b == 3) & (c.z == 2.0)]
for ag in ("fedavg", "median", "geomed", "trimmed"):
    x = g[g["agg"] == ag].sort_values("seed").ap.values; k = g[g["agg"] == "krum"].sort_values("seed").ap.values; d = x - k; t = stats.ttest_rel(x, k)
    N[f"conv_b3z2_{ag}_minus_krum"] = round(float(d.mean()), 3); N[f"conv_b3z2_{ag}_minus_krum_ci"] = round(float(stats.t.ppf(.975, 9) * d.std(ddof=1) / np.sqrt(10)), 3); N[f"conv_b3z2_{ag}_minus_krum_p"] = float(t.pvalue)
g = c[(c.b == 3) & (c.z == 3.0)]
for ag in ("fedavg", "trimmed"):
    x = g[g["agg"] == ag].sort_values("seed").ap.values; k = g[g["agg"] == "median"].sort_values("seed").ap.values; d = x - k; t = stats.ttest_rel(x, k)
    N[f"conv_b3z3_{ag}_minus_median"] = round(float(d.mean()), 3); N[f"conv_b3z3_{ag}_minus_median_p"] = float(t.pvalue)

# ---- D: replication on fresh seeds
d = pd.read_csv(R + "r3_replication.csv"); rows = []
for ag in AG:
    cells = [pm(col(d, **{"agg": ag, "attack": at})) for at in ("clean", "boost", "alie")]
    for at, v in zip(("clean", "boost", "alie"), cells): pass
    for at in ("clean", "boost", "alie"): N[f"rep_{ag}_{at}"] = round(float(col(d, **{"agg": ag, "attack": at}).mean()), 3)
    cl = col(d, **{"agg": ag, "attack": "clean"}); rets = [mean_ci(col(d, **{"agg": ag, "attack": at}) / cl)[0] for at in ("boost", "alie")]
    rows.append(f"{NM[ag]} & " + " & ".join(cells) + f" & {rets[0]:.3f} & {rets[1]:.3f} \\\\")
w("tab_r3_repl.tex", "\\begin{tabular}{lccccc}\n\\toprule\nAggregator & Clean & Naive & ALIE & \\shortstack{Naive\\\\retention} & \\shortstack{ALIE\\\\retention} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
for at in ("alie",):
    W = d[d.attack == at].pivot(index="seed", columns="agg", values="ap"); rr = []
    for A, B in itertools.combinations(AG, 2):
        t = stats.ttest_rel(W[A], W[B]); rr.append((A, B, float((W[A] - W[B]).mean()), float(t.pvalue)))
    adj = holm([x[3] for x in rr])
    for x, ah in zip(rr, adj): N[f"rep_alie_{x[0]}_minus_{x[1]}"] = round(x[2], 3); N[f"rep_alie_{x[0]}_minus_{x[1]}_holm"] = float(ah)
N["rep_nseeds"] = int(d.seed.nunique()); N["rep_krum_lowest_alie"] = bool(min(AG, key=lambda x: N[f"rep_{x}_alie"]) == "krum")
N["rep_boost_fedavg_trim_max"] = max(N["rep_fedavg_boost"], N["rep_trimmed_boost"])

# ---- E: logit check
l = pd.read_csv(R + "r3_logit_check.csv"); rows = []
for ag in ("fedavg", "trimmed"):
    for at in ("clean", "boost"):
        g = l[(l["agg"] == ag) & (l.attack == at)].sort_values("seed"); r0 = fe[(fe["agg"] == ag) & (fe.attack == at)].sort_values("seed")
        rows.append(f"{NM[ag]} & {'model replacement' if at == 'boost' else 'clean'} & {r0.ap.mean():.3f} & {g.ap_logit.mean():.3f} & {g.w_norm.mean():.1f} \\\\")
        N[f"logit_{ag}_{at}_rep"], N[f"logit_{ag}_{at}_logit"], N[f"logit_{ag}_{at}_wnorm"] = round(float(r0.ap.mean()), 3), round(float(g.ap_logit.mean()), 3), round(float(g.w_norm.mean()), 1)
m_ = l.merge(fe, on=["agg", "attack", "seed"]); m_["dd"] = (m_.ap_logit - m_.ap).abs()
N["logit_maxdiff_other"] = round(float(m_[~((m_.attack == "boost") & m_["agg"].isin(["fedavg", "trimmed"]))].dd.max()), 6)
N["logit_maxdiff_boost_fedavg_trim"] = round(float(m_[(m_.attack == "boost") & m_["agg"].isin(["fedavg", "trimmed"])].dd.max()), 4)
w("tab_r3_logit.tex", "\\begin{tabular}{llcccc}\n\\toprule\nAggregator & Condition & \\shortstack{PR-AUC\\\\(reported)} & \\shortstack{PR-AUC\\\\(raw logits)} & \\shortstack{Mean\\\\$\\|w\\|_2$} \\\\\n\\midrule\n".replace("cccc", "ccc") + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump(N, open("r3_numbers.json", "w"), indent=1)
print(json.dumps(N, indent=1))
