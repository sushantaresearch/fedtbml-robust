"""Round 3b: numbers for the Supplement text, computed from existing results (no training). Writes r3_extra_numbers.json."""
import json, itertools, numpy as np, pandas as pd
from scipy import stats
R = "results_rev/"
def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj
def paired(x, y):
    d = np.asarray(x) - np.asarray(y); n = len(d); t = stats.ttest_rel(x, y)
    return dict(diff=float(d.mean()), ci=float(stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)), p=float(t.pvalue), n=n)
def col(d, **kw):
    m = np.ones(len(d), bool)
    for k, v in kw.items(): m &= (d[k] == v).values
    return d[m].sort_values("seed").ap.values
N = {}
b = pd.read_csv(R + "r3_krum_m.csv"); fe = pd.read_csv(R + "frontier_ext.csv")
# m contrasts, Holm within the two m=6 vs m=2 contrasts (ALIE, clean)
cs = {a: paired(col(b, lr=0.2, m=6, attack=a), col(b, lr=0.2, m=2, attack=a)) for a in ("alie", "clean")}
h = holm([cs["alie"]["p"], cs["clean"]["p"]]); cs["alie"]["holm2"], cs["clean"]["holm2"] = float(h[0]), float(h[1])
N["m6_vs_m2"] = cs
# m=6 Multi-Krum vs the four others under ALIE, Holm within the four
rows = {}
x6 = col(b, lr=0.2, m=6, attack="alie")
for ag in ("fedavg", "trimmed", "median", "geomed"):
    rows[ag] = paired(col(fe, **{"agg": ag, "attack": "alie"}), x6)
hh = holm([rows[a]["p"] for a in rows])
for a, v in zip(rows, hh): rows[a]["holm4"] = float(v)
N["m6_krum_vs_others_alie"] = rows
# attack-induced loss (clean minus ALIE) by m, for the table-free statement
N["loss_by_m"] = {int(m): float(col(b, lr=0.2, m=m, attack="clean").mean() - col(b, lr=0.2, m=m, attack="alie").mean()) for m in (1, 2, 4, 6)}
# b=3
c = pd.read_csv(R + "r3_converged.csv")
def cc(bb, z, ag): return c[(c.b == bb) & (c.z == z) & (c["agg"] == ag)].sort_values("seed").ap.values
k = cc(3, 2.0, "krum"); N["b3z2_krum_seed_values_sorted"] = [round(float(v), 3) for v in np.sort(k)]
N["b3z2_krum_median"] = float(np.median(k)); N["b3z2_krum_n_below_0.5"] = int((k < 0.5).sum())
rows = {}
for ag in ("fedavg", "trimmed", "median", "geomed"): rows[ag] = paired(cc(3, 2.0, ag), k)
hh = holm([rows[a]["p"] for a in rows])
for a, v in zip(rows, hh): rows[a]["holm4"] = float(v)
N["b3z2_vs_krum"] = rows
N["b3z3_fedavg_minus_median"] = paired(cc(3, 3.0, "fedavg"), cc(3, 3.0, "median"))
N["b3z3_trimmed_minus_median"] = paired(cc(3, 3.0, "trimmed"), cc(3, 3.0, "median"))
# fresh seeds
d = pd.read_csv(R + "r3_replication.csv")
W = d[d.attack == "alie"].pivot(index="seed", columns="agg", values="ap")
N["H2_fedavg_minus_krum_alie"] = paired(W["fedavg"].values, W["krum"].values)
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]; pr = []
for A, B in itertools.combinations(AG, 2): pr.append((A, B, stats.ttest_rel(W[A], W[B]).pvalue))
adj = holm([x[2] for x in pr]); N["rep_alie_holm_family_size"] = len(pr)
N["H2_holm"] = float([a for x, a in zip(pr, adj) if (x[0], x[1]) == ("fedavg", "krum")][0])
# H1 with Multi-Krum vs each other, paired, raw p
N["H1_krum_vs_each"] = {a: paired(W[a].values, W["krum"].values) for a in AG if a != "krum"}
# raw-logit retention seeds 0-9 and fresh-seed raw logit
l = pd.read_csv(R + "r3_logit_check.csv")
for ag in ("fedavg", "trimmed"):
    cl = l[(l["agg"] == ag) & (l.attack == "clean")].sort_values("seed"); bo = l[(l["agg"] == ag) & (l.attack == "boost")].sort_values("seed")
    N[f"logit_ret_{ag}_seeds0_9"] = float((bo.ap_logit.values / cl.ap_logit.values).mean())
    N[f"logit_{ag}_boost_min_max_seeds0_9"] = [float(bo.ap_logit.min()), float(bo.ap_logit.max())]
    N[f"logit_{ag}_boost_unique_scores_mean_seeds0_9"] = float(bo.n_unique.mean())
f = pd.read_csv(R + "r3_logit_fresh.csv")
for ag in ("fedavg", "trimmed"):
    cl = f[(f["agg"] == ag) & (f.attack == "clean")].sort_values("seed"); bo = f[(f["agg"] == ag) & (f.attack == "boost")].sort_values("seed")
    rep = d[(d["agg"] == ag) & (d.attack == "boost")].sort_values("seed").ap.values
    N[f"fresh_logit_{ag}_boost_mean"] = float(bo.ap_logit.mean()); N[f"fresh_logit_{ag}_boost_min_max"] = [float(bo.ap_logit.min()), float(bo.ap_logit.max())]
    N[f"fresh_logit_{ag}_boost_n"] = int(len(bo)); N[f"fresh_logit_{ag}_clean_mean"] = float(cl.ap_logit.mean())
    N[f"fresh_logit_{ag}_ret"] = float((bo.ap_logit.values / cl.ap_logit.values).mean())
    N[f"fresh_sigmoid_{ag}_boost_mean"] = float(rep.mean())
    N[f"fresh_logit_{ag}_n_below_0.05"] = int((bo.ap_logit.values <= 0.05).sum())
    N[f"fresh_logit_{ag}_unique_scores_mean"] = float(bo.n_unique.mean())
    N[f"fresh_logit_vs_sigmoid_clean_maxdiff_{ag}"] = float(np.abs(cl.ap_logit.values - d[(d["agg"] == ag) & (d.attack == "clean")].sort_values("seed").ap.values).max())
json.dump(N, open("r3_extra_numbers.json", "w"), indent=1)
print(json.dumps(N, indent=1))
