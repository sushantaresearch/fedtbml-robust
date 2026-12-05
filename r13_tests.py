"""Round 13 analyses A, B and the summary of C (design lock: DESIGN_LOCK_round13.md).
Writes results_rev/r13_tests.csv and results_rev/r13_numbers.json from stored per-seed results.  python r13_tests.py
"""
import json, itertools, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats

R = "results_rev/"
AGGS = ["fedavg", "trimmed", "krum", "median", "geomed"]

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (n - i) * p[j])); adj[j] = run
    return adj

def tests(a, b):
    d = a - b
    if np.all(d == 0): return float(d.mean()), 1.0, 1.0
    pt = stats.ttest_rel(a, b).pvalue
    try: pw = stats.wilcoxon(a, b).pvalue
    except ValueError: pw = 1.0
    return float(d.mean()), float(pt), float(pw)

def family(W, label, attack, seeds, rows):
    out = []
    for a, b in itertools.combinations(AGGS, 2):
        if a not in W or b not in W: continue
        m, pt, pw = tests(W[a].values, W[b].values); out.append([a, b, m, pt, pw])
    ht = holm([r[3] for r in out]); hw = holm([r[4] for r in out])
    for r, x, y in zip(out, ht, hw):
        rows.append({"family": label, "attack": attack, "seeds": seeds, "A": r[0], "B": r[1], "mean_diff": r[2],
                     "p_t": r[3], "holm_t": x, "p_w": r[4], "holm_w": y})

rows = []
fe = pd.read_csv(R + "frontier_ext.csv"); rep = pd.read_csv(R + "r3_replication.csv")
lg = pd.read_csv(R + "r3_logit_check.csv"); lf = pd.read_csv(R + "r3_logit_fresh.csv")
for att in ("boost", "alie"):
    family(fe[fe.attack == att].pivot(index="seed", columns="agg", values="ap"), "A_sigmoid", att, "0-9", rows)
    family(rep[rep.attack == att].pivot(index="seed", columns="agg", values="ap"), "A_sigmoid", att, "10-29", rows)
    family(lg[lg.attack == att].pivot(index="seed", columns="agg", values="ap_logit"), "B_logit", att, "0-9", rows)
W = lf[lf.attack == "boost"].pivot(index="seed", columns="agg", values="ap_logit")
family(W, "B_logit", "boost", "10-29", rows)
T = pd.DataFrame(rows)

# C: non-identical ALIE
C = pd.read_csv(R + "r13_alie_noniid.csv"); r2 = pd.read_csv(R + "r2_eval.csv")
num = {"A_B": {}, "C": {}}
for _, r in T.iterrows():
    num["A_B"][f"{r.family}|{r.attack}|{r.seeds}|{r.A}-{r.B}"] = {k: round(float(r[k]), 4) for k in ("mean_diff", "p_t", "holm_t", "p_w", "holm_w")}
san = {}
for lr in (0.2, 4.0):
    ref = (fe[fe.attack == "alie"] if lr == 0.2 else r2[(r2.lr == 4.0) & (r2.attack == "alie")]).set_index(["agg", "seed"]).ap
    got = C[(C.lr == lr) & (C.tau == 0.0)].set_index(["agg", "seed"]).ap
    san[str(lr)] = float((got - ref.reindex(got.index)).abs().max())
num["C"]["sanity_tau0_maxabsdiff"] = san
ctab = []
for lr in (0.2, 4.0):
    cl = (fe[fe.attack == "clean"] if lr == 0.2 else r2[(r2.lr == 4.0) & (r2.attack == "clean")]).set_index(["agg", "seed"]).ap
    for tau in (0.0, 0.5, 1.0):
        g = C[(C.lr == lr) & (C.tau == tau)]
        Wt = g.pivot(index="seed", columns="agg", values="ap")
        for agg in AGGS:
            v = Wt[agg].values; h = v.std(ddof=1) / np.sqrt(len(v)) * stats.t.ppf(0.975, len(v) - 1)
            ret = (g[g["agg"] == agg].set_index("seed").ap / cl.xs(agg, level="agg")).values
            ctab.append({"lr": lr, "tau": tau, "agg": agg, "mean": float(v.mean()), "ci": float(h), "ret": float(ret.mean())})
        lowest = min(AGGS, key=lambda a: Wt[a].mean())
        key = f"lr{lr}_tau{tau}"
        num["C"][key] = {"lowest": lowest, "means": {a: round(float(Wt[a].mean()), 4) for a in AGGS},
                         "min_mean": round(float(min(Wt[a].mean() for a in AGGS)), 4)}
        k = g[g["agg"] == "krum"]
        num["C"][key]["krum_rounds_mal_any"] = int(k.r_mal_any.sum()); num["C"][key]["krum_rounds"] = int(k.rounds.sum())
        num["C"][key]["krum_rounds_mal2"] = int(k.r_mal2.sum())
        rr_ = []; family(Wt, "C", "alie", f"lr{lr}_tau{tau}", rr_)
        num["C"][key]["krum_contrasts"] = {f"{r['A']}-{r['B']}": {x: round(r[x], 4) for x in ("mean_diff", "p_t", "holm_t", "p_w", "holm_w")}
                                           for r in rr_ if "krum" in (r["A"], r["B"])}
        rows += rr_
pd.DataFrame(rows).to_csv(R + "r13_tests.csv", index=False)
pd.DataFrame(ctab).to_csv(R + "r13_alie_noniid_summary.csv", index=False)
json.dump(num, open(R + "r13_numbers.json", "w"), indent=1)
print("sanity", san)
for lr in (0.2, 4.0):
    for tau in (0.0, 0.5, 1.0):
        k = num["C"][f"lr{lr}_tau{tau}"]; print(lr, tau, k["lowest"], k["means"], "krum mal-any", k["krum_rounds_mal_any"], "/", k["krum_rounds"])
