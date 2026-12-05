"""Round 15 analysis (design lock: DESIGN_LOCK_round15.md). No training.
Writes results_rev/r15_numbers.json, results_rev/r15_alie_noniid_fresh_summary.csv and results_rev/r15_tests.csv.
python r15_tests.py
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


def family(W, label):
    out = []
    for a, b in itertools.combinations(AGGS, 2):
        m, pt, pw = tests(W[a].values, W[b].values); out.append([a, b, m, pt, pw])
    ht = holm([r[3] for r in out]); hw = holm([r[4] for r in out])
    return [{"family": label, "A": r[0], "B": r[1], "mean_diff": r[2], "p_t": r[3], "holm_t": x, "p_w": r[4], "holm_w": y}
            for r, x, y in zip(out, ht, hw)]


C = pd.read_csv(R + "r15_alie_noniid_fresh.csv"); rep = pd.read_csv(R + "r3_replication.csv")
ref = rep[rep.attack == "alie"].set_index(["agg", "seed"]).ap
cl = rep[rep.attack == "clean"].set_index(["agg", "seed"]).ap
got = C[C.tau == 0.0].set_index(["agg", "seed"]).ap
num = {"sanity_tau0_maxabsdiff_vs_r3_replication": float((got - ref.reindex(got.index)).abs().max()),
       "n_runs": int(len(C)), "seeds": [int(C.seed.min()), int(C.seed.max())]}
rows, summ = [], []
for tau in (0.0, 0.5, 1.0):
    g = C[C.tau == tau]; W = g.pivot(index="seed", columns="agg", values="ap")
    for agg in AGGS:
        v = W[agg].values; h = v.std(ddof=1) / np.sqrt(len(v)) * stats.t.ppf(0.975, len(v) - 1)
        ret = (g[g["agg"] == agg].set_index("seed").ap / cl.xs(agg, level="agg")).dropna().values
        summ.append({"lr": 0.2, "tau": tau, "agg": agg, "mean": float(v.mean()), "ci": float(h), "ret": float(ret.mean()), "n": len(v)})
    fam = family(W, f"fresh_tau{tau}"); rows += fam
    k = g[g["agg"] == "krum"]
    num[f"tau{tau}"] = {"lowest": min(AGGS, key=lambda a: W[a].mean()),
                        "means": {a: round(float(W[a].mean()), 4) for a in AGGS},
                        "krum_rounds_mal_any": int(k.r_mal_any.sum()), "krum_rounds": int(k.rounds.sum()),
                        "krum_rounds_mal2": int(k.r_mal2.sum()),
                        "krum_contrasts": {f"{r['A']}-{r['B']}": {x: round(float(r[x]), 4) for x in ("mean_diff", "p_t", "holm_t", "p_w", "holm_w")}
                                           for r in fam if "krum" in (r["A"], r["B"])}}
pd.DataFrame(rows).to_csv(R + "r15_tests.csv", index=False)
pd.DataFrame(summ).to_csv(R + "r15_alie_noniid_fresh_summary.csv", index=False)
json.dump(num, open(R + "r15_numbers.json", "w"), indent=1)
print("sanity tau=0 vs r3_replication:", num["sanity_tau0_maxabsdiff_vs_r3_replication"], "runs", num["n_runs"])
for tau in (0.0, 0.5, 1.0):
    t = num[f"tau{tau}"]
    print(tau, "lowest", t["lowest"], t["means"], "krum mal-any", t["krum_rounds_mal_any"], "/", t["krum_rounds"])
    for k2, v in t["krum_contrasts"].items(): print("   ", k2, v)
