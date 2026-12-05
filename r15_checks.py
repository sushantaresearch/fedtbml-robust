"""Round 15 checks (no training). Prints the facts quoted in the round-15 text edits.
(1) Wilcoxon inputs: zero and tied paired differences in every pair of Table S17.
(2) Platform: the b=3, z=2 Multi-Krum contrasts and FedAvg minus median at z=3 on the Linux and laptop files.
(3) Retention of all five aggregators in Table S18 (lr 0.2).
(4) Naive retention of the trimmed mean at 1/8 malicious (fraction sweep).
python r15_checks.py
"""
import itertools, numpy as np, pandas as pd
from scipy import stats
R = "results_rev/"; AGGS = ["fedavg", "trimmed", "krum", "median", "geomed"]


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (n - i) * p[j])); adj[j] = run
    return adj


def scan(W, label):
    for a, b in itertools.combinations(AGGS, 2):
        if a not in W or b not in W: continue
        d = (W[a] - W[b]).values; z = int((d == 0).sum()); nz = d[d != 0]; ties = len(nz) - len(np.unique(np.abs(nz)))
        if z or ties: print("  ", label, a, b, "n", len(d), "zeros", z, "ties", ties)


print("(1) pairs with zero or tied differences (all others have none):")
fe = pd.read_csv(R + "frontier_ext.csv"); rep = pd.read_csv(R + "r3_replication.csv")
lg = pd.read_csv(R + "r3_logit_check.csv"); lf = pd.read_csv(R + "r3_logit_fresh.csv")
for att in ("boost", "alie"):
    scan(fe[fe.attack == att].pivot(index="seed", columns="agg", values="ap"), "sigmoid 0-9 " + att)
    scan(rep[rep.attack == att].pivot(index="seed", columns="agg", values="ap"), "sigmoid 10-29 " + att)
    scan(lg[lg.attack == att].pivot(index="seed", columns="agg", values="ap_logit"), "logit 0-9 " + att)
scan(lf[lf.attack == "boost"].pivot(index="seed", columns="agg", values="ap_logit"), "logit 10-29 boost")

print("(2) platform check of the inferences at rate 4.0:")
for f in ("r3_converged_linuxvm", "r3_converged"):
    d = pd.read_csv(R + f + ".csv"); g = d[(d.z == 2.0) & (d.b == 3)]
    k = g[g["agg"] == "krum"].sort_values("seed").ap.values; ps = []
    for a in ("fedavg", "trimmed", "median", "geomed"):
        x = g[g["agg"] == a].sort_values("seed").ap.values; ps.append(stats.ttest_rel(x, k).pvalue)
    g3 = d[(d.z == 3.0) & (d.b == 3)]
    fa = g3[g3["agg"] == "fedavg"].sort_values("seed").ap.values; me = g3[g3["agg"] == "median"].sort_values("seed").ap.values
    print("  ", f, "krum mean %.3f" % k.mean(), "Holm over 4:", np.round(holm(ps), 3), "| z=3 FedAvg-median p %.3f" % stats.ttest_rel(fa, me).pvalue)

print("(3) Table S18 retention at lr 0.2:")
s = pd.read_csv(R + "r13_alie_noniid_summary.csv")
print(s[s.lr == 0.2].pivot(index="agg", columns="tau", values="ret").round(3).to_string())

print("(4) trimmed-mean naive retention by malicious count (fraction sweep):")
d = pd.read_csv("results/fraction.csv"); c = d[(d.frac == 0) & (d.attack == "clean")].set_index(["agg", "seed"]).ap
for f in (1, 2):
    x = d[(d.frac == f) & (d.attack == "boost")].set_index(["agg", "seed"]).ap
    print("  ", f, "of 8:", (x / c.reindex(x.index)).groupby(level=0).mean().round(3).to_dict())

print("(5) ALIE strength sweep: z = 0 (malicious clients send the honest mean) against z = 1:")
z = pd.read_csv("results/zsweep.csv"); m = z.groupby(["agg", "z"]).ap.mean().unstack()
print(m[[0.0, 1.0]].round(4).to_string())
print("   drop from z=0 to z=1:", (m[0.0] - m[1.0]).round(4).to_dict())
print("   FedAvg minus Multi-Krum at z=0: %.4f, at z=1: %.4f" % (m.loc["fedavg", 0.0] - m.loc["krum", 0.0], m.loc["fedavg", 1.0] - m.loc["krum", 1.0]))
print("   trimmed minus Multi-Krum at z=0: %.4f, at z=1: %.4f" % (m.loc["trimmed", 0.0] - m.loc["krum", 0.0], m.loc["trimmed", 1.0] - m.loc["krum", 1.0]))
fr = pd.read_csv("results/frontier.csv"); print("   frontier ALIE means:", fr[fr.attack == "alie"].groupby("agg").ap.mean().round(4).to_dict())

print("(6) DP grid: sigma = 0 at C = 25 and C = 100, per seed:")
dc = pd.read_csv(R + "dp_clip.csv")
a = dc[(dc["clip"] == 25) & (dc["sigma"] == 0)].sort_values("seed")["ap"].values
b = dc[(dc["clip"] == 100) & (dc["sigma"] == 0)].sort_values("seed")["ap"].values
print("   identical in every seed:", bool(np.array_equal(a, b)), "mean %.4f" % a.mean(), "n", len(a))
