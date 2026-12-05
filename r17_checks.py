"""Round 17 checks (no training). Prints the facts quoted in the round-17 text edits.
(1) Multi-Krum's gap to each other aggregator, clean and under ALIE with client-specific noise (rate 0.2),
    pair by pair, on seeds 0 to 9 (Table S18 against the frontier) and on the fresh seeds 10 to 29 (Table S26 against Table S4).
(2) Zero and tied paired differences in the Wilcoxon families of Tables S18 and S26.
(3) Unrounded Holm p of the four Multi-Krum contrasts in Table S26.
python r17_checks.py
"""
import itertools, numpy as np, pandas as pd
R = "results_rev/"; AGGS = ["fedavg", "trimmed", "krum", "median", "geomed"]; OTH = ["fedavg", "trimmed", "median", "geomed"]

print("(1) gap = other minus Multi-Krum (mean over seeds); 'excess' = ALIE gap minus clean gap")
fe = pd.read_csv(R + "frontier_ext.csv"); c0 = fe[fe.attack == "clean"].groupby("agg").ap.mean()
rp = pd.read_csv(R + "r3_replication.csv"); c1 = rp[rp.attack == "clean"].groupby("agg").ap.mean()
a0 = pd.read_csv(R + "r13_alie_noniid_summary.csv"); a0 = a0[a0.lr == 0.2].pivot(index="agg", columns="tau", values="mean")
a1 = pd.read_csv(R + "r15_alie_noniid_fresh_summary.csv").pivot(index="agg", columns="tau", values="mean")
for lab, c, a in (("seeds 0-9", c0, a0), ("seeds 10-29", c1, a1)):
    cg = (c - c["krum"])[OTH]
    print(f"  {lab}: clean gaps", cg.round(4).to_dict())
    for tau in (0.0, 0.5, 1.0):
        g = (a[tau] - a.loc["krum", tau])[OTH]; ex = g - cg
        print(f"    tau {tau}: gaps", g.round(4).to_dict(), "| excess", ex.round(4).to_dict(),
              "| max excess %.4f, pairs with gap > clean gap: %d of 4" % (ex.max(), int((ex > 0).sum())))

print("(2) zero or tied paired differences in the Wilcoxon families (none printed = none found)")


def scan(W, label):
    found = False
    for a, b in itertools.combinations(AGGS, 2):
        d = (W[a] - W[b]).values; z = int((d == 0).sum()); nz = d[d != 0]; ties = len(nz) - len(np.unique(np.abs(nz)))
        if z or ties:
            print("   ", label, a, b, "n", len(d), "zeros", z, "ties", ties); found = True
    return found


f13 = pd.read_csv(R + "r13_alie_noniid.csv"); f15 = pd.read_csv(R + "r15_alie_noniid_fresh.csv"); any_found = False
for lr in sorted(f13.lr.unique()):
    for tau in (0.0, 0.5, 1.0):
        W = f13[(f13.lr == lr) & (f13.tau == tau)].pivot(index="seed", columns="agg", values="ap")
        any_found |= scan(W, f"S18 lr {lr} tau {tau} (n={len(W)})")
for tau in (0.0, 0.5, 1.0):
    W = f15[f15.tau == tau].pivot(index="seed", columns="agg", values="ap")
    any_found |= scan(W, f"S26 tau {tau} (n={len(W)})")
print("  any zero or tie found:", any_found)

print("(3) Table S26, tau = 1: unrounded Holm p of the Multi-Krum contrasts")
t = pd.read_csv(R + "r15_tests.csv"); t = t[(t.family == "fresh_tau1.0") & ((t.A == "krum") | (t.B == "krum"))]
for _, r in t.iterrows():
    print(f"    {r.A}-{r.B}: diff {r.mean_diff:.4f}  Holm t {r.holm_t:.5f}  Holm W {r.holm_w:.5f}")
print("  Wilcoxon Holm p below 0.05:", int((t.holm_w < 0.05).sum()), "of 4; t-test Holm p below 0.05:", int((t.holm_t < 0.05).sum()), "of 4")

print("(4) norm bounding at the tuned rate 4.0 under model replacement, pinned laptop and Linux machine")
from scipy import stats
for f in ("r2_eval", "r2_eval_linuxvm"):
    d = pd.read_csv(R + f + ".csv"); g = d[(d.lr == 4.0) & (d.attack == "boost")]
    nb = g[g["agg"] == "normclip"].sort_values("seed").ap.values; fa = g[g["agg"] == "fedavg"].sort_values("seed").ap.values
    me = g[g["agg"] == "median"].sort_values("seed").ap.values
    d1 = nb - me; h = stats.t.ppf(0.975, len(d1) - 1) * d1.std(ddof=1) / len(d1) ** 0.5
    print(f"    {f}: norm bounding {nb.mean():.4f}, FedAvg {fa.mean():.4f}, median {me.mean():.4f}; "
          f"norm bounding minus median {d1.mean():+.4f} +/- {h:.4f}, unadjusted t p {stats.ttest_rel(nb, me).pvalue:.4f}; "
          f"minus FedAvg {(nb - fa).mean():+.4f}, p {stats.ttest_rel(nb, fa).pvalue:.2e}")

print("(5) camouflage sweep of Fig. 3 (right), relational regime rho = 1: mean PR-AUC by entity overlap")
g = pd.read_csv(R + "graph_eval.csv"); g = g[(g.rs == 1.0) & (g.protocol == "random_trans") & g.model.isin(["gcn", "lr"])]
print(g.groupby(["ov", "model"]).ap.agg(["mean", "count"]).round(4).to_string())
