import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci

d = pd.read_csv("results_rev/graph_eval.csv")
M = ["lr", "hgb", "sgc", "entity_hgb", "gcn"]
print("seeds:", d.seed.nunique(), "| rows:", len(d))
print("test nodes per graph (mean):", d.groupby("protocol").n_test.mean().round(0).to_dict(),
      "| test positives per graph (mean):", d.groupby("protocol").npos.mean().round(1).to_dict())
for prot in ["random_trans", "ring_trans", "ring_induc"]:
    print(f"\n== {prot}: PR-AUC, mean +/- 95% CI, 10 seeds (recall at 5% budget in brackets)")
    print(f"{'rs':>4} {'ov':>4} | " + " | ".join(f"{m:>22}" for m in M))
    for (rs, ov), g in d[d.protocol == prot].groupby(["rs", "ov"], sort=False):
        cells = []
        for m in M:
            a = g[g["model"] == m].sort_values("seed")
            mm, hh = mean_ci(a.ap.values); rr = a.rec5.mean()
            cells.append(f"{mm:>6.3f}+/-{hh:.3f} [{rr:.2f}]")
        print(f"{rs:>4} {ov:>4} | " + " | ".join(f"{c:>22}" for c in cells))

print("\n== Paired differences in PR-AUC, GCN minus comparator (positive = GCN better), 10 seeds")
print(f"{'protocol':>13} {'rs':>4} {'ov':>4} | " + " | ".join(f"{'vs '+m:>26}" for m in ["lr", "sgc", "entity_hgb"]))
for prot in ["random_trans", "ring_trans", "ring_induc"]:
    for (rs, ov), g in d[d.protocol == prot].groupby(["rs", "ov"], sort=False):
        W = g.pivot(index="seed", columns="model", values="ap")
        row = f"{prot:>13} {rs:>4} {ov:>4} | "
        cells = []
        for m in ["lr", "sgc", "entity_hgb"]:
            diff = (W["gcn"] - W[m]).values; n = len(diff)
            h = diff.std(ddof=1) / np.sqrt(n) * stats.t.ppf(0.975, n - 1)
            p = stats.ttest_rel(W["gcn"], W[m]).pvalue
            cells.append(f"{diff.mean():>+7.3f}+/-{h:.3f} p={p:.3f}")
        print(row + " | ".join(f"{c:>26}" for c in cells))
