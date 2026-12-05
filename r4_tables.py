"""Round 4 tables and numbers (computed only from results_rev/r4_*.csv and frontier_ext.csv). Writes results_rev/r4_numbers.json."""
import json, numpy as np, pandas as pd
from scipy import stats
R = "results_rev/"
t = pd.read_csv(R + "r4_timing.csv"); f = pd.read_csv(R + "frontier_ext.csv")
m = t.merge(f, on=["agg", "attack", "seed"], suffixes=("_new", "_old"))
out = {"timing": {"n_runs": int(len(t)), "median_s": float(t.sec.median()), "min_s": float(t.sec.min()),
       "max_s": float(t.sec.max()), "total_s": float(t.sec.sum()),
       "max_abs_ap_diff_vs_frontier": float((m.ap_new - m.ap_old).abs().max()), "n_matched": int(len(m))}}
d = pd.read_csv(R + "r4_mlp.csv")
out["mlp_time"] = {"median_s": float(d.sec.median()), "max_s": float(d.sec.max()), "n": int(len(d))}
res = {}
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]
for lr in (0.2, 2.0):
    for ag in AG:
        row = {}
        for at in ("clean", "boost", "alie"):
            x = d[(d.lr == lr) & (d["agg"] == ag) & (d.attack == at)].sort_values("seed").ap.to_numpy()
            n = len(x); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
            row[at] = [float(x.mean()), float(h)]
        c = d[(d.lr == lr) & (d["agg"] == ag) & (d.attack == "clean")].sort_values("seed").ap.to_numpy()
        for at in ("boost", "alie"):
            a = d[(d.lr == lr) & (d["agg"] == ag) & (d.attack == at)].sort_values("seed").ap.to_numpy()
            row["ret_" + at] = float(np.mean(a / c))
        res[f"{lr}|{ag}"] = row
out["mlp"] = res
# ALIE ordering and paired Multi-Krum contrasts at each lr
for lr in (0.2, 2.0):
    k = d[(d.lr == lr) & (d["agg"] == "krum") & (d.attack == "alie")].sort_values("seed").ap.to_numpy()
    cc = {}
    for ag in AG:
        if ag == "krum": continue
        o = d[(d.lr == lr) & (d["agg"] == ag) & (d.attack == "alie")].sort_values("seed").ap.to_numpy()
        diff = o - k; tt = stats.ttest_rel(o, k)
        cc[ag] = [float(diff.mean()), float(tt.pvalue)]
    out[f"krum_alie_contrasts_{lr}"] = cc
json.dump(out, open(R + "r4_numbers.json", "w"), indent=1)
print(json.dumps(out["timing"], indent=1)); print(json.dumps(out["mlp_time"]))
for k_, v in res.items():
    print(k_, {a: (round(b[0], 3), round(b[1], 3)) if isinstance(b, list) else round(b, 3) for a, b in v.items()})
for lr in (0.2, 2.0): print(lr, {a: [round(x, 3) for x in b] for a, b in out[f"krum_alie_contrasts_{lr}"].items()})
