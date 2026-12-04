import pandas as pd, numpy as np
from scipy import stats
d = pd.read_csv("results_rev/r2_eval.csv")
def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), h
rows = []
for lr in sorted(d.lr.unique()):
    for agg in ("fedavg", "trimmed", "krum", "median", "geomed", "normclip"):
        c = d[(d.lr==lr)&(d["agg"]==agg)&(d.attack=="clean")].sort_values("seed").ap.values
        r = {"lr": lr, "agg": agg, "clean": ci(c)[0]}
        for a in ("boost", "alie"):
            v = d[(d.lr==lr)&(d["agg"]==agg)&(d.attack==a)].sort_values("seed").ap.values
            m, h = ci(v); r[a] = m; r[a+"_ci"] = h; ret = v / c; r[a+"_ret"] = ret.mean()
        rows.append(r)
R = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False)); R.to_csv("results_rev/r2_summary.csv", index=False)
print("\nPaired normclip vs others (ALIE and boost PR-AUC), unadjusted p")
for lr in sorted(d.lr.unique()):
    for a in ("boost", "alie"):
        for o in ("fedavg", "trimmed", "median"):
            x = d[(d.lr==lr)&(d["agg"]=="normclip")&(d.attack==a)].sort_values("seed").ap.values
            y = d[(d.lr==lr)&(d["agg"]==o)&(d.attack==a)].sort_values("seed").ap.values
            t = stats.ttest_rel(x, y); m, h = ci(x - y)
            print(f"lr={lr} {a} normclip-{o}: diff {m:+.3f} +/- {h:.3f} p={t.pvalue:.3g}")
