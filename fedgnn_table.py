import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci
d = pd.read_csv("results_rev/fedgnn_rev.csv"); old = pd.read_csv("results/fedgnn.csv")
print("seeds", d.seed.nunique())
for c in ("clean", "poisoned", "trimmed", "local_only_30", "local_only_150"):
    v = d[d.cond == c].sort_values("seed").ap.values
    m, h = mean_ci(v); extra = ""
    if c in ("clean", "poisoned", "trimmed"):
        o = old[old.cond == c].sort_values("seed").ap.values; extra = f"  | original run: {mean_ci(o)[0]:.3f} +/- {mean_ci(o)[1]:.3f}, max |diff| per seed {np.abs(o - v).max():.3f}"
    print(f"{c:>15}: {m:.3f} +/- {h:.3f}  range {v.min():.3f}-{v.max():.3f}{extra}")
fc = d[d.cond == "clean"].sort_values("seed").ap.values
for c in ("local_only_30", "local_only_150"):
    lo = d[d.cond == c].sort_values("seed").ap.values
    print(f"federated clean minus {c}: {np.mean(fc - lo):+.3f}  p={stats.ttest_rel(fc, lo).pvalue:.3f}")
