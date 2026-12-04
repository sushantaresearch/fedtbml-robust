"""Reviewer 1, point 7: when does ONE malicious client (1 of 8) break each aggregator? Depends on the attacker's scale."""
import numpy as np
from rev_run import Store, metrics, gen, fed
S = Store("boost_scale.csv", ["agg", "scale", "seed"])
SCALES = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)      # boost_factor x 8 clients = multiplier on the attacker's update
for s in range(10):
    df = gen(s)
    for agg in ("fedavg", "trimmed", "krum", "median"):
        for sc in SCALES:
            if S.has(agg=agg, scale=sc, seed=s): continue
            r = fed(df, agg, "boost", s, frac=1, boost_factor=sc) if sc > 0 else fed(df, agg, "clean", s)
            S.add({"agg": agg, "scale": sc, "seed": s, **metrics(r["y"], r["p"])})
    print("boost_scale seed", s, flush=True)

import pandas as pd
from phase1 import mean_ci
d = pd.read_csv("results_rev/boost_scale.csv")
print("\nOne malicious client of 8. Absolute PR-AUC (mean over 10 seeds) vs attacker scale (multiplier on its update = scale x 8; 0 = no attack)")
print(f"{'aggregator':>10} | " + " ".join(f"{s:>7}" for s in SCALES))
for a in ("fedavg", "trimmed", "krum", "median"):
    print(f"{a:>10} | " + " ".join(f"{d[(d['agg']==a)&(d.scale==s)].ap.mean():>7.3f}" for s in SCALES))
