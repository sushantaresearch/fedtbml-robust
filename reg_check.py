"""Regression: the extended fed_core must reproduce results/frontier.csv exactly."""
import pandas as pd, numpy as np
import synth_trade as st
from phase1 import PER, HET, ROUNDS, _ap

old = pd.read_csv("results/frontier.csv")
bad, n = 0, 0
for s in (0, 1, 2):
    df = st.generate(n_clients=8, n_per_client=PER, heterogeneity=HET, seed=s)
    for _, r in old[old.seed == s].iterrows():
        new = _ap(df, r["agg"], r["attack"], s)
        n += 1
        if abs(new - r["ap"]) > 1e-12:
            bad += 1
            print("MISMATCH", r["agg"], r["attack"], s, r["ap"], new)
print(f"checked {n} frontier cells, mismatches: {bad}")
