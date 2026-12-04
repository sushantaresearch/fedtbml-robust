"""Re-derive the paper's original sweeps in the current environment and compare with the published CSVs row by row."""
import os, sys
import numpy as np, pandas as pd
import phase1
phase1.RES = os.path.abspath("results_rev/phase1_rerun"); os.makedirs(phase1.RES, exist_ok=True)
seeds = range(10)
for fn in (phase1.sweep_frontier, phase1.sweep_beta, phase1.sweep_fraction, phase1.sweep_zsweep):
    fn(seeds); print("rerun", fn.__name__, flush=True)
print("\nCOMPARISON with the original results/*.csv (max absolute difference in PR-AUC over all rows)")
for name in ("frontier", "beta", "fraction", "zsweep"):
    a = pd.read_csv(f"results/{name}.csv"); b = pd.read_csv(f"results_rev/phase1_rerun/{name}.csv")
    val = "ap" if "ap" in a.columns else a.columns[-1]
    keys = [c for c in a.columns if c != val]
    m = a.merge(b, on=keys, suffixes=("_old", "_new"))
    d = (m[val + "_old"] - m[val + "_new"]).abs()
    print(f"{name:>9}: rows old {len(a)}, new {len(b)}, matched {len(m)}, max |diff| = {d.max():.2e}, rows differing > 1e-9: {(d > 1e-9).sum()}")
print("RERUN DONE", flush=True)
