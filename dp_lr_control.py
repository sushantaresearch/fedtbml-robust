"""Post-hoc diagnostic (added after the original design lock; not part of the pre-specified grid).
Question: is the clip-only collapse at C=1 a loss of step size (clipping shrinks every step) or a loss of
gradient information (clipping equalises norms)?  Control: clip at C with sigma=0 and scale the learning rate by m."""
import os, csv, sys
import numpy as np, pandas as pd
import synth_trade as st
import fed_core as fc
from phase1 import mean_ci, PER, HET, ROUNDS
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_rev"); path = os.path.join(OUT, "dp_lr_control.csv")
fields = ["clip", "lr_mult", "seed", "ap"]
CONFIGS = [(1.0, m) for m in (1, 2, 4, 8, 16, 32)] + [(25.0, 1)]
orig = fc.local_train
done = set()
if os.path.exists(path): done = {(r["clip"], r["lr_mult"], r["seed"]) for r in csv.DictReader(open(path))}
new = not os.path.exists(path); f = open(path, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
if new: w.writeheader()
for s in range(10):
    df = st.generate(n_clients=8, n_per_client=PER, heterogeneity=HET, seed=s)
    for C, m in CONFIGS:
        if (str(C), str(m), str(s)) in done: continue
        fc.local_train = lambda *a, _m=m, **k: orig(*a, **{**k, "lr": 0.2 * _m})
        ap = fc.run_federation(df, rounds=ROUNDS, agg="fedavg", poison_clients=(),
                               dp={"clip": C, "noise_mult": 0.0, "sampler": "poisson"}, seed=s, verbose=False)["final_ap"]
        w.writerow({"clip": C, "lr_mult": m, "seed": s, "ap": ap}); f.flush()
    print("seed", s, flush=True)
fc.local_train = orig; f.close()
d = pd.read_csv(path)
for (C, m), g in d.groupby(["clip", "lr_mult"], sort=False):
    mm, h = mean_ci(g.ap.values); print(f"C={C:g} lr x{m:g}: PR-AUC {mm:.3f} +/- {h:.3f} (n={len(g)})")
