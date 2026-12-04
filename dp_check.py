"""Reviewer 1, point 5: does the sampler match the Poisson accountant, and does it change the results?"""
import os, csv
import numpy as np
import synth_trade as st
import fed_core as fc
from phase1 import mean_ci, PER, HET, ROUNDS, CLIP
import dp_accountant as dpa

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_rev")
os.makedirs(OUT, exist_ok=True)

# ---- Part 1: measure the realised batch-size distribution of each sampler -----
n, B, C = 2100, 256, 1.0
q = B / n
rng0 = np.random.default_rng(0)
X = rng0.normal(size=(n, 7)); y = (rng0.random(n) < 0.03).astype(float)

orig = np.flatnonzero
poisson_sizes = []
def spy(a):
    r = orig(a)
    if getattr(a, "dtype", None) == bool and len(a) == n:
        poisson_sizes.append(len(r))
    return r

np.flatnonzero = spy
for k in range(200):
    fc.local_train(np.zeros(8), X, y, epochs=3, batch_size=B,
                   dp={"clip": C, "noise_mult": 1.0, "sampler": "poisson"},
                   rng=np.random.default_rng(k))
np.flatnonzero = orig
ps = np.array(poisson_sizes)
print(f"Poisson sampler : {len(ps)} steps, batch size mean {ps.mean():.1f} (target {B}), "
      f"var {ps.var():.1f} (target n*q*(1-q) = {n*q*(1-q):.1f}), min {ps.min()}, max {ps.max()}")
legacy = [min(B, n - s) for s in range(0, n, B)]
print(f"Legacy shuffle  : batch sizes are fixed {legacy}  (variance 0, last batch {legacy[-1]})")
print(f"  accountant assumes q = {q:.4f}, steps = "
      f"{dpa.steps_from_config(2100, 256, 3, ROUNDS)[0]}\n")

# ---- Part 2: rerun the DP slice under each sampler, same seeds ------------------
path = os.path.join(OUT, "dp_sampler.csv")
fields = ["sampler", "sigma", "seed", "ap"]
done = set()
if os.path.exists(path):
    done = {(r["sampler"], r["sigma"], r["seed"]) for r in csv.DictReader(open(path))}
new = not os.path.exists(path)
f = open(path, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
if new: w.writeheader()
SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
for s in range(10):
    df = st.generate(n_clients=8, n_per_client=PER, heterogeneity=HET, seed=s)
    for sampler in ("poisson", "shuffle"):
        for sig in SIGMAS:
            if sig == 0.0 and sampler == "shuffle":
                continue
            if (sampler, str(sig), str(s)) in done:
                continue
            dp = None if sig == 0.0 else {"clip": CLIP, "noise_mult": sig, "sampler": sampler}
            ap = fc.run_federation(df, rounds=ROUNDS, agg="fedavg", poison_clients=(),
                                   dp=dp, seed=s, verbose=False)["final_ap"]
            w.writerow({"sampler": sampler, "sigma": sig, "seed": s, "ap": ap}); f.flush()
f.close()

import pandas as pd
d = pd.read_csv(path)
steps, qq = dpa.steps_from_config(2100, 256, 3, ROUNDS)
print("DP slice, clean FedAvg, minority-class PR-AUC, 10 seeds, mean +/- 95% CI")
print(f"{'sigma':>6} {'eps':>7} | {'Poisson (matches accountant)':>30} | {'legacy shuffle':>22}")
base = d[d.sigma == 0.0].ap.values
m0, c0 = mean_ci(base)
print(f"{'0 (no DP)':>6} {'inf':>7} | {m0:>22.3f} +/- {c0:.3f} | {'same':>22}")
for sig in SIGMAS[1:]:
    eps = dpa.compute_epsilon(sig, qq, steps)
    p = mean_ci(d[(d.sampler == "poisson") & (d.sigma == sig)].ap.values)
    l = mean_ci(d[(d.sampler == "shuffle") & (d.sigma == sig)].ap.values)
    print(f"{sig:>6} {eps:>7.2f} | {p[0]:>22.3f} +/- {p[1]:.3f} | {l[0]:>14.3f} +/- {l[1]:.3f}")
