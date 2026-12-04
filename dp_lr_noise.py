"""Post-hoc diagnostic (continues dp_lr_control.py): privacy-utility grid at C=1 with the learning rate scaled by m.
The full grid is reported; no value of m is selected on the evaluation data."""
import os, csv
import numpy as np, pandas as pd
import synth_trade as st, fed_core as fc
from phase1 import mean_ci, PER, HET, ROUNDS
import dp_accountant as dpa
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_rev"); path = os.path.join(OUT, "dp_lr_noise.csv")
fields = ["clip", "lr_mult", "sigma", "seed", "ap"]; MULTS = (8, 16, 32); SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
orig = fc.local_train; done = set()
if os.path.exists(path): done = {(r["clip"], r["lr_mult"], r["sigma"], r["seed"]) for r in csv.DictReader(open(path))}
new = not os.path.exists(path); f = open(path, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
if new: w.writeheader()
for s in range(10):
    df = st.generate(n_clients=8, n_per_client=PER, heterogeneity=HET, seed=s)
    for m in MULTS:
        for sig in SIGMAS:
            if ("1.0", str(m), str(sig), str(s)) in done: continue
            fc.local_train = lambda *a, _m=m, **k: orig(*a, **{**k, "lr": 0.2 * _m})
            ap = fc.run_federation(df, rounds=ROUNDS, agg="fedavg", poison_clients=(), dp={"clip": 1.0, "noise_mult": sig, "sampler": "poisson"}, seed=s, verbose=False)["final_ap"]
            w.writerow({"clip": 1.0, "lr_mult": m, "sigma": sig, "seed": s, "ap": ap}); f.flush()
fc.local_train = orig; f.close()
d = pd.read_csv(path); steps, q = dpa.steps_from_config(2100, 256, 3, ROUNDS)
print("eps:", {s: round(dpa.compute_epsilon(s, q, steps), 2) for s in SIGMAS if s > 0})
for m in MULTS:
    print(f"C=1 lr x{m}:", "  ".join(f"sigma={s:g}: {mean_ci(d[(d.lr_mult==m)&(d.sigma==s)].ap.values)[0]:.3f}+/-{mean_ci(d[(d.lr_mult==m)&(d.sigma==s)].ap.values)[1]:.3f}" for s in SIGMAS))
