"""Reviewer 1, point 5: separate the effect of clipping from the effect of noise."""
import os, csv
import numpy as np
import pandas as pd
import synth_trade as st
import fed_core as fc
from phase1 import mean_ci, PER, HET, ROUNDS
import dp_accountant as dpa

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_rev")
path = os.path.join(OUT, "dp_clip.csv")
fields = ["clip", "sigma", "seed", "ap"]
CLIPS = (0.5, 1.0, 5.0, 25.0, 100.0)
SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0)      # 0.0 = clipping only, no noise

# how often is the clip active at the default C = 1?  per-example grad norm at w = 0
df0 = st.generate(n_clients=8, n_per_client=PER, heterogeneity=HET, seed=0)
Xb = np.hstack([df0[st.FEATURES].to_numpy(), np.ones((len(df0), 1))])
gn = 0.5 * np.linalg.norm(Xb, axis=1)          # |p - y| = 0.5 at w = 0
y0 = df0["label"].to_numpy()
print(f"per-example gradient norm at w=0: median {np.median(gn):.2f}; "
      f"positives {np.median(gn[y0==1]):.2f}, negatives {np.median(gn[y0==0]):.2f}; "
      f"share above C=1: {(gn>1).mean():.1%}")
scale = np.abs(Xb[:, :-1]).mean(axis=0)
print("mean |feature| (scale):", dict(zip(st.FEATURES, np.round(scale, 2))), "\n")

done = set()
if os.path.exists(path):
    done = {(r["clip"], r["sigma"], r["seed"]) for r in csv.DictReader(open(path))}
new = not os.path.exists(path)
f = open(path, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
if new: w.writeheader()
for s in range(10):
    df = st.generate(n_clients=8, n_per_client=PER, heterogeneity=HET, seed=s)
    for C in CLIPS:
        for sig in SIGMAS:
            if (str(C), str(sig), str(s)) in done:
                continue
            ap = fc.run_federation(df, rounds=ROUNDS, agg="fedavg", poison_clients=(),
                                   dp={"clip": C, "noise_mult": sig, "sampler": "poisson"},
                                   seed=s, verbose=False)["final_ap"]
            w.writerow({"clip": C, "sigma": sig, "seed": s, "ap": ap}); f.flush()
    print("seed", s, "done", flush=True)
f.close()

d = pd.read_csv(path)
steps, q = dpa.steps_from_config(2100, 256, 3, ROUNDS)
print("\nPR-AUC (clean FedAvg, Poisson DP-SGD, 10 seeds, mean +/- 95% CI); no-DP reference 0.615")
hdr = f"{'clip C':>7} |" + "".join(f"{('sigma='+str(s)+(' (clip only)' if s==0 else ' eps='+format(dpa.compute_epsilon(s,q,steps),'.1f'))):>24}" for s in SIGMAS)
print(hdr)
for C in CLIPS:
    row = f"{C:>7} |"
    for sig in SIGMAS:
        m, c = mean_ci(d[(d.clip == C) & (d.sigma == sig)].ap.values)
        row += f"{m:>14.3f} +/-{c:.3f}"
    print(row)
