"""Round 10 check (DESIGN_LOCK_round10.md): raw-logit PR-AUC at tuned rate 4.0, model replacement and clean, FedAvg and trimmed mean."""
import os, csv, warnings; warnings.filterwarnings("ignore")
import numpy as np
import fed_core as fc, rev_run as rr
def _logit(w, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))]); return Xb @ w
fc.predict_proba = _logit
OUT = "results_rev/r10_logit_lr4.csv"
done = set()
if os.path.exists(OUT): done = {(r["agg"], r["attack"], r["seed"]) for r in csv.DictReader(open(OUT))}
for s in range(10):
    df = rr.gen(s)
    for agg in ("fedavg", "trimmed"):
        for att in ("clean", "boost"):
            if (agg, att, str(s)) in done: continue
            r = rr.fed(df, agg, att, s, lr=4.0)
            row = {"agg": agg, "attack": att, "seed": s, "ap_logit": r["final_ap"], "n_unique": len(np.unique(r["p"])), "w_norm": float(np.linalg.norm(r["w"]))}
            new = not os.path.exists(OUT)
            with open(OUT, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(row))
                if new: wr.writeheader()
                wr.writerow(row)
    print("seed", s, flush=True)
