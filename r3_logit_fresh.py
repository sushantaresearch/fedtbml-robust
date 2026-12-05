"""Round 3b post hoc check (reviewer request, 5 Dec 2026, see DESIGN_LOCK_round3.md addendum):
H3 re-examined on raw logits for the fresh seeds 10-29, FedAvg and trimmed mean, clean and model replacement.
Same patch as r3_logit_check.py (predict_proba returns the logit); data, split, training, aggregation unchanged.
Writes results_rev/r3_logit_fresh.csv (checkpointed). The seeds 0-9 file r3_logit_check.csv is not touched."""
import os, sys, csv, warnings; warnings.filterwarnings("ignore")
import numpy as np
import fed_core as fc, rev_run as rr
def _logit(w, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))]); return Xb @ w
fc.predict_proba = _logit
OUT = "results_rev/r3_logit_fresh.csv"
done = set()
if os.path.exists(OUT): done = {(r["agg"], r["attack"], r["seed"]) for r in csv.DictReader(open(OUT))}
for s in range(10, 30):
    df = rr.gen(s)
    for agg in ("fedavg", "trimmed"):
        for att in ("clean", "boost"):
            if (agg, att, str(s)) in done: continue
            r = rr.fed(df, agg, att, s)
            row = {"agg": agg, "attack": att, "seed": s, "ap_logit": r["final_ap"], "n_unique": len(np.unique(r["p"])), "w_norm": float(np.linalg.norm(r["w"]))}
            new = not os.path.exists(OUT)
            with open(OUT, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(row))
                if new: wr.writeheader()
                wr.writerow(row)
    print("seed", s, "done", flush=True)
