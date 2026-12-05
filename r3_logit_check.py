"""Round 3 check: does PR-AUC computed on raw logits (no sigmoid saturation) differ from the reported PR-AUC?
Monkeypatches predict_proba to return the logit; everything else (data, split, training, aggregation) is unchanged.
Writes results_rev/r3_logit_check.csv (checkpointed)."""
import os, sys, csv, warnings; warnings.filterwarnings("ignore")
import numpy as np
import fed_core as fc, rev_run as rr
def _logit(w, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))]); return Xb @ w
fc.predict_proba = _logit
OUT = "results_rev/r3_logit_check.csv"
done = set()
if os.path.exists(OUT): done = {(r["agg"], r["attack"], r["seed"]) for r in csv.DictReader(open(OUT))}
seeds = [int(a) for a in sys.argv[1:]] or list(range(10))
for s in seeds:
    df = rr.gen(s)
    for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
        for att in ("clean", "boost", "alie"):
            if (agg, att, str(s)) in done: continue
            r = rr.fed(df, agg, att, s)
            row = {"agg": agg, "attack": att, "seed": s, "ap_logit": r["final_ap"], "n_unique": len(np.unique(r["p"])), "w_norm": float(np.linalg.norm(r["w"]))}
            new = not os.path.exists(OUT)
            with open(OUT, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(row)); 
                if new: wr.writeheader()
                wr.writerow(row)
    print("seed", s, "done", flush=True)
