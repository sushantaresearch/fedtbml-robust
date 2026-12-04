"""Round-2 experiments (design lock: DESIGN_LOCK_round2.md). Checkpointed; rerun resumes.
  python round2_run.py tune   # E1 learning-rate tuning on seeds 100-104, clean FedAvg
  python round2_run.py eval   # E1/E2 evaluation on seeds 0-9 at lr in {0.2, tuned}
"""
import sys, json, os
import numpy as np, pandas as pd
import rev_run as rr

LRS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
OUT = rr.OUT

def tune():
    S = rr.Store("r2_tune.csv", ["lr", "seed"])
    for s in range(100, 105):
        df = rr.gen(s)
        for lr in LRS:
            if S.has(lr=lr, seed=s): continue
            r = rr.fed(df, "fedavg", "clean", s, lr=lr)
            S.add({"lr": lr, "seed": s, "ap": r["final_ap"]})
    t = pd.read_csv(os.path.join(OUT, "r2_tune.csv")).groupby("lr").ap.mean()
    print(t.round(4)); best = float(t.idxmax()); print("selected lr", best)
    json.dump({"selected_lr": best, "grid": LRS, "tuning_seeds": [100, 104]}, open(os.path.join(OUT, "r2_selected_lr.json"), "w"))

def evaluate():
    best = json.load(open(os.path.join(OUT, "r2_selected_lr.json")))["selected_lr"]
    S = rr.Store("r2_eval.csv", ["lr", "agg", "attack", "seed"])
    for s in rr.SEEDS:
        df = rr.gen(s)
        for lr in sorted({0.2, best}):
            for agg in ("fedavg", "trimmed", "krum", "median", "geomed", "normclip"):
                for attack in ("clean", "boost", "alie"):
                    if S.has(lr=lr, agg=agg, attack=attack, seed=s): continue
                    r = rr.fed(df, agg, attack, s, lr=lr)
                    S.add({"lr": lr, "agg": agg, "attack": attack, "seed": s, **rr.metrics(r["y"], r["p"])})
        print("eval seed", s, flush=True)

if __name__ == "__main__":
    {"tune": tune, "eval": evaluate}[sys.argv[1]]()
