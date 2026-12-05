"""Round 3 experiments (design lock: DESIGN_LOCK_round3.md). Checkpointed; reruns skip finished work.
  python r3_run.py A   # Multi-Krum selection log
  python r3_run.py B   # Multi-Krum m sensitivity
  python r3_run.py C   # converged regime (lr 4.0), ALIE z x b
  python r3_run.py D   # replication on seeds 10-29
"""
import os, sys, csv, warnings; warnings.filterwarnings("ignore")
import numpy as np
import fed_core as fc, rev_run as rr

OUT = rr.OUT
_orig_krum = fc.agg_krum
KM = {"m": 2, "log": None}
def _krum(updates, n_byzantine=1, multi=1):
    W = np.stack(updates); m = W.shape[0]
    d2 = np.sum((W[:, None, :] - W[None, :, :]) ** 2, axis=2)
    closest = max(1, m - n_byzantine - 2)
    scores = np.array([np.sort(d2[i])[1: 1 + closest].sum() for i in range(m)])
    chosen = np.argsort(scores)[:KM["m"]]
    if KM["log"] is not None: KM["log"].append("-".join(str(int(c)) for c in sorted(chosen)))
    return W[chosen].mean(axis=0)
fc.agg_krum = _krum

def store(name, keys):
    return rr.Store(name, keys)

def run_A():
    S = store("r3_krum_select.csv", ["attack", "z", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for att, z in (("alie", 1.0), ("alie", 1.5), ("alie", 3.0), ("boost", 0), ("label", 0), ("signflip", 0)):
            if S.has(attack=att, z=z, seed=s): continue
            KM["m"] = 2; KM["log"] = []
            r = rr.fed(df, "krum", att, s, z=z if att == "alie" else 1.0)
            sel = KM["log"]; KM["log"] = None
            n_mal = [sum(1 for t in x.split("-") if int(t) in (0, 1)) for x in sel]
            S.add({"attack": att, "z": z, "seed": s, "ap": r["final_ap"], "rounds": len(sel),
                   "r_mal2": sum(1 for k in n_mal if k == 2), "r_mal1": sum(1 for k in n_mal if k == 1),
                   "r_mal0": sum(1 for k in n_mal if k == 0), "sel": ";".join(sel)})
    print("A done")

def run_B():
    S = store("r3_krum_m.csv", ["lr", "m", "attack", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for lr in (0.2, 4.0):
            for m in (1, 2, 4, 6):
                for att in ("clean", "boost", "alie"):
                    if S.has(lr=lr, m=m, attack=att, seed=s): continue
                    KM["m"] = m; KM["log"] = None
                    r = rr.fed(df, "krum", att, s, lr=lr)
                    S.add({"lr": lr, "m": m, "attack": att, "seed": s, "ap": r["final_ap"],
                           **rr.metrics(r["y"], r["p"])})
    KM["m"] = 2
    print("B done")

def run_C():
    S = store("r3_converged.csv", ["z", "b", "agg", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for z in (1.0, 2.0, 3.0):
            for b in (2, 3):
                for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
                    if S.has(z=z, b=b, agg=agg, seed=s): continue
                    KM["m"] = 2; KM["log"] = None
                    r = rr.fed(df, agg, "alie", s, frac=b, z=z, lr=4.0)
                    S.add({"z": z, "b": b, "agg": agg, "seed": s, **rr.metrics(r["y"], r["p"])})
    print("C done")

def run_D():
    S = store("r3_replication.csv", ["agg", "attack", "seed"])
    for s in range(10, 30):
        df = rr.gen(s)
        for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
            for att in ("clean", "boost", "alie"):
                if S.has(agg=agg, attack=att, seed=s): continue
                KM["m"] = 2; KM["log"] = None
                r = rr.fed(df, agg, att, s)
                S.add({"agg": agg, "attack": att, "seed": s, **rr.metrics(r["y"], r["p"])})
    print("D done")

if __name__ == "__main__":
    for k in sys.argv[1:]: {"A": run_A, "B": run_B, "C": run_C, "D": run_D}[k]()
