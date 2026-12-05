"""Round 2b experiments (design lock: DESIGN_LOCK_round2b.md). Checkpointed; rerun resumes.
  python round2b_run.py check     # default path must reproduce frontier_ext.csv seed 0
  python round2b_run.py flip      # D1 label flip and sign flip
  python round2b_run.py trainonly # D2 train-only preprocessing
  python round2b_run.py narrow    # D7 narrow target set
"""
import sys
import numpy as np, pandas as pd
import rev_run as rr

AGGS = ("fedavg", "trimmed", "krum", "median", "geomed")

def check():
    df = rr.gen(0); r = rr.fed(df, "fedavg", "clean", 0)
    ap = rr.metrics(r["y"], r["p"])["ap"]
    ref = pd.read_csv(rr.OUT + "/frontier_ext.csv"); ref = ref[(ref["agg"] == "fedavg") & (ref.attack == "clean") & (ref.seed == 0)].ap.iloc[0]
    print("default ap", ap, "reference", ref, "identical:", abs(ap - ref) < 1e-12)
    r2 = rr.fed(df, "fedavg", "clean", 0, train_only=True)
    print("train-only ap", rr.metrics(r2["y"], r2["p"])["ap"])
    assert abs(ap - ref) < 1e-12

def flip():
    S = rr.Store("r2b_flip.csv", ["agg", "attack", "seed"])
    for s in rr.SEEDS:
        df = rr.gen(s)
        for agg in AGGS:
            for attack in ("label", "signflip"):
                if S.has(agg=agg, attack=attack, seed=s): continue
                r = rr.fed(df, agg, attack, s)
                S.add({"agg": agg, "attack": attack, "seed": s, **rr.metrics(r["y"], r["p"])})
        print("flip seed", s, flush=True)

def trainonly():
    S = rr.Store("r2b_trainonly.csv", ["agg", "attack", "seed"])
    for s in rr.SEEDS:
        df = rr.gen(s)
        for agg in AGGS:
            for attack in ("clean", "boost", "alie"):
                if S.has(agg=agg, attack=attack, seed=s): continue
                r = rr.fed(df, agg, attack, s, train_only=True)
                S.add({"agg": agg, "attack": attack, "seed": s, **rr.metrics(r["y"], r["p"])})
        print("trainonly seed", s, flush=True)

def narrow_set(df, share=0.05):
    att = df[df.client_id.isin([0, 1])]
    cnt = att[att.label == 1].groupby("hs6").size()
    lines = sorted(att.hs6.unique(), key=lambda h: (-int(cnt.get(h, 0)), h))
    N = len(df); T = []
    for h in lines:
        if (df.hs6.isin(T + [h])).sum() / N > share and T: break
        T.append(h)
    return T

def narrow():
    S = rr.Store("r2b_narrow.csv", ["agg", "mode", "seed"])
    for s in rr.SEEDS:
        df = rr.gen(s); T = narrow_set(df)
        for agg in AGGS:
            for mode in ("clean", "gamma1", "gamma4"):
                if S.has(agg=agg, mode=mode, seed=s): continue
                if mode == "clean": r = rr.fed(df, agg, "clean", s)
                else: r = rr.fed(df, agg, "targeted", s, target_hs6=T, target_gamma=(1.0 if mode == "gamma1" else 4.0))
                y, p = r["y"], r["p"]; inm = np.isin(r["hs6"], T)
                S.add({"agg": agg, "mode": mode, "seed": s, "n_target_lines": len(T),
                       "share_rows_all": float(df.hs6.isin(T).mean()), "share_rows_test": float(inm.mean()),
                       **rr.metrics(y, p), **rr.metrics(y, p, inm, "_in"), **rr.metrics(y, p, ~inm, "_out")})
        print("narrow seed", s, "lines", len(T), flush=True)

if __name__ == "__main__":
    for n in sys.argv[1:]:
        {"check": check, "flip": flip, "trainonly": trainonly, "narrow": narrow}[n]()
    print("DONE", flush=True)
