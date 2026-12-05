"""Round 9 (DESIGN_LOCK_round9.md). Checkpointed; reruns skip finished work.
  python r9_run.py narrow   # R9-A
  python r9_run.py gnn      # R9-B
  python r9_run.py logit    # R9-C
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
import rev_run as rr

AGGS = ("fedavg", "trimmed", "krum", "median", "geomed")

def narrow_set_train(df, seed, share=0.05):
    parts = rr.split_like_fed(df, seed)
    tr = np.concatenate([parts[c][0].index.values for c in (0, 1)])
    att = df.loc[tr]
    cnt = att[att.label == 1].groupby("hs6").size()
    lines = sorted(df[df.client_id.isin([0, 1])].hs6.unique(), key=lambda h: (-int(cnt.get(h, 0)), h))
    N = len(df); T = []
    for h in lines:
        if (df.hs6.isin(T + [h])).sum() / N > share and T: break
        T.append(h)
    return T

def narrow():
    S = rr.Store("r9_narrow_trainrows.csv", ["agg", "mode", "seed"])
    for s in rr.SEEDS:
        df = rr.gen(s); T = narrow_set_train(df, s)
        for agg in AGGS:
            for mode in ("clean", "gamma1", "gamma4"):
                if S.has(agg=agg, mode=mode, seed=s): continue
                if mode == "clean": r = rr.fed(df, agg, "clean", s)
                else: r = rr.fed(df, agg, "targeted", s, target_hs6=T, target_gamma=(1.0 if mode == "gamma1" else 4.0))
                y, p = r["y"], r["p"]; inm = np.isin(r["hs6"], T)
                S.add({"agg": agg, "mode": mode, "seed": s, "n_target_lines": len(T),
                       "share_rows_all": float(df.hs6.isin(T).mean()), "share_rows_test": float(inm.mean()),
                       **rr.metrics(y, p), **rr.metrics(y, p, inm, "_in"), **rr.metrics(y, p, ~inm, "_out")})
        print("r9 narrow seed", s, "lines", len(T), flush=True)

def gnn():
    from gnn_ref import federated_gnn
    S = rr.Store("r9_fedgnn_matched.csv", ["cond", "seed"])
    conds = {"clean": dict(agg="fedavg", poison_client=None), "poisoned": dict(agg="fedavg", poison_client=0),
             "trimmed": dict(agg="trimmed", poison_client=0)}
    for s in range(10):
        for cond, kw in conds.items():
            if S.has(cond=cond, seed=s): continue
            ap = federated_gnn(relational_strength=1.0, rounds=50, local_epochs=3, seed=s, **kw)
            S.add({"cond": cond, "seed": s, "rounds": 50, "ap": ap})
        print("r9 gnn seed", s, flush=True)

def logit():
    import r4_mlp as m
    from sklearn.metrics import average_precision_score
    m.predict = lambda w, X: m.forward(w, X)[1]
    S = rr.Store("r9_mlp_logit.csv", ["lr", "agg", "attack", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for lr in (0.2, 2.0):
            for agg in AGGS:
                for att in ("clean", "boost", "alie"):
                    if S.has(lr=lr, agg=agg, attack=att, seed=s): continue
                    r = m.run_mlp(df, agg, att, s, lr=lr)
                    S.add({"lr": lr, "agg": agg, "attack": att, "seed": s, "wnorm": r["wnorm"],
                           **rr.metrics(r["y"], r["p"])})
        print("r9 logit seed", s, flush=True)

if __name__ == "__main__":
    for n in sys.argv[1:]:
        {"narrow": narrow, "gnn": gnn, "logit": logit}[n]()
    print("R9 DONE", flush=True)
