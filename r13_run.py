"""Round 13, part C (design lock: DESIGN_LOCK_round13.md): ALIE with non-identical malicious vectors.
Each malicious client adds tau * sigma * xi_c to the ALIE vector just before aggregation; tau = 0 is the main ALIE.
Checkpointed; reruns skip finished work.  python r13_run.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import fed_core as fc, rev_run as rr

MAL = (0, 1)
ST = {"on": False, "tau": 0.0, "seed": 0, "round": 0, "log": None}

def _perturb(updates):
    ST["round"] += 1
    if not ST["on"] or ST["tau"] == 0.0:
        return updates
    W = [np.array(u, dtype=float, copy=True) for u in updates]
    H = np.stack([W[i] for i in range(len(W)) if i not in MAL])
    sigma = H.std(axis=0)
    for c in MAL:
        xi = np.random.default_rng([ST["seed"], ST["round"], c, 13]).standard_normal(W[c].shape[0])
        W[c] = W[c] + ST["tau"] * sigma * xi
    return W

_fedavg, _trim, _med, _geo = fc.agg_fedavg, fc.agg_trimmed_mean, fc.agg_median, fc.agg_geomed
def _krum(updates, n_byzantine=1, multi=1):
    W = np.stack(updates); m = W.shape[0]
    d2 = np.sum((W[:, None, :] - W[None, :, :]) ** 2, axis=2)
    closest = max(1, m - n_byzantine - 2)
    scores = np.array([np.sort(d2[i])[1: 1 + closest].sum() for i in range(m)])
    chosen = np.argsort(scores)[:multi]
    if ST["log"] is not None: ST["log"].append("-".join(str(int(c)) for c in sorted(chosen)))
    return W[chosen].mean(axis=0)
fc.agg_fedavg = lambda u, s: _fedavg(_perturb(u), s)
fc.agg_trimmed_mean = lambda u, beta=0.2: _trim(_perturb(u), beta=beta)
fc.agg_krum = lambda u, n_byzantine=1, multi=1: _krum(_perturb(u), n_byzantine=n_byzantine, multi=multi)
fc.agg_median = lambda u: _med(_perturb(u))
fc.agg_geomed = lambda u: _geo(_perturb(u))

def main():
    S = rr.Store("r13_alie_noniid.csv", ["lr", "tau", "agg", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for lr in (0.2, 4.0):
            for tau in (0.0, 0.5, 1.0):
                for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
                    if S.has(lr=lr, tau=tau, agg=agg, seed=s): continue
                    ST.update(on=True, tau=tau, seed=s, round=0, log=([] if agg == "krum" else None))
                    r = rr.fed(df, agg, "alie", s, z=1.0, lr=lr)
                    sel = ST["log"] or []
                    ST.update(on=False, log=None)
                    nm = [sum(1 for t in x.split("-") if int(t) in MAL) for x in sel]
                    S.add({"lr": lr, "tau": tau, "agg": agg, "seed": s, **rr.metrics(r["y"], r["p"]),
                           "rounds": len(sel), "r_mal_any": sum(1 for k in nm if k >= 1),
                           "r_mal2": sum(1 for k in nm if k == 2), "sel": ";".join(sel)})
        print("r13 seed", s, flush=True)

if __name__ == "__main__":
    main()
