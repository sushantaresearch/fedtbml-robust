"""Round 15 (design lock: DESIGN_LOCK_round15.md): ALIE with client-specific noise on the fresh seeds 10 to 29, rate 0.2.
Same wrapper as r13_run.py (imported). Checkpointed; reruns skip finished work.  python r15_run.py
"""
import warnings; warnings.filterwarnings("ignore")
import rev_run as rr
from r13_run import ST, MAL  # importing r13_run installs the noise wrapper around the aggregators


def main():
    S = rr.Store("r15_alie_noniid_fresh.csv", ["lr", "tau", "agg", "seed"])
    lr = 0.2
    for s in range(10, 30):
        df = rr.gen(s)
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
        print("r15 seed", s, flush=True)


if __name__ == "__main__":
    main()
