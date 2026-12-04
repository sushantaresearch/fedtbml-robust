"""Revision experiments for FedTBML-Robust. Every result is checkpointed; re-running resumes.

  python rev_run.py frontier   # abs PR-AUC, recall/FN at a 5% budget, 5 aggregators
  python rev_run.py krumf      # Multi-Krum assumed Byzantine count f
  python rev_run.py targeted   # corridor-targeted poisoning, per-corridor metrics
  python rev_run.py baselines  # centralised LR / gradient boosting / local-only
  python rev_run.py prev       # prevalence x heterogeneity sensitivity
"""
import os, csv, sys, math
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import synth_trade as st
import fed_core as fc
from phase1 import PER, HET, ROUNDS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_rev")
os.makedirs(OUT, exist_ok=True)
SEEDS = range(10)
BUDGET = 0.05          # fixed in advance: the administration can inspect 5% of declarations


class Store:
    def __init__(self, name, keys):
        self.path, self.keys, self.done = os.path.join(OUT, name), keys, set()
        if os.path.exists(self.path):
            self.done = {tuple(r[k] for k in keys) for r in csv.DictReader(open(self.path))}
    def has(self, **kw):
        return tuple(str(kw[k]) for k in self.keys) in self.done
    def add(self, row):
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new: w.writeheader()
            w.writerow(row)
        self.done.add(tuple(str(row[k]) for k in self.keys))


def flagged(p, frac=BUDGET):
    """Top-frac of scores flagged; ties broken by a fixed random order (constant scores => no-skill)."""
    k = int(math.ceil(frac * len(p)))
    tb = np.random.RandomState(0).random(len(p))
    order = np.lexsort((tb, -p))
    f = np.zeros(len(p), bool); f[order[:k]] = True
    return f

def metrics(y, p, m=None, tag=""):
    f = flagged(p)
    if m is None: m = np.ones(len(y), bool)
    pos = (y == 1) & m
    npos = int(pos.sum())
    tp = int((f & pos).sum())
    ap = average_precision_score(y[m], p[m]) if npos > 0 else float("nan")
    return {f"npos{tag}": npos, f"ap{tag}": ap,
            f"rec5{tag}": (tp / npos if npos else float("nan")), f"fn5{tag}": npos - tp}

def fed(df, agg, attack, seed, frac=2, beta=0.2, z=1.0, **extra):
    pc = () if attack == "clean" else tuple(range(frac))
    return fc.run_federation(df, rounds=ROUNDS, agg=agg, poison_clients=pc,
                             attack="boost" if attack == "clean" else attack,
                             beta=beta, alie_z=z, seed=seed, verbose=False, **extra)

def gen(seed, per=PER, het=HET, prev=1.0):
    return st.generate(n_clients=8, n_per_client=per, prevalence_scale=prev, heterogeneity=het, seed=seed)


def sweep_frontier():
    S = Store("frontier_ext.csv", ["agg", "attack", "seed"])
    for s in SEEDS:
        df = gen(s)
        for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
            for attack in ("clean", "boost", "alie"):
                if S.has(agg=agg, attack=attack, seed=s): continue
                r = fed(df, agg, attack, s)
                S.add({"agg": agg, "attack": attack, "seed": s, **metrics(r["y"], r["p"])})
        print("frontier seed", s, flush=True)

def sweep_krumf():
    S = Store("krumf.csv", ["f", "attack", "seed"])
    for s in SEEDS:
        df = gen(s)
        for f in (1, 2, 3, 4):
            for attack in ("clean", "boost", "alie"):
                if S.has(f=f, attack=attack, seed=s): continue
                r = fed(df, "krum", attack, s, krum_f=f)
                S.add({"f": f, "attack": attack, "seed": s, **metrics(r["y"], r["p"])})
        print("krumf seed", s, flush=True)

def sweep_targeted():
    S = Store("targeted.csv", ["agg", "mode", "seed"])
    for s in SEEDS:
        df = gen(s)
        T = sorted(set(df[df.client_id.isin([0, 1])].hs6.tolist()))   # commodity lines the attackers trade
        for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
            for mode in ("clean", "gamma1", "gamma4"):
                if S.has(agg=agg, mode=mode, seed=s): continue
                if mode == "clean":
                    r = fed(df, agg, "clean", s)
                else:
                    r = fed(df, agg, "targeted", s, target_hs6=T, target_gamma=(1.0 if mode == "gamma1" else 4.0))
                y, p = r["y"], r["p"]
                inm = np.isin(r["hs6"], T)
                S.add({"agg": agg, "mode": mode, "seed": s, "n_target_lines": len(T),
                       "share_rows_in_corridor": float(inm.mean()),
                       **metrics(y, p), **metrics(y, p, inm, "_in"), **metrics(y, p, ~inm, "_out")})
        print("targeted seed", s, flush=True)

def split_like_fed(df, seed):
    rng = np.random.default_rng(seed); parts = {}
    for c in sorted(df.client_id.unique()):
        sub = df[df.client_id == c]; n = len(sub); idx = rng.permutation(n); cut = int(n * (1 - 0.3))
        parts[c] = (sub.iloc[idx[:cut]], sub.iloc[idx[cut:]])
    return parts

def sweep_baselines():
    S = Store("baselines.csv", ["model", "seed"])
    F = st.FEATURES
    for s in SEEDS:
        df = gen(s); parts = split_like_fed(df, s)
        import pandas as pd
        tr = pd.concat([parts[c][0] for c in sorted(parts)]); te = pd.concat([parts[c][1] for c in sorted(parts)])
        y = te["label"].to_numpy().astype(float); Xte = te[F].to_numpy()
        if not S.has(model="central_lr", seed=s):
            m = LogisticRegression(max_iter=3000).fit(tr[F].to_numpy(), tr["label"].to_numpy())
            S.add({"model": "central_lr", "seed": s, **metrics(y, m.predict_proba(Xte)[:, 1])})
        if not S.has(model="central_hgb", seed=s):
            m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(tr[F].to_numpy(), tr["label"].to_numpy())
            S.add({"model": "central_hgb", "seed": s, **metrics(y, m.predict_proba(Xte)[:, 1])})
        if not S.has(model="local_only_lr", seed=s):
            aps = []
            for c in sorted(parts):
                m = LogisticRegression(max_iter=3000).fit(parts[c][0][F].to_numpy(), parts[c][0]["label"].to_numpy())
                aps.append(metrics(y, m.predict_proba(Xte)[:, 1]))
            S.add({"model": "local_only_lr", "seed": s,
                   **{k: float(np.mean([a[k] for a in aps])) for k in aps[0]}})
        print("baselines seed", s, flush=True)

def sweep_prev():
    S = Store("prev.csv", ["prev", "het", "agg", "attack", "seed"])
    for prev in (1.0, 0.5, 0.25):
        for het in (0.3, 1.0, 1.8):
            per = int(round(PER / prev))
            for s in SEEDS:
                df = None
                for agg in ("fedavg", "trimmed", "krum"):
                    for attack in ("clean", "boost", "alie"):
                        if S.has(prev=prev, het=het, agg=agg, attack=attack, seed=s): continue
                        if df is None: df = gen(s, per=per, het=het, prev=prev)
                        r = fed(df, agg, attack, s)
                        S.add({"prev": prev, "het": het, "agg": agg, "attack": attack, "seed": s,
                               "n_per_client": per, "realised_prev": float(df.label.mean()),
                               **metrics(r["y"], r["p"])})
            print("prev", prev, "het", het, "done", flush=True)

if __name__ == "__main__":
    for name in sys.argv[1:] or ["frontier", "krumf", "targeted", "baselines", "prev"]:
        {"frontier": sweep_frontier, "krumf": sweep_krumf, "targeted": sweep_targeted,
         "baselines": sweep_baselines, "prev": sweep_prev}[name]()
    print("ALL DONE", flush=True)
