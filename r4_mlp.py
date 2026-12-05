"""Round 4 (design lock: DESIGN_LOCK_round4.md). Checkpointed; reruns skip finished work.
  python r4_mlp.py          # R4-A federated MLP check (300 runs), with wall-clock per run
  python r4_mlp.py timing   # R4-B timed re-run of the linear frontier (150 runs)
"""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import average_precision_score
import synth_trade as st
import fed_core as fc, rev_run as rr
from phase1 import ROUNDS

H = 16
D = len(st.FEATURES)
NP = D * H + H + H + 1          # W1, b1, W2, b2


def unpack(w):
    i = 0
    W1 = w[i:i + D * H].reshape(D, H); i += D * H
    b1 = w[i:i + H]; i += H
    W2 = w[i:i + H]; i += H
    b2 = w[i]
    return W1, b1, W2, b2


def forward(w, X):
    W1, b1, W2, b2 = unpack(w)
    A = np.tanh(X @ W1 + b1)
    z = A @ W2 + b2
    return A, z


def predict(w, X):
    return fc._sigmoid(forward(w, X)[1])


def local_train(w0, X, y, epochs=3, lr=0.2, batch_size=256, l2=1e-4, rng=None):
    rng = rng or np.random.default_rng()
    w = w0.copy(); n = X.shape[0]
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            Xb, yb = X[b], y[b]
            W1, b1, W2, b2 = unpack(w)
            A = np.tanh(Xb @ W1 + b1)
            p = fc._sigmoid(A @ W2 + b2)
            e = (p - yb) / len(b)                       # dL/dz
            gW2 = A.T @ e
            gb2 = e.sum()
            dA = np.outer(e, W2) * (1 - A ** 2)
            gW1 = Xb.T @ dA
            gb1 = dA.sum(axis=0)
            g = np.concatenate([gW1.ravel(), gb1, gW2, [gb2]]) + l2 * w
            w = w - lr * g
    return w


def run_mlp(df, agg, attack, seed, frac=2, z=1.0, lr=0.2, beta=0.2, boost_factor=2.0, krum_m=2):
    rng = np.random.default_rng(seed)
    feats = st.FEATURES
    cids = sorted(df["client_id"].unique())
    pc = () if attack == "clean" else tuple(range(frac))
    train, Xt, yt = {}, [], []
    for c in cids:                                      # identical split code to fed_core.run_federation
        sub = df[df["client_id"] == c]
        Xc = sub[feats].to_numpy(); yc = sub["label"].to_numpy().astype(float)
        n_c = len(yc); idx = rng.permutation(n_c); cut = int(n_c * 0.7)
        tr, te = idx[:cut], idx[cut:]
        train[c] = (Xc[tr], yc[tr]); Xt.append(Xc[te]); yt.append(yc[te])
    Xt = np.vstack(Xt); yt = np.concatenate(yt)
    w_g = np.random.default_rng(seed + 9999).normal(0.0, 0.1, NP)
    for r in range(1, ROUNDS + 1):
        upd = {}
        for c in cids:
            Xc, yc = train[c]
            w_c = local_train(w_g, Xc, yc, lr=lr, rng=np.random.default_rng(seed + r * 100 + c))
            if c in pc and attack == "boost":
                w_c = w_g - boost_factor * len(cids) * (w_c - w_g)
            upd[c] = w_c
        mal = [c for c in cids if c in pc]; hon = [c for c in cids if c not in pc]
        if attack == "alie" and mal and hon:
            Hs = np.stack([upd[c] for c in hon])
            m_up = Hs.mean(axis=0) - z * Hs.std(axis=0)
            for c in mal: upd[c] = m_up
        U = [upd[c] for c in cids]; sizes = [len(train[c][1]) for c in cids]
        if agg == "fedavg": w_g = fc.agg_fedavg(U, sizes)
        elif agg == "trimmed": w_g = fc.agg_trimmed_mean(U, beta=beta)
        elif agg == "krum":
            f = max(1, len(pc))
            w_g = fc.agg_krum(U, n_byzantine=f, multi=krum_m)
        elif agg == "median": w_g = fc.agg_median(U)
        elif agg == "geomed": w_g = fc.agg_geomed(U)
        else: raise ValueError(agg)
    p = predict(w_g, Xt)
    return {"y": yt, "p": p, "final_ap": average_precision_score(yt, p), "wnorm": float(np.linalg.norm(w_g))}


def run_A():
    S = rr.Store("r4_mlp.csv", ["lr", "agg", "attack", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for lr in (0.2, 2.0):
            for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
                for att in ("clean", "boost", "alie"):
                    if S.has(lr=lr, agg=agg, attack=att, seed=s): continue
                    t0 = time.perf_counter()
                    r = run_mlp(df, agg, att, s, lr=lr)
                    dt = time.perf_counter() - t0
                    S.add({"lr": lr, "agg": agg, "attack": att, "seed": s, "sec": round(dt, 3),
                           "wnorm": r["wnorm"], **rr.metrics(r["y"], r["p"])})
        print("mlp seed", s, flush=True)


def run_B():
    S = rr.Store("r4_timing.csv", ["agg", "attack", "seed"])
    for s in range(10):
        df = rr.gen(s)
        for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
            for att in ("clean", "boost", "alie"):
                if S.has(agg=agg, attack=att, seed=s): continue
                t0 = time.perf_counter()
                r = rr.fed(df, agg, att, s)
                dt = time.perf_counter() - t0
                S.add({"agg": agg, "attack": att, "seed": s, "sec": round(dt, 3), **rr.metrics(r["y"], r["p"])})
        print("timing seed", s, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "timing": run_B()
    else: run_A()
