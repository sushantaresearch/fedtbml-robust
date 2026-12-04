"""Reviewer 1, point 1: external check on the public DATE synthetic customs declarations.

Source: Roytsai27/Dual-Attentive-Tree-aware-Embedding, data/synthetic-imports-declarations.csv
(100,000 declarations, SHA-256 E89C9772...67C6). This file is itself SYNTHETIC; it is used as an
independent public data-generating process, not as evidence about real customs data.
Clients are customs offices with >= 1000 declarations; each client is subsampled to <= CAP rows
(seeded), so the seed varies the subsample, the train/test split and the training order.
"""
import numpy as np, pandas as pd
import synth_trade as st
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from rev_run import Store, metrics, fed, split_like_fed

PATH = "data_public/synthetic-imports-declarations.csv"
CAP, MIN_ROWS = 4000, 1000

def load_date(seed):
    d = pd.read_csv(PATH)
    d = d[(d.quantity > 0) & (d["gross.weight"] > 0) & (d["fob.value"] > 0) & (d["cif.value"] > 0)].copy()
    vc = d["office.id"].value_counts(); keep = sorted(vc[vc >= MIN_ROWS].index)
    d = d[d["office.id"].isin(keep)]
    d = pd.concat([g.sample(min(len(g), CAP), random_state=seed) for _, g in d.groupby("office.id")])
    out = pd.DataFrame({
        "client_id": d["office.id"].map({k: i for i, k in enumerate(keep)}).to_numpy(),
        "hs6": (d["tariff.code"] // 10000).astype(int).to_numpy(),
        "declared_unit_value": (d["fob.value"] / d["quantity"]).to_numpy(),
        "quantity": d["quantity"].astype(float).to_numpy(),
        "weight": d["gross.weight"].astype(float).to_numpy(),
        "label": d["illicit"].astype(int).to_numpy(),
    }).reset_index(drop=True)
    return st._engineer(out), keep

if __name__ == "__main__":
    S = Store("date_transfer.csv", ["model", "attack", "seed"])
    df0, keep = load_date(0)
    print("clients:", keep)
    print("rows per client:", df0.groupby("client_id").size().tolist())
    print("illicit rate per client:", df0.groupby("client_id").label.mean().round(3).tolist(),
          "| overall", round(df0.label.mean(), 4), "| distinct hs6:", df0.hs6.nunique(), flush=True)
    F = st.FEATURES
    for s in range(10):
        df, _ = load_date(s); parts = split_like_fed(df, s)
        tr = pd.concat([parts[c][0] for c in sorted(parts)]); te = pd.concat([parts[c][1] for c in sorted(parts)])
        y = te["label"].to_numpy().astype(float); Xte = te[F].to_numpy()
        for name, mk in (("central_lr", lambda: LogisticRegression(max_iter=3000)),
                         ("central_hgb", lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0))):
            if not S.has(model=name, attack="none", seed=s):
                m = mk().fit(tr[F].to_numpy(), tr["label"].to_numpy())
                S.add({"model": name, "attack": "none", "seed": s, "prev": float(df.label.mean()),
                       **metrics(y, m.predict_proba(Xte)[:, 1])})
        if not S.has(model="local_only_lr", attack="none", seed=s):
            ms = []
            for c in sorted(parts):
                m = LogisticRegression(max_iter=3000).fit(parts[c][0][F].to_numpy(), parts[c][0]["label"].to_numpy())
                ms.append(metrics(y, m.predict_proba(Xte)[:, 1]))
            S.add({"model": "local_only_lr", "attack": "none", "seed": s, "prev": float(df.label.mean()),
                   **{k: float(np.mean([a[k] for a in ms])) for k in ms[0]}})
        for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
            for attack in ("clean", "boost", "alie"):
                if S.has(model=agg, attack=attack, seed=s): continue
                r = fed(df, agg, attack, s)
                S.add({"model": agg, "attack": attack, "seed": s, "prev": float(df.label.mean()),
                       **metrics(r["y"], r["p"])})
        print("date seed", s, flush=True)
    print("DATE DONE", flush=True)
