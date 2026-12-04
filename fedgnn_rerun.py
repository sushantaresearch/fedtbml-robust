"""Federated GCN re-run (current environment) plus local-only GCN baselines on the same per-client graphs."""
import numpy as np
from sklearn.metrics import average_precision_score
import synth_trade as st
from gnn_ref import federated_gnn, _split_masks
from graph_eval import graph, gcn_fit_predict
from rev_run import Store

S = Store("fedgnn_rev.csv", ["cond", "seed"])
conds = {"clean": dict(agg="fedavg", poison_client=None), "poisoned": dict(agg="fedavg", poison_client=0),
         "trimmed": dict(agg="trimmed", poison_client=0)}
for s in range(10):
    for cond, kw in conds.items():
        if S.has(cond=cond, seed=s): continue
        ap = federated_gnn(relational_strength=1.0, rounds=10, local_epochs=3, seed=s, **kw)
        S.add({"cond": cond, "seed": s, "ap": ap})
    df = st.generate_relational(relational_strength=1.0, seed=s)
    for ep in (30, 150):
        cond = f"local_only_{ep}"
        if S.has(cond=cond, seed=s): continue
        ys, ps = [], []
        for c in sorted(df.client_id.unique()):
            G = graph(df[df.client_id == c]); tr, te = _split_masks(G["y"], seed=s)
            p = gcn_fit_predict(G, tr, G, s, epochs=ep); ys.append(G["y"][te]); ps.append(p[te])
        S.add({"cond": cond, "seed": s, "ap": float(average_precision_score(np.concatenate(ys), np.concatenate(ps)))})
    print("fedgnn seed", s, flush=True)
print("FEDGNN DONE", flush=True)
