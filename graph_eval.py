"""Reviewer 1, point 4: split strategy, ring overlap, transductive vs inductive, graph-aware baselines.

Protocols
  random_trans : random 70/30 split of declaration nodes over ONE graph (what the paper used).
                 Transductive: test nodes and edges are visible during training; rings appear in both folds.
  ring_trans   : whole RINGS are held out (no ring has declarations in both folds); still transductive.
  ring_induc   : same ring-disjoint split, but train and test graphs are separate induced subgraphs,
                 so the model never sees test nodes or edges (inductive). Edges between folds are dropped.
Models: lr, hgb (tabular), sgc (logistic regression on A^2 X), entity_hgb (boosting on entity-level
aggregates of importer/exporter), gcn (the paper's reference GCN, 150 epochs).
"""
import numpy as np, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import synth_trade as st
from gnn_ref import GCN, normalized_adj, _split_masks
from rev_run import Store, metrics

CELLS = [(0.0, 0.5), (0.5, 0.5), (1.0, 0.5), (1.0, 0.0), (1.0, 1.0)]
MODELS = ["lr", "hgb", "sgc", "entity_hgb", "gcn"]
PROTOCOLS = ["random_trans", "ring_trans", "ring_induc"]


def graph(df):
    d = df.reset_index(drop=True)
    X, ei, y = st.build_graph(d)
    return {"df": d, "X": X, "ei": ei, "y": y, "A": None}

def adj(G):
    if G["A"] is None:
        G["A"] = normalized_adj(G["ei"], len(G["y"]))
    return G["A"]

def smooth2(G):
    A = adj(G); Xt = torch.tensor(G["X"])
    return (A @ (A @ Xt)).numpy()

def entity_feats(d):
    cols = []
    for col in ("importer", "exporter"):
        g = d.groupby(col)["abs_dev_from_hs6_median"]
        cols += [g.transform("mean").to_numpy(), g.transform("max").to_numpy(), g.transform("count").to_numpy()]
    return np.column_stack(cols).astype("float32")

def ring_masks(df, seed):
    rng = np.random.default_rng(seed + 1000)
    ring = df["ring"].to_numpy(); n = len(df)
    rings = np.unique(ring[ring >= 0]); rng.shuffle(rings)
    tr_rings = rings[: int(round(0.7 * len(rings)))]
    honest = np.where(ring < 0)[0]; perm = rng.permutation(honest); cut = int(0.7 * len(honest))
    tr = np.zeros(n, bool); te = np.zeros(n, bool)
    tr[perm[:cut]] = True; te[perm[cut:]] = True
    ill = np.where(ring >= 0)[0]; is_tr = np.isin(ring[ill], tr_rings)
    tr[ill[is_tr]] = True; te[ill[~is_tr]] = True
    return tr, te

def gcn_fit_predict(Gtr, mtr, Gte, seed, epochs=150, cw=10.0):
    torch.manual_seed(seed)
    Xt = torch.tensor(Gtr["X"]); yt = torch.tensor(Gtr["y"]); A = adj(Gtr)
    model = GCN(Xt.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)
    w = torch.tensor([1.0, cw]); trm = torch.tensor(mtr)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(Xt, A)[trm], yt[trm], weight=w).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return F.softmax(model(torch.tensor(Gte["X"]), adj(Gte)), dim=1)[:, 1].numpy()

def run_models(Gtr, mtr, Gte, mte, seed):
    out = {}; Xtr, Xte = Gtr["X"], Gte["X"]; ytr = Gtr["y"][mtr]
    out["lr"] = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr[mtr], ytr).predict_proba(Xte[mte])[:, 1]
    out["hgb"] = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr[mtr], ytr).predict_proba(Xte[mte])[:, 1]
    Str, Ste = smooth2(Gtr), smooth2(Gte)
    out["sgc"] = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Str[mtr], ytr).predict_proba(Ste[mte])[:, 1]
    Etr = np.hstack([Xtr, entity_feats(Gtr["df"])]); Ete = np.hstack([Xte, entity_feats(Gte["df"])])
    out["entity_hgb"] = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Etr[mtr], ytr).predict_proba(Ete[mte])[:, 1]
    out["gcn"] = gcn_fit_predict(Gtr, mtr, Gte, seed)[mte]
    return out

if __name__ == "__main__":
    S = Store("graph_eval.csv", ["protocol", "rs", "ov", "seed", "model"])
    for seed in range(10):
        for rs, ov in CELLS:
            df = st.generate_relational(relational_strength=rs, entity_overlap=ov, seed=seed)
            G = graph(df); y = G["y"]
            for prot in PROTOCOLS:
                if all(S.has(protocol=prot, rs=rs, ov=ov, seed=seed, model=m) for m in MODELS):
                    continue
                if prot == "random_trans":
                    mtr, mte = _split_masks(y, seed=seed); Gtr = Gte = G
                elif prot == "ring_trans":
                    mtr, mte = ring_masks(G["df"], seed); Gtr = Gte = G
                else:
                    tr, te = ring_masks(G["df"], seed)
                    Gtr, Gte = graph(G["df"][tr]), graph(G["df"][te])
                    mtr = np.ones(len(Gtr["y"]), bool); mte = np.ones(len(Gte["y"]), bool)
                preds = run_models(Gtr, mtr, Gte, mte, seed)
                yte = Gte["y"][mte].astype(float)
                for m, p in preds.items():
                    S.add({"protocol": prot, "rs": rs, "ov": ov, "seed": seed, "model": m,
                           "n_test": len(yte), **metrics(yte, p)})
            print("graph seed", seed, "rs", rs, "ov", ov, flush=True)
    print("GRAPH DONE", flush=True)
