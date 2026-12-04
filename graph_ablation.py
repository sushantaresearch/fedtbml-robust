"""Does the entity-aggregate baseline win only because ring entities have few declarations (a count shortcut)?"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import synth_trade as st
from gnn_ref import _split_masks
from graph_eval import graph, ring_masks, entity_feats, CELLS
from rev_run import Store, metrics

S = Store("graph_ablation.csv", ["protocol", "rs", "ov", "seed", "model"])
for seed in range(10):
    for rs, ov in CELLS:
        df = st.generate_relational(relational_strength=rs, entity_overlap=ov, seed=seed)
        G = graph(df); y = G["y"]
        for prot in ("random_trans", "ring_trans", "ring_induc"):
            if prot == "random_trans":
                mtr, mte = _split_masks(y, seed=seed); Gtr = Gte = G
            elif prot == "ring_trans":
                mtr, mte = ring_masks(G["df"], seed); Gtr = Gte = G
            else:
                tr, te = ring_masks(G["df"], seed)
                Gtr, Gte = graph(G["df"][tr]), graph(G["df"][te])
                mtr = np.ones(len(Gtr["y"]), bool); mte = np.ones(len(Gte["y"]), bool)
            Etr, Ete = entity_feats(Gtr["df"]), entity_feats(Gte["df"])
            for name, cols in (("ent_no_count", [0, 1, 3, 4]), ("count_only", [2, 5])):
                if S.has(protocol=prot, rs=rs, ov=ov, seed=seed, model=name): continue
                Xtr = np.hstack([Gtr["X"], Etr[:, cols]]); Xte = np.hstack([Gte["X"], Ete[:, cols]])
                m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr[mtr], Gtr["y"][mtr])
                p = m.predict_proba(Xte[mte])[:, 1]
                S.add({"protocol": prot, "rs": rs, "ov": ov, "seed": seed, "model": name,
                       **metrics(Gte["y"][mte].astype(float), p)})
    print("ablation seed", seed, flush=True)
print("ABLATION DONE")
