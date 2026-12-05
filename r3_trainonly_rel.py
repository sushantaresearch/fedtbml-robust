"""Addendum 3c: relational graph evaluation with preprocessing fitted on training rows only.
Checkpointed; re-running resumes. Output: results_rev/r3_trainonly_rel.csv"""
import sys, os, numpy as np, pandas as pd
import synth_trade as st
import graph_eval as ge
from gnn_ref import _split_masks
from rev_run import Store, metrics

def refit(df, trmask):
    d = df.reset_index(drop=True).copy()
    trmask = np.asarray(trmask, bool)
    s = d[trmask]
    med = s.groupby(["client_id", "hs6"])["declared_unit_value"].median()
    fb = s.groupby("client_id")["declared_unit_value"].median()
    key = pd.MultiIndex.from_frame(d[["client_id", "hs6"]])
    hm = pd.Series(med.reindex(key).to_numpy(), index=d.index)
    hm = hm.fillna(d["client_id"].map(fb))
    d["hs6_median"] = hm
    d["dev_from_hs6_median"] = np.log(d["declared_unit_value"] / d["hs6_median"])
    d["abs_dev_from_hs6_median"] = d["dev_from_hs6_median"].abs()
    vpk = np.log(d["declared_unit_value"] / d["weight"].clip(lower=1e-3))
    vpu = np.log(d["declared_unit_value"] / d["quantity"].clip(lower=1e-3))
    d["value_per_kg_z"] = (vpk - vpk[trmask].mean()) / (vpk[trmask].std() + 1e-9)
    d["value_per_unit_z"] = (vpu - vpu[trmask].mean()) / (vpu[trmask].std() + 1e-9)
    return d

def control():
    mx = 0.0
    for rs, ov in ge.CELLS:
        df = st.generate_relational(relational_strength=rs, entity_overlap=ov, seed=0)
        a = df.reset_index(drop=True)[st.FEATURES].to_numpy("float64")
        b = refit(df, np.ones(len(df), bool))[st.FEATURES].to_numpy("float64")
        mx = max(mx, float(np.abs(a - b).max()))
    print("CONTROL max abs feature difference (all-rows refit vs original):", mx, flush=True)
    return mx

if __name__ == "__main__":
    mx = control()
    assert mx < 1e-4, "control failed"
    OUTF = os.environ.get("R3_OUT", "r3_trainonly_rel.csv")
    SEEDS = [int(x) for x in os.environ.get("R3_SEEDS", "0,1,2,3,4,5,6,7,8,9").split(",")]
    S = Store(OUTF, ["protocol", "rs", "ov", "seed", "model"])
    for seed in SEEDS:
        for rs, ov in ge.CELLS:
            df = st.generate_relational(relational_strength=rs, entity_overlap=ov, seed=seed).reset_index(drop=True)
            for prot in ge.PROTOCOLS:
                if all(S.has(protocol=prot, rs=rs, ov=ov, seed=seed, model=m) for m in ge.MODELS):
                    continue
                y = df["label"].to_numpy()
                if prot == "random_trans":
                    mtr, mte = _split_masks(y, seed=seed); tr = mtr
                    G = ge.graph(refit(df, tr)); Gtr = Gte = G
                elif prot == "ring_trans":
                    mtr, mte = ge.ring_masks(df, seed); tr = mtr
                    G = ge.graph(refit(df, tr)); Gtr = Gte = G
                else:
                    tr, te = ge.ring_masks(df, seed)
                    d2 = refit(df, tr)
                    Gtr, Gte = ge.graph(d2[tr]), ge.graph(d2[te])
                    mtr = np.ones(len(Gtr["y"]), bool); mte = np.ones(len(Gte["y"]), bool)
                preds = ge.run_models(Gtr, mtr, Gte, mte, seed)
                yte = Gte["y"][mte].astype(float)
                for m, p in preds.items():
                    S.add({"protocol": prot, "rs": rs, "ov": ov, "seed": seed, "model": m,
                           "n_test": len(yte), **metrics(yte, p)})
            print("trainonly seed", seed, "rs", rs, "ov", ov, flush=True)
    print("TRAINONLY DONE", flush=True)
