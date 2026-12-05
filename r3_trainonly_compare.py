"""Addendum 3c: compare train-only relational run with graph_eval.csv. Writes manuscript_rev/tab_r3_trainonly_rel.tex and results_rev/r3_trainonly_rel_numbers.json. Nothing typed by hand."""
import os, json, numpy as np, pandas as pd
os.makedirs("manuscript_rev", exist_ok=True)
a = pd.read_csv("results_rev/graph_eval.csv"); import glob
A0 = pd.read_csv("results_rev/r3_trainonly_rel.csv"); A0 = A0[A0.seed <= 5]  # job A was stopped after seed 5; seeds 6-9 come from the jobs b and c
b = pd.concat([A0] + [pd.read_csv(f) for f in ["results_rev/r3_trainonly_rel_b.csv", "results_rev/r3_trainonly_rel_c.csv"]])
assert not b.duplicated(["protocol","rs","ov","seed","model"]).any()
K = ["protocol", "rs", "ov", "seed", "model"]
m = a.merge(b, on=K, suffixes=("_all", "_tr"))
assert len(m) == len(b) == len(a), (len(a), len(b), len(m))
assert (m["n_test_all"] == m["n_test_tr"]).all() and (m["npos_all"] == m["npos_tr"]).all()
m["d_ap"] = m["ap_tr"] - m["ap_all"]; m["d_rec"] = m["rec5_tr"] - m["rec5_all"]
g = m.groupby(["protocol", "rs", "ov", "model"], sort=False)
cell = g.agg(d_ap=("d_ap", "mean"), mx_ap=("d_ap", lambda x: x.abs().max()), d_rec=("d_rec", "mean"), mx_rec=("d_rec", lambda x: x.abs().max())).reset_index()
MODELS = ["lr", "hgb", "sgc", "entity_hgb", "gcn"]; NM = {"lr": "LR", "hgb": "HGB", "sgc": "SGC", "entity_hgb": "Entity HGB", "gcn": "GCN"}
PN = {"random_trans": "Random split", "ring_trans": "Ring-disjoint, transductive", "ring_induc": "Ring-disjoint, inductive"}
rows = []
for prot in ["random_trans", "ring_trans", "ring_induc"]:
    for rs, ov in [(0.0, 0.5), (0.5, 0.5), (1.0, 0.5), (1.0, 0.0), (1.0, 1.0)]:
        c = cell[(cell.protocol == prot) & (cell.rs == rs) & (cell.ov == ov)].set_index("model")
        rows.append(f"{PN[prot]} & {rs:g} & {ov:g} & " + " & ".join(f"{c.loc[x,'d_ap']:+.4f}" for x in MODELS) + " \\\\")
tab = ("\\begin{tabular}{lcc" + "c" * 5 + "}\n\\toprule\nProtocol & $\\rho$ & $o$ & " + " & ".join(NM[x] for x in MODELS) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
open("manuscript_rev/tab_r3_trainonly_rel.tex", "w").write(tab)
byp = {}
for prot in ["random_trans", "ring_trans", "ring_induc"]:
    s = cell[cell.protocol == prot]
    byp[prot] = {"max_abs_mean_dap": float(s.d_ap.abs().max()), "max_abs_seed_dap": float(s.mx_ap.max()), "max_abs_mean_drec": float(s.d_rec.abs().max()), "max_abs_seed_drec": float(s.mx_rec.max())}
gc = cell[cell.model == "gcn"]
out = {"n_rows": int(len(m)), "n_cells": int(len(cell)), "overall_max_abs_mean_dap": float(cell.d_ap.abs().max()), "overall_max_abs_seed_dap": float(cell.mx_ap.max()),
       "overall_max_abs_mean_drec": float(cell.d_rec.abs().max()), "overall_max_abs_seed_drec": float(cell.mx_rec.max()), "by_protocol": byp,
       "gcn_max_abs_mean_dap": float(gc.d_ap.abs().max()), "worst_cell": cell.loc[cell.d_ap.abs().idxmax()].to_dict(), "worst_seed_cell": cell.loc[cell.mx_ap.idxmax()].to_dict()}
json.dump(out, open("results_rev/r3_trainonly_rel_numbers.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

# extra numbers quoted in the text: relational cell rho=1, o=0.5
from scipy import stats
ex = {}
for prot in ["random_trans", "ring_trans", "ring_induc"]:
    r = {}
    for tag, d in (("all", a), ("train", b)):
        g = d[(d.protocol == prot) & (d.rs == 1.0) & (d.ov == 0.5)].pivot(index="seed", columns="model", values="ap")
        r[tag] = {"means": {k: float(g[k].mean()) for k in MODELS},
                  "order": list(g.mean().sort_values(ascending=False).index),
                  "gcn_minus_entity": float((g["gcn"] - g["entity_hgb"]).mean()),
                  "gcn_minus_entity_p": float(stats.ttest_rel(g["gcn"], g["entity_hgb"]).pvalue),
                  "gcn_minus_lr": float((g["gcn"] - g["lr"]).mean()), "gcn_minus_lr_p": float(stats.ttest_rel(g["gcn"], g["lr"]).pvalue)}
    r["order_same"] = r["all"]["order"] == r["train"]["order"]
    ex[prot] = r
out["rho1_o05"] = ex
json.dump(out, open("results_rev/r3_trainonly_rel_numbers.json", "w"), indent=1, default=str)
print(json.dumps(ex, indent=1))
