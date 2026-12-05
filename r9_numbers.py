"""Round 9 numbers (computed from results_rev/r9_*.csv and the original files). Writes results_rev/r9_numbers.json."""
import json, numpy as np, pandas as pd
from scipy import stats
R = "results_rev/"
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n-1)*x.std(ddof=1)/np.sqrt(n) if n > 1 else float("nan")
    return float(m), float(h)
out = {}
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]
# A
for tag, f in (("orig", "r2b_narrow.csv"), ("train", "r9_narrow_trainrows.csv")):
    d = pd.read_csv(R+f); out["A_"+tag] = {"lines_mean": float(d.groupby("seed").n_target_lines.first().mean()),
        "share_rows_all_mean": float(d.groupby("seed").share_rows_all.first().mean()),
        "npos_in_mean": float(d[d["mode"]=="clean"].groupby("seed").npos_in.first().mean()),
        "npos_in_min": int(d[d["mode"]=="clean"].groupby("seed").npos_in.first().min()),
        "npos_in_max": int(d[d["mode"]=="clean"].groupby("seed").npos_in.first().max())}
    for a in AG:
        for g in ("gamma1", "gamma4"):
            c = d[(d["agg"]==a)&(d["mode"]=="clean")].set_index("seed"); k = d[(d["agg"]==a)&(d["mode"]==g)].set_index("seed")
            out["A_"+tag][f"{a}|{g}"] = {"rec_in_clean": float(c.rec5_in.mean()), "rec_in_att": float(k.rec5_in.mean()),
                "d_in": ci((k.rec5_in-c.rec5_in).values), "d_out": ci((k.rec5_out-c.rec5_out).values)}
o=pd.read_csv(R+"r2b_narrow.csv"); t=pd.read_csv(R+"r9_narrow_trainrows.csv")
out["A_clean_identical_ap"] = float(np.abs(o[o["mode"]=="clean"].sort_values(["agg","seed"]).ap.values - t[t["mode"]=="clean"].sort_values(["agg","seed"]).ap.values).max())
# B
b = pd.read_csv(R+"r9_fedgnn_matched.csv"); b0 = pd.read_csv(R+"fedgnn_rev.csv")
out["B"] = {c: ci(b[b.cond==c].ap) for c in ("clean","poisoned","trimmed")}
out["B_orig"] = {c: ci(b0[b0.cond==c].ap) for c in ("clean","poisoned","trimmed","local_only_30","local_only_150")}
g = pd.read_csv(R+"graph_eval.csv"); g = g[(g.protocol=="random_trans")&(g.rs==1.0)&(g.ov==0.5)]
out["B_central"] = {m: ci(g[g.model==m].ap) for m in g.model.unique()}
# C
c = pd.read_csv(R+"r9_mlp_logit.csv"); w = pd.read_csv(R+"r4_mlp.csv")
for tag, d in (("logit", c), ("sigmoid", w)):
    out["C_"+tag] = {}
    for lr in (0.2, 2.0):
        for a in AG:
            cl = d[(d.lr==lr)&(d["agg"]==a)&(d.attack=="clean")].sort_values("seed").ap.values
            rec = {}
            for att in ("clean","boost","alie"):
                x = d[(d.lr==lr)&(d["agg"]==a)&(d.attack==att)].sort_values("seed").ap.values
                rec[att] = ci(x)
                if att != "clean": rec["ret_"+att] = float(np.mean(x/cl))
            out["C_"+tag][f"{lr}|{a}"] = rec
json.dump(out, open(R+"r9_numbers.json","w"), indent=1)
print("ok")

# ---- Round 9b additions (review fixes): selectivity contrast on the training-rows target set, and paired GCN contrasts ----
def pt(x):
    x = np.asarray(x, float); m, h = ci(x); p = float(stats.ttest_1samp(x, 0.0).pvalue); return [m, h, p]
out2 = {}
for tag, f in (("orig", "r2b_narrow.csv"), ("train", "r9_narrow_trainrows.csv")):
    d = pd.read_csv(R+f); out2["S_"+tag] = {}
    for a in AG:
        for g in ("gamma1", "gamma4"):
            c = d[(d["agg"]==a)&(d["mode"]=="clean")].set_index("seed").sort_index(); k = d[(d["agg"]==a)&(d["mode"]==g)].set_index("seed").sort_index()
            D = (k.rec5_in-c.rec5_in) - (k.rec5_out-c.rec5_out)
            out2["S_"+tag][f"{a}|{g}"] = pt(D.values)
    cl = d[d["mode"]=="clean"].groupby("seed").first()
    out2["S_"+tag]["lines_min"] = int(cl.n_target_lines.min()); out2["S_"+tag]["lines_max"] = int(cl.n_target_lines.max())
    out2["S_"+tag]["share_min"] = float(cl.share_rows_all.min()); out2["S_"+tag]["share_max"] = float(cl.share_rows_all.max())
    out2["S_"+tag]["test_share_mean"] = float(cl.share_rows_test.mean())
b = pd.read_csv(R+"r9_fedgnn_matched.csv").sort_values(["cond","seed"]); b0 = pd.read_csv(R+"fedgnn_rev.csv").sort_values(["cond","seed"])
g = lambda df, c: df[df.cond==c].ap.values
out2["G"] = {"fed150_minus_local150": pt(g(b,"clean")-g(b0,"local_only_150")),
             "fed150_minus_fed30": pt(g(b,"clean")-g(b0,"clean")),
             "fed30_minus_local30": pt(g(b0,"clean")-g(b0,"local_only_30")),
             "fed150_minus_central": None,
             "trim150_minus_clean150": pt(g(b,"trimmed")-g(b,"clean")),
             "trim30_minus_clean30": pt(g(b0,"trimmed")-g(b0,"clean"))}
out["Round9b"] = out2
json.dump(out, open(R+"r9_numbers.json","w"), indent=1)
print("ok 9b")
