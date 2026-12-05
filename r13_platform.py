"""Round 13: compare the rate-4.0 result files first made on the Linux test machine (*_linuxvm.csv) with the
re-runs on the pinned laptop (the files the paper uses). Writes results_rev/r13_platform.json.  python r13_platform.py"""
import os, json, numpy as np, pandas as pd
os.makedirs("manuscript_rev", exist_ok=True)
R = "results_rev/"
spec = [("r2_eval", ["lr", "agg", "attack", "seed"], "ap"), ("r3_converged", ["z", "b", "agg", "seed"], "ap"),
        ("r10_logit_lr4", ["agg", "attack", "seed"], "ap_logit")]
out = {"files": {}}; tot = chg = 0; mx = 0.0; mxc = 0.0
for name, keys, col in spec:
    a = pd.read_csv(R + name + "_linuxvm.csv"); b = pd.read_csv(R + name + ".csv")
    if "lr" in keys: a, b = a[a.lr == 4.0], b[b.lr == 4.0]
    m = a.merge(b, on=keys, suffixes=("_linux", "_laptop")); d = (m[col + "_laptop"] - m[col + "_linux"]).abs()
    cell = m.groupby([k for k in keys if k != "seed"])[[col + "_linux", col + "_laptop"]].mean()
    cd = (cell[col + "_laptop"] - cell[col + "_linux"]).abs()
    out["files"][name] = {"runs": int(len(m)), "changed": int((d > 0).sum()), "max_run_diff": round(float(d.max()), 4), "max_cell_mean_diff": round(float(cd.max()), 4)}
    tot += len(m); chg += int((d > 0).sum()); mx = max(mx, float(d.max())); mxc = max(mxc, float(cd.max()))
out.update(runs=tot, changed=chg, max_run_diff=round(mx, 4), max_cell_mean_diff=round(mxc, 4))
json.dump(out, open(R + "r13_platform.json", "w"), indent=1); print(json.dumps(out, indent=1))

# Table S21: every rate-4.0 cell whose mean PR-AUC changed between the two machines (written from the same files)
NAME = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geometric median", "normclip": "Norm bounding"}
EXP = {"r2_eval": "Learning-rate table", "r3_converged": "Larger ALIE grid", "r10_logit_lr4": "Raw logits, rate 4.0"}
rows = []
for name, keys, col in spec:
    a = pd.read_csv(R + name + "_linuxvm.csv"); b = pd.read_csv(R + name + ".csv")
    if "lr" in keys: a, b = a[a.lr == 4.0], b[b.lr == 4.0]
    m = a.merge(b, on=keys, suffixes=("_linux", "_laptop"))
    grp = [k for k in keys if k not in ("seed", "lr")]
    for g, d in m.groupby(grp):
        g = g if isinstance(g, tuple) else (g,)
        lin, lap = d[col + "_linux"].mean(), d[col + "_laptop"].mean(); n = int((d[col + "_linux"] != d[col + "_laptop"]).sum())
        if n == 0: continue
        lab = dict(zip(grp, g)); cell = NAME[lab["agg"]]
        if "attack" in lab: cell += ", " + {"boost": "model replacement", "alie": "ALIE", "clean": "clean"}[lab["attack"]]
        if "z" in lab: cell += f", $b{{=}}{int(lab['b'])}$, $z{{=}}{lab['z']:g}$"
        rows.append(f"{EXP[name]} & {cell} & {lin:.3f} & {lap:.3f} & {lap - lin:+.5f} & {n} of {len(d)} \\\\")
L = ["\\begin{tabular}{llcccc}", "\\toprule", "Experiment & Cell & Linux & Laptop & Change & Runs changed \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
open("manuscript_rev/tab_r13_platform.tex", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("wrote tab_r13_platform.tex", len(rows), "cells")
