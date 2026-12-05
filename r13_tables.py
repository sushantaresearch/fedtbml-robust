"""Round 13 tables for the Supplement (design lock: DESIGN_LOCK_round13.md). Reads results_rev/r13_*.csv.
Writes manuscript_rev/tab_r13_tests.tex and manuscript_rev/tab_r13_alie.tex.  python r13_tables.py
"""
import os; os.makedirs("manuscript_rev", exist_ok=True)
import pandas as pd
R, M = "results_rev/", "manuscript_rev/"
NAME = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord.\\ median", "geomed": "Geometric median"}
def pf(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
T = pd.read_csv(R + "r13_tests.csv")
def col(fam, att, seeds, k):
    g = T[(T.family == fam) & (T.attack == att) & (T.seeds == seeds)].set_index(["A", "B"])
    return g[k]
mrt, mrw = col("A_sigmoid", "boost", "0-9", "holm_t"), col("A_sigmoid", "boost", "0-9", "holm_w")
mlt, mlw = col("B_logit", "boost", "0-9", "holm_t"), col("B_logit", "boost", "0-9", "holm_w")
mld = col("B_logit", "boost", "0-9", "mean_diff")
alt, alw = col("A_sigmoid", "alie", "0-9", "holm_t"), col("A_sigmoid", "alie", "0-9", "holm_w")
frw = col("A_sigmoid", "alie", "10-29", "holm_w")
L = ["\\begin{tabular}{lrcccccc}", "\\toprule",
     " & & \\multicolumn{2}{c}{Model replacement} & \\multicolumn{2}{c}{Model replacement, raw logits} & \\multicolumn{2}{c}{ALIE} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
     "Pair (A $-$ B) & Diff.\\ (logits) & Holm $t$ & Holm W & Holm $t$ & Holm W & Holm $t$ & Holm W \\\\", "\\midrule"]
for ix in mrt.index:
    a, b = ix
    L.append(f"{NAME[a]} $-$ {NAME[b]} & ${mld[ix]:+.4f}$ & {pf(mrt[ix])} & {pf(mrw[ix])} & {pf(mlt[ix])} & {pf(mlw[ix])} & {pf(alt[ix])} & {pf(alw[ix])} \\\\")
frt, frw = col("A_sigmoid", "boost", "10-29", "holm_t"), col("A_sigmoid", "boost", "10-29", "holm_w")
fat, faw = col("A_sigmoid", "alie", "10-29", "holm_t"), col("A_sigmoid", "alie", "10-29", "holm_w")
fl = T[(T.family == "B_logit") & (T.attack == "boost") & (T.seeds == "10-29")].set_index(["A", "B"])
L += ["\\midrule", "\\multicolumn{8}{l}{Fresh seeds $10$--$29$ (raw logits stored for FedAvg and trimmed mean only)} \\\\", "\\midrule"]
for ix in frt.index:
    a, b = ix
    if ix in fl.index:
        lg = f"${fl.loc[[ix], 'mean_diff'].iloc[0]:+.4f}$ & & & {pf(fl.loc[[ix], 'p_t'].iloc[0])} & {pf(fl.loc[[ix], 'p_w'].iloc[0])}"
    else:
        lg = "-- & & & -- & --"
    L.append(f"{NAME[a]} $-$ {NAME[b]} & " + lg.split(' & & & ')[0] + f" & {pf(frt[ix])} & {pf(frw[ix])} & " + lg.split(' & & & ')[1] + f" & {pf(fat[ix])} & {pf(faw[ix])} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(M + "tab_r13_tests.tex", "w", encoding="utf-8").write("\n".join(L) + "\n")

S = pd.read_csv(R + "r13_alie_noniid_summary.csv"); C = pd.read_csv(R + "r13_alie_noniid.csv")
L = ["\\begin{tabular}{lcccccc}", "\\toprule",
     " & \\multicolumn{3}{c}{Learning rate 0.2} & \\multicolumn{3}{c}{Learning rate 4.0} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Aggregator & $\\tau{=}0$ & $\\tau{=}0.5$ & $\\tau{=}1$ & $\\tau{=}0$ & $\\tau{=}0.5$ & $\\tau{=}1$ \\\\", "\\midrule"]
for agg in ("fedavg", "trimmed", "krum", "median", "geomed"):
    cells = []
    for lr in (0.2, 4.0):
        for tau in (0.0, 0.5, 1.0):
            r = S[(S.lr == lr) & (S.tau == tau) & (S["agg"] == agg)].iloc[0]
            cells.append(f"{r['mean']:.3f} $\\pm$ {r['ci']:.3f}")
    L.append(f"{NAME[agg]} & " + " & ".join(cells) + " \\\\")
L.append("\\midrule")
cells = []
for lr in (0.2, 4.0):
    for tau in (0.0, 0.5, 1.0):
        k = C[(C.lr == lr) & (C.tau == tau) & (C["agg"] == "krum")]
        cells.append(f"{int(k.r_mal_any.sum())} of {int(k.rounds.sum())}")
L.append("Multi-Krum rounds with a malicious pick & " + " & ".join(cells) + " \\\\")
cells = []
for lr in (0.2, 4.0):
    for tau in (0.0, 0.5, 1.0):
        r = S[(S.lr == lr) & (S.tau == tau) & (S["agg"] == "krum")].iloc[0]; cells.append(f"{r['ret']:.3f}")
L.append("Multi-Krum retention & " + " & ".join(cells) + " \\\\")
L.append("\\midrule")
L.append("\\multicolumn{7}{l}{Paired difference from Multi-Krum (Holm $p$, $t$-test, ten pairs at each $\\tau$ and rate)} \\\\")
for other in ("fedavg", "trimmed", "median", "geomed"):
    cells = []
    for lr in (0.2, 4.0):
        for tau in (0.0, 0.5, 1.0):
            g = T[(T.family == "C") & (T.seeds == f"lr{lr}_tau{tau}")]
            r = g[((g.A == other) & (g.B == "krum")) | ((g.A == "krum") & (g.B == other))].iloc[0]
            d = r.mean_diff if r.A == other else -r.mean_diff
            cells.append(f"${d:+.3f}$ ({pf(r.holm_t)})")
    L.append(f"{NAME[other]} $-$ Multi-Krum & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(M + "tab_r13_alie.tex", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote tab_r13_tests.tex and tab_r13_alie.tex")
