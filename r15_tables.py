"""Writes manuscript_rev/tab_r15_noise.tex (main-paper table of the ALIE noise result) and
manuscript_rev/tab_r15_fresh_detail.tex (Supplement: all means and paired differences on seeds 10 to 29) from the unrounded files:
seeds 0 to 9: results_rev/r13_alie_noniid_summary.csv, r13_alie_noniid.csv, r13_tests.csv (round 13);
seeds 10 to 29: results_rev/r15_alie_noniid_fresh_summary.csv, r15_alie_noniid_fresh.csv, r15_tests.csv (round 15).
python r15_tables.py
"""
import os
import pandas as pd
os.makedirs("manuscript_rev", exist_ok=True)
R = "results_rev/"
S13 = pd.read_csv(R + "r13_alie_noniid_summary.csv"); S13 = S13[S13.lr == 0.2]
S15 = pd.read_csv(R + "r15_alie_noniid_fresh_summary.csv")
C13 = pd.read_csv(R + "r13_alie_noniid.csv"); C13 = C13[C13.lr == 0.2]
C15 = pd.read_csv(R + "r15_alie_noniid_fresh.csv")
T13 = pd.read_csv(R + "r13_tests.csv"); T15 = pd.read_csv(R + "r15_tests.csv")


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fr(x):  # round 17: smallest to largest Holm p of the four Multi-Krum contrasts
    lo, hi = x.min(), x.max()  # round 18: a value from 0.001 to 0.01 gets four decimals (0.0013, not 0.001)
    f = lambda p: f"{p:.4f}" if 0.001 <= p < 0.01 else fp(p)
    return f(hi) if (hi < 0.001 or f(lo) == f(hi)) else f"{f(lo)}--{f(hi)}"


def fp4(p):  # round 17: four decimals in the detail table, so values near 0.05 are not shown as 0.050
    return "$<$0.001" if p < 0.001 else f"{p:.4f}"


def row(tau, seeds, S, C, T):
    s = S[S.tau == tau].set_index("agg")["mean"]; others = s.drop("krum")
    k = C[(C.tau == tau) & (C["agg"] == "krum")]
    t = T[(T.A == "krum") | (T.B == "krum")]
    tl = "0" if tau == 0 else ("0.5" if tau == 0.5 else "1")
    return (f"{tl} & {seeds} & {s['krum']:.3f} & {others.min():.3f}--{others.max():.3f} & "
            f"{int(k.r_mal_any.sum())} of {int(k.rounds.sum())} & {fr(t.holm_t)} & {fr(t.holm_w)} \\\\")


L = [r"\begin{tabular}{llccccc}", r"\toprule",
     r"$\tau$ & Seeds & \shortstack{Multi-\\Krum} & \shortstack{Other four\\(range)} & \shortstack{Rounds with a\\malicious pick} & \shortstack{Holm $p$ ($t$),\\range} & \shortstack{Holm $p$ (W),\\range} \\",
     r"\midrule"]
for tau in (0.0, 0.5, 1.0):
    L.append(row(tau, "0--9", S13, C13, T13[(T13.family == "C") & (T13.seeds == f"lr0.2_tau{tau}")]))
L.append(r"\midrule")
for tau in (0.0, 0.5, 1.0):
    L.append(row(tau, "10--29", S15, C15, T15[T15.family == f"fresh_tau{tau}"]))
L += [r"\bottomrule", r"\end{tabular}"]
open("manuscript_rev/tab_r15_noise.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))

# Supplement table: every aggregator on seeds 10 to 29 at rate 0.2, with the paired difference from Multi-Krum
from scipy import stats
AGG = [("fedavg", "FedAvg"), ("trimmed", "Trimmed mean"), ("krum", "Multi-Krum"), ("median", "Coord.\\ median"), ("geomed", "Geom.\\ median")]


def pm(m, h):
    return f"${m:.3f} \\pm {h:.3f}$"


def sgn(m, h):
    return f"${m:+.3f} \\pm {h:.3f}$"


D = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"$\tau$ & Aggregator & PR-AUC & \shortstack{Difference from\\Multi-Krum} & \shortstack{Holm\\$p$ ($t$)} & \shortstack{Holm\\$p$ (W)} \\", r"\midrule"]
for tau in (0.0, 0.5, 1.0):
    s15 = S15[S15.tau == tau].set_index("agg"); c = C15[C15.tau == tau]
    T = T15[T15.family == f"fresh_tau{tau}"]
    k = c[c["agg"] == "krum"].set_index("seed").ap
    tl = {0.0: "0", 0.5: "0.5", 1.0: "1"}[tau]
    for i, (a, name) in enumerate(AGG):
        first = tl if i == 0 else ""
        if a == "krum":
            D.append(f"{first} & {name} & {pm(s15.loc[a, 'mean'], s15.loc[a, 'ci'])} & -- & -- & -- \\\\")
            continue
        d = (c[c["agg"] == a].set_index("seed").ap - k).dropna()
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        rr = T[((T.A == a) & (T.B == "krum")) | ((T.A == "krum") & (T.B == a))].iloc[0]
        D.append(f"{first} & {name} & {pm(s15.loc[a, 'mean'], s15.loc[a, 'ci'])} & {sgn(d.mean(), h)} & {fp4(rr.holm_t)} & {fp4(rr.holm_w)} \\\\")
    D.append(r"\midrule" if tau != 1.0 else r"\bottomrule")
D.append(r"\end{tabular}")
open("manuscript_rev/tab_r15_fresh_detail.tex", "w", encoding="utf-8", newline="\n").write("\n".join(D) + "\n")
print("\n".join(D))
