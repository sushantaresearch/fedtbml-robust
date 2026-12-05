"""Writes manuscript_rev/tab_r15_noise.tex (main-paper table of the ALIE noise result) from the unrounded files:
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


def row(tau, seeds, S, C, T):
    s = S[S.tau == tau].set_index("agg")["mean"]; others = s.drop("krum")
    k = C[(C.tau == tau) & (C["agg"] == "krum")]
    t = T[(T.A == "krum") | (T.B == "krum")]
    tl = "0" if tau == 0 else ("0.5" if tau == 0.5 else "1")
    return (f"{tl} & {seeds} & {s['krum']:.3f} & {others.min():.3f}--{others.max():.3f} & "
            f"{int(k.r_mal_any.sum())} of {int(k.rounds.sum())} & {fp(t.holm_t.min())} & {fp(t.holm_w.min())} \\\\")


L = [r"\begin{tabular}{llccccc}", r"\toprule",
     r"$\tau$ & Seeds & \shortstack{Multi-\\Krum} & \shortstack{Other four\\(range)} & \shortstack{Rounds with a\\malicious pick} & \shortstack{Min.\ Holm\\$p$ ($t$)} & \shortstack{Min.\ Holm\\$p$ (W)} \\",
     r"\midrule"]
for tau in (0.0, 0.5, 1.0):
    L.append(row(tau, "0--9", S13, C13, T13[(T13.family == "C") & (T13.seeds == f"lr0.2_tau{tau}")]))
L.append(r"\midrule")
for tau in (0.0, 0.5, 1.0):
    L.append(row(tau, "10--29", S15, C15, T15[T15.family == f"fresh_tau{tau}"]))
L += [r"\bottomrule", r"\end{tabular}"]
open("manuscript_rev/tab_r15_noise.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))
