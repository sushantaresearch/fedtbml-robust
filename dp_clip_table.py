import pandas as pd
from phase1 import mean_ci
import dp_accountant as dpa

d = pd.read_csv("results_rev/dp_clip.csv")
print("rows:", len(d), "| seeds:", d["seed"].nunique())
steps, q = dpa.steps_from_config(2100, 256, 3, 8)
SIG = sorted(d["sigma"].unique())
print("\nPR-AUC, clean FedAvg, Poisson DP-SGD, 10 seeds, mean +/- 95% CI (no-DP reference 0.615)")
print(f"{'clip C':>7} |" + "".join(
    f"{('clip only' if s == 0 else 'eps=' + format(dpa.compute_epsilon(s, q, steps), '.1f')):>18}" for s in SIG))
for C in sorted(d["clip"].unique()):
    row = f"{C:>7} |"
    for s in SIG:
        m, c = mean_ci(d[(d["clip"] == C) & (d["sigma"] == s)]["ap"].values)
        row += f"{m:>10.3f}+/-{c:.3f}"
    print(row)
