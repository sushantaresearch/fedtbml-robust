"""Round 4 assets: table of the federated MLP check and the numbers quoted in the text (all from results_rev/r4_*.csv)."""
import json, numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci
R = "results_rev/"; OUT = "manuscript_rev/"
d = pd.read_csv(R + "r4_mlp.csv"); t = pd.read_csv(R + "r4_timing.csv"); f = pd.read_csv(R + "frontier_ext.csv")
AG = [("fedavg", "FedAvg"), ("trimmed", "Trimmed mean ($\\beta=0.2$)"), ("krum", "Multi-Krum"), ("median", "Coord. median"), ("geomed", "Geom. median")]
def v(lr, ag, at): return d[(d.lr == lr) & (d["agg"] == ag) & (d.attack == at)].sort_values("seed").ap.to_numpy()
pm = lambda a: "${:.3f} \\pm {:.3f}$".format(*mean_ci(a))
rows = []
for ag, nm in AG:
    rows.append(nm + " & " + " & ".join(pm(v(lr, ag, at)) for lr in (0.2, 2.0) for at in ("clean", "boost", "alie")) + " \\\\")
open(OUT + "tab_r4_mlp.tex", "w").write(
 "\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{Local learning rate $0.2$} & \\multicolumn{3}{c}{Local learning rate $2.0$} \\\\\n"
 "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nAggregator & Clean & Model repl. & ALIE & Clean & Model repl. & ALIE \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
N = {}
for lr in (0.2, 2.0):
    k = str(lr).replace(".", "")
    for ag, _ in AG:
        for at in ("clean", "boost", "alie"):
            N[f"mlp_{k}_{ag}_{at}"] = "%.3f" % v(lr, ag, at).mean()
    ok = v(lr, "krum", "alie")
    for ag, _ in AG:
        if ag == "krum": continue
        o = v(lr, ag, "alie"); dd = o - ok
        N[f"mlp_{k}_{ag}_minus_krum_alie"] = "%.3f" % dd.mean(); N[f"mlp_{k}_{ag}_minus_krum_alie_p"] = "%.3f" % stats.ttest_rel(o, ok).pvalue
    means = {ag: v(lr, ag, "alie").mean() for ag, _ in AG}
    N[f"mlp_{k}_alie_lowest"] = min(means, key=means.get)
N["mlp_median_s"] = "%.2f" % d.sec.median(); N["mlp_max_s"] = "%.2f" % d.sec.max()
m = t.merge(f, on=["agg", "attack", "seed"], suffixes=("_new", "_old"))
N["time_n"] = int(len(t)); N["time_median_s"] = "%.2f" % t.sec.median(); N["time_min_s"] = "%.2f" % t.sec.min(); N["time_max_s"] = "%.2f" % t.sec.max()
N["time_total_s"] = "%.0f" % t.sec.sum(); N["time_maxdiff"] = "%.1e" % (m.ap_new - m.ap_old).abs().max(); N["time_matched"] = int(len(m))
json.dump(N, open(OUT + "numbers_r4.json", "w"), indent=1); print(json.dumps(N, indent=1)); print(open(OUT + "tab_r4_mlp.tex").read())
