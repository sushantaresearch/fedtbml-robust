import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from phase1 import mean_ci
a = pd.read_csv("results_rev/graph_ablation.csv"); g = pd.read_csv("results_rev/graph_eval.csv")
print("rows in ablation:", len(a), "(300 expected)")
rows = pd.concat([g[g["model"].isin(["entity_hgb", "gcn"])], a])
print("PR-AUC mean +/- 95% CI, 10 seeds. entity_hgb = tabular + entity [mean, max, COUNT]; ent_no_count drops the count; count_only keeps only counts.")
for prot in ["random_trans", "ring_trans", "ring_induc"]:
    print(f"\n== {prot}")
    print(f"{'rs':>4} {'ov':>4} | {'gcn':>14} | {'entity_hgb':>14} | {'ent_no_count':>14} | {'count_only':>14}")
    for (rs, ov), x in rows[rows.protocol == prot].groupby(["rs", "ov"], sort=False):
        c = []
        for m in ("gcn", "entity_hgb", "ent_no_count", "count_only"):
            v = x[x["model"] == m].ap.values
            mm, hh = mean_ci(v); c.append(f"{mm:.3f}+/-{hh:.3f}")
        print(f"{rs:>4} {ov:>4} | " + " | ".join(f"{s:>14}" for s in c))
