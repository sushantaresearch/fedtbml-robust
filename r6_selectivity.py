"""Round 6 (post hoc, reviewer-driven, descriptive; see DESIGN_LOCK_round6.md).
Paired target-minus-other recall change per seed: D = (R_T,attack - R_T,clean) - (R_O,attack - R_O,clean),
Recall@5% from results_rev/targeted.csv (broad target set) and results_rev/r2b_narrow.csv (narrow set).
Student-t 95% CI of the mean over seeds, unadjusted paired t-test p. No model is re-run.
Also writes the narrow-set change in other-line recall at gamma=1 for the text range check.
"""
import numpy as np, pandas as pd
from scipy import stats
rows = []
for name, f in (("broad", "results_rev/targeted.csv"), ("narrow", "results_rev/r2b_narrow.csv")):
    t = pd.read_csv(f)
    for agg in sorted(t["agg"].unique()):
        c = t[(t["agg"] == agg) & (t["mode"] == "clean")].sort_values("seed")
        for g in ("gamma1", "gamma4"):
            a = t[(t["agg"] == agg) & (t["mode"] == g)].sort_values("seed")
            assert (a.seed.values == c.seed.values).all()
            dT = a.rec5_in.values - c.rec5_in.values
            dO = a.rec5_out.values - c.rec5_out.values
            d = dT - dO
            h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append(dict(target_set=name, agg=agg, mode=g, mean_D=d.mean(), lo=d.mean() - h, hi=d.mean() + h,
                             p_unadj=stats.ttest_1samp(d, 0).pvalue, mean_dTarget=dT.mean(), mean_dOther=dO.mean(),
                             mean_pos_target=a.npos_in.mean(), n_seeds=len(d)))
out = pd.DataFrame(rows)
out.to_csv("results_rev/r6_selectivity.csv", index=False)
print(out.round(3).to_string())
n = out[out.target_set == "narrow"]
print("intervals including zero:", int(((out.lo <= 0) & (out.hi >= 0)).sum()), "of", len(out))
print("narrow gamma1 other-line change range:", n[n["mode"] == "gamma1"].mean_dOther.round(4).tolist())
