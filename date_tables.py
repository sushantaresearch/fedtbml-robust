import warnings; warnings.filterwarnings("ignore")
import itertools, numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci

d = pd.read_csv("results_rev/date_transfer.csv")
ci = lambda a: "{:.3f} +/- {:.3f}".format(*mean_ci(a))
print("seeds:", d.seed.nunique(), "| mean realised prevalence", round(d.prev.mean(), 4), "(no-skill PR-AUC)")
print("\nDetector baselines (no attack):")
for m in ("central_lr", "central_hgb", "local_only_lr"):
    g = d[d.model == m]; print(f"  {m:>14} AP {ci(g.ap.values)}  recall@5% {ci(g.rec5.values)}")
AG = ["fedavg", "trimmed", "krum", "median", "geomed"]
print(f"\n{'aggregator':>10} {'attack':>6} | {'abs PR-AUC':>16} | {'retention':>16} | {'recall@5%':>16} | missed")
for a in AG:
    cl = d[(d.model == a) & (d.attack == "clean")].set_index("seed")
    for atk in ("clean", "boost", "alie"):
        g = d[(d.model == a) & (d.attack == atk)].set_index("seed")
        print(f"{a:>10} {atk:>6} | {ci(g.ap.values):>16} | {ci((g.ap/cl.ap).values):>16} | {ci(g.rec5.values):>16} | {g.fn5.mean():.1f}/{g.npos.mean():.0f}")
for atk in ("boost", "alie"):
    print(f"\nPaired differences in absolute PR-AUC under {atk.upper()} (A minus B), 10 seeds, Holm over 10 pairs")
    W = d[d.attack == atk].pivot(index="seed", columns="model", values="ap")[AG]
    rows = []
    for a, b in itertools.combinations(AG, 2):
        df_ = (W[a] - W[b]).values; n = len(df_)
        h = df_.std(ddof=1) / np.sqrt(n) * stats.t.ppf(0.975, n - 1)
        rows.append((a, b, df_.mean(), h, stats.ttest_rel(W[a], W[b]).pvalue))
    ps = np.array([r[4] for r in rows]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1, run)
    for r, ah in zip(rows, adj):
        print(f"  {r[0]:>8} - {r[1]:<8} {r[2]:>+7.3f} +/- {r[3]:.3f}  p={r[4]:.4f}  Holm={ah:.3f}")
