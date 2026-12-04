import warnings; warnings.filterwarnings('ignore')
"""Tables for the revision. Every number printed here comes from results_rev/*.csv."""
import itertools, sys, os
import numpy as np, pandas as pd
from scipy import stats
from phase1 import mean_ci

R = "results_rev/"
lines = []
def out(s=""):
    print(s); lines.append(s)

def ci(a):
    m, h = mean_ci(a); return f"{m:.3f} +/- {h:.3f}"

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj

def paired(a, b):
    d = a - b; n = len(d); m = d.mean(); h = d.std(ddof=1) / np.sqrt(n) * stats.t.ppf(0.975, n - 1)
    pt = stats.ttest_rel(a, b).pvalue
    try: pw = stats.wilcoxon(a, b).pvalue
    except ValueError: pw = 1.0
    return m, h, pt, pw

def wide(d, col, aggs, attack):
    g = d[d.attack == attack].pivot(index="seed", columns="agg", values=col)
    return g[aggs]

# ---------------------------------------------------------------- frontier
p = R + "frontier_ext.csv"
if os.path.exists(p):
    d = pd.read_csv(p); AGGS = ["fedavg", "trimmed", "krum", "median", "geomed"]
    out(f"[T1] Frontier, {d.seed.nunique()} seeds, 2/8 malicious, 5% inspection budget. Mean +/- 95% CI.")
    out(f"{'aggregator':>9} {'attack':>6} | {'abs PR-AUC':>17} | {'retention':>17} | {'recall@5%':>17} | {'missed (FN)':>12} | npos")
    for agg in AGGS:
        cl = d[(d["agg"] == agg) & (d.attack == "clean")].set_index("seed")
        for attack in ("clean", "boost", "alie"):
            g = d[(d["agg"] == agg) & (d.attack == attack)].set_index("seed")
            ret = (g.ap / cl.ap).values
            out(f"{agg:>9} {attack:>6} | {ci(g.ap.values):>17} | {ci(ret):>17} | {ci(g.rec5.values):>17} | {g.fn5.mean():>12.1f} | {g.npos.mean():.0f}")
    for attack in ("boost", "alie"):
        out(f"\n[T2] Paired comparisons of absolute PR-AUC under {attack.upper()} (same 10 seeds). Holm-adjusted over 10 pairs.")
        W = wide(d, "ap", AGGS, attack); rows = []
        for a, b in itertools.combinations(AGGS, 2):
            m, h, pt, pw = paired(W[a].values, W[b].values); rows.append((a, b, m, h, pt, pw))
        ps_t = holm(np.array([r[4] for r in rows])); ps_w = holm(np.array([r[5] for r in rows]))
        out(f"{'A':>8} - {'B':<8} | {'mean diff':>9} {'95% CI':>8} | {'p (t)':>7} {'Holm':>6} | {'p (Wilcoxon)':>12} {'Holm':>6}")
        for r, ht, hw in zip(rows, ps_t, ps_w):
            out(f"{r[0]:>8} - {r[1]:<8} | {r[2]:>+9.3f} {r[3]:>8.3f} | {r[4]:>7.4f} {ht:>6.3f} | {r[5]:>12.4f} {hw:>6.3f}")

# ---------------------------------------------------------------- multi-Krum f
p = R + "krumf.csv"
if os.path.exists(p):
    d = pd.read_csv(p)
    out("\n[T3] Multi-Krum: assumed Byzantine count f (true number of attackers = 2 of 8; Krum needs m - f - 2 >= 1)")
    out(f"{'f':>3} | {'clean AP':>16} | {'boost AP':>16} {'boost retention':>16} | {'ALIE AP':>16} {'ALIE retention':>16}")
    for f in sorted(d.f.unique()):
        cl = d[(d.f == f) & (d.attack == "clean")].set_index("seed").ap
        row = f"{f:>3} | {ci(cl.values):>16} |"
        for attack in ("boost", "alie"):
            g = d[(d.f == f) & (d.attack == attack)].set_index("seed").ap
            row += f" {ci(g.values):>16} {ci((g / cl).values):>16} |"
        out(row)

# ---------------------------------------------------------------- targeted
p = R + "targeted.csv"
if os.path.exists(p):
    d = pd.read_csv(p); AGGS = ["fedavg", "trimmed", "krum", "median", "geomed"]
    out(f"\n[T4] Targeted corridor poisoning (attackers relabel their own positives on their commodity lines as negative).")
    out(f"     Corridor = the HS6 lines the 2 attackers trade ({d.n_target_lines.mean():.0f} lines, {d.share_rows_in_corridor.mean():.0%} of test rows). Recall at a 5% inspection budget.")
    out(f"{'aggregator':>10} {'mode':>7} | {'overall AP':>16} | {'recall in corridor':>18} | {'recall elsewhere':>17} | {'missed in corridor':>10}")
    for agg in AGGS:
        for mode in ("clean", "gamma1", "gamma4"):
            g = d[(d["agg"] == agg) & (d["mode"] == mode)]
            out(f"{agg:>10} {mode:>7} | {ci(g.ap.values):>16} | {ci(g.rec5_in.values):>18} | {ci(g.rec5_out.values):>17} | {g.fn5_in.mean():>10.1f}")
    out("     Paired loss in corridor recall (clean minus attacked), 10 seeds:")
    for agg in AGGS:
        cl = d[(d["agg"] == agg) & (d["mode"] == "clean")].set_index("seed").rec5_in
        for mode in ("gamma1", "gamma4"):
            g = d[(d["agg"] == agg) & (d["mode"] == mode)].set_index("seed").rec5_in
            m, h, pt, pw = paired(cl.values, g.values)
            out(f"{agg:>10} {mode:>7} | loss {m:+.3f} +/- {h:.3f}  p(t)={pt:.4f}  p(W)={pw:.4f}")

# ---------------------------------------------------------------- baselines
p = R + "baselines.csv"
if os.path.exists(p):
    d = pd.read_csv(p); fe = pd.read_csv(R + "frontier_ext.csv")
    out("\n[T5] Detector baselines on the same split (clean, no attack). Mean +/- 95% CI, 10 seeds.")
    out(f"{'model':>16} | {'abs PR-AUC':>17} | {'recall@5%':>17}")
    for mdl in ("central_lr", "central_hgb", "local_only_lr"):
        g = d[d.model == mdl]; out(f"{mdl:>16} | {ci(g.ap.values):>17} | {ci(g.rec5.values):>17}")
    g = fe[(fe["agg"] == "fedavg") & (fe.attack == "clean")]
    out(f"{'federated FedAvg':>16} | {ci(g.ap.values):>17} | {ci(g.rec5.values):>17}")

# ---------------------------------------------------------------- prevalence x heterogeneity
p = R + "prev.csv"
if os.path.exists(p):
    d = pd.read_csv(p)
    out("\n[T6] Prevalence x heterogeneity. Cells: abs PR-AUC and retention. Mean over seeds.")
    out(f"{'prev':>5} {'het':>4} {'real prev':>9} {'seeds':>5} | " + " | ".join(f"{a:>7} {k:>5}" for a in ('fedavg','trimmed','krum') for k in ('clean','boost','alie')))
    for (prev, het), g in d.groupby(["prev", "het"]):
        row = f"{prev:>5} {het:>4} {g.realised_prev.mean():>9.4f} {g.seed.nunique():>5} | "
        cells = []
        for agg in ("fedavg", "trimmed", "krum"):
            cl = g[(g["agg"] == agg) & (g.attack == "clean")].set_index("seed").ap
            for attack in ("clean", "boost", "alie"):
                a = g[(g["agg"] == agg) & (g.attack == attack)].set_index("seed").ap
                cells.append(f"{a.mean():>7.3f} {'-' if attack=='clean' else format((a/cl).mean(),'.2f'):>5}")
        out(row + " | ".join(cells))
    out("\n     Does Krum beat FedAvg under the naive attack? Paired AP difference (Krum - FedAvg), boost:")
    for (prev, het), g in d.groupby(["prev", "het"]):
        a = g[(g["agg"] == "krum") & (g.attack == "boost")].set_index("seed").ap
        b = g[(g["agg"] == "fedavg") & (g.attack == "boost")].set_index("seed").ap
        m, h, pt, pw = paired(a.values, b.values)
        out(f"  prev={prev:<4} het={het:<3} diff {m:+.3f} +/- {h:.3f}  p(t)={pt:.4f}")

open(R + "TABLES.md", "w", encoding="utf-8").write("\n".join(lines))
print("\nwrote results_rev/TABLES.md")
