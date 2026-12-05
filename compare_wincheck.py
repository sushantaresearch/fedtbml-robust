"""Compare stored result files with a re-run in another folder (same code, pinned Windows environment).
python compare_wincheck.py <other_folder>   -> prints, per file, rows matched and the largest absolute difference per numeric column."""
import sys, os, glob
import numpy as np, pandas as pd
O = sys.argv[1]
KEYS = {"agg", "attack", "seed", "lr", "f", "mode", "prev", "het", "beta", "frac", "z", "b", "m", "tau", "model", "protocol",
        "cell", "C", "sigma", "noise", "noise_mult", "mult", "lr_mult", "scale", "rs", "ov", "cond", "setting", "system", "kind",
        "variant", "clients", "n_mal", "gamma", "set", "split", "clip", "eps_target", "attack_scale", "factor", "condition", "rounds_cfg"}
out = []
for d in ("results_rev", "results"):
    for f in sorted(glob.glob(os.path.join(O, d, "*.csv"))):
        name = os.path.join(d, os.path.basename(f)); mine = name
        if not os.path.exists(mine): out.append((name, "only in re-run")); continue
        a, b = pd.read_csv(mine), pd.read_csv(f)
        keys = [c for c in a.columns if (c in KEYS or a[c].dtype == object) and c in b.columns]
        num = [c for c in a.columns if c not in keys and c in b.columns and np.issubdtype(a[c].dtype, np.number) and c not in ("sec",)]
        m = a.merge(b, on=keys, how="outer", suffixes=("", "_w"), indicator=True)
        both = m[m["_merge"] == "both"]
        diffs = {c: float(np.nanmax(np.abs(both[c].astype(float) - both[c + "_w"].astype(float)))) if len(both) else float("nan") for c in num}
        ndiff = int(sum(((both[c].astype(float) - both[c + "_w"].astype(float)).abs() > 0).any() for c in num))
        rows_diff = int(((np.abs(both[num].astype(float).values - both[[c + "_w" for c in num]].astype(float).values) > 0).any(axis=1)).sum()) if num else 0
        out.append((name, f"stored {len(a)}, re-run {len(b)}, matched {len(both)}, rows differing {rows_diff}, max diffs " +
                    ", ".join(f"{c}={v:.3g}" for c, v in diffs.items() if v and v > 0) + f" | keys {keys}"))
for n, s in out: print(n, "::", s)
