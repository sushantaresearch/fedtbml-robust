# Design lock, round 4 (5 Dec 2026, written BEFORE these runs)
Origin: the author asked (12:45 Dhaka) for a deep reviewer-style audit. Two audit points need new runs: M3 (single model family) and M4 (run times not recorded). The author chose both (5 Dec 2026).
Cost: local CPU only, no API spend. Checkpointed; reruns skip finished work. Existing results and scripts are untouched. New files: r4_mlp.py, r4_timing.py, results_rev/r4_*.csv.
Honest status: a written plan kept in the repository, not time-stamped outside the author's files. The paper says "specified in advance", not "pre-registered".

## R4-A Federated MLP check (M3)
- Same data, split, seeds (0 to 9), K=8 clients, 2 malicious (clients 0 and 1), 8 rounds, 3 local epochs, batch 256, l2 1e-4, as the main tabular grid. Same attack code and aggregators (fed_core.agg_*; Multi-Krum m=2, true b=2 in attacked runs, b=1 in clean runs; trimmed mean beta 0.2).
- Model: one hidden layer, 16 tanh units, sigmoid output, same seven features, no class weights. Weights initialised from N(0, 0.1^2) with a generator separate from the split (default_rng(seed + 9999)), shared by all clients (broadcast).
- Conditions: 5 aggregators x {clean, model replacement (lambda 2, so 16x), ALIE z=1} x seeds 0 to 9 x local learning rate {0.2, 2.0} = 300 runs. Both rates fixed now; none chosen on test results.
- Metrics: PR-AUC (average precision), recall at 5%, as rev_run.metrics. Retention as the paper defines it (mean of per-seed attacked/clean ratios).
- Questions (descriptive, no new hypothesis tests): (i) does model replacement still defeat FedAvg and trimmed mean while Multi-Krum and the medians survive? (ii) is Multi-Krum still lowest under ALIE? Report each as held or not held, including "not held". Output results_rev/r4_mlp.csv.
- Scope: a robustness check of the aggregator ranking for one small non-linear model. It does not claim the result holds for deep models in general. Goes to the Supplement, with one sentence in the main text.

## R4-B Timed re-run (M4)
- Re-run the frontier (5 aggregators x {clean, boost, alie} x seeds 0 to 9 = 150 runs, lr 0.2, linear model) with a wall-clock timer around each run (time.perf_counter, generation excluded, one process). Output results_rev/r4_timing.csv.
- Also time the R4-A runs.
- Reproducibility check: PR-AUC of each re-run against results_rev/frontier_ext.csv; report the maximum absolute difference.
- The paper reports median and range of seconds per run and the machine (Intel Core Ultra 7 155H, 16 cores, 31.5 GB, no GPU, CPU only). Timing is from this single machine and run, with other programs open; it is indicative only.

## What will not change
lr 0.2 stays primary. Seeds 0 to 9 stay the main results. Robustness parts kept. A text number goes into the manuscript only if computed from these files.

## Deviation log (filled during the work)
- (1) The first background launch was killed with its shell (no results written); the runs were then repeated in the foreground (Linux test machine, Python 3.10.12, NumPy 2.2.6, 4 cores) with the same code and seeds. No design change.
- (2) 5 Dec 2026 (round 5 audit): the paper named the pinned Windows laptop (Python 3.12.10, NumPy 2.4.4, Intel Core Ultra 7 155H) as the machine for all runs, but the r4 runs of (1) were made on the Linux machine. R4-A and R4-B were therefore rerun unchanged on the pinned laptop. The Linux files are kept as results_rev/r4_mlp_linuxvm.csv and r4_timing_linuxvm.csv. The paper reports the laptop values. No design, model, seed, metric or rate was changed.
- Outcome of (2): the linear frontier (150 runs) equals frontier_ext.csv on both machines (maximum PR-AUC difference 0). The network at local rate 0.2 is identical on both machines (maximum difference 0). The network at rate 2.0 differs on 122 of 150 runs (largest single-run difference 0.67, largest change in a cell mean 0.11): it is sensitive to floating-point order, so its values are not reproducible across platforms. Model replacement still defeats FedAvg and trimmed mean at both rates and Multi-Krum, the median and the geometric median survive. Multi-Krum has the lowest ALIE mean at rate 0.2 (not significant); at rate 2.0 the lowest is the coordinate median (it was FedAvg in the Linux run). Timing on the laptop: median 0.20 s per run for the linear frontier (range 0.17 to 0.43 s, 32 s in total), 0.36 s for the network.
- The author's text-check script (not part of this release) recomputes every new text number from the CSVs (all PASS).
