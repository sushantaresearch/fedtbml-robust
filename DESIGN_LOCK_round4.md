# Design lock, round 4 (5 Dec 2026, written BEFORE these runs)
Origin: SP asked (12:45 Dhaka) for a deep reviewer-style audit for IEEE Access. Two audit points need new runs: M3 (single model family) and M4 (run times not recorded). SP chose both (5 Dec 2026).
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
- No deviation from R4-A or R4-B. All 300 + 150 runs reported. The first background launch was killed with its shell (no results written); the runs were then repeated in the foreground with the same code and seeds.
- Outcome: verify_round4.py recomputes every new text number from the CSVs (all PASS). Model replacement still defeats FedAvg and trimmed mean; the Multi-Krum lowest-ALIE ordering holds at lr 0.2 (not significant) and does not hold at lr 2.0. Timing: median 0.18 s per run, reruns identical to the original.
