# Design lock, round 15 (5 Dec 2026, 21:17 Dhaka, written BEFORE this run)
Origin: round-15 reviews (the noise variant of round 13 used seeds 0 to 9 only, while the main replication used seeds 10 to 29). The author approved this run on 5 Dec 2026 (about 21:15 Dhaka).
Environment: the pinned Windows laptop (Python 3.12.10, NumPy 2.4.4, SciPy 1.17.1). Local CPU, no API cost. Checkpointed; reruns skip finished work.
None of this is deposited outside the author's files, so it is specified in advance, not pre-registered. It is a follow-up written after the round-13 results had been seen.

## Run
ALIE with client-specific noise exactly as in DESIGN_LOCK_round13.md, part C (same code: r15_run.py imports the r13_run.py wrapper), on the fresh seeds 10 to 29 only.
Grid: z = 1; tau in {0, 0.5, 1.0}; local learning rate 0.2 only; five aggregators (FedAvg, trimmed mean beta 0.2, Multi-Krum m=2 with the true b=2, coordinate median, geometric median); K=8, clients 0 and 1 malicious, 8 rounds; seeds 10 to 29. 300 runs. Multi-Krum selections are logged per round.
Clean runs are not repeated: retention uses the clean runs of results_rev/r3_replication.csv (seeds 10 to 29).
Output: results_rev/r15_alie_noniid_fresh.csv.

## Sanity check (must pass before the results are used)
At tau = 0 every PR-AUC equals the stored ALIE value of results_rev/r3_replication.csv for the same aggregator and seed (maximum absolute difference 0).

## Questions (descriptive; each reported whether or not it holds)
F1. On seeds 10 to 29, does Multi-Krum have the lowest mean ALIE PR-AUC of the five aggregators at tau = 0.5 and at tau = 1.0?
F2. Paired differences of each other aggregator from Multi-Krum: paired t-test (primary) and two-sided Wilcoxon signed-rank test (scipy defaults), Holm over the ten aggregator pairs at each tau, as in round 13. Which differences reach Holm 0.05?
F3. Number of rounds (of 160) in which Multi-Krum selects at least one malicious update, per tau.
No pooling with seeds 0 to 9 and no test across tau (no interaction test); the two seed sets are reported side by side.

## Reporting
Analysis: r15_tests.py writes results_rev/r15_numbers.json and results_rev/r15_alie_noniid_fresh_summary.csv. r15_tables.py writes the main-paper table of the noise result (seeds 0 to 9 from round 13 and seeds 10 to 29 from this run). The abstract and text state the result as found.

## Outcome (added after the run, 5 Dec 2026, about 21:20 Dhaka)
Sanity check passed: at tau = 0 the maximum absolute difference from results_rev/r3_replication.csv is 0 (all 100 runs at tau = 0; 300 runs in total).
F1: yes at every tau. Multi-Krum 0.433, 0.466 and 0.530 at tau = 0, 0.5 and 1; the other four 0.525 to 0.591, 0.547 to 0.591 and 0.572 to 0.592.
F2: at tau = 0 and 0.5 all four differences from Multi-Krum reach Holm 0.05 by both tests (largest Holm p 0.0006 and 0.0013 by the t-test). At tau = 1 none reaches Holm 0.05 by the t-test (Holm p 0.052 to 0.068; unadjusted 0.005 to 0.014); by the Wilcoxon test one does (smallest Holm p 0.049).
F3: 148, 117 and 31 of 160 rounds at tau = 0, 0.5 and 1.
On seeds 0 to 9 (round 13) none of the differences reached Holm 0.05 at tau = 0.5 or 1, which suggests that the ten-seed runs had little power; the text now says the gap narrows as the malicious updates are made to differ, instead of saying that significance needs identical vectors.

## Deviations
- None in the run or the analysis.
- Reporting: the result is a table in the main paper (with seeds 0 to 9 beside the fresh seeds), not only a supplement table.
- Reporting (added after review, same day, no new runs): a Supplement table with every mean, paired difference from Multi-Krum and Holm value on the fresh seeds (r15_tables.py writes it); the text compares the remaining gap at tau = 1 with Multi-Krum's clean-level gap (clean runs of results_rev/frontier_ext.csv and results_rev/r3_replication.csv). Descriptive only; no test across tau.
