# Design lock, round 13 (5 Dec 2026, about 17:50 Dhaka, written BEFORE these analyses and runs)
Origin: round-13 hostile reviews (points M1, M6 and #1). The author approved all three items on 5 Dec 2026 (17:36 Dhaka).
Environment: the pinned Windows environment (Python 3.12.10, NumPy 2.4.4, SciPy 1.17.1, scikit-learn 1.8.0, pandas 2.3.3). Local CPU, no API cost.
None of this is deposited outside the author's files, so it is specified in advance, not pre-registered.

## A. Wilcoxon signed-rank sensitivity row (no new training)
Data: the stored per-seed PR-AUC of the main frontier (results_rev/frontier_ext.csv, seeds 0 to 9) and of the fresh-seed replication (results_rev/r3_replication.csv, seeds 10 to 29).
For each of the 10 aggregator pairs of Table 4, under model replacement and under ALIE (z=1): two-sided Wilcoxon signed-rank test on the paired per-seed differences (scipy.stats.wilcoxon, default settings), Holm over the 10 pairs within each attack and seed set, running maximum, as in Table 4. A pair whose differences are all exactly zero gets p = 1 (no test possible), as in Table 4.
Question (descriptive): does any Table 4 conclusion at Holm 0.05 change when the paired t-test is replaced by the Wilcoxon test? Report every pair, whether or not it changes. With 10 seeds the smallest possible two-sided exact Wilcoxon p is 0.002, so Holm over 10 pairs cannot go below 0.02 on seeds 0 to 9; this limit is stated with the result.

## B. Raw-logit paired tests (no new training)
Data: results_rev/r3_logit_check.csv (all 150 main-frontier runs scored on raw logits, seeds 0 to 9) and results_rev/r3_logit_fresh.csv (FedAvg and trimmed mean, clean and model replacement, seeds 10 to 29).
Repeat the Table 4 paired t-tests and the Wilcoxon tests of A with PR-AUC on raw logits, same pairs, same Holm rule.
Question (descriptive): does any Table 4 conclusion change on raw logits? In particular, FedAvg minus trimmed mean under model replacement is exactly zero on sigmoid scores; on raw logits it can be tested. Report held or not held for each conclusion.

## C. Non-identical ALIE (new training runs)
Change from the main ALIE: each malicious client c adds its own Gaussian noise to the ALIE vector, u_c = mu - z*sigma + tau * sigma * xi_c, with mu and sigma the coordinate-wise mean and population standard deviation of the honest updates of that round (the same mu and sigma as the main ALIE), and xi_c standard normal, drawn from numpy.random.default_rng([seed, round, c, 13]). tau = 0 is the main ALIE (identical vectors).
Grid: z = 1; tau in {0, 0.5, 1.0}; local learning rate 0.2 (main) and 4.0 (tuned); five aggregators (FedAvg, trimmed mean beta 0.2, Multi-Krum m=2 with the true b=2, coordinate median, geometric median); K=8, clients 0 and 1 malicious, 8 rounds; seeds 0 to 9. 300 runs. Clean runs are not repeated: retention uses the clean runs of the main frontier (rate 0.2) and of r2_eval/r3 at rate 4.0 where stored; if a needed clean run is not stored, it is run with the same code and reported as such.
Implementation: r13_run.py wraps the aggregation functions of fed_core.py (the same monkeypatch pattern as r3_run.py) and adds the noise to the two malicious rows just before aggregation; nothing else changes. Multi-Krum selections are logged per round.
Sanity check (must pass before C is used): at tau = 0 and rate 0.2 every PR-AUC equals the stored main-frontier ALIE value for the same aggregator and seed (maximum absolute difference 0).
Questions (descriptive, reported whether or not they hold):
 C1. At rate 0.2, does Multi-Krum still have the lowest mean ALIE PR-AUC of the five aggregators at tau = 0.5 and at tau = 1.0?
 C2. At rate 0.2, paired differences of Multi-Krum from each other aggregator (t-test and Wilcoxon, Holm over the 10 pairs per tau).
 C3. Share of rounds in which Multi-Krum selects at least one malicious update, per tau.
 C4. At rate 4.0, does every aggregator keep a PR-AUC of at least 0.925 (the bound reported for b=2 in Section V-H) at each tau?
Output: results_rev/r13_alie_noniid.csv (checkpointed; reruns skip finished work), results_rev/r13_tests.csv (A and B), results_rev/r13_numbers.json, and a text-check script (not part of this release).
Any change to this plan after the runs start is logged below as a deviation with its date.

## Deviations
- D1 (5 Dec 2026, about 18:00 Dhaka). An extra check, not required above: at tau = 0 and rate 4.0 the C runs differed from results_rev/r2_eval.csv by up to 0.0007 in 3 of 50 runs. Cause: the rate-4.0 rows of r2_eval.csv, r3_converged.csv and r10_logit_lr4.csv had been made on the Linux test machine (Python 3.10.12, NumPy 2.2.6), not on the pinned laptop. Every experiment was then re-run on the pinned laptop in a separate folder (compare_wincheck.py). Four result files under results_rev differed: these three (53 of 520 rate-4.0 runs changed; r13_platform.py), which were replaced by the laptop runs (the Linux files are kept as *_linuxvm.csv), and the relational train-only check (r3_trainonly_rel_b.csv and r3_trainonly_rel_c.csv: GCN and SGC values of seeds 6 to 9, at most 0.0018 PR-AUC in 24 of 750 runs), whose stored files were kept and which Supplement S3 reports. Stored weight norms in r3_logit_check.csv differ by at most 3e-14. The phase-1 files results/dp.csv, results/gnn.csv and results/fedgnn.csv also differ; no reported value uses them. (This sentence was corrected the same day; its first version named only the three rate-4.0 files.) After the replacement the tau = 0 check is exact at both rates, and C uses the laptop clean runs at rate 4.0. The text numbers that changed were recomputed from the new files and checked with the author's text-check scripts (not part of this release). No model, seed, attack, aggregator or analysis was changed.
- D2 (same day). r2_table.py now writes the column layout that the stored tab_r2.tex already had (narrow padding, two-line headers); the numbers come from the script as before.
