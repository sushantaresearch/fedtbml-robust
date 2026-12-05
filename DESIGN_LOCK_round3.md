# Design lock, round 3 experiments (5 Dec 2026, written BEFORE these runs)
Origin: line-by-line audit of the manuscript and code (5 Dec 2026). The author asked to strengthen the paper with the tools available.
Cost: local CPU only, no API spend. About 1 s per run. Every run is checkpointed; reruns skip finished work.
Existing results are untouched. New results go to new files in results_rev/ (prefix r3_). No existing script output is rewritten.

## Already done before this lock (post hoc, disclosed as such)
- r3_logit_check.py: PR-AUC recomputed from raw logits (no sigmoid saturation) for the frontier (150 runs). Finding: only FedAvg and trimmed mean under model replacement differ (their weights reach norm 250 to 600, the sigmoid saturates, all scores tie). Reported AP 0.034 (no skill); on logits 0.044 and 0.043. Results file: results_rev/r3_logit_check.csv. The reported metric is not changed; the paper discloses this.

## Setting for all runs
Main tabular grid: K=8, 2 malicious (clients 0 and 1) unless stated, h=1.0, 8 rounds, 3 local epochs, seeds as stated, same generator and split as the frontier. Metrics: PR-AUC, recall at 5%, misses (as in rev_run.py).

## R3-A Multi-Krum selection log (tests mechanisms the paper states but did not test)
- Attacks: ALIE z in {1, 1.5, 3}, model replacement, label flip, sign flip; aggregator Multi-Krum (b=2, m=2); lr 0.2; seeds 0 to 9.
- Log per round: indices of the two selected updates. Output: results_rev/r3_krum_select.csv. Report the share of rounds with 2, 1, 0 malicious updates selected.
- Questions: (i) is the ALIE selection mechanism real (are the two identical malicious updates selected)? (ii) does label flip equal model replacement because both malicious updates are excluded in every round?

## R3-B Multi-Krum m sensitivity
- m in {1, 2, 4, 6} (m=6 is K-b, the usual Multi-Krum choice; m=2 is the main-text choice); attacks: clean (b=1 assumed), model replacement, ALIE z=1; b=2 in attacked runs; lr 0.2 and lr 4.0; seeds 0 to 9 (240 runs).
- Output: results_rev/r3_krum_m.csv. Report as is. No m is chosen on test results; the main text keeps m=2 and states the sensitivity.

## R3-C Converged-regime stress (tuned lr 4.0)
- lr 4.0; ALIE z in {1, 2, 3} x malicious count b in {2, 3}; 5 aggregators; seeds 0 to 9 (300 runs). Clean runs are reused from r2_eval.csv.
- Output: results_rev/r3_converged.csv. Question: at a converged optimiser, does any aggregator ranking appear under stronger or larger ALIE? Report as is, including "no effect".

## R3-D Replication on fresh seeds
- Frontier at lr 0.2: 5 aggregators x {clean, boost, ALIE z=1}, seeds 10 to 29 (300 runs). Output: results_rev/r3_replication.csv.
- Hypotheses fixed now. H1: under ALIE, Multi-Krum has the lowest mean PR-AUC of the five aggregators. H2: FedAvg minus Multi-Krum under ALIE is positive with unadjusted paired p < 0.05. H3: under model replacement FedAvg and trimmed mean have mean PR-AUC at most 0.05. Report each as held or not held. Seeds 0 to 9 stay the main results.

## What will not change
lr 0.2 stays primary. Seeds 0 to 9 stay the main results. No model, aggregator or attack is changed. Robustness parts are kept. Any new text claim is added to the manuscript only with its number computed from these files.

## Deviation log (filled during the work)
- No deviation from R3-A to R3-D. All runs reported. The raw-logit check was run before this lock and is disclosed as post hoc (manuscript Section V-A and V-H).
- After the runs: verify_round3.py recomputes every new text number from the CSVs (0 failures). H1, H2, H3 of R3-D all held.
- Run C note: Multi-Krum is given the true b; b=3 is outside its formal regime (K >= 2b+3 = 9 > 8). Stated in the paper.
