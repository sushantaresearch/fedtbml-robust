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
- After the runs: the author's text-check script (not part of this release) recomputes every new text number from the CSVs (0 failures). H1, H2, H3 of R3-D all held.
- Run C note: Multi-Krum is given the true b; b=3 is outside its formal regime (K >= 2b+3 = 9 > 8). Stated in the paper.

## Addendum 3b (5 Dec 2026, written BEFORE these extra runs and computations; prompted by cross-model red-team round 3)
- Post hoc, not part of the locked H1 to H3. No new model, attack or aggregator.
- r3_logit_fresh.py: raw-logit PR-AUC for FedAvg and trimmed mean, clean and model replacement, seeds 10 to 29 (80 runs). Question: does H3 (mean PR-AUC at most 0.05 under model replacement) also hold on raw logits? Reported as is, whichever way it falls. Output results_rev/r3_logit_fresh.csv.
- r3_extra.py: no new training. Recomputes from the existing r3_*.csv files: paired 95% intervals and exact p-values for the contrasts quoted in the Supplement, Holm within the stated families, the ten Multi-Krum seed values at b=3, z=2, and the raw-logit retention on seeds 0 to 9.
- Honest status of this lock: it is a written plan kept in the repository. It was not deposited or time-stamped outside the author's files before the runs, and its deviation log was filled in afterwards. The paper calls it "specified in advance", not "pre-registered".

## Addendum 3c (5 Dec 2026, written BEFORE this run; prompted by review round 3, defect 5)
- Post hoc, not part of the locked H1 to H3. No new model, protocol or aggregator. Local CPU only, no API spend.
- r3_trainonly_rel.py: re-runs the relational graph evaluation (graph_eval.py: 3 protocols x 5 cells x 5 models x seeds 0 to 9) with the declaration-level preprocessing fitted on TRAINING rows only: HS6 median per (client, HS6) from the client's training rows (fallback: the client's training median of declared unit value), and the pooled standardisation of value per kg and per unit from training rows. Splits, seeds, models, hyperparameters unchanged. Entity aggregates and edges keep the transductive/inductive behaviour of each protocol (unchanged by design).
- Control check before the run: the same re-fit function applied with ALL rows must reproduce the original feature matrix (max abs difference reported).
- Output results_rev/r3_trainonly_rel.csv. Comparison against results_rev/graph_eval.csv: mean paired change in PR-AUC and recall at 5%, and the largest single-seed change, per protocol x cell x model. Reported as is, whichever way it falls.
- Addendum 3c outcome (5 Dec 2026): run as planned, 750 rows (3 protocols x 5 cells x 5 models x 10 seeds). Control check (all-rows refit vs original features): max abs difference 0.0. Deviation in execution only: the run was split over three processes (seeds 0-5, 6-7, 8-9; environment variables R3_OUT and R3_SEEDS) to save time; the first process was stopped after seed 5 and its few seed-6 rows (duplicates) are excluded in r3_trainonly_compare.py. Same code, same seeds, no change to design. The author's text-check script (not part of this release): all PASS.
- Result: mean change in PR-AUC at most 0.0387 (Entity HGB, random split, rho 1, overlap 1), GCN at most 0.0167, largest single-seed change 0.168 (Entity HGB, inductive, rho 1, overlap 0.5); model ranking at rho 1, overlap 0.5 unchanged in all three protocols; unadjusted p of GCN minus Entity HGB (inductive) 0.077 -> 0.034. Main relational numbers in the paper are unchanged (they stay on all-rows preprocessing, disclosed).
