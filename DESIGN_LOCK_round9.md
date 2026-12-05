# Design lock, round 9 (5 Dec 2026, written BEFORE these runs)
Origin: the author approved three runs after the round-8 reviews (5 Dec 2026). Local CPU only, no API spend. Checkpointed. Existing scripts and results untouched. New files: r9_run.py, results_rev/r9_*.csv.
Status: a written plan kept in the repository, not time-stamped outside the author's files ("specified in advance", not "pre-registered").

## R9-A Target set from training rows only (reviewers: held-out labels used to pick target lines)
- Same data, seeds 0 to 9, K=8, malicious clients 0 and 1, 8 rounds, lr 0.2, five aggregators, targeted attack gamma 1 and 4 (and clean), as round2b narrow.
- Change: narrow_set counts laundering-linked declarations only in the malicious clients' TRAINING rows (the same 70% permutation split as the federation, via rev_run.split_like_fed). The 5% row-share rule is unchanged (it uses no labels).
- Output results_rev/r9_narrow_trainrows.csv. Report: target-line recall change (clean to attacked) per aggregator, as Table 9 does. Question (descriptive): does the conclusion "no consistent selective suppression" still hold? Report held or not held.

## R9-B Federated GCN at matched step budget
- The centralised GCN uses 150 epochs. Federated GCN (FedAvg; clean, one poisoned client by model replacement boost 8.0, trimmed mean) is re-run with rounds=50, local_epochs=3 (150 local epochs per client), seeds 0 to 9, relational_strength 1.0. Original 10 rounds x 3 epochs results stay.
- Output results_rev/r9_fedgnn_matched.csv. Question: does the Table 14 reading (federation costs little or nothing versus the centralised GCN) change at matched budget? Report as is.

## R9-C Network on raw logits
- Same code as r4_mlp.run_A (16 tanh units, lr 0.2 and 2.0, 5 aggregators x clean, boost, ALIE x seeds 0 to 9 = 300 runs), with PR-AUC computed on the raw logit instead of the sigmoid. Output results_rev/r9_mlp_logit.csv. Run on the pinned Windows environment. Question: do the model-replacement values for FedAvg and trimmed mean stay near no-skill, and does the aggregator ordering change?

## What will not change
lr 0.2 primary. Seeds 0 to 9. Robustness parts kept. A number goes into the manuscript only if computed from these files. Table and text additions go to the Supplement, with at most one sentence in the main text; main stays at most 20 pages.

## Deviation log
- (none yet)
