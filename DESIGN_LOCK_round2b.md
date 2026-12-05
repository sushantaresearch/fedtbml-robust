# Design lock, round 2b experiments (5 Dec 2026, written BEFORE any run)
Origin: red-team round 2 rulings D1, D2, D7; the author chose these three on 5 Dec 2026.
Cost: local CPU only, no API spend. Each run about 1 s or less. Every run is checkpointed; reruns skip finished work.
Existing results are untouched. Existing result files are not rewritten; new results go to new files in results_rev/.

## Code change
fed_core.py gets one optional argument `train_only=False` (default keeps every existing result identical).
Backup: SUPERSEDED_before_round2b_fed_core.py. New driver: round2b_run.py.
Check before use: with the default, seed 0 FedAvg clean must reproduce PR-AUC 0.7325270817759302 (frontier_ext.csv).

## D1 Label-flip and sign-flip (attacks already implemented, never evaluated)
- Setting: the main tabular grid. K=8, 2 malicious (clients 0 and 1), h=1.0, lr 0.2, 8 rounds, seeds 0 to 9.
- Aggregators: FedAvg, trimmed mean (beta 0.2), Multi-Krum (b=2), coordinate median, geometric median.
- Attacks: label (local label inversion), signflip (negated update). Clean runs are reused from frontier_ext.csv.
- Output: results_rev/r2b_flip.csv. Same metrics as the frontier (PR-AUC, recall at 5%, misses). Retention is the mean of per-seed ratios against the matching clean runs, as in the paper.
- No tuning, no selection. All 100 runs are reported.

## D2 Train-only preprocessing (leakage sensitivity, tabular frontier only)
- Same grid as the frontier: 5 aggregators x {clean, boost, alie} x seeds 0 to 9 (150 runs), lr 0.2.
- The split is unchanged (same per-client random 70/30 permutation, same random stream).
- The HS6 reference median per (client, HS6) uses that client's training rows only. A test row whose HS6 has no training row falls back to the client's training median of declared unit value.
- The two standardised features use the pooled training rows' mean and standard deviation (pandas ddof 1, +1e-9 as in the generator).
- Output: results_rev/r2b_trainonly.csv. Compared with frontier_ext.csv seed by seed (paired).
- Not covered: the relational (graph) generator's preprocessing; the inductive protocol keeps its transductive feature step. Stated as untested.

## D7 Narrow target set for the targeted attack
- Target set T chosen by a rule fixed here, from the attackers' own data and row counts only (no test labels): sort the HS6 lines traded by the malicious clients by the number of laundering-linked declarations in the attackers' data (descending, ties by HS6 code ascending); add lines in that order while the share of all declarations on T stays at or below 5%. T has at least one line.
- Grid: 5 aggregators x {clean, gamma 1, gamma 4} x seeds 0 to 9 (150 runs), lr 0.2, K=8, 2 malicious.
- Output: results_rev/r2b_narrow.csv with recall on target lines and elsewhere (5% inspection budget on the pooled test set), number of target lines, share of declarations and of positives on T.
- Report as is. If positives on T are too few in a seed, that seed's target-line recall is reported with its count; nothing is dropped.

## What will not change
- lr 0.2 stays the primary protocol. Seeds 0 to 9. Same metrics. No model, aggregator or attack is changed. Robustness parts of the paper are kept.

## Deviation log (filled during the work)
No change to the locked design. Notes, all dated 5 Dec 2026:
1. Check passed: the default code path reproduces seed 0 FedAvg clean PR-AUC 0.7325270817759302.
2. D1 (flip): 100 runs, all reported. Multi-Krum label-flip PR-AUC equals its model-replacement PR-AUC in every seed (max abs difference 0). Selected updates were not logged, so "both malicious updates excluded" is an inference, stated as such in the paper.
3. D2 (train-only): 150 runs, paired against frontier_ext.csv. Mean paired PR-AUC change at most 0.0014 in absolute value over the 15 cells; largest single-seed change 0.0137 (Multi-Krum, clean); recall at 5%: at most 0.0030 in mean, 0.0126 in any seed. An earlier message in the session called 0.0014 the largest change; that was the mean, not the single-seed maximum. Corrected in the paper. Scope: tabular frontier only; graph preprocessing untested.
4. D7 (narrow set): 150 runs. The rule gave 1 line in nine seeds and 2 in one. Share of declarations 3.4% on average (1.5% to 5.1%); the 5.1% case is the first line alone exceeding 5%, kept because the rule requires at least one line. Positives on the target lines: 4 to 21 per seed (mean 10.8; 4.5% of test positives). Reported as is.
5. Tooling: build_assets2.py and build_assets3.py need torch, which the VM lacks. build_assets.py was re-run (it rewrote five tables in an older style); those five (tab_ablation, tab_dp_lr, tab_frontier_abs, tab_graph, tab_prev) were restored from the earlier full build. tab_krumf, tab_date, tab_dp_lr (x1 and x2/x4 cells), tab_prevpaired are now written by round2b_tables.py, which must run after the build_assets scripts. fig_dp.pdf was regenerated with the new axis labels (backup manuscript_rev/results/SUPERSEDED_before_round2b_fig_dp.pdf).
6. Not run (the author chose only D1, D2, D7): D3 (ALIE jitter), D4 (cross-jurisdiction rings), D5 (tuned rate as primary; kept lr 0.2 primary and qualified claims), D6 (Poisson-sampled unclipped noise-free control; stated as not run).
