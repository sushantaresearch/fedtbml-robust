# Design lock addendum, round 6 (5 Dec 2026). POST HOC, reviewer-driven, descriptive only.
Origin: the author asked (13:52 Dhaka) for a strict check by six or more AI reviewers, with every point verified and fixed.
Status: written AFTER seeing the reviews and AFTER a first look at the numbers below. It is a record of a post hoc analysis, not a plan made in advance.
Cost: none (no model run, no API call). Reads results_rev/targeted.csv and results_rev/r2b_narrow.csv only.

## R6-A Paired selectivity contrast (review point R4)
D = (recall_target,attack - recall_target,clean) - (recall_other,attack - recall_other,clean), per seed, Recall@5%.
Ten seeds, five aggregators, gamma in {1, 4}, broad and narrow target sets (20 cells). Student-t 95% interval, unadjusted paired t-test.
Script: r6_selectivity.py. Output: results_rev/r6_selectivity.csv.
Result: 19 of 20 intervals include zero. Exception: narrow set, coordinate median, gamma 4, D = -0.027 [-0.054, -0.000], p = 0.048 (unadjusted; about 11 target positives per seed).
Reading: no detectable selective suppression; one nominally small exception among 20 cells. No claim of equivalence.

## Text-only changes (no new runs)
Recorded in the author's review log (not part of this release), round 6. Added to Supplement S3: generator specification restated from synth_trade.py.

## Deviation log
- R6-A was computed before this note was written.
