# Design lock, round 2 experiments (5 Dec 2026, written BEFORE any run)
Cost: local CPU only, no API spend. Each run under 1 s.
Code change: fed_core.py gets (a) optional `lr` (default 0.2, so every existing result is unchanged) and (b) a new aggregator "normclip". Backup: SUPERSEDED_before_lr_normclip_fed_core.py.

## E1 Tuned learning rate
- Grid: lr in {0.05, 0.1, 0.2, 0.5, 1.0, 2.0}.
- Tuning data: seeds 100 to 104 (separate data realisations, never used in evaluation). Criterion: mean clean FedAvg PR-AUC. No attack data and no evaluation seed is used for tuning (no leakage).
- Evaluation: seeds 0 to 9, 5 aggregators x {clean, boost, alie}, at the selected lr. Same retention definition as the paper.
- Reported next to the lr=0.2 results; the lr=0.2 results stay the primary ones.

## E2 Norm-bounding baseline ("normclip")
- Each client update delta = w_c - w_global is scaled by min(1, tau/||delta||) with tau = median of the clients' delta norms in that round (adaptive, nothing tuned); then size-weighted FedAvg.
- Evaluation: seeds 0 to 9, {clean, boost, alie}, at lr=0.2 and at the E1 lr.
- Tests are paired t-tests versus trimmed mean and FedAvg, unadjusted and descriptive.

## Rules
Deviations will be logged below with date and reason. Failures are reported, not hidden.
## Deviations
- 2026-12-05 D1: first tuning run selected lr=2.0, the top of the grid. Grid extended with 4.0 and 8.0 (same tuning seeds 100-104, same criterion) because the optimum may lie beyond the edge. The first six rows stay in r2_tune.csv.
