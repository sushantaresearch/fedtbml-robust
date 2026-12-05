# Design lock, round 10 (5 Dec 2026, written BEFORE this run)
Origin: round-10 hostile review (minor point m2): at the tuned rate 4.0 the model-replacement scores for FedAvg and trimmed mean (0.034, 0.033) are sigmoid-saturated values; raw logits were not recomputed at rate 4.0.
Run: r10_logit_lr4.py. Same data, split, seeds 0 to 9, K=8, 2 malicious, 8 rounds, model replacement (16x), local learning rate 4.0, aggregators FedAvg and trimmed mean (beta 0.2), 20 runs. Clean runs for the same two aggregators at rate 4.0 (20 runs) for the ratio. PR-AUC computed on raw logits (same monkeypatch as r3_logit_check.py). Local CPU, no API cost.
Question (descriptive): do FedAvg and trimmed mean stay near the no-skill level (about 0.034) at rate 4.0 when scored on raw logits? Report held or not held, including "not held". The text claim changes only if it does not hold.
Output: results_rev/r10_logit_lr4.csv (checkpointed).
