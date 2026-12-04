[T1] Frontier, 10 seeds, 2/8 malicious, 5% inspection budget. Mean +/- 95% CI.
aggregator attack |        abs PR-AUC |         retention |         recall@5% |  missed (FN) | npos
   fedavg  clean |   0.615 +/- 0.107 |   1.000 +/- 0.000 |   0.648 +/- 0.074 |         82.5 | 244
   fedavg  boost |   0.034 +/- 0.005 |   0.056 +/- 0.005 |   0.050 +/- 0.013 |        232.0 | 244
   fedavg   alie |   0.493 +/- 0.123 |   0.786 +/- 0.090 |   0.534 +/- 0.089 |        109.4 | 244
  trimmed  clean |   0.603 +/- 0.121 |   1.000 +/- 0.000 |   0.635 +/- 0.084 |         84.7 | 244
  trimmed  boost |   0.034 +/- 0.005 |   0.058 +/- 0.007 |   0.050 +/- 0.013 |        232.0 | 244
  trimmed   alie |   0.461 +/- 0.128 |   0.749 +/- 0.091 |   0.501 +/- 0.091 |        116.7 | 244
     krum  clean |   0.515 +/- 0.139 |   1.000 +/- 0.000 |   0.559 +/- 0.098 |        102.4 | 244
     krum  boost |   0.489 +/- 0.157 |   0.916 +/- 0.115 |   0.537 +/- 0.116 |        106.8 | 244
     krum   alie |   0.364 +/- 0.096 |   0.715 +/- 0.074 |   0.397 +/- 0.080 |        143.0 | 244
   median  clean |   0.613 +/- 0.121 |   1.000 +/- 0.000 |   0.650 +/- 0.083 |         82.0 | 244
   median  boost |   0.425 +/- 0.154 |   0.661 +/- 0.169 |   0.472 +/- 0.117 |        122.1 | 244
   median   alie |   0.416 +/- 0.128 |   0.667 +/- 0.128 |   0.461 +/- 0.091 |        126.3 | 244
   geomed  clean |   0.584 +/- 0.116 |   1.000 +/- 0.000 |   0.618 +/- 0.081 |         89.0 | 244
   geomed  boost |   0.408 +/- 0.147 |   0.660 +/- 0.158 |   0.463 +/- 0.114 |        124.7 | 244
   geomed   alie |   0.414 +/- 0.119 |   0.694 +/- 0.102 |   0.459 +/- 0.083 |        127.2 | 244

[T2] Paired comparisons of absolute PR-AUC under BOOST (same 10 seeds). Holm-adjusted over 10 pairs.
       A - B        | mean diff   95% CI |   p (t)   Holm | p (Wilcoxon)   Holm
  fedavg - trimmed  |    +0.000    0.000 |     nan  0.158 |       1.0000  1.000
  fedavg - krum     |    -0.455    0.153 |  0.0001  0.001 |       0.0020  0.020
  fedavg - median   |    -0.391    0.149 |  0.0002  0.002 |       0.0020  0.020
  fedavg - geomed   |    -0.374    0.143 |  0.0002  0.002 |       0.0020  0.020
 trimmed - krum     |    -0.455    0.153 |  0.0001  0.001 |       0.0020  0.020
 trimmed - median   |    -0.391    0.149 |  0.0002  0.002 |       0.0020  0.020
 trimmed - geomed   |    -0.374    0.143 |  0.0002  0.002 |       0.0020  0.020
    krum - median   |    +0.064    0.039 |  0.0053  0.016 |       0.0039  0.020
    krum - geomed   |    +0.081    0.047 |  0.0034  0.014 |       0.0059  0.020
  median - geomed   |    +0.017    0.020 |  0.0791  0.158 |       0.0488  0.098

[T2] Paired comparisons of absolute PR-AUC under ALIE (same 10 seeds). Holm-adjusted over 10 pairs.
       A - B        | mean diff   95% CI |   p (t)   Holm | p (Wilcoxon)   Holm
  fedavg - trimmed  |    +0.033    0.025 |  0.0157  0.054 |       0.0020  0.020
  fedavg - krum     |    +0.130    0.067 |  0.0018  0.018 |       0.0020  0.020
  fedavg - median   |    +0.077    0.053 |  0.0097  0.054 |       0.0020  0.020
  fedavg - geomed   |    +0.080    0.051 |  0.0065  0.052 |       0.0020  0.020
 trimmed - krum     |    +0.097    0.054 |  0.0028  0.025 |       0.0059  0.029
 trimmed - median   |    +0.044    0.032 |  0.0121  0.054 |       0.0020  0.020
 trimmed - geomed   |    +0.047    0.032 |  0.0090  0.054 |       0.0059  0.029
    krum - median   |    -0.053    0.041 |  0.0170  0.054 |       0.0273  0.055
    krum - geomed   |    -0.050    0.033 |  0.0071  0.052 |       0.0098  0.029
  median - geomed   |    +0.003    0.017 |  0.7191  0.719 |       0.4922  0.492

[T3] Multi-Krum: assumed Byzantine count f (true number of attackers = 2 of 8; Krum needs m - f - 2 >= 1)
  f |         clean AP |         boost AP  boost retention |          ALIE AP   ALIE retention
  1 |  0.515 +/- 0.139 |  0.507 +/- 0.151  0.969 +/- 0.163 |  0.370 +/- 0.103  0.722 +/- 0.077 |
  2 |  0.518 +/- 0.147 |  0.489 +/- 0.157  0.914 +/- 0.091 |  0.364 +/- 0.096  0.724 +/- 0.101 |
  3 |  0.532 +/- 0.130 |  0.504 +/- 0.163  0.909 +/- 0.138 |  0.349 +/- 0.090  0.663 +/- 0.095 |
  4 |  0.557 +/- 0.116 |  0.484 +/- 0.155  0.857 +/- 0.187 |  0.340 +/- 0.089  0.615 +/- 0.112 |

[T4] Targeted corridor poisoning (attackers relabel their own positives on their commodity lines as negative).
     Corridor = the HS6 lines the 2 attackers trade (27 lines, 58% of test rows). Recall at a 5% inspection budget.
aggregator    mode |       overall AP | recall in corridor |  recall elsewhere | missed in corridor
    fedavg   clean |  0.615 +/- 0.107 |    0.637 +/- 0.079 |   0.664 +/- 0.082 |       48.8
    fedavg  gamma1 |  0.334 +/- 0.099 |    0.401 +/- 0.073 |   0.429 +/- 0.092 |       83.5
    fedavg  gamma4 |  0.244 +/- 0.073 |    0.328 +/- 0.065 |   0.354 +/- 0.074 |       94.4
   trimmed   clean |  0.603 +/- 0.121 |    0.621 +/- 0.089 |   0.653 +/- 0.092 |       50.5
   trimmed  gamma1 |  0.338 +/- 0.111 |    0.398 +/- 0.079 |   0.428 +/- 0.096 |       83.4
   trimmed  gamma4 |  0.273 +/- 0.088 |    0.349 +/- 0.071 |   0.366 +/- 0.082 |       91.0
      krum   clean |  0.515 +/- 0.139 |    0.542 +/- 0.108 |   0.583 +/- 0.100 |       61.7
      krum  gamma1 |  0.460 +/- 0.171 |    0.502 +/- 0.120 |   0.527 +/- 0.140 |       66.7
      krum  gamma4 |  0.489 +/- 0.157 |    0.525 +/- 0.117 |   0.556 +/- 0.127 |       64.3
    median   clean |  0.613 +/- 0.121 |    0.638 +/- 0.085 |   0.664 +/- 0.095 |       48.6
    median  gamma1 |  0.403 +/- 0.142 |    0.445 +/- 0.100 |   0.476 +/- 0.117 |       75.5
    median  gamma4 |  0.411 +/- 0.144 |    0.453 +/- 0.100 |   0.482 +/- 0.115 |       74.5
    geomed   clean |  0.584 +/- 0.116 |    0.602 +/- 0.086 |   0.642 +/- 0.087 |       53.6
    geomed  gamma1 |  0.392 +/- 0.136 |    0.440 +/- 0.093 |   0.478 +/- 0.113 |       76.7
    geomed  gamma4 |  0.426 +/- 0.138 |    0.469 +/- 0.092 |   0.514 +/- 0.112 |       72.7
     Paired loss in corridor recall (clean minus attacked), 10 seeds:
    fedavg  gamma1 | loss +0.236 +/- 0.060  p(t)=0.0000  p(W)=0.0020
    fedavg  gamma4 | loss +0.309 +/- 0.071  p(t)=0.0000  p(W)=0.0020
   trimmed  gamma1 | loss +0.223 +/- 0.060  p(t)=0.0000  p(W)=0.0020
   trimmed  gamma4 | loss +0.273 +/- 0.067  p(t)=0.0000  p(W)=0.0020
      krum  gamma1 | loss +0.039 +/- 0.031  p(t)=0.0193  p(W)=0.0078
      krum  gamma4 | loss +0.016 +/- 0.029  p(t)=0.2403  p(W)=0.1289
    median  gamma1 | loss +0.193 +/- 0.066  p(t)=0.0001  p(W)=0.0020
    median  gamma4 | loss +0.185 +/- 0.066  p(t)=0.0001  p(W)=0.0020
    geomed  gamma1 | loss +0.162 +/- 0.044  p(t)=0.0000  p(W)=0.0020
    geomed  gamma4 | loss +0.134 +/- 0.039  p(t)=0.0000  p(W)=0.0020

[T5] Detector baselines on the same split (clean, no attack). Mean +/- 95% CI, 10 seeds.
           model |        abs PR-AUC |         recall@5%
      central_lr |   1.000 +/- 0.000 |   1.000 +/- 0.000
     central_hgb |   0.999 +/- 0.001 |   1.000 +/- 0.000
   local_only_lr |   0.999 +/- 0.001 |   1.000 +/- 0.000
federated FedAvg |   0.615 +/- 0.107 |   0.648 +/- 0.074

[T6] Prevalence x heterogeneity. Cells: abs PR-AUC and retention. Mean over seeds.
 prev  het real prev seeds |  fedavg clean |  fedavg boost |  fedavg  alie | trimmed clean | trimmed boost | trimmed  alie |    krum clean |    krum boost |    krum  alie
 0.25  0.3    0.0087    10 |   0.297     - |   0.009  0.03 |   0.277  0.94 |   0.295     - |   0.009  0.03 |   0.275  0.94 |   0.296     - |   0.303  1.10 |   0.259  0.94
 0.25  1.0    0.0086    10 |   0.283     - |   0.008  0.04 |   0.229  0.81 |   0.290     - |   0.008  0.04 |   0.223  0.80 |   0.265     - |   0.253  0.98 |   0.209  0.91
 0.25  1.8    0.0087    10 |   0.278     - |   0.009  0.07 |   0.200  0.66 |   0.284     - |   0.009  0.10 |   0.197  0.69 |   0.265     - |   0.225  0.89 |   0.174  0.83
  0.5  0.3    0.0173    10 |   0.459     - |   0.017  0.04 |   0.428  0.93 |   0.461     - |   0.017  0.04 |   0.422  0.91 |   0.467     - |   0.473  1.02 |   0.377  0.82
  0.5  1.0    0.0170    10 |   0.427     - |   0.017  0.05 |   0.352  0.78 |   0.422     - |   0.017  0.05 |   0.341  0.77 |   0.406     - |   0.406  0.99 |   0.286  0.82
  0.5  1.8    0.0177    10 |   0.386     - |   0.018  0.06 |   0.280  0.65 |   0.379     - |   0.018  0.08 |   0.269  0.65 |   0.356     - |   0.268  0.70 |   0.217  0.60
  1.0  0.3    0.0344    10 |   0.651     - |   0.034  0.05 |   0.608  0.93 |   0.649     - |   0.034  0.05 |   0.594  0.91 |   0.649     - |   0.624  0.96 |   0.515  0.79
  1.0  1.0    0.0342    10 |   0.615     - |   0.034  0.06 |   0.493  0.79 |   0.603     - |   0.034  0.06 |   0.461  0.75 |   0.515     - |   0.489  0.92 |   0.364  0.71
  1.0  1.8    0.0352    10 |   0.542     - |   0.035  0.07 |   0.402  0.67 |   0.510     - |   0.035  0.08 |   0.363  0.63 |   0.444     - |   0.394  0.82 |   0.252  0.56

     Does Krum beat FedAvg under the naive attack? Paired AP difference (Krum - FedAvg), boost:
  prev=0.25 het=0.3 diff +0.294 +/- 0.058  p(t)=0.0000
  prev=0.25 het=1.0 diff +0.245 +/- 0.125  p(t)=0.0017
  prev=0.25 het=1.8 diff +0.216 +/- 0.178  p(t)=0.0227
  prev=0.5  het=0.3 diff +0.456 +/- 0.065  p(t)=0.0000
  prev=0.5  het=1.0 diff +0.389 +/- 0.170  p(t)=0.0006
  prev=0.5  het=1.8 diff +0.250 +/- 0.179  p(t)=0.0116
  prev=1.0  het=0.3 diff +0.590 +/- 0.084  p(t)=0.0000
  prev=1.0  het=1.0 diff +0.455 +/- 0.153  p(t)=0.0001
  prev=1.0  het=1.8 diff +0.358 +/- 0.219  p(t)=0.0049