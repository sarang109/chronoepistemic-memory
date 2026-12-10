# E2: ChronoRevise-Bench with model baselines

Model: `gpt-6-luna`; stronger model: `gpt-6.1-terra` (first 1 seeds only). 30 users, 5 seeds.

Differences are arm minus SJR (learned rates) on the same queries, 95% interval, users resampled.
The stronger model's means cover its seeds only: compare it through the difference columns, not with other rows' means.
The simulated world matches SJR's assumptions.

## Weibull shape 1.0

| Arm | T1 Brier ↓ | difference | T2 accuracy ↑ | difference | T3 Brier ↓ | difference |
|---|---|---|---|---|---|---|
| supersession | 0.206 | +0.122 [+0.102, +0.142] | 0.793 | -0.074 [-0.096, -0.052] | 0.247 | +0.209 [+0.155, +0.267] |
| supersession + learned expiry | 0.139 | +0.055 [+0.043, +0.067] | 0.793 | -0.074 [-0.096, -0.052] | 0.106 | +0.069 [+0.041, +0.098] |
| SJR (learned rates) | 0.084 | - | 0.866 | - | 0.037 | - |
| SJR (age-dependent law) | 0.084 | +0.000 [-0.002, +0.002] | 0.871 | +0.004 [+0.000, +0.008] | 0.037 | -0.001 [-0.003, +0.002] |
| model arbitration | 0.157 | +0.074 [+0.057, +0.090] | 0.840 | -0.026 [-0.041, -0.011] | 0.051 | +0.014 [-0.002, +0.030] |
| model estimator | 0.114 | +0.030 [+0.021, +0.040] | 0.842 | -0.024 [-0.040, -0.009] | 0.045 | +0.007 [-0.006, +0.020] |
| informed model estimator | 0.097 | +0.013 [+0.004, +0.022] | 0.842 | -0.024 [-0.040, -0.009] | 0.042 | +0.004 [-0.006, +0.015] |
| informed estimator, stronger model | 0.075 | -0.005 [-0.014, +0.004] | 0.789 | -0.063 [-0.110, -0.021] | 0.031 | -0.015 [-0.039, +0.003] |

## Weibull shape 0.5

| Arm | T1 Brier ↓ | difference | T2 accuracy ↑ | difference | T3 Brier ↓ | difference |
|---|---|---|---|---|---|---|
| supersession | 0.188 | +0.142 [+0.120, +0.165] | 0.824 | -0.097 [-0.119, -0.075] | 0.138 | +0.101 [+0.060, +0.145] |
| supersession + learned expiry | 0.130 | +0.085 [+0.074, +0.096] | 0.824 | -0.097 [-0.119, -0.075] | 0.147 | +0.109 [+0.074, +0.145] |
| SJR (learned rates) | 0.046 | - | 0.920 | - | 0.037 | - |
| SJR (age-dependent law) | 0.047 | +0.001 [-0.002, +0.004] | 0.908 | -0.012 [-0.021, -0.003] | 0.036 | -0.001 [-0.004, +0.003] |
| model arbitration | 0.100 | +0.054 [+0.040, +0.069] | 0.887 | -0.034 [-0.049, -0.019] | 0.064 | +0.027 [+0.010, +0.047] |
| model estimator | 0.078 | +0.032 [+0.023, +0.042] | 0.887 | -0.033 [-0.048, -0.018] | 0.051 | +0.014 [+0.003, +0.026] |
| informed model estimator | 0.060 | +0.014 [+0.008, +0.020] | 0.887 | -0.033 [-0.048, -0.018] | 0.048 | +0.011 [+0.003, +0.020] |
| informed estimator, stronger model | 0.068 | +0.010 [-0.005, +0.026] | 0.867 | -0.058 [-0.087, -0.029] | 0.015 | +0.011 [+0.005, +0.018] |
