# E11: ToolSandbox, confirmation histories, agent gpt-6-luna

20 histories x 6 change processes x 10 users; 12 decisions per user, one lookup allowed (cost 1), a wrong action costs 10, giving up 5. Wrong actions and completions are expected counts from 375 played rollouts.

Families the scorer can judge: boss, fredrik_phone, homer_phone.  Strongest baseline on the development histories: temporal Bayes, no dependencies.

## Families the scorer can judge, all histories

| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |
|---|---|---|---|---|---|
| latest-wins | 2.441 | 24.4% | 75.6% | 0.0% | 0.00 |
| latest-wins + doubt flags | 1.250 | 4.3% | 95.7% | 0.0% | 0.82 |
| tuned expiry | 1.329 | 3.3% | 96.7% | 0.0% | 1.00 |
| exponential survival | 1.058 | 5.5% | 94.5% | 0.0% | 0.50 |
| Weibull survival | 1.071 | 5.7% | 94.3% | 0.0% | 0.51 |
| Kaplan-Meier survival | 1.126 | 6.7% | 93.3% | 0.0% | 0.46 |
| Kaplan-Meier + doubt flags | 1.080 | 8.4% | 91.6% | 0.0% | 0.24 |
| Kaplan-Meier + premise links | 1.080 | 8.4% | 91.6% | 0.0% | 0.24 |
| temporal Bayes, no dependencies | 0.972 | 6.1% | 93.9% | 0.0% | 0.36 |
| dependencies, no decay | 1.176 | 10.2% | 89.8% | 0.0% | 0.16 |
| full SJR | 0.956 | 5.9% | 94.1% | 0.0% | 0.36 |
| SJR, true parameters | 0.987 | 6.9% | 93.1% | 0.0% | 0.29 |
| oracle truth | 0.335 | 3.3% | 96.7% | 0.0% | 0.00 |

## Families the scorer can judge, newest report no longer true

| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |
|---|---|---|---|---|---|
| latest-wins | 10.000 | 100.0% | 0.0% | 0.0% | 0.00 |
| latest-wins + doubt flags | 1.572 | 7.9% | 92.1% | 0.0% | 0.78 |
| tuned expiry | 1.298 | 3.0% | 97.0% | 0.0% | 1.00 |
| exponential survival | 2.223 | 14.3% | 85.7% | 0.0% | 0.79 |
| Weibull survival | 2.274 | 14.9% | 85.1% | 0.0% | 0.79 |
| Kaplan-Meier survival | 2.669 | 19.4% | 80.6% | 0.0% | 0.73 |
| Kaplan-Meier + doubt flags | 3.281 | 26.7% | 73.3% | 0.0% | 0.61 |
| Kaplan-Meier + premise links | 3.281 | 26.7% | 73.3% | 0.0% | 0.61 |
| temporal Bayes, no dependencies | 2.381 | 17.2% | 82.8% | 0.0% | 0.66 |
| dependencies, no decay | 3.860 | 34.3% | 65.7% | 0.0% | 0.43 |
| full SJR | 2.305 | 16.4% | 83.6% | 0.0% | 0.67 |
| SJR, true parameters | 2.630 | 20.2% | 79.8% | 0.0% | 0.61 |
| oracle truth | 0.365 | 3.6% | 96.4% | 0.0% | 0.00 |

## Families the scorer can judge, newest report still true

| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |
|---|---|---|---|---|---|
| latest-wins | 0.327 | 3.3% | 96.7% | 0.0% | 0.00 |
| latest-wins + doubt flags | 1.160 | 3.2% | 96.8% | 0.0% | 0.84 |
| tuned expiry | 1.338 | 3.4% | 96.6% | 0.0% | 1.00 |
| exponential survival | 0.732 | 3.1% | 96.9% | 0.0% | 0.42 |
| Weibull survival | 0.735 | 3.1% | 96.9% | 0.0% | 0.43 |
| Kaplan-Meier survival | 0.695 | 3.2% | 96.8% | 0.0% | 0.38 |
| Kaplan-Meier + doubt flags | 0.464 | 3.2% | 96.8% | 0.0% | 0.14 |
| Kaplan-Meier + premise links | 0.464 | 3.2% | 96.8% | 0.0% | 0.14 |
| temporal Bayes, no dependencies | 0.578 | 3.0% | 97.0% | 0.0% | 0.27 |
| dependencies, no decay | 0.425 | 3.5% | 96.5% | 0.0% | 0.08 |
| full SJR | 0.579 | 3.0% | 97.0% | 0.0% | 0.28 |
| SJR, true parameters | 0.528 | 3.2% | 96.8% | 0.0% | 0.21 |
| oracle truth | 0.327 | 3.3% | 96.7% | 0.0% | 0.00 |

## Full SJR minus each memory (cost per decision; 95% CI over histories)

| Memory | Judged families | Stale | Still valid |
|---|---|---|---|
| latest-wins | -1.484 [-1.563, -1.407] | -7.701 [-7.833, -7.562] | +0.254 [+0.236, +0.274] |
| latest-wins + doubt flags | -0.293 [-0.333, -0.252] | +0.722 [+0.567, +0.877] | -0.579 [-0.602, -0.556] |
| tuned expiry | -0.372 [-0.409, -0.334] | +0.997 [+0.865, +1.132] | -0.756 [-0.777, -0.733] |
| exponential survival | -0.102 [-0.132, -0.071] | +0.064 [-0.071, +0.200] | -0.153 [-0.168, -0.137] |
| Weibull survival | -0.115 [-0.143, -0.087] | +0.013 [-0.115, +0.144] | -0.156 [-0.172, -0.140] |
| Kaplan-Meier survival | -0.170 [-0.203, -0.136] | -0.374 [-0.530, -0.212] | -0.115 [-0.131, -0.098] |
| Kaplan-Meier + doubt flags | -0.124 [-0.160, -0.089] | -0.955 [-1.097, -0.819] | +0.116 [+0.099, +0.133] |
| Kaplan-Meier + premise links | -0.124 [-0.160, -0.089] | -0.955 [-1.097, -0.819] | +0.116 [+0.099, +0.133] |
| temporal Bayes, no dependencies | -0.016 [-0.024, -0.008] | -0.078 [-0.118, -0.043] | +0.001 [+0.000, +0.002] |
| dependencies, no decay | -0.219 [-0.263, -0.177] | -1.510 [-1.677, -1.350] | +0.154 [+0.135, +0.173] |
| SJR, true parameters | -0.031 [-0.057, -0.005] | -0.306 [-0.424, -0.191] | +0.052 [+0.036, +0.067] |

Leaving out one family, against Kaplan-Meier + premise links:

- without boss: -0.045 [-0.089, -0.003]
- without fredrik_phone: -0.159 [-0.204, -0.115]
- without homer_phone: -0.163 [-0.212, -0.118]

Leaving out one family, against temporal Bayes, no dependencies:

- without boss: +0.000 [+0.000, +0.000]
- without fredrik_phone: -0.023 [-0.035, -0.012]
- without homer_phone: -0.023 [-0.035, -0.012]

## By family

| System | homer_phone | homer_relationship | boss | fredrik_phone |
|---|---|---|---|---|
| latest-wins | 2.00 | - | 3.07 | 2.25 |
| latest-wins + doubt flags | 0.93 | - | 1.04 | 1.79 |
| tuned expiry | 1.00 | - | 1.00 | 2.00 |
| exponential survival | 0.72 | - | 1.10 | 1.36 |
| Weibull survival | 0.74 | - | 1.09 | 1.38 |
| Kaplan-Meier survival | 0.78 | - | 1.22 | 1.38 |
| Kaplan-Meier + doubt flags | 0.70 | - | 1.35 | 1.19 |
| Kaplan-Meier + premise links | 0.70 | - | 1.35 | 1.19 |
| temporal Bayes, no dependencies | 0.65 | - | 1.11 | 1.15 |
| dependencies, no decay | 0.78 | - | 1.53 | 1.22 |
| full SJR | 0.65 | - | 1.07 | 1.15 |
| SJR, true parameters | 0.62 | - | 1.21 | 1.13 |
| oracle truth | 0.00 | - | 0.67 | 0.33 |
