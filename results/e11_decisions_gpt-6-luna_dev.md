# E11: ToolSandbox, development histories, agent gpt-6-luna

5 histories x 6 change processes x 10 users; 12 decisions per user, one lookup allowed (cost 1), a wrong action costs 10, giving up 5. Wrong actions and completions are expected counts from 375 played rollouts.

Families the scorer can judge: boss, fredrik_phone, homer_phone.  Strongest baseline on the development histories: temporal Bayes, no dependencies.

## Families the scorer can judge, all histories

| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |
|---|---|---|---|---|---|
| latest-wins | 2.379 | 23.8% | 76.2% | 0.0% | 0.00 |
| latest-wins + doubt flags | 1.221 | 4.1% | 95.9% | 0.0% | 0.81 |
| tuned expiry | 1.334 | 3.3% | 96.7% | 0.0% | 1.00 |
| exponential survival | 1.071 | 5.7% | 94.3% | 0.0% | 0.50 |
| Weibull survival | 1.086 | 5.8% | 94.2% | 0.0% | 0.51 |
| Kaplan-Meier survival | 1.119 | 6.8% | 93.2% | 0.0% | 0.44 |
| Kaplan-Meier + doubt flags | 1.072 | 8.4% | 91.6% | 0.0% | 0.23 |
| Kaplan-Meier + premise links | 1.072 | 8.4% | 91.6% | 0.0% | 0.23 |
| temporal Bayes, no dependencies | 0.979 | 6.1% | 93.9% | 0.0% | 0.37 |
| dependencies, no decay | 1.158 | 10.0% | 90.0% | 0.0% | 0.15 |
| full SJR | 0.953 | 5.8% | 94.2% | 0.0% | 0.37 |
| SJR, true parameters | 0.978 | 6.9% | 93.1% | 0.0% | 0.29 |
| oracle truth | 0.323 | 3.2% | 96.8% | 0.0% | 0.00 |

## Families the scorer can judge, newest report no longer true

| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |
|---|---|---|---|---|---|
| latest-wins | 10.000 | 100.0% | 0.0% | 0.0% | 0.00 |
| latest-wins + doubt flags | 1.526 | 7.6% | 92.4% | 0.0% | 0.77 |
| tuned expiry | 1.339 | 3.4% | 96.6% | 0.0% | 1.00 |
| exponential survival | 2.306 | 15.4% | 84.6% | 0.0% | 0.77 |
| Weibull survival | 2.352 | 15.8% | 84.2% | 0.0% | 0.77 |
| Kaplan-Meier survival | 2.769 | 20.5% | 79.5% | 0.0% | 0.71 |
| Kaplan-Meier + doubt flags | 3.366 | 27.7% | 72.3% | 0.0% | 0.59 |
| Kaplan-Meier + premise links | 3.366 | 27.7% | 72.3% | 0.0% | 0.59 |
| temporal Bayes, no dependencies | 2.461 | 17.9% | 82.1% | 0.0% | 0.67 |
| dependencies, no decay | 3.929 | 35.0% | 65.0% | 0.0% | 0.43 |
| full SJR | 2.334 | 16.5% | 83.5% | 0.0% | 0.68 |
| SJR, true parameters | 2.620 | 20.2% | 79.8% | 0.0% | 0.60 |
| oracle truth | 0.341 | 3.4% | 96.6% | 0.0% | 0.00 |

## Families the scorer can judge, newest report still true

| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |
|---|---|---|---|---|---|
| latest-wins | 0.318 | 3.2% | 96.8% | 0.0% | 0.00 |
| latest-wins + doubt flags | 1.138 | 3.2% | 96.8% | 0.0% | 0.82 |
| tuned expiry | 1.333 | 3.3% | 96.7% | 0.0% | 1.00 |
| exponential survival | 0.737 | 3.1% | 96.9% | 0.0% | 0.43 |
| Weibull survival | 0.744 | 3.1% | 96.9% | 0.0% | 0.43 |
| Kaplan-Meier survival | 0.673 | 3.1% | 96.9% | 0.0% | 0.36 |
| Kaplan-Meier + doubt flags | 0.452 | 3.2% | 96.8% | 0.0% | 0.14 |
| Kaplan-Meier + premise links | 0.452 | 3.2% | 96.8% | 0.0% | 0.14 |
| temporal Bayes, no dependencies | 0.578 | 3.0% | 97.0% | 0.0% | 0.28 |
| dependencies, no decay | 0.409 | 3.3% | 96.7% | 0.0% | 0.08 |
| full SJR | 0.579 | 2.9% | 97.1% | 0.0% | 0.29 |
| SJR, true parameters | 0.534 | 3.3% | 96.7% | 0.0% | 0.21 |
| oracle truth | 0.318 | 3.2% | 96.8% | 0.0% | 0.00 |

## Full SJR minus each memory (cost per decision; 95% CI over histories)

| Memory | Judged families | Stale | Still valid |
|---|---|---|---|
| latest-wins | -1.430 [-1.578, -1.283] | -7.631 [-7.934, -7.311] | +0.260 [+0.235, +0.287] |
| latest-wins + doubt flags | -0.267 [-0.348, -0.179] | +0.823 [+0.506, +1.144] | -0.559 [-0.598, -0.519] |
| tuned expiry | -0.381 [-0.446, -0.309] | +1.032 [+0.731, +1.349] | -0.753 [-0.788, -0.717] |
| exponential survival | -0.118 [-0.187, -0.052] | +0.058 [-0.222, +0.332] | -0.159 [-0.189, -0.128] |
| Weibull survival | -0.133 [-0.207, -0.058] | -0.014 [-0.309, +0.276] | -0.165 [-0.187, -0.144] |
| Kaplan-Meier survival | -0.168 [-0.230, -0.106] | -0.470 [-0.745, -0.198] | -0.096 [-0.125, -0.067] |
| Kaplan-Meier + doubt flags | -0.119 [-0.199, -0.043] | -1.031 [-1.402, -0.687] | +0.127 [+0.097, +0.157] |
| Kaplan-Meier + premise links | -0.119 [-0.199, -0.043] | -1.031 [-1.402, -0.687] | +0.127 [+0.097, +0.157] |
| temporal Bayes, no dependencies | -0.026 [-0.052, +0.001] | -0.129 [-0.250, -0.007] | +0.001 [+0.000, +0.003] |
| dependencies, no decay | -0.207 [-0.289, -0.124] | -1.572 [-1.900, -1.250] | +0.170 [+0.146, +0.196] |
| SJR, true parameters | -0.026 [-0.086, +0.029] | -0.259 [-0.485, -0.039] | +0.043 [+0.020, +0.070] |

Leaving out one family, against Kaplan-Meier + premise links:

- without boss: -0.061 [-0.153, +0.020]
- without fredrik_phone: -0.168 [-0.259, -0.082]
- without homer_phone: -0.131 [-0.239, -0.030]

Leaving out one family, against temporal Bayes, no dependencies:

- without boss: +0.000 [+0.000, +0.000]
- without fredrik_phone: -0.038 [-0.078, +0.004]
- without homer_phone: -0.040 [-0.079, -0.001]

## By family

| System | homer_phone | homer_relationship | boss | fredrik_phone |
|---|---|---|---|---|
| latest-wins | 1.95 | - | 2.81 | 2.42 |
| latest-wins + doubt flags | 0.95 | - | 1.00 | 1.72 |
| tuned expiry | 1.00 | - | 1.00 | 2.00 |
| exponential survival | 0.67 | - | 1.16 | 1.40 |
| Weibull survival | 0.71 | - | 1.15 | 1.42 |
| Kaplan-Meier survival | 0.74 | - | 1.25 | 1.39 |
| Kaplan-Meier + doubt flags | 0.71 | - | 1.26 | 1.27 |
| Kaplan-Meier + premise links | 0.71 | - | 1.26 | 1.27 |
| temporal Bayes, no dependencies | 0.61 | - | 1.09 | 1.26 |
| dependencies, no decay | 0.84 | - | 1.39 | 1.27 |
| full SJR | 0.61 | - | 1.01 | 1.26 |
| SJR, true parameters | 0.68 | - | 1.17 | 1.11 |
| oracle truth | 0.00 | - | 0.67 | 0.33 |
