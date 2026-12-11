# P0.2: SJR against a coupled hidden Markov model

Test seeds 1200-1319 (120 runs per world and condition, scored once); fitting seeds 1100-1159. Brier and NLL are over the whole distribution of a slot. Cost per query by cem.policy at each system's own confidence: act (10 if wrong), abstain (5) and, where a check exists, check (1); without a check a system acts from 0.5. Intervals are 95% paired bootstrap over runs. The coupled HMM is the process that generated the data, so with true parameters it cannot be beaten in expectation; the question is how much of its advantage the marginal filters keep, and at what cost in computation.

## strongly coupled chain of two, 4 values, oracle parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.474 | 0.615 | 1.156 | 0.018 | 4.175 | 0.998 | 96.5% |
| SJR | 0.465 | 0.621 | 1.167 | 0.025 | 4.186 | 0.997 | 96.2% |
| independent filters | 0.470 | 0.671 | 1.260 | 0.106 | 4.604 | 1.050 | 94.8% |
| latest wins | 0.463 | 0.760 | 1.443 | 0.232 | 4.922 | 2.192 | 62.5% |

SJR minus coupled HMM: Brier +0.006 [+0.001, +0.011], NLL +0.012 [+0.003, +0.020], cost with no check +0.011 [-0.046, +0.066]. SJR minus independent filters: Brier -0.050 [-0.065, -0.036], NLL -0.093 [-0.121, -0.067]. Share of the HMM's gain over independent filters that SJR keeps: Brier 89%, NLL 89%.

## strongly coupled chain of two, 4 values, fitted parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.470 | 0.618 | 1.160 | 0.014 | 4.184 | 0.994 | 97.1% |
| SJR | 0.471 | 0.619 | 1.162 | 0.013 | 4.189 | 0.994 | 97.1% |
| independent filters | 0.471 | 0.621 | 1.166 | 0.020 | 4.211 | 0.994 | 97.1% |
| latest wins | 0.463 | 0.760 | 1.443 | 0.232 | 4.922 | 2.192 | 62.5% |

SJR minus coupled HMM: Brier +0.001 [+0.000, +0.002], NLL +0.002 [+0.000, +0.003], cost with no check +0.004 [-0.017, +0.026]. SJR minus independent filters: Brier -0.002 [-0.004, -0.001], NLL -0.004 [-0.006, -0.002]. Share of the HMM's gain over independent filters that SJR keeps: Brier 69%, NLL 70%.

## strongly coupled chain of two, 4 values, fitted parameters, 30% late

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.454 | 0.641 | 1.201 | 0.022 | 4.350 | 0.996 | 97.7% |
| SJR | 0.455 | 0.641 | 1.201 | 0.020 | 4.353 | 0.996 | 97.7% |
| independent filters | 0.455 | 0.642 | 1.203 | 0.019 | 4.364 | 0.997 | 97.6% |
| latest wins | 0.432 | 0.790 | 1.501 | 0.237 | 5.077 | 2.386 | 62.5% |

SJR minus coupled HMM: Brier +0.000 [-0.001, +0.001], NLL +0.000 [-0.001, +0.001], cost with no check +0.003 [-0.010, +0.018]. SJR minus independent filters: Brier -0.001 [-0.003, -0.000], NLL -0.002 [-0.004, -0.001]. The HMM's gain over independent filters is too small to take a share of.

## chain of two, 4 values, oracle parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.529 | 0.580 | 1.096 | 0.024 | 3.906 | 0.968 | 94.7% |
| SJR | 0.534 | 0.591 | 1.115 | 0.044 | 3.980 | 0.975 | 94.1% |
| independent filters | 0.533 | 0.598 | 1.126 | 0.065 | 4.107 | 0.972 | 93.9% |
| latest wins | 0.519 | 0.716 | 1.372 | 0.227 | 4.570 | 2.259 | 55.9% |

SJR minus coupled HMM: Brier +0.010 [+0.006, +0.015], NLL +0.018 [+0.011, +0.026], cost with no check +0.074 [+0.015, +0.133]. SJR minus independent filters: Brier -0.007 [-0.016, +0.001], NLL -0.011 [-0.026, +0.003]. Share of the HMM's gain over independent filters that SJR keeps: Brier 42%, NLL 38%.

## chain of two, 4 values, fitted parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.530 | 0.581 | 1.098 | 0.021 | 3.899 | 0.969 | 95.2% |
| SJR | 0.532 | 0.583 | 1.100 | 0.031 | 3.902 | 0.970 | 95.2% |
| independent filters | 0.532 | 0.583 | 1.102 | 0.028 | 3.905 | 0.969 | 95.3% |
| latest wins | 0.519 | 0.716 | 1.372 | 0.227 | 4.570 | 2.259 | 55.9% |

SJR minus coupled HMM: Brier +0.001 [+0.000, +0.003], NLL +0.003 [+0.000, +0.005], cost with no check +0.003 [-0.020, +0.025]. SJR minus independent filters: Brier -0.001 [-0.003, +0.002], NLL -0.001 [-0.005, +0.002]. Share of the HMM's gain over independent filters that SJR keeps: NLL 35%.

## chain of two, 4 values, fitted parameters, 30% late

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.472 | 0.621 | 1.166 | 0.016 | 4.180 | 0.981 | 96.5% |
| SJR | 0.476 | 0.624 | 1.170 | 0.016 | 4.191 | 0.983 | 96.5% |
| independent filters | 0.475 | 0.623 | 1.168 | 0.015 | 4.188 | 0.982 | 96.5% |
| latest wins | 0.458 | 0.780 | 1.487 | 0.245 | 4.984 | 2.464 | 59.5% |

SJR minus coupled HMM: Brier +0.002 [+0.001, +0.004], NLL +0.004 [+0.002, +0.006], cost with no check +0.010 [-0.009, +0.030]. SJR minus independent filters: Brier +0.001 [-0.001, +0.003], NLL +0.002 [-0.001, +0.005]. The HMM's gain over independent filters is too small to take a share of.

## chain of three, 3 values, oracle parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.537 | 0.553 | 0.936 | 0.022 | 4.026 | 0.995 | 96.9% |
| SJR | 0.540 | 0.565 | 0.954 | 0.046 | 4.169 | 0.994 | 95.8% |
| independent filters | 0.539 | 0.569 | 0.961 | 0.062 | 4.202 | 0.995 | 95.3% |
| latest wins | 0.536 | 0.660 | 1.138 | 0.196 | 4.399 | 2.158 | 57.8% |

SJR minus coupled HMM: Brier +0.012 [+0.005, +0.018], NLL +0.017 [+0.008, +0.026], cost with no check +0.144 [+0.069, +0.215]. SJR minus independent filters: Brier -0.004 [-0.011, +0.003], NLL -0.007 [-0.017, +0.003]. Share of the HMM's gain over independent filters that SJR keeps: Brier 26%, NLL 30%.

## chain of three, 3 values, fitted parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.537 | 0.555 | 0.938 | 0.024 | 4.054 | 0.998 | 97.4% |
| SJR | 0.540 | 0.556 | 0.940 | 0.025 | 4.058 | 0.997 | 97.3% |
| independent filters | 0.540 | 0.556 | 0.940 | 0.025 | 4.058 | 0.997 | 97.3% |
| latest wins | 0.536 | 0.660 | 1.138 | 0.196 | 4.399 | 2.158 | 57.8% |

SJR minus coupled HMM: Brier +0.001 [-0.000, +0.002], NLL +0.001 [-0.000, +0.003], cost with no check +0.004 [-0.019, +0.026]. SJR minus independent filters: Brier +0.000 [+0.000, +0.000], NLL +0.000 [+0.000, +0.000]. The HMM's gain over independent filters is too small to take a share of.

## chain of three, 3 values, fitted parameters, 30% late

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.489 | 0.587 | 0.985 | 0.009 | 4.360 | 0.999 | 98.2% |
| SJR | 0.485 | 0.588 | 0.986 | 0.008 | 4.359 | 0.999 | 98.2% |
| independent filters | 0.485 | 0.588 | 0.986 | 0.008 | 4.359 | 0.999 | 98.2% |
| latest wins | 0.477 | 0.734 | 1.256 | 0.237 | 4.901 | 2.462 | 59.2% |

SJR minus coupled HMM: Brier +0.001 [-0.000, +0.002], NLL +0.001 [-0.001, +0.002], cost with no check -0.001 [-0.024, +0.021]. SJR minus independent filters: Brier +0.000 [+0.000, +0.000], NLL +0.000 [+0.000, +0.000]. The HMM's gain over independent filters is too small to take a share of.

## fan-out of three, 3 values, oracle parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.506 | 0.563 | 0.948 | 0.018 | 4.106 | 0.990 | 96.9% |
| SJR | 0.511 | 0.571 | 0.962 | 0.021 | 4.197 | 0.998 | 96.3% |
| independent filters | 0.509 | 0.577 | 0.972 | 0.070 | 4.258 | 1.001 | 95.8% |
| latest wins | 0.505 | 0.689 | 1.178 | 0.210 | 4.650 | 2.163 | 59.4% |

SJR minus coupled HMM: Brier +0.008 [+0.004, +0.013], NLL +0.013 [+0.006, +0.020], cost with no check +0.090 [+0.027, +0.153]. SJR minus independent filters: Brier -0.006 [-0.014, +0.002], NLL -0.010 [-0.021, +0.002]. Share of the HMM's gain over independent filters that SJR keeps: Brier 43%, NLL 42%.

## fan-out of three, 3 values, fitted parameters

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.505 | 0.565 | 0.952 | 0.025 | 4.145 | 0.993 | 95.8% |
| SJR | 0.511 | 0.568 | 0.957 | 0.020 | 4.178 | 0.994 | 95.8% |
| independent filters | 0.511 | 0.568 | 0.957 | 0.029 | 4.177 | 0.995 | 95.7% |
| latest wins | 0.505 | 0.689 | 1.178 | 0.210 | 4.650 | 2.163 | 59.4% |

SJR minus coupled HMM: Brier +0.003 [+0.001, +0.005], NLL +0.005 [+0.002, +0.008], cost with no check +0.033 [-0.002, +0.069]. SJR minus independent filters: Brier +0.001 [-0.002, +0.003], NLL +0.001 [-0.002, +0.004]. Share of the HMM's gain over independent filters that SJR keeps: NLL -20%.

## fan-out of three, 3 values, fitted parameters, 30% late

| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |
|---|---|---|---|---|---|---|---|
| coupled HMM | 0.504 | 0.587 | 0.987 | 0.022 | 4.310 | 1.007 | 97.2% |
| SJR | 0.504 | 0.589 | 0.990 | 0.029 | 4.353 | 1.008 | 97.1% |
| independent filters | 0.504 | 0.589 | 0.990 | 0.029 | 4.356 | 1.008 | 97.1% |
| latest wins | 0.500 | 0.704 | 1.205 | 0.218 | 4.722 | 2.276 | 60.1% |

SJR minus coupled HMM: Brier +0.002 [+0.001, +0.003], NLL +0.003 [+0.001, +0.005], cost with no check +0.043 [+0.018, +0.069]. SJR minus independent filters: Brier -0.000 [-0.002, +0.001], NLL -0.001 [-0.003, +0.002]. Share of the HMM's gain over independent filters that SJR keeps: NLL 16%.

## Cost of one report and of a query, over the number of coupled slots (chain, 3 values)

| Slots | Joint states | Kernel entries | HMM ms/report | HMM ms/query | HMM peak MB | SJR ms/report | SJR ms/query | SJR peak MB |
|---|---|---|---|---|---|---|---|---|
| 2 | 9 | 72 | 0.27 | 0.25 | 0.01 | 0.04 | 0.012 | 0.02 |
| 3 | 27 | 594 | 0.61 | 0.74 | 0.06 | 0.04 | 0.011 | 0.02 |
| 4 | 81 | 4212 | 9.63 | 13.93 | 0.42 | 0.04 | 0.010 | 0.02 |
| 5 | 243 | 27702 | 72.09 | 99.45 | 2.70 | 0.05 | 0.011 | 0.02 |
| 6 | 729 | 174960 | 462.50 | 639.91 | 20.51 | 0.05 | 0.012 | 0.02 |
| 7 | 2187 | 1080378 | 2861.58 | 4396.93 | 134.81 | 0.06 | 0.007 | 0.02 |

## Time on the small worlds (mean over test runs)

| World, condition | coupled HMM ms/report | SJR ms/report | independent filters ms/report |
|---|---|---|---|
| strongly coupled chain of two, 4 values, oracle parameters | 0.09 | 0.02 | 0.01 |
| strongly coupled chain of two, 4 values, fitted parameters | 0.11 | 0.02 | 0.01 |
| strongly coupled chain of two, 4 values, fitted parameters, 30% late | 0.30 | 0.03 | 0.02 |
| chain of two, 4 values, oracle parameters | 0.09 | 0.02 | 0.01 |
| chain of two, 4 values, fitted parameters | 0.12 | 0.02 | 0.01 |
| chain of two, 4 values, fitted parameters, 30% late | 0.29 | 0.04 | 0.02 |
| chain of three, 3 values, oracle parameters | 0.23 | 0.02 | 0.01 |
| chain of three, 3 values, fitted parameters | 0.20 | 0.02 | 0.01 |
| chain of three, 3 values, fitted parameters, 30% late | 0.63 | 0.03 | 0.01 |
| fan-out of three, 3 values, oracle parameters | 0.23 | 0.02 | 0.01 |
| fan-out of three, 3 values, fitted parameters | 0.19 | 0.02 | 0.01 |
| fan-out of three, 3 values, fitted parameters, 30% late | 0.50 | 0.02 | 0.01 |
