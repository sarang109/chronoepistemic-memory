# P0.1: justification graph benchmark

100 random instances per setting. The reference is every possible world of the assumed distribution (sampled worlds past 18 variables). SJR is exact by construction wherever its world budget allows, so its zero error checks the implementation against brute force; what the table measures is what the other estimators lose, and where they lose nothing (tree-shaped support). Cost is the expected cost under the reference: error 10, abstain 5, check 1. A wrong act is the chance the conclusion is false when a system acts. A decision change is a different action from the one the reference probability gives. Intervals are 95% paired bootstrap over instances.

## Shared premises

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR joint inference minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR joint inference | 0.0000 | +0.0000 | 0.0% | 0.13% | 0.996 | 0.000 | 37 | - |
| SJR, 4 worlds | 0.0743 | +0.0743 | 3.1% | 1.38% | 1.089 | 0.094 | 30 | -0.094 [-0.127, -0.063] |
| independent aggregation | 0.1433 | +0.1433 | 6.2% | 2.14% | 1.134 | 0.138 | 10 | -0.138 [-0.175, -0.103] |
| latest-value invalidation | 0.3649 | +0.1419 | 60.2% | 25.34% | 2.915 | 1.919 | 3 | -1.919 [-2.029, -1.803] |
| linked Kaplan-Meier (flat links) | 0.5115 | +0.5115 | 95.7% | 49.96% | 5.022 | 4.026 | 3 | -4.026 [-4.143, -3.900] |

Cost without a check: SJR joint inference 4.208, SJR, 4 worlds 4.431, independent aggregation 4.586, latest-value invalidation 4.438, linked Kaplan-Meier (flat links) 5.228

## Independent alternatives

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR joint inference minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR joint inference | 0.0000 | +0.0000 | 0.0% | 1.14% | 0.867 | 0.000 | 34 | - |
| SJR, 4 worlds | 0.0000 | +0.0000 | 0.0% | 1.14% | 0.867 | 0.000 | 31 | +0.000 [+0.000, +0.000] |
| independent aggregation | 0.0000 | +0.0000 | 0.0% | 1.14% | 0.867 | 0.000 | 14 | +0.000 [+0.000, +0.000] |
| latest-value invalidation | 0.2505 | +0.1314 | 63.5% | 19.10% | 2.028 | 1.161 | 4 | -1.161 [-1.276, -1.054] |
| linked Kaplan-Meier (flat links) | 0.2472 | +0.2472 | 75.3% | 24.97% | 2.497 | 1.630 | 3 | -1.630 [-1.760, -1.507] |

Cost without a check: SJR joint inference 2.411, SJR, 4 worlds 2.411, independent aggregation 2.411, latest-value invalidation 2.501, linked Kaplan-Meier (flat links) 2.497

## Nested conclusions

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR joint inference minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR joint inference | 0.0000 | +0.0000 | 0.0% | 2.02% | 0.847 | 0.000 | 56 | - |
| SJR, 4 worlds | 0.0000 | +0.0000 | 0.0% | 2.02% | 0.847 | 0.000 | 51 | +0.000 [+0.000, +0.000] |
| independent aggregation | 0.0149 | -0.0149 | 4.8% | 1.58% | 0.851 | 0.004 | 23 | -0.004 [-0.006, -0.002] |
| latest-value invalidation | 0.1814 | +0.0835 | 56.2% | 13.24% | 1.407 | 0.560 | 6 | -0.560 [-0.635, -0.491] |
| linked Kaplan-Meier (flat links) | 0.1523 | +0.1523 | 62.0% | 15.44% | 1.569 | 0.721 | 4 | -0.721 [-0.815, -0.636] |

Cost without a check: SJR joint inference 1.659, SJR, 4 worlds 1.659, independent aggregation 1.659, latest-value invalidation 1.737, linked Kaplan-Meier (flat links) 1.660

## Mutually exclusive premises

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR joint inference minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR joint inference | 0.0000 | +0.0000 | 0.0% | 0.03% | 1.000 | 0.000 | 38 | - |
| SJR, 4 worlds | 0.0374 | -0.0374 | 0.0% | 0.03% | 1.000 | 0.000 | 32 | +0.000 [+0.000, +0.000] |
| independent aggregation | 0.0689 | -0.0559 | 0.3% | 0.00% | 1.000 | 0.000 | 12 | -0.000 [-0.001, +0.000] |
| latest-value invalidation | 0.4584 | -0.1443 | 48.3% | 15.70% | 2.084 | 1.084 | 4 | -1.084 [-1.229, -0.935] |
| linked Kaplan-Meier (flat links) | 0.3570 | +0.3570 | 99.7% | 36.91% | 3.691 | 2.691 | 3 | -2.691 [-2.842, -2.554] |

Cost without a check: SJR joint inference 3.588, SJR, 4 worlds 3.647, independent aggregation 3.658, latest-value invalidation 4.137, linked Kaplan-Meier (flat links) 3.691

## Cascading dependencies

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR joint inference minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR joint inference | 0.0000 | +0.0000 | 0.0% | 0.48% | 0.986 | 0.000 | 34 | - |
| SJR, 4 worlds | 0.0000 | +0.0000 | 0.0% | 0.48% | 0.986 | 0.000 | 30 | +0.000 [+0.000, +0.000] |
| independent aggregation | 0.0278 | +0.0278 | 3.9% | 1.01% | 1.000 | 0.014 | 12 | -0.014 [-0.019, -0.009] |
| latest-value invalidation | 0.3282 | +0.3282 | 93.8% | 32.82% | 3.282 | 2.295 | 4 | -2.295 [-2.376, -2.212] |
| linked Kaplan-Meier (flat links) | 0.1729 | +0.1729 | 36.1% | 10.01% | 1.578 | 0.592 | 3 | -0.592 [-0.653, -0.532] |

Cost without a check: SJR joint inference 3.220, SJR, 4 worlds 3.220, independent aggregation 3.221, latest-value invalidation 3.282, linked Kaplan-Meier (flat links) 3.282

## Redundant support

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR joint inference minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR joint inference | 0.0000 | +0.0000 | 0.0% | 1.52% | 0.852 | 0.000 | 43 | - |
| SJR, 4 worlds | 0.0000 | +0.0000 | 0.0% | 1.52% | 0.852 | 0.000 | 39 | +0.000 [+0.000, +0.000] |
| independent aggregation | 0.0111 | +0.0111 | 4.8% | 2.12% | 0.864 | 0.013 | 16 | -0.013 [-0.018, -0.007] |
| latest-value invalidation | 0.2150 | +0.1361 | 61.0% | 17.55% | 1.845 | 0.994 | 4 | -0.994 [-1.102, -0.892] |
| linked Kaplan-Meier (flat links) | 0.2232 | +0.2232 | 69.8% | 22.48% | 2.250 | 1.399 | 4 | -1.399 [-1.532, -1.273] |

Cost without a check: SJR joint inference 2.159, SJR, 4 worlds 2.159, independent aggregation 2.159, latest-value invalidation 2.205, linked Kaplan-Meier (flat links) 2.261

## Delayed evidence

| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | Median us | SJR (replays late reports) minus this, cost [95% CI] |
|---|---|---|---|---|---|---|---|---|
| SJR (replays late reports) | 0.0000 | +0.0000 | 0.0% | 0.00% | 1.000 | 0.000 | 188 | - |
| no retroactive revision | 0.2750 | +0.2727 | 14.5% | 6.59% | 1.514 | 0.514 | 174 | -0.514 [-0.705, -0.339] |
| independent aggregation | 0.0399 | +0.0399 | 0.5% | 0.08% | 1.003 | 0.003 | 7 | -0.003 [-0.009, +0.000] |
| latest report to arrive | 0.6358 | +0.6358 | 100.0% | 63.58% | 6.358 | 5.358 | 2 | -5.358 [-5.658, -5.060] |
| linked Kaplan-Meier (flat links) | 0.5011 | +0.5011 | 48.0% | 23.50% | 2.870 | 1.870 | 6 | -1.870 [-2.189, -1.564] |

Cost without a check: SJR (replays late reports) 4.669, no retroactive revision 5.490, independent aggregation 4.703, latest report to arrive 6.358, linked Kaplan-Meier (flat links) 6.238

### Mean absolute error by setting: shared premises (routes, premises per route, premises shared by every route)

| Setting | SJR joint inference | SJR, 4 worlds | independent aggregation | latest-value invalidation | linked Kaplan-Meier (flat links) |
|---|---|---|---|---|---|
| 2,3,0 | 0.0000 | 0.0000 | 0.0000 | 0.4056 | 0.4821 |
| 2,3,1 | 0.0000 | 0.0000 | 0.0337 | 0.4007 | 0.5224 |
| 2,3,2 | 0.0000 | 0.0000 | 0.0949 | 0.4207 | 0.5980 |
| 2,3,3 | 0.0000 | 0.1789 | 0.1789 | 0.3119 | 0.6737 |
| 3,3,0 | 0.0000 | 0.0000 | 0.0000 | 0.3314 | 0.3235 |
| 3,3,1 | 0.0000 | 0.0000 | 0.0906 | 0.3742 | 0.4505 |
| 3,3,2 | 0.0000 | 0.0000 | 0.2018 | 0.3818 | 0.5881 |
| 3,3,3 | 0.0000 | 0.3063 | 0.3063 | 0.3538 | 0.6614 |
| 4,3,0 | 0.0000 | 0.0000 | 0.0000 | 0.2653 | 0.2389 |
| 4,3,1 | 0.0000 | 0.0000 | 0.1326 | 0.3427 | 0.3968 |
| 4,3,2 | 0.0000 | 0.0000 | 0.2740 | 0.3858 | 0.5639 |
| 4,3,3 | 0.0000 | 0.4066 | 0.4066 | 0.4053 | 0.6391 |

### Mean absolute error by setting: nested conclusions (levels)

| Setting | SJR joint inference | SJR, 4 worlds | independent aggregation | latest-value invalidation | linked Kaplan-Meier (flat links) |
|---|---|---|---|---|---|
| 1 | 0.0000 | 0.0000 | 0.0000 | 0.2377 | 0.1805 |
| 2 | 0.0000 | 0.0000 | 0.0148 | 0.1714 | 0.1450 |
| 3 | 0.0000 | 0.0000 | 0.0221 | 0.1608 | 0.1442 |
| 4 | 0.0000 | 0.0000 | 0.0228 | 0.1558 | 0.1397 |

### Mean absolute error by setting: cascading dependencies (depth, q, side route)

| Setting | SJR joint inference | SJR, 4 worlds | independent aggregation | latest-value invalidation | linked Kaplan-Meier (flat links) |
|---|---|---|---|---|---|
| 1,0.95,False | 0.0000 | 0.0000 | 0.0000 | 0.2426 | 0.0399 |
| 1,0.95,True | 0.0000 | 0.0000 | 0.0000 | 0.2590 | 0.0390 |
| 2,0.95,False | 0.0000 | 0.0000 | 0.0000 | 0.2911 | 0.0766 |
| 2,0.95,True | 0.0000 | 0.0000 | 0.0821 | 0.2400 | 0.1602 |
| 4,0.95,False | 0.0000 | 0.0000 | 0.0000 | 0.3680 | 0.1439 |
| 4,0.95,True | 0.0000 | 0.0000 | 0.0764 | 0.2583 | 0.1906 |
| 8,0.95,False | 0.0000 | 0.0000 | 0.0000 | 0.4742 | 0.2668 |
| 8,0.95,True | 0.0000 | 0.0000 | 0.0588 | 0.3088 | 0.2340 |
| 10,0.95,False | 0.0000 | 0.0000 | 0.0000 | 0.5200 | 0.3217 |
| 10,0.95,True | 0.0000 | 0.0000 | 0.0603 | 0.3198 | 0.2562 |

### Mean absolute error by setting: redundant support (derivations, half through one conclusion)

| Setting | SJR joint inference | SJR, 4 worlds | independent aggregation | latest-value invalidation | linked Kaplan-Meier (flat links) |
|---|---|---|---|---|---|
| 2,False | 0.0000 | 0.0000 | 0.0000 | 0.3323 | 0.3382 |
| 2,True | 0.0000 | 0.0000 | 0.0000 | 0.4123 | 0.4776 |
| 4,False | 0.0000 | 0.0000 | 0.0000 | 0.1175 | 0.1132 |
| 4,True | 0.0000 | 0.0000 | 0.0277 | 0.2383 | 0.2276 |
| 6,False | 0.0000 | 0.0000 | 0.0000 | 0.0460 | 0.0460 |
| 6,True | 0.0000 | 0.0000 | 0.0391 | 0.1435 | 0.1364 |

### Time to a probability, SJR against enumerating every world

| Variables | Instances | SJR (us) | Enumeration (us) |
|---|---|---|---|
| 2 | 200 | 12 | 8 |
| 3 | 500 | 36 | 23 |
| 4 | 300 | 32 | 39 |
| 5 | 600 | 27 | 81 |
| 6 | 500 | 27 | 155 |
| 7 | 200 | 35 | 399 |
| 8 | 100 | 28 | 558 |
| 9 | 500 | 40 | 1422 |
| 10 | 100 | 38 | 2815 |
| 11 | 200 | 53 | 12024 |
| 12 | 200 | 41 | 11635 |
| 13 | 300 | 62 | 38018 |
| 15 | 100 | 75 | 104682 |
| 17 | 100 | 116 | 778435 |
| 18 | 200 | 96 | 770169 |

Instances for which SJR with a 4-world budget fell back to the independence approximation: shared premises 300, independent alternatives 0, nested conclusions 0, mutually exclusive premises 100, cascading dependencies 0, redundant support 0, delayed evidence 0.
