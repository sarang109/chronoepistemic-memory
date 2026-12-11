# P1.3: which question to verify

20 test seeds x 6 change processes x 10 users; every policy reads the same beliefs (full SJR) and the same verifier. Cost: 1 per question, the error cost per wrong act, half of it per abstention. Intervals are 95% paired bootstrap over episodes; Holm over all comparisons.

## Error cost 5, up to 1 question

| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | Greedy VOI minus this [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| no verification | 0.965 | 9.8% | 18.9% | 0.00 | 0.00 | 0.01 | -0.150 [-0.170, -0.131] | 0.0120 |
| random | 0.999 | 5.7% | 10.8% | 0.44 | 0.27 | 0.08 | -0.184 [-0.200, -0.168] | 0.0120 |
| lowest confidence | 0.929 | 5.5% | 8.6% | 0.44 | 0.25 | 0.07 | -0.114 [-0.127, -0.101] | 0.0120 |
| entropy | 0.923 | 4.9% | 9.4% | 0.44 | 0.27 | 0.41 | -0.108 [-0.121, -0.094] | 0.0120 |
| greedy VOI | 0.815 | 7.2% | 8.9% | 0.23 | 0.14 | 0.45 | - | - |
| exhaustive VOI | 0.815 | 7.2% | 8.9% | 0.23 | 0.14 | 0.49 | +0.000 [+0.000, +0.000] | 1.0000 |

## Error cost 5, up to 3 questions

| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | Greedy VOI minus this [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| no verification | 0.965 | 9.8% | 18.9% | 0.00 | 0.00 | 0.01 | -0.150 [-0.169, -0.131] | 0.0120 |
| random | 1.026 | 4.6% | 7.9% | 0.60 | 0.34 | 0.11 | -0.210 [-0.228, -0.193] | 0.0120 |
| lowest confidence | 0.988 | 4.7% | 7.8% | 0.56 | 0.30 | 0.10 | -0.173 [-0.189, -0.157] | 0.0120 |
| entropy | 0.975 | 4.7% | 7.7% | 0.55 | 0.30 | 0.47 | -0.160 [-0.176, -0.144] | 0.0120 |
| greedy VOI | 0.815 | 7.2% | 8.9% | 0.23 | 0.15 | 0.47 | - | - |
| exhaustive VOI | 0.808 | 7.2% | 6.7% | 0.28 | 0.18 | 1.77 | +0.007 [+0.002, +0.012] | 0.0288 |

## Error cost 10, up to 1 question

| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | Greedy VOI minus this [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| no verification | 1.930 | 9.8% | 18.9% | 0.00 | 0.00 | 0.01 | -0.584 [-0.638, -0.532] | 0.0120 |
| random | 1.615 | 4.6% | 10.9% | 0.61 | 0.42 | 0.09 | -0.268 [-0.298, -0.239] | 0.0120 |
| lowest confidence | 1.475 | 4.3% | 8.6% | 0.61 | 0.39 | 0.08 | -0.129 [-0.146, -0.112] | 0.0120 |
| entropy | 1.466 | 3.8% | 9.5% | 0.61 | 0.42 | 0.53 | -0.120 [-0.136, -0.104] | 0.0120 |
| greedy VOI | 1.346 | 4.5% | 9.1% | 0.44 | 0.32 | 0.60 | - | - |
| exhaustive VOI | 1.346 | 4.5% | 9.1% | 0.44 | 0.32 | 0.64 | +0.000 [+0.000, +0.000] | 1.0000 |

## Error cost 10, up to 3 questions

| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | Greedy VOI minus this [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| no verification | 1.930 | 9.8% | 18.9% | 0.00 | 0.00 | 0.01 | -0.615 [-0.668, -0.564] | 0.0120 |
| random | 1.524 | 2.9% | 8.1% | 0.83 | 0.55 | 0.12 | -0.209 [-0.234, -0.185] | 0.0120 |
| lowest confidence | 1.501 | 3.0% | 8.1% | 0.79 | 0.50 | 0.11 | -0.185 [-0.206, -0.165] | 0.0120 |
| entropy | 1.474 | 3.0% | 8.0% | 0.77 | 0.50 | 0.64 | -0.159 [-0.180, -0.139] | 0.0120 |
| greedy VOI | 1.315 | 3.8% | 9.0% | 0.48 | 0.35 | 0.66 | - | - |
| exhaustive VOI | 1.296 | 3.8% | 7.9% | 0.52 | 0.38 | 2.56 | +0.020 [+0.010, +0.029] | 0.0120 |

## Error cost 20, up to 1 question

| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | Greedy VOI minus this [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| no verification | 3.860 | 9.8% | 18.9% | 0.00 | 0.00 | 0.01 | -1.618 [-1.733, -1.509] | 0.0120 |
| random | 2.699 | 4.3% | 10.9% | 0.74 | 0.54 | 0.10 | -0.457 [-0.519, -0.399] | 0.0120 |
| lowest confidence | 2.423 | 4.1% | 8.7% | 0.74 | 0.50 | 0.08 | -0.181 [-0.211, -0.152] | 0.0120 |
| entropy | 2.394 | 3.5% | 9.6% | 0.74 | 0.54 | 0.61 | -0.152 [-0.180, -0.126] | 0.0120 |
| greedy VOI | 2.242 | 3.8% | 9.0% | 0.58 | 0.44 | 0.69 | - | - |
| exhaustive VOI | 2.242 | 3.8% | 9.0% | 0.58 | 0.44 | 0.74 | +0.000 [+0.000, +0.000] | 1.0000 |

## Error cost 20, up to 3 questions

| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | Greedy VOI minus this [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| no verification | 3.860 | 9.8% | 18.9% | 0.00 | 0.00 | 0.01 | -1.739 [-1.853, -1.630] | 0.0120 |
| random | 2.337 | 2.5% | 8.1% | 1.01 | 0.72 | 0.14 | -0.215 [-0.257, -0.177] | 0.0120 |
| lowest confidence | 2.325 | 2.5% | 8.2% | 1.00 | 0.68 | 0.13 | -0.204 [-0.240, -0.169] | 0.0120 |
| entropy | 2.283 | 2.5% | 8.1% | 0.96 | 0.68 | 0.78 | -0.162 [-0.197, -0.128] | 0.0120 |
| greedy VOI | 2.121 | 2.8% | 8.9% | 0.66 | 0.51 | 0.80 | - | - |
| exhaustive VOI | 2.067 | 2.9% | 8.0% | 0.70 | 0.54 | 3.04 | +0.055 [+0.038, +0.071] | 0.0120 |
