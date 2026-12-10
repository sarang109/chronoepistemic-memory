# Pilot results (synthetic controlled world)

### Condition: noise = `random`  (5 seeds, 150 entities, 41076 reports, 3899 derived memories per seed; 22s)

| System | Slot acc ↑ | Slot Brier ↓ | Slot ECE ↓ | AUROC(conf→correct) ↑ | Decision cost ↓ | Silent-stale flagged ↑ | Fresh false-flag ↓ |
|---|---|---|---|---|---|---|---|
| Supersession (last-write-wins) | 0.751 ± 0.009 | 0.249 ± 0.009 | 0.249 ± 0.009 | 0.500 ± 0.000 | 2.495 ± 0.093 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Supersession + binary cascade | 0.751 ± 0.009 | 0.249 ± 0.009 | 0.249 ± 0.009 | 0.500 ± 0.000 | 2.495 ± 0.093 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Recency-decay scoring (heuristic) | 0.680 ± 0.005 | 0.152 ± 0.004 | 0.039 ± 0.006 | 0.830 ± 0.011 | 0.896 ± 0.046 | 0.857 ± 0.026 | 0.603 ± 0.020 |
| Reliability-weighted Bayes, no time (lam=0) | 0.472 ± 0.013 | 0.481 ± 0.012 | 0.486 ± 0.011 | 0.608 ± 0.014 | 4.461 ± 0.112 | 0.171 ± 0.020 | 0.141 ± 0.008 |
| SJR, fixed prior hazard (ablation) | 0.750 ± 0.005 | 0.194 ± 0.004 | 0.108 ± 0.011 | 0.639 ± 0.013 | 1.262 ± 0.032 | 0.596 ± 0.026 | 0.600 ± 0.006 |
| SJR, learned hazard (proposed) | 0.806 ± 0.004 | 0.116 ± 0.003 | 0.023 ± 0.006 | 0.838 ± 0.009 | 0.721 ± 0.029 | 0.830 ± 0.017 | 0.401 ± 0.016 |
| SJR, oracle hazard+reliability (upper bound) | 0.813 ± 0.004 | 0.110 ± 0.002 | 0.010 ± 0.002 | 0.847 ± 0.007 | 0.693 ± 0.023 | 0.854 ± 0.020 | 0.434 ± 0.005 |

| System | Derived acc ↑ | Derived Brier ↓ | Stale derived kept ↓ | Derived AUROC ↑ |
|---|---|---|---|---|
| Supersession (last-write-wins) | 0.080 ± 0.004 | 0.920 ± 0.004 | 0.920 ± 0.004 | 0.500 ± 0.000 |
| Supersession + binary cascade | 0.953 ± 0.008 | 0.047 ± 0.008 | 0.030 ± 0.006 | 0.872 ± 0.011 |
| Recency-decay scoring (heuristic) | 0.948 ± 0.008 | 0.041 ± 0.005 | 0.014 ± 0.004 | 0.943 ± 0.014 |
| Reliability-weighted Bayes, no time (lam=0) | 0.832 ± 0.010 | 0.156 ± 0.011 | 0.121 ± 0.006 | 0.705 ± 0.028 |
| SJR, fixed prior hazard (ablation) | 0.948 ± 0.006 | 0.036 ± 0.005 | 0.028 ± 0.005 | 0.966 ± 0.007 |
| SJR, learned hazard (proposed) | 0.967 ± 0.008 | 0.024 ± 0.005 | 0.018 ± 0.007 | 0.980 ± 0.007 |
| SJR, oracle hazard+reliability (upper bound) | 0.968 ± 0.006 | 0.023 ± 0.004 | 0.017 ± 0.005 | 0.981 ± 0.007 |

| Relation | True λ (/day) | Learned λ (/day) | True half-life (d) | Learned half-life (d) |
|---|---|---|---|---|
| employer | 0.00111 | 0.00099 | 624 | 703 |
| project | 0.01333 | 0.01240 | 52 | 56 |
| location | 0.10000 | 0.09163 | 7 | 8 |
| preference | 0.00067 | 0.00049 | 1040 | 1414 |

Derivative-erasure leakage (fraction of erasures whose dependent derived memories stayed retrievable): without lineage = 1.00; SJR lineage cascade = 0.00 (45 such erasures per seed).

Mean write-path cost (µs per report, pure Python): Supersession (last-write-wins): 0.2, Recency-decay scoring (heuristic): 0.1, Reliability-weighted Bayes, no time (lam=0): 4.6, SJR, fixed prior hazard (ablation): 4.5, SJR, learned hazard (proposed): 4.4, SJR, oracle hazard+reliability (upper bound): 4.3

### Condition: noise = `stale`  (5 seeds, 150 entities, 41080 reports, 3917 derived memories per seed; 21s)

| System | Slot acc ↑ | Slot Brier ↓ | Slot ECE ↓ | AUROC(conf→correct) ↑ | Decision cost ↓ | Silent-stale flagged ↑ | Fresh false-flag ↓ |
|---|---|---|---|---|---|---|---|
| Supersession (last-write-wins) | 0.747 ± 0.008 | 0.253 ± 0.008 | 0.253 ± 0.008 | 0.500 ± 0.000 | 2.531 ± 0.077 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Supersession + binary cascade | 0.747 ± 0.008 | 0.253 ± 0.008 | 0.253 ± 0.008 | 0.500 ± 0.000 | 2.531 ± 0.077 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Recency-decay scoring (heuristic) | 0.667 ± 0.007 | 0.156 ± 0.003 | 0.041 ± 0.002 | 0.827 ± 0.008 | 0.922 ± 0.025 | 0.860 ± 0.009 | 0.604 ± 0.014 |
| Reliability-weighted Bayes, no time (lam=0) | 0.471 ± 0.005 | 0.482 ± 0.003 | 0.484 ± 0.006 | 0.601 ± 0.014 | 4.503 ± 0.021 | 0.169 ± 0.011 | 0.142 ± 0.007 |
| SJR, fixed prior hazard (ablation) | 0.737 ± 0.003 | 0.206 ± 0.003 | 0.122 ± 0.007 | 0.618 ± 0.011 | 1.335 ± 0.035 | 0.604 ± 0.022 | 0.605 ± 0.009 |
| SJR, learned hazard (proposed) | 0.796 ± 0.003 | 0.126 ± 0.002 | 0.037 ± 0.005 | 0.820 ± 0.006 | 0.770 ± 0.024 | 0.830 ± 0.006 | 0.404 ± 0.019 |
| SJR, oracle hazard+reliability (upper bound) | 0.811 ± 0.004 | 0.118 ± 0.003 | 0.019 ± 0.002 | 0.826 ± 0.007 | 0.735 ± 0.019 | 0.858 ± 0.014 | 0.433 ± 0.009 |

| System | Derived acc ↑ | Derived Brier ↓ | Stale derived kept ↓ | Derived AUROC ↑ |
|---|---|---|---|---|
| Supersession (last-write-wins) | 0.079 ± 0.013 | 0.921 ± 0.013 | 0.921 ± 0.013 | 0.500 ± 0.000 |
| Supersession + binary cascade | 0.948 ± 0.006 | 0.052 ± 0.006 | 0.033 ± 0.005 | 0.862 ± 0.018 |
| Recency-decay scoring (heuristic) | 0.949 ± 0.008 | 0.040 ± 0.004 | 0.015 ± 0.003 | 0.948 ± 0.006 |
| Reliability-weighted Bayes, no time (lam=0) | 0.840 ± 0.002 | 0.149 ± 0.002 | 0.118 ± 0.010 | 0.722 ± 0.029 |
| SJR, fixed prior hazard (ablation) | 0.945 ± 0.005 | 0.039 ± 0.002 | 0.032 ± 0.003 | 0.961 ± 0.007 |
| SJR, learned hazard (proposed) | 0.964 ± 0.003 | 0.026 ± 0.002 | 0.023 ± 0.003 | 0.979 ± 0.006 |
| SJR, oracle hazard+reliability (upper bound) | 0.966 ± 0.002 | 0.024 ± 0.002 | 0.020 ± 0.003 | 0.980 ± 0.006 |

| Relation | True λ (/day) | Learned λ (/day) | True half-life (d) | Learned half-life (d) |
|---|---|---|---|---|
| employer | 0.00111 | 0.00093 | 624 | 744 |
| project | 0.01333 | 0.01226 | 52 | 57 |
| location | 0.10000 | 0.08604 | 7 | 8 |
| preference | 0.00067 | 0.00046 | 1040 | 1504 |

Derivative-erasure leakage (fraction of erasures whose dependent derived memories stayed retrievable): without lineage = 1.00; SJR lineage cascade = 0.00 (46 such erasures per seed).

Mean write-path cost (µs per report, pure Python): Supersession (last-write-wins): 0.1, Recency-decay scoring (heuristic): 0.1, Reliability-weighted Bayes, no time (lam=0): 4.5, SJR, fixed prior hazard (ablation): 4.3, SJR, learned hazard (proposed): 4.2, SJR, oracle hazard+reliability (upper bound): 4.1
