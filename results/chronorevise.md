# ChronoRevise-Bench (5 seeds, 60 users each)

## Weibull shape 1.0 (memoryless change)

| System | T1 Brier | T1 AUROC | T1 stale asserted | T2 current accuracy | T2 confidently wrong | T3 derived Brier | T3 collateral damage | T4 leakage, sole support | T4 leakage, shared support |
|---|---|---|---|---|---|---|---|---|---|
| supersession | 0.223 | 0.500 | 0.223 | 0.788 | 0.212 | 0.239 | 0.000 | 1.000 | 1.000 |
| supersession + binary cascade | 0.223 | 0.500 | 0.223 | 0.788 | 0.212 | 0.114 | 0.110 | 0.000 | 1.000 |
| supersession + learned expiry | 0.145 | 0.774 | 0.203 | 0.788 | 0.193 | 0.129 | 0.113 | 0.000 | 1.000 |
| SJR (learned rates) | 0.088 | 0.902 | 0.075 | 0.864 | 0.108 | 0.042 | 0.021 | 0.000 | 0.000 |
| SJR (age-dependent law) | 0.087 | 0.907 | 0.076 | 0.864 | 0.104 | 0.042 | 0.024 | 0.000 | 0.000 |

## Weibull shape 0.5 (age-dependent change, as in real data)

| System | T1 Brier | T1 AUROC | T1 stale asserted | T2 current accuracy | T2 confidently wrong | T3 derived Brier | T3 collateral damage | T4 leakage, sole support | T4 leakage, shared support |
|---|---|---|---|---|---|---|---|---|---|
| supersession | 0.180 | 0.500 | 0.180 | 0.819 | 0.181 | 0.143 | 0.000 | 1.000 | 1.000 |
| supersession + binary cascade | 0.180 | 0.500 | 0.180 | 0.819 | 0.181 | 0.115 | 0.109 | 0.000 | 1.000 |
| supersession + learned expiry | 0.129 | 0.764 | 0.173 | 0.819 | 0.175 | 0.129 | 0.113 | 0.000 | 1.000 |
| SJR (learned rates) | 0.051 | 0.948 | 0.039 | 0.924 | 0.068 | 0.034 | 0.014 | 0.000 | 0.000 |
| SJR (age-dependent law) | 0.053 | 0.942 | 0.036 | 0.915 | 0.078 | 0.035 | 0.009 | 0.000 | 0.000 |
