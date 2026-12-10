# Real-world validity durations

Retrieved 2026-12-10.

## Duration laws (right-censored maximum likelihood)

| Source | Slots | Changes | KM median (d) | Exp. half-life (d) | Weibull shape | AIC gain of Weibull |
|---|---|---|---|---|---|---|
| wikidata: head_coach_of_football_club | 1000 | 7855 | 316 | 476 | 0.63 | 3661 |
| wikidata: chief_executive_of_company | 958 | 670 | 5946 | 5852 | 0.75 | 87 |
| wikidata: head_of_government_of_city | 488 | 875 | 2899 | 2670 | 0.92 | 7 |
| pypi: latest version | 30 | 6561 | 3 | 16 | 0.52 | 7439 |
| npm: latest version | 20 | 6171 | 3 | 10 | 0.53 | 6859 |
| repository: dependency constraint | 332 | 1815 | 146 | 369 | 0.48 | 2141 |
| repository: test command | 3 | 35 | 139 | 271 | 0.49 | 34 |

## Held-out prediction that a confirmed value still holds (Brier ↓ / AUROC ↑)

| Predictor | wikidata: head_coach_of_football_club | wikidata: chief_executive_of_company | wikidata: head_of_government_of_city | pypi: latest version | npm: latest version | repository: dependency constraint |
|---|---|---|---|---|---|---|
| supersession (confidence 1) | 0.173 / 0.500 | 0.106 / 0.500 | 0.119 / 0.500 | 0.298 / 0.500 | 0.327 / 0.500 | 0.163 / 0.500 |
| best single confidence (evidence-triggered) | 0.143 / 0.500 | 0.095 / 0.500 | 0.105 / 0.500 | 0.210 / 0.500 | 0.221 / 0.500 | 0.136 / 0.500 |
| exponential, rate from whole durations | 0.100 / 0.891 | 0.043 / 0.955 | 0.057 / 0.941 | 0.199 / 0.800 | 0.227 / 0.756 | 0.106 / 0.884 |
| exponential, rate from remaining lifetimes | 0.105 / 0.891 | 0.048 / 0.955 | 0.057 / 0.941 | 0.177 / 0.800 | 0.218 / 0.756 | 0.092 / 0.884 |
| Weibull on remaining lifetimes | 0.095 / 0.891 | 0.049 / 0.955 | 0.057 / 0.941 | 0.162 / 0.800 | 0.184 / 0.756 | 0.090 / 0.884 |
| Kaplan-Meier on remaining lifetimes | 0.094 / 0.891 | 0.050 / 0.955 | 0.057 / 0.941 | 0.161 / 0.800 | 0.184 / 0.756 | 0.090 / 0.884 |
| SJR phase-type filter, 3 phases | 0.094 / 0.891 | 0.050 / 0.955 | 0.057 / 0.941 | 0.161 / 0.800 | 0.184 / 0.756 | 0.090 / 0.884 |
