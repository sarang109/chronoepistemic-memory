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

## Slots held out: did the confirmed value stay unchanged? (Brier ↓ / AUROC ↑)

Brier is averaged over the horizons, AUROC pooled over them.

| Predictor | wikidata: head_coach_of_football_club | wikidata: chief_executive_of_company | wikidata: head_of_government_of_city | pypi: latest version | npm: latest version | repository: dependency constraint |
|---|---|---|---|---|---|---|
| supersession (confidence 1) | 0.175 / 0.500 | 0.026 / 0.500 | 0.065 / 0.500 | 0.548 / 0.500 | 0.580 / 0.500 | 0.164 / 0.500 |
| best single confidence (evidence-triggered) | 0.144 / 0.500 | 0.026 / 0.500 | 0.061 / 0.500 | 0.248 / 0.500 | 0.245 / 0.500 | 0.137 / 0.500 |
| exponential, rate from whole durations | 0.110 / 0.876 | 0.024 / 0.865 | 0.052 / 0.875 | 0.147 / 0.901 | 0.171 / 0.876 | 0.127 / 0.868 |
| exponential, rate from remaining lifetimes | 0.111 / 0.876 | 0.024 / 0.865 | 0.052 / 0.875 | 0.132 / 0.901 | 0.158 / 0.876 | 0.101 / 0.868 |
| Weibull on remaining lifetimes | 0.102 / 0.876 | 0.024 / 0.865 | 0.052 / 0.875 | 0.121 / 0.901 | 0.139 / 0.876 | 0.099 / 0.868 |
| Kaplan-Meier on remaining lifetimes | 0.101 / 0.876 | 0.024 / 0.865 | 0.052 / 0.875 | 0.121 / 0.901 | 0.138 / 0.876 | 0.099 / 0.868 |
| SJR phase-type filter, 3 phases | 0.101 / 0.876 | 0.024 / 0.865 | 0.052 / 0.875 | 0.121 / 0.901 | 0.138 / 0.876 | 0.099 / 0.868 |

The same predictions scored on "is the value the same" (Brier):

| Predictor | wikidata: head_coach_of_football_club | wikidata: chief_executive_of_company | wikidata: head_of_government_of_city | pypi: latest version | npm: latest version | repository: dependency constraint |
|---|---|---|---|---|---|---|
| supersession (confidence 1) | 0.167 | 0.026 | 0.065 | 0.548 | 0.580 | 0.160 |
| best single confidence (evidence-triggered) | 0.139 | 0.026 | 0.060 | 0.248 | 0.245 | 0.135 |
| exponential, rate from whole durations | 0.114 | 0.024 | 0.052 | 0.147 | 0.171 | 0.128 |
| exponential, rate from remaining lifetimes | 0.109 | 0.024 | 0.052 | 0.132 | 0.158 | 0.100 |
| Weibull on remaining lifetimes | 0.101 | 0.024 | 0.052 | 0.121 | 0.139 | 0.098 |
| Kaplan-Meier on remaining lifetimes | 0.101 | 0.024 | 0.052 | 0.121 | 0.138 | 0.099 |
| SJR phase-type filter, 3 phases | 0.101 | 0.024 | 0.052 | 0.121 | 0.138 | 0.099 |

### Queries per horizon (slots held out, mean over samplings)

| Source | Horizon (d) | Scored | Excluded: not watched long enough | Unchanged | Changed and back |
|---|---|---|---|---|---|
| wikidata: head_coach_of_football_club | 1 | 7863 | 1 | 99.9% | 0.0% |
| wikidata: head_coach_of_football_club | 7 | 7853 | 11 | 99.0% | 0.0% |
| wikidata: head_coach_of_football_club | 30 | 7822 | 43 | 96.4% | 0.0% |
| wikidata: head_coach_of_football_club | 90 | 7735 | 129 | 89.8% | 0.1% |
| wikidata: head_coach_of_football_club | 365 | 7331 | 533 | 67.2% | 0.9% |
| wikidata: head_coach_of_football_club | 1095 | 6294 | 1570 | 42.8% | 4.0% |
| wikidata: chief_executive_of_company | 1 | 1461 | 1 | 100.0% | 0.0% |
| wikidata: chief_executive_of_company | 7 | 1460 | 2 | 99.9% | 0.0% |
| wikidata: chief_executive_of_company | 30 | 1455 | 7 | 99.7% | 0.0% |
| wikidata: chief_executive_of_company | 90 | 1442 | 20 | 99.2% | 0.0% |
| wikidata: chief_executive_of_company | 365 | 1379 | 82 | 96.3% | 0.0% |
| wikidata: chief_executive_of_company | 1095 | 1211 | 251 | 89.0% | 0.1% |
| wikidata: head_of_government_of_city | 1 | 1220 | 0 | 100.0% | 0.0% |
| wikidata: head_of_government_of_city | 7 | 1218 | 2 | 99.9% | 0.0% |
| wikidata: head_of_government_of_city | 30 | 1215 | 5 | 99.3% | 0.0% |
| wikidata: head_of_government_of_city | 90 | 1206 | 14 | 97.6% | 0.0% |
| wikidata: head_of_government_of_city | 365 | 1158 | 62 | 90.6% | 0.0% |
| wikidata: head_of_government_of_city | 1095 | 1028 | 192 | 73.8% | 0.1% |
| pypi: latest version | 1 | 6387 | 1 | 95.3% | 0.0% |
| pypi: latest version | 7 | 6376 | 11 | 82.4% | 0.0% |
| pypi: latest version | 30 | 6348 | 40 | 56.9% | 0.0% |
| pypi: latest version | 90 | 6262 | 126 | 27.7% | 0.0% |
| pypi: latest version | 365 | 5894 | 494 | 6.8% | 0.0% |
| pypi: latest version | 1095 | 4874 | 1513 | 1.8% | 0.0% |
| npm: latest version | 1 | 5890 | 2 | 93.9% | 0.0% |
| npm: latest version | 7 | 5881 | 10 | 72.8% | 0.0% |
| npm: latest version | 30 | 5851 | 41 | 46.3% | 0.0% |
| npm: latest version | 90 | 5778 | 113 | 27.1% | 0.0% |
| npm: latest version | 365 | 5434 | 457 | 9.4% | 0.0% |
| npm: latest version | 1095 | 4507 | 1384 | 2.6% | 0.0% |
| repository: dependency constraint | 1 | 1792 | 0 | 99.8% | 0.0% |
| repository: dependency constraint | 7 | 1788 | 4 | 98.9% | 0.0% |
| repository: dependency constraint | 30 | 1770 | 22 | 96.0% | 0.1% |
| repository: dependency constraint | 90 | 1732 | 60 | 90.0% | 0.2% |
| repository: dependency constraint | 365 | 1555 | 237 | 71.1% | 0.7% |
| repository: dependency constraint | 1095 | 1137 | 655 | 45.9% | 1.0% |

## Later time held out: did the confirmed value stay unchanged? (Brier ↓ / AUROC ↑)

Brier is averaged over the horizons, AUROC pooled over them.

| Predictor | wikidata: head_coach_of_football_club | wikidata: chief_executive_of_company | wikidata: head_of_government_of_city | pypi: latest version | npm: latest version | repository: dependency constraint |
|---|---|---|---|---|---|---|
| supersession (confidence 1) | 0.211 / 0.500 | 0.023 / 0.500 | 0.045 / 0.500 | 0.579 / 0.500 | 0.586 / 0.500 | 0.165 / 0.500 |
| best single confidence (evidence-triggered) | 0.168 / 0.500 | 0.022 / 0.500 | 0.043 / 0.500 | 0.246 / 0.500 | 0.243 / 0.500 | 0.138 / 0.500 |
| exponential, rate from whole durations | 0.108 / 0.879 | 0.021 / 0.867 | 0.040 / 0.879 | 0.125 / 0.887 | 0.160 / 0.858 | 0.122 / 0.871 |
| exponential, rate from remaining lifetimes | 0.135 / 0.879 | 0.021 / 0.867 | 0.040 / 0.879 | 0.139 / 0.887 | 0.148 / 0.858 | 0.091 / 0.871 |
| Weibull on remaining lifetimes | 0.114 / 0.879 | 0.021 / 0.867 | 0.040 / 0.879 | 0.118 / 0.887 | 0.129 / 0.858 | 0.092 / 0.871 |
| Kaplan-Meier on remaining lifetimes | 0.110 / 0.879 | 0.021 / 0.867 | 0.040 / 0.879 | 0.117 / 0.887 | 0.128 / 0.858 | 0.092 / 0.871 |
| SJR phase-type filter, 3 phases | 0.110 / 0.879 | 0.021 / 0.867 | 0.040 / 0.879 | 0.117 / 0.887 | 0.128 / 0.858 | 0.092 / 0.871 |

The same predictions scored on "is the value the same" (Brier):

| Predictor | wikidata: head_coach_of_football_club | wikidata: chief_executive_of_company | wikidata: head_of_government_of_city | pypi: latest version | npm: latest version | repository: dependency constraint |
|---|---|---|---|---|---|---|
| supersession (confidence 1) | 0.205 | 0.022 | 0.045 | 0.579 | 0.586 | 0.165 |
| best single confidence (evidence-triggered) | 0.164 | 0.022 | 0.043 | 0.246 | 0.243 | 0.138 |
| exponential, rate from whole durations | 0.110 | 0.021 | 0.040 | 0.125 | 0.160 | 0.122 |
| exponential, rate from remaining lifetimes | 0.133 | 0.021 | 0.040 | 0.139 | 0.148 | 0.091 |
| Weibull on remaining lifetimes | 0.113 | 0.021 | 0.040 | 0.118 | 0.129 | 0.092 |
| Kaplan-Meier on remaining lifetimes | 0.110 | 0.021 | 0.040 | 0.117 | 0.128 | 0.092 |
| SJR phase-type filter, 3 phases | 0.110 | 0.021 | 0.040 | 0.117 | 0.128 | 0.092 |

### Queries per horizon (later time held out, mean over samplings)

| Source | Horizon (d) | Scored | Excluded: not watched long enough | Unchanged | Changed and back |
|---|---|---|---|---|---|
| wikidata: head_coach_of_football_club | 1 | 12460 | 8 | 99.8% | 0.0% |
| wikidata: head_coach_of_football_club | 7 | 12416 | 52 | 98.7% | 0.0% |
| wikidata: head_coach_of_football_club | 30 | 12248 | 220 | 95.0% | 0.0% |
| wikidata: head_coach_of_football_club | 90 | 11798 | 670 | 86.7% | 0.0% |
| wikidata: head_coach_of_football_club | 365 | 9690 | 2778 | 60.0% | 0.9% |
| wikidata: head_coach_of_football_club | 1095 | 4283 | 8185 | 33.1% | 2.7% |
| wikidata: chief_executive_of_company | 1 | 3400 | 2 | 100.0% | 0.0% |
| wikidata: chief_executive_of_company | 7 | 3384 | 18 | 99.9% | 0.0% |
| wikidata: chief_executive_of_company | 30 | 3346 | 56 | 99.7% | 0.0% |
| wikidata: chief_executive_of_company | 90 | 3234 | 168 | 99.2% | 0.0% |
| wikidata: chief_executive_of_company | 365 | 2704 | 698 | 96.8% | 0.0% |
| wikidata: chief_executive_of_company | 1095 | 1331 | 2071 | 90.9% | 0.2% |
| wikidata: head_of_government_of_city | 1 | 2017 | 2 | 100.0% | 0.0% |
| wikidata: head_of_government_of_city | 7 | 2010 | 9 | 99.9% | 0.0% |
| wikidata: head_of_government_of_city | 30 | 1986 | 33 | 99.5% | 0.0% |
| wikidata: head_of_government_of_city | 90 | 1927 | 92 | 98.4% | 0.0% |
| wikidata: head_of_government_of_city | 365 | 1652 | 367 | 93.6% | 0.0% |
| wikidata: head_of_government_of_city | 1095 | 962 | 1057 | 81.6% | 0.0% |
| pypi: latest version | 1 | 7926 | 6 | 94.8% | 0.0% |
| pypi: latest version | 7 | 7897 | 35 | 79.7% | 0.0% |
| pypi: latest version | 30 | 7769 | 163 | 50.8% | 0.0% |
| pypi: latest version | 90 | 7445 | 487 | 22.4% | 0.0% |
| pypi: latest version | 365 | 5989 | 1943 | 4.9% | 0.0% |
| pypi: latest version | 1095 | 2267 | 5665 | 0.0% | 0.0% |
| npm: latest version | 1 | 5391 | 3 | 94.5% | 0.0% |
| npm: latest version | 7 | 5368 | 26 | 74.1% | 0.0% |
| npm: latest version | 30 | 5275 | 119 | 45.0% | 0.0% |
| npm: latest version | 90 | 5038 | 356 | 24.8% | 0.0% |
| npm: latest version | 365 | 3956 | 1438 | 9.7% | 0.0% |
| npm: latest version | 1095 | 1019 | 4375 | 0.0% | 0.0% |
| repository: dependency constraint | 1 | 1885 | 2 | 99.9% | 0.0% |
| repository: dependency constraint | 7 | 1872 | 15 | 99.3% | 0.0% |
| repository: dependency constraint | 30 | 1820 | 67 | 96.9% | 0.0% |
| repository: dependency constraint | 90 | 1689 | 198 | 92.5% | 0.0% |
| repository: dependency constraint | 365 | 1107 | 780 | 73.0% | 0.1% |
| repository: dependency constraint | 1095 | 192 | 1695 | 39.2% | 0.0% |

Time split days: wikidata: head_coach_of_football_club 2022-04-17; wikidata: chief_executive_of_company 2021-11-22; wikidata: head_of_government_of_city 2020-09-05; pypi: latest version 2022-09-27; npm: latest version 2023-03-31; repository: dependency constraint 2023-05-25.
