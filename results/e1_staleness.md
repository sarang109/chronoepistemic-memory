# E1: is a confirmed fact still true?

Model: `gpt-6-luna`; stronger model: `gpt-6.1-terra`. Entity names withheld, so a model gives one answer per horizon. Queries are scored at fixed horizons (at most 300 per horizon) where the slot was watched that long.

## Slots held out

| Source | Predictor | n | Brier ↓ | AUROC ↑ | ECE ↓ | Brier minus SJR [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|
| wikidata: head_coach_of_football_club | SJR fitted law | 1800 | 0.101 | 0.875 | 0.008 | - | - |
| wikidata: head_coach_of_football_club | Kaplan-Meier | 1800 | 0.101 | 0.875 | 0.008 | -0.000 [-0.000, +0.000] | 1.0000 |
| wikidata: head_coach_of_football_club | constant confidence | 1800 | 0.149 | 0.500 | 0.002 | +0.048 [+0.037, +0.059] | 0.0060 |
| wikidata: head_coach_of_football_club | model, zero-shot | 1800 | 0.111 | 0.875 | 0.067 | +0.010 [+0.003, +0.017] | 0.1440 |
| wikidata: head_coach_of_football_club | model, told the half-life | 1800 | 0.102 | 0.875 | 0.022 | +0.001 [-0.001, +0.002] | 1.0000 |
| wikidata: head_coach_of_football_club | stronger model, zero-shot | 1800 | 0.107 | 0.875 | 0.041 | +0.006 [+0.000, +0.011] | 0.6731 |
| wikidata: chief_executive_of_company | SJR fitted law | 1800 | 0.028 | 0.824 | 0.006 | - | - |
| wikidata: chief_executive_of_company | Kaplan-Meier | 1800 | 0.028 | 0.824 | 0.007 | +0.000 [-0.000, +0.000] | 0.8669 |
| wikidata: chief_executive_of_company | constant confidence | 1800 | 0.030 | 0.500 | 0.005 | +0.001 [+0.000, +0.003] | 0.3268 |
| wikidata: chief_executive_of_company | model, zero-shot | 1800 | 0.044 | 0.820 | 0.064 | +0.016 [+0.011, +0.020] | 0.0060 |
| wikidata: chief_executive_of_company | model, told the half-life | 1800 | 0.029 | 0.824 | 0.014 | +0.000 [-0.000, +0.001] | 1.0000 |
| wikidata: chief_executive_of_company | stronger model, zero-shot | 1800 | 0.036 | 0.824 | 0.050 | +0.007 [+0.004, +0.011] | 0.0060 |
| wikidata: head_of_government_of_city | SJR fitted law | 1800 | 0.056 | 0.854 | 0.006 | - | - |
| wikidata: head_of_government_of_city | Kaplan-Meier | 1800 | 0.056 | 0.854 | 0.006 | -0.000 [-0.000, +0.000] | 1.0000 |
| wikidata: head_of_government_of_city | constant confidence | 1800 | 0.064 | 0.500 | 0.006 | +0.008 [+0.004, +0.013] | 0.0060 |
| wikidata: head_of_government_of_city | model, zero-shot | 1800 | 0.065 | 0.854 | 0.063 | +0.009 [+0.004, +0.015] | 0.0210 |
| wikidata: head_of_government_of_city | model, told the half-life | 1800 | 0.056 | 0.854 | 0.006 | +0.000 [-0.000, +0.000] | 1.0000 |
| wikidata: head_of_government_of_city | stronger model, zero-shot | 1800 | 0.058 | 0.854 | 0.025 | +0.003 [-0.000, +0.005] | 0.8951 |
| pypi: latest version | SJR fitted law | 1800 | 0.115 | 0.914 | 0.026 | - | - |
| pypi: latest version | Kaplan-Meier | 1800 | 0.115 | 0.914 | 0.029 | +0.000 [-0.000, +0.001] | 1.0000 |
| pypi: latest version | constant confidence | 1800 | 0.250 | 0.500 | 0.027 | +0.135 [+0.112, +0.156] | 0.0060 |
| pypi: latest version | model, zero-shot | 1800 | 0.114 | 0.910 | 0.010 | -0.000 [-0.006, +0.005] | 1.0000 |
| pypi: latest version | model, told the half-life | 1800 | 0.277 | 0.610 | 0.207 | +0.162 [+0.139, +0.186] | 0.0060 |
| pypi: latest version | stronger model, zero-shot | 1800 | 0.115 | 0.914 | 0.023 | -0.000 [-0.004, +0.005] | 1.0000 |
| npm: latest version | SJR fitted law | 1800 | 0.132 | 0.892 | 0.075 | - | - |
| npm: latest version | Kaplan-Meier | 1800 | 0.131 | 0.892 | 0.075 | -0.000 [-0.000, +0.000] | 1.0000 |
| npm: latest version | constant confidence | 1800 | 0.236 | 0.500 | 0.075 | +0.105 [+0.080, +0.127] | 0.0060 |
| npm: latest version | model, zero-shot | 1800 | 0.146 | 0.892 | 0.123 | +0.014 [-0.001, +0.029] | 0.8903 |
| npm: latest version | model, told the half-life | 1800 | 0.136 | 0.892 | 0.091 | +0.005 [-0.000, +0.010] | 0.8223 |
| npm: latest version | stronger model, zero-shot | 1800 | 0.142 | 0.889 | 0.110 | +0.010 [-0.001, +0.022] | 0.8903 |
| repository: dependency constraint | SJR fitted law | 1800 | 0.094 | 0.872 | 0.012 | - | - |
| repository: dependency constraint | Kaplan-Meier | 1800 | 0.094 | 0.872 | 0.014 | +0.000 [-0.000, +0.000] | 1.0000 |
| repository: dependency constraint | constant confidence | 1800 | 0.132 | 0.500 | 0.014 | +0.038 [+0.024, +0.051] | 0.0060 |
| repository: dependency constraint | model, zero-shot | 1800 | 0.100 | 0.872 | 0.058 | +0.006 [+0.001, +0.012] | 0.5975 |
| repository: dependency constraint | model, told the half-life | 1800 | 0.095 | 0.872 | 0.016 | +0.000 [-0.001, +0.002] | 1.0000 |
| repository: dependency constraint | stronger model, zero-shot | 1800 | 0.118 | 0.872 | 0.102 | +0.023 [+0.013, +0.034] | 0.0060 |

Queries left out because the slot was not watched long enough, by horizon in days: wikidata: head_coach_of_football_club: 1 d 1, 7 d 12, 30 d 41, 90 d 133, 365 d 536, 1095 d 1570; wikidata: chief_executive_of_company: 1 d 1, 7 d 2, 30 d 9, 90 d 20, 365 d 87, 1095 d 260; wikidata: head_of_government_of_city: 1 d 0, 7 d 0, 30 d 3, 90 d 19, 365 d 68, 1095 d 198; pypi: latest version: 1 d 1, 7 d 11, 30 d 35, 90 d 79, 365 d 276, 1095 d 833; npm: latest version: 1 d 4, 7 d 12, 30 d 52, 90 d 139, 365 d 641, 1095 d 1963; repository: dependency constraint: 1 d 0, 7 d 1, 30 d 14, 90 d 48, 365 d 232, 1095 d 608.

## Later time held out

| Source | Predictor | n | Brier ↓ | AUROC ↑ | ECE ↓ | Brier minus SJR [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|
| wikidata: head_coach_of_football_club | SJR fitted law | 1800 | 0.105 | 0.879 | 0.028 | - | - |
| wikidata: head_coach_of_football_club | Kaplan-Meier | 1800 | 0.105 | 0.879 | 0.026 | -0.000 [-0.000, -0.000] | 0.0204 |
| wikidata: head_coach_of_football_club | constant confidence | 1800 | 0.158 | 0.500 | 0.026 | +0.052 [+0.043, +0.062] | 0.0060 |
| wikidata: head_coach_of_football_club | model, zero-shot | 1800 | 0.110 | 0.879 | 0.054 | +0.004 [-0.002, +0.011] | 1.0000 |
| wikidata: head_coach_of_football_club | model, told the half-life | 1800 | 0.107 | 0.879 | 0.037 | +0.001 [+0.000, +0.003] | 0.1680 |
| wikidata: head_coach_of_football_club | stronger model, zero-shot | 1800 | 0.107 | 0.879 | 0.029 | +0.002 [-0.003, +0.008] | 1.0000 |
| wikidata: chief_executive_of_company | SJR fitted law | 1800 | 0.025 | 0.834 | 0.003 | - | - |
| wikidata: chief_executive_of_company | Kaplan-Meier | 1800 | 0.025 | 0.834 | 0.004 | +0.000 [-0.000, +0.000] | 1.0000 |
| wikidata: chief_executive_of_company | constant confidence | 1800 | 0.026 | 0.500 | 0.002 | +0.001 [+0.000, +0.002] | 0.2376 |
| wikidata: chief_executive_of_company | model, zero-shot | 1800 | 0.041 | 0.830 | 0.068 | +0.016 [+0.012, +0.020] | 0.0060 |
| wikidata: chief_executive_of_company | model, told the half-life | 1800 | 0.025 | 0.834 | 0.008 | +0.000 [-0.000, +0.001] | 1.0000 |
| wikidata: chief_executive_of_company | stronger model, zero-shot | 1800 | 0.033 | 0.834 | 0.053 | +0.008 [+0.005, +0.011] | 0.0060 |
| wikidata: head_of_government_of_city | SJR fitted law | 1800 | 0.034 | 0.890 | 0.034 | - | - |
| wikidata: head_of_government_of_city | Kaplan-Meier | 1800 | 0.033 | 0.890 | 0.032 | -0.000 [-0.001, -0.000] | 0.0480 |
| wikidata: head_of_government_of_city | constant confidence | 1800 | 0.036 | 0.500 | 0.032 | +0.002 [-0.001, +0.006] | 1.0000 |
| wikidata: head_of_government_of_city | model, zero-shot | 1800 | 0.052 | 0.890 | 0.096 | +0.018 [+0.014, +0.022] | 0.0060 |
| wikidata: head_of_government_of_city | model, told the half-life | 1800 | 0.034 | 0.890 | 0.034 | +0.000 [+0.000, +0.000] | 0.0060 |
| wikidata: head_of_government_of_city | stronger model, zero-shot | 1800 | 0.040 | 0.890 | 0.058 | +0.006 [+0.004, +0.008] | 0.0060 |
| pypi: latest version | SJR fitted law | 1800 | 0.122 | 0.908 | 0.050 | - | - |
| pypi: latest version | Kaplan-Meier | 1800 | 0.122 | 0.908 | 0.047 | -0.000 [-0.001, +0.000] | 1.0000 |
| pypi: latest version | constant confidence | 1800 | 0.246 | 0.500 | 0.047 | +0.124 [+0.104, +0.140] | 0.0060 |
| pypi: latest version | model, zero-shot | 1800 | 0.125 | 0.905 | 0.056 | +0.002 [+0.001, +0.004] | 0.0480 |
| pypi: latest version | model, told the half-life | 1800 | 0.291 | 0.618 | 0.227 | +0.169 [+0.152, +0.186] | 0.0060 |
| pypi: latest version | stronger model, zero-shot | 1800 | 0.124 | 0.908 | 0.064 | +0.002 [+0.001, +0.003] | 0.0480 |
| npm: latest version | SJR fitted law | 1800 | 0.130 | 0.889 | 0.018 | - | - |
| npm: latest version | Kaplan-Meier | 1800 | 0.130 | 0.889 | 0.019 | +0.000 [-0.000, +0.000] | 1.0000 |
| npm: latest version | constant confidence | 1800 | 0.241 | 0.500 | 0.008 | +0.111 [+0.096, +0.127] | 0.0060 |
| npm: latest version | model, zero-shot | 1800 | 0.141 | 0.889 | 0.079 | +0.011 [-0.004, +0.025] | 1.0000 |
| npm: latest version | model, told the half-life | 1800 | 0.304 | 0.610 | 0.235 | +0.175 [+0.160, +0.190] | 0.0060 |
| npm: latest version | stronger model, zero-shot | 1800 | 0.138 | 0.884 | 0.066 | +0.008 [-0.005, +0.020] | 1.0000 |
| repository: dependency constraint | SJR fitted law | 1676 | 0.080 | 0.871 | 0.034 | - | - |
| repository: dependency constraint | Kaplan-Meier | 1676 | 0.081 | 0.871 | 0.035 | +0.000 [+0.000, +0.000] | 0.0448 |
| repository: dependency constraint | constant confidence | 1676 | 0.112 | 0.500 | 0.064 | +0.031 [+0.021, +0.043] | 0.0060 |
| repository: dependency constraint | model, zero-shot | 1676 | 0.082 | 0.871 | 0.056 | +0.002 [-0.001, +0.004] | 1.0000 |
| repository: dependency constraint | model, told the half-life | 1676 | 0.078 | 0.871 | 0.013 | -0.002 [-0.004, -0.001] | 0.0180 |
| repository: dependency constraint | stronger model, zero-shot | 1676 | 0.107 | 0.871 | 0.106 | +0.027 [+0.019, +0.035] | 0.0060 |

Queries left out because the slot was not watched long enough, by horizon in days: wikidata: head_coach_of_football_club: 1 d 5, 7 d 56, 30 d 232, 90 d 701, 365 d 2762, 1095 d 8182; wikidata: chief_executive_of_company: 1 d 0, 7 d 10, 30 d 59, 90 d 163, 365 d 722, 1095 d 2085; wikidata: head_of_government_of_city: 1 d 2, 7 d 9, 30 d 35, 90 d 90, 365 d 388, 1095 d 1092; pypi: latest version: 1 d 3, 7 d 30, 30 d 142, 90 d 445, 365 d 1866, 1095 d 5633; npm: latest version: 1 d 2, 7 d 24, 30 d 116, 90 d 359, 365 d 1476, 1095 d 4390; repository: dependency constraint: 1 d 1, 7 d 17, 30 d 73, 90 d 192, 365 d 810, 1095 d 1711.
