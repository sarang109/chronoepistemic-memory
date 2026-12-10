# E1: is a confirmed fact still true?

Model: `gpt-6-luna`; stronger model: `gpt-6.1-terra`. Held-out slots; entity names withheld.

| Source | Predictor | n | Brier ↓ | AUROC ↑ | ECE ↓ | Brier minus SJR [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|
| wikidata: head_coach_of_football_club | SJR fitted law | 600 | 0.095 | 0.895 | 0.020 | - | - |
| wikidata: head_coach_of_football_club | constant confidence | 600 | 0.139 | 0.500 | 0.013 | +0.044 [+0.028, +0.062] | 0.0048 |
| wikidata: head_coach_of_football_club | model, zero-shot | 600 | 0.112 | 0.890 | 0.087 | +0.017 [+0.006, +0.028] | 0.0360 |
| wikidata: head_coach_of_football_club | model, told the half-life | 600 | 0.098 | 0.895 | 0.036 | +0.003 [-0.000, +0.006] | 0.9635 |
| wikidata: head_coach_of_football_club | stronger model, zero-shot | 600 | 0.104 | 0.895 | 0.062 | +0.009 [+0.001, +0.017] | 0.4480 |
| wikidata: chief_executive_of_company | SJR fitted law | 600 | 0.045 | 0.936 | 0.017 | - | - |
| wikidata: chief_executive_of_company | constant confidence | 600 | 0.082 | 0.500 | 0.014 | +0.037 [+0.021, +0.055] | 0.0048 |
| wikidata: chief_executive_of_company | model, zero-shot | 600 | 0.073 | 0.938 | 0.096 | +0.028 [+0.009, +0.047] | 0.0608 |
| wikidata: chief_executive_of_company | model, told the half-life | 600 | 0.045 | 0.937 | 0.032 | +0.001 [-0.001, +0.002] | 1.0000 |
| wikidata: chief_executive_of_company | stronger model, zero-shot | 600 | 0.063 | 0.937 | 0.081 | +0.019 [+0.002, +0.035] | 0.4050 |
| wikidata: head_of_government_of_city | SJR fitted law | 600 | 0.049 | 0.961 | 0.018 | - | - |
| wikidata: head_of_government_of_city | constant confidence | 600 | 0.100 | 0.500 | 0.003 | +0.051 [+0.035, +0.067] | 0.0048 |
| wikidata: head_of_government_of_city | model, zero-shot | 600 | 0.059 | 0.960 | 0.063 | +0.010 [-0.001, +0.020] | 0.9333 |
| wikidata: head_of_government_of_city | model, told the half-life | 600 | 0.049 | 0.961 | 0.019 | -0.000 [-0.000, +0.000] | 0.9333 |
| wikidata: head_of_government_of_city | stronger model, zero-shot | 600 | 0.054 | 0.961 | 0.049 | +0.005 [-0.003, +0.012] | 1.0000 |
| pypi: latest version | SJR fitted law | 600 | 0.145 | 0.808 | 0.032 | - | - |
| pypi: latest version | constant confidence | 600 | 0.190 | 0.500 | 0.028 | +0.045 [+0.032, +0.056] | 0.0048 |
| pypi: latest version | model, zero-shot | 600 | 0.150 | 0.793 | 0.038 | +0.005 [-0.002, +0.013] | 1.0000 |
| pypi: latest version | model, told the half-life | 600 | 0.146 | 0.808 | 0.035 | +0.001 [-0.002, +0.004] | 1.0000 |
| pypi: latest version | stronger model, zero-shot | 600 | 0.147 | 0.803 | 0.028 | +0.002 [-0.002, +0.004] | 1.0000 |
| npm: latest version | SJR fitted law | 600 | 0.207 | 0.750 | 0.104 | - | - |
| npm: latest version | constant confidence | 600 | 0.251 | 0.500 | 0.102 | +0.044 [+0.026, +0.066] | 0.0048 |
| npm: latest version | model, zero-shot | 600 | 0.208 | 0.753 | 0.107 | +0.001 [-0.004, +0.004] | 1.0000 |
| npm: latest version | model, told the half-life | 600 | 0.215 | 0.751 | 0.132 | +0.008 [+0.002, +0.016] | 0.0360 |
| npm: latest version | stronger model, zero-shot | 600 | 0.215 | 0.744 | 0.126 | +0.007 [-0.002, +0.017] | 1.0000 |
| repository: dependency constraint | SJR fitted law | 600 | 0.083 | 0.914 | 0.027 | - | - |
| repository: dependency constraint | constant confidence | 600 | 0.139 | 0.500 | 0.002 | +0.056 [+0.037, +0.076] | 0.0048 |
| repository: dependency constraint | model, zero-shot | 600 | 0.086 | 0.918 | 0.060 | +0.003 [-0.004, +0.011] | 1.0000 |
| repository: dependency constraint | model, told the half-life | 600 | 0.082 | 0.914 | 0.028 | -0.001 [-0.004, +0.001] | 1.0000 |
| repository: dependency constraint | stronger model, zero-shot | 600 | 0.091 | 0.911 | 0.066 | +0.008 [-0.001, +0.018] | 0.9739 |
