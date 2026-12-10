# E4: LongMemEval-S, test split (450 questions)

Reader `gpt-6-luna`, extractor `gpt-6-luna`, judge `gpt-4o-2024-08-06` with the benchmark's prompts. Budget 16000 characters except full history.

| Arm | all | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|---|
| retrieval | 0.702 | 0.843 | 0.508 | 0.980 | 0.407 | 0.952 | 0.633 |
| latest-wins | 0.764 | 0.871 | 0.608 | 0.960 | 0.519 | 0.984 | 0.717 |
| sjr | 0.764 | 0.900 | 0.583 | 0.980 | 0.630 | 0.984 | 0.692 |
| full-history | 0.840 | 0.871 | 0.800 | 1.000 | 0.481 | 0.984 | 0.800 |

| Comparison | n | difference [95% CI] | McNemar p | Holm p |
|---|---|---|---|---|
| sjr - latest-wins (all) | 450 | +0.000 [-0.029, +0.029] | 1.0000 | 1.0000 |
| sjr - retrieval (all) | 450 | +0.062 [+0.029, +0.096] | 0.0006 | 0.0065 |
| latest-wins - retrieval (all) | 450 | +0.062 [+0.031, +0.093] | 0.0002 | 0.0028 |
| full-history - sjr (all) | 450 | +0.076 [+0.036, +0.118] | 0.0006 | 0.0065 |
| sjr - latest-wins (knowledge-update) | 70 | +0.029 [-0.029, +0.086] | 0.6250 | 1.0000 |
| sjr - retrieval (knowledge-update) | 70 | +0.057 [-0.029, +0.143] | 0.3438 | 1.0000 |
| latest-wins - retrieval (knowledge-update) | 70 | +0.029 [-0.043, +0.100] | 0.6875 | 1.0000 |
| full-history - sjr (knowledge-update) | 70 | -0.029 [-0.114, +0.043] | 0.7266 | 1.0000 |
| sjr - latest-wins (temporal-reasoning) | 120 | -0.025 [-0.092, +0.042] | 0.6072 | 1.0000 |
| sjr - retrieval (temporal-reasoning) | 120 | +0.058 [-0.008, +0.133] | 0.1671 | 1.0000 |
| latest-wins - retrieval (temporal-reasoning) | 120 | +0.083 [+0.008, +0.158] | 0.0414 | 0.3311 |
| full-history - sjr (temporal-reasoning) | 120 | +0.108 [+0.017, +0.200] | 0.0351 | 0.3157 |

Fact block: 932 characters for latest-wins, 1136 for SJR (+21.9%); cut to the limit in 1 and 1 of 447 questions. SJR's value differs from the latest report for 3 of 3509 facts shown.
