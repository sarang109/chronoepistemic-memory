# E4: LongMemEval-S, dev split (50 questions)

Reader `gpt-6-luna`, extractor `gpt-6-luna`, judge `gpt-4o-2024-08-06` with the benchmark's prompts. Budget 16000 characters except full history.

| Arm | all | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|---|
| retrieval | 0.860 | 1.000 | 0.769 | 1.000 | 0.667 | 1.000 | 0.769 |
| latest-wins | 0.780 | 0.875 | 0.538 | 1.000 | 0.667 | 1.000 | 0.769 |
| sjr | 0.780 | 0.875 | 0.462 | 1.000 | 1.000 | 1.000 | 0.769 |
| full-history | 0.860 | 1.000 | 0.846 | 1.000 | 0.333 | 1.000 | 0.769 |

| Comparison | n | difference [95% CI] | McNemar p | Holm p |
|---|---|---|---|---|
| sjr - latest-wins (all) | 50 | +0.000 [-0.100, +0.100] | 1.0000 | 1.0000 |
| sjr - retrieval (all) | 50 | -0.080 [-0.200, +0.020] | 0.2891 | 1.0000 |
| latest-wins - retrieval (all) | 50 | -0.080 [-0.200, +0.020] | 0.2891 | 1.0000 |
| full-history - sjr (all) | 50 | +0.080 [-0.060, +0.220] | 0.3877 | 1.0000 |
| sjr - latest-wins (knowledge-update) | 8 | +0.000 [+0.000, +0.000] | 1.0000 | 1.0000 |
| sjr - retrieval (knowledge-update) | 8 | -0.125 [-0.375, +0.000] | 1.0000 | 1.0000 |
| latest-wins - retrieval (knowledge-update) | 8 | -0.125 [-0.375, +0.000] | 1.0000 | 1.0000 |
| full-history - sjr (knowledge-update) | 8 | +0.125 [+0.000, +0.375] | 1.0000 | 1.0000 |
| sjr - latest-wins (temporal-reasoning) | 13 | +0.000 [-0.231, +0.231] | 1.0000 | 1.0000 |
| sjr - retrieval (temporal-reasoning) | 13 | +0.000 [-0.231, +0.231] | 1.0000 | 1.0000 |
| latest-wins - retrieval (temporal-reasoning) | 13 | +0.000 [-0.231, +0.231] | 1.0000 | 1.0000 |
| full-history - sjr (temporal-reasoning) | 13 | +0.000 [-0.308, +0.308] | 1.0000 | 1.0000 |
