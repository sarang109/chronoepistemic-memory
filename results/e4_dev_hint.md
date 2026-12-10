# E4: LongMemEval-S, dev split (50 questions)

Reader `gpt-6-luna`, extractor `gpt-6-luna`, judge `gpt-4o-2024-08-06` with the benchmark's prompts. Budget 16000 characters except full history.

| Arm | all | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|---|
| latest-wins | 0.780 | 0.875 | 0.462 | 1.000 | 1.000 | 1.000 | 0.769 |
| sjr | 0.800 | 0.875 | 0.462 | 1.000 | 1.000 | 1.000 | 0.846 |

| Comparison | n | difference [95% CI] | McNemar p | Holm p |
|---|---|---|---|---|
| sjr - latest-wins (all) | 50 | +0.020 [-0.040, +0.100] | 1.0000 | 1.0000 |
| sjr - latest-wins (knowledge-update) | 8 | +0.000 [+0.000, +0.000] | 1.0000 | 1.0000 |
| sjr - latest-wins (temporal-reasoning) | 13 | +0.077 [+0.000, +0.231] | 1.0000 | 1.0000 |
