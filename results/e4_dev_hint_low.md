# E4: LongMemEval-S, dev split (50 questions)

Reader `gpt-6-luna`, extractor `gpt-6-luna`, judge `gpt-4o-2024-08-06` with the benchmark's prompts. Budget 16000 characters except full history.

| Arm | all | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|---|
| latest-wins | 0.840 | 1.000 | 0.692 | 1.000 | 0.667 | 1.000 | 0.769 |
| sjr | 0.900 | 1.000 | 0.769 | 1.000 | 1.000 | 1.000 | 0.846 |

| Comparison | n | difference [95% CI] | McNemar p | Holm p |
|---|---|---|---|---|
| sjr - latest-wins (all) | 50 | +0.060 [-0.020, +0.160] | 0.3750 | 1.0000 |
| sjr - latest-wins (knowledge-update) | 8 | +0.000 [+0.000, +0.000] | 1.0000 | 1.0000 |
| sjr - latest-wins (temporal-reasoning) | 13 | +0.077 [-0.154, +0.308] | 1.0000 | 1.0000 |
