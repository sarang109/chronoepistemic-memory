# E9: Memora with the revised filter, weekly (150 questions, 10 personas)

Reader, extractor and judge `gpt-6-luna`, with the benchmark's answer prompt, judge prompt and FAMA formula. One judge instead of three, so compare only the rows here. User turns, which the released model evaluator drops, are included.

| Arm | FAMA | FAMA remembering | FAMA reasoning | FAMA recommending | recalled | obsolete kept out |
|---|---|---|---|---|---|---|
| retrieval | 0.585 | 0.582 | 0.653 | 0.519 | 0.656 | 0.762 |
| record store | 0.623 | 0.601 | 0.673 | 0.593 | 0.697 | 0.812 |
| strict filter | 0.535 | 0.364 | 0.647 | 0.595 | 0.541 | 0.859 |
| revised filter | 0.540 | 0.355 | 0.647 | 0.619 | 0.543 | 0.879 |

Intervals resample personas.

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| revised filter - retrieval (FAMA) | 150 | -0.044 [-0.074, -0.015] | 0.0170 |
| revised filter - retrieval (obsolete kept out) | 98 | +0.123 [+0.073, +0.172] | 0.0018 |
| revised filter - retrieval (recalled) | 150 | -0.073 [-0.113, -0.034] | 0.0018 |
| revised filter - record store (FAMA) | 150 | -0.083 [-0.124, -0.044] | 0.0018 |
| revised filter - record store (obsolete kept out) | 98 | +0.053 [-0.017, +0.122] | 0.5543 |
| revised filter - record store (recalled) | 150 | -0.100 [-0.144, -0.054] | 0.0018 |
| revised filter - strict filter (FAMA) | 150 | +0.005 [-0.017, +0.028] | 1.0000 |
| revised filter - strict filter (obsolete kept out) | 98 | +0.021 [-0.008, +0.048] | 0.5543 |
| revised filter - strict filter (recalled) | 150 | -0.000 [-0.026, +0.025] | 1.0000 |
