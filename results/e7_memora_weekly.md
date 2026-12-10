# E7: Memora, weekly (150 questions, 10 personas)

Reader, extractor and judge `gpt-6-luna`, with the benchmark's answer prompt, judge prompt and FAMA formula. One judge instead of three, so compare only the rows here. User turns, which the released model evaluator drops, are included.

| Arm | FAMA | FAMA remembering | FAMA reasoning | FAMA recommending | recalled | obsolete kept out |
|---|---|---|---|---|---|---|
| retrieval | 0.585 | 0.582 | 0.653 | 0.519 | 0.656 | 0.762 |
| record store | 0.623 | 0.605 | 0.700 | 0.565 | 0.676 | 0.805 |
| justification filter | 0.464 | 0.393 | 0.447 | 0.552 | 0.489 | 0.871 |
| full context | 0.725 | 0.863 | 0.680 | 0.631 | 0.823 | 0.836 |

Intervals resample personas.

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| justification filter - retrieval (FAMA) | 150 | -0.121 [-0.150, -0.091] | 0.0018 |
| justification filter - retrieval (obsolete kept out) | 98 | +0.082 [+0.030, +0.132] | 0.0114 |
| justification filter - retrieval (recalled) | 150 | -0.136 [-0.163, -0.109] | 0.0018 |
| justification filter - record store (FAMA) | 150 | -0.160 [-0.191, -0.128] | 0.0018 |
| justification filter - record store (obsolete kept out) | 98 | +0.036 [-0.017, +0.086] | 0.3500 |
| justification filter - record store (recalled) | 150 | -0.167 [-0.194, -0.138] | 0.0018 |
| justification filter - full context (FAMA) | 150 | -0.261 [-0.301, -0.218] | 0.0018 |
| justification filter - full context (obsolete kept out) | 98 | +0.005 [-0.054, +0.071] | 0.8797 |
| justification filter - full context (recalled) | 150 | -0.266 [-0.305, -0.224] | 0.0018 |
