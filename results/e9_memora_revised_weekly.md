# E9: Memora, follow-up variants, weekly (150 questions, 10 personas)

Reader, extractor and judge `gpt-6-luna`, with the benchmark's answer prompt, judge prompt and FAMA formula. One judge instead of three, so compare only the rows here. User turns, which the released model evaluator drops, are included.

Development data: every variant here was designed after seeing the E7 result on these same questions, so none of these numbers confirms anything.

| Arm | FAMA | FAMA remembering | FAMA reasoning | FAMA recommending | recalled | obsolete kept out |
|---|---|---|---|---|---|---|
| retrieval | 0.585 | 0.582 | 0.653 | 0.519 | 0.656 | 0.762 |
| record store | 0.623 | 0.601 | 0.673 | 0.593 | 0.697 | 0.812 |
| strict filter | 0.536 | 0.366 | 0.647 | 0.595 | 0.543 | 0.859 |
| revised filter | 0.540 | 0.355 | 0.647 | 0.619 | 0.543 | 0.879 |
| forgetting only | 0.556 | 0.376 | 0.700 | 0.593 | 0.551 | 0.863 |
| marked filter | 0.553 | 0.366 | 0.640 | 0.652 | 0.545 | 0.914 |
| labelled store | 0.616 | 0.574 | 0.667 | 0.606 | 0.653 | 0.859 |

Intervals resample personas.

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| labelled store - retrieval (FAMA) | 150 | +0.031 [+0.007, +0.056] | 0.1170 |
| labelled store - retrieval (obsolete kept out) | 98 | +0.111 [+0.066, +0.161] | 0.0036 |
| labelled store - retrieval (recalled) | 150 | +0.008 [-0.020, +0.037] | 1.0000 |
| labelled store - record store (FAMA) | 150 | -0.007 [-0.051, +0.032] | 1.0000 |
| labelled store - record store (obsolete kept out) | 98 | +0.041 [+0.007, +0.070] | 0.1568 |
| labelled store - record store (recalled) | 150 | -0.018 [-0.059, +0.022] | 1.0000 |
| labelled store - strict filter (FAMA) | 150 | +0.080 [+0.043, +0.118] | 0.0036 |
| labelled store - strict filter (obsolete kept out) | 98 | +0.009 [-0.035, +0.062] | 1.0000 |
| labelled store - strict filter (recalled) | 150 | +0.080 [+0.032, +0.130] | 0.0192 |
| labelled store - revised filter (FAMA) | 150 | +0.076 [+0.037, +0.112] | 0.0036 |
| labelled store - revised filter (obsolete kept out) | 98 | -0.012 [-0.070, +0.052] | 1.0000 |
| labelled store - revised filter (recalled) | 150 | +0.082 [+0.035, +0.127] | 0.0084 |
| labelled store - forgetting only (FAMA) | 150 | +0.059 [+0.021, +0.095] | 0.0192 |
| labelled store - forgetting only (obsolete kept out) | 98 | -0.012 [-0.058, +0.048] | 1.0000 |
| labelled store - forgetting only (recalled) | 150 | +0.065 [+0.027, +0.103] | 0.0060 |
| labelled store - marked filter (FAMA) | 150 | +0.063 [+0.021, +0.098] | 0.0440 |
| labelled store - marked filter (obsolete kept out) | 98 | -0.044 [-0.083, +0.002] | 0.4144 |
| labelled store - marked filter (recalled) | 150 | +0.073 [+0.034, +0.107] | 0.0084 |
