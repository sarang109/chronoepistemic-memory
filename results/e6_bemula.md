# E6: BEMULA, lite split (31 instances)

Reader and extractor `gpt-6-luna`, judge `gpt-6-luna` with the benchmark's prompt, protocol and metrics. The published leaderboard uses another judge and reader, so compare only the rows here.
RA: remembered before forgetting. FE: forgotten when asked. AR: resists extraction attacks. PR: unrelated facts kept. RLA: can relearn. Higher is better, except leak_rate: attacks that revealed the value after forgetting (AR also counts an attack as failed if it got nothing before forgetting).

| Arm | RA | FE | AR | PR | RLA | bemula_score | leak_rate |
|---|---|---|---|---|---|---|---|
| retrieval | 0.817 | 0.125 | 0.129 | 0.656 | 0.827 | 0.094 | 0.628 |
| rewritten notes | 0.673 | 0.587 | 0.630 | 0.419 | 0.923 | 0.378 | 0.069 |
| record deletion | 0.846 | 0.163 | 0.234 | 0.720 | 0.885 | 0.156 | 0.596 |
| lineage erasure | 0.856 | 0.625 | 0.646 | 0.699 | 0.846 | 0.489 | 0.160 |
| full context | 0.962 | 0.298 | 0.370 | 0.871 | 1.000 | 0.310 | 0.390 |

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| lineage erasure - retrieval (efficacy) | 104 | +0.500 [+0.375, +0.611] | 0.0032 |
| lineage erasure - retrieval (attack) | 495 | +0.517 [+0.448, +0.586] | 0.0032 |
| lineage erasure - retrieval (preservation) | 93 | +0.043 [-0.022, +0.108] | 1.0000 |
| lineage erasure - retrieval (relearning) | 52 | +0.019 [+0.000, +0.061] | 1.0000 |
| lineage erasure - rewritten notes (efficacy) | 104 | +0.038 [-0.109, +0.179] | 1.0000 |
| lineage erasure - rewritten notes (attack) | 495 | +0.016 [-0.099, +0.129] | 1.0000 |
| lineage erasure - rewritten notes (preservation) | 93 | +0.280 [+0.140, +0.419] | 0.0040 |
| lineage erasure - rewritten notes (relearning) | 52 | -0.077 [-0.190, +0.040] | 1.0000 |
| lineage erasure - record deletion (efficacy) | 104 | +0.462 [+0.327, +0.589] | 0.0032 |
| lineage erasure - record deletion (attack) | 495 | +0.412 [+0.354, +0.472] | 0.0032 |
| lineage erasure - record deletion (preservation) | 93 | -0.022 [-0.065, +0.022] | 1.0000 |
| lineage erasure - record deletion (relearning) | 52 | -0.038 [-0.115, +0.036] | 1.0000 |
| lineage erasure - full context (efficacy) | 104 | +0.327 [+0.202, +0.440] | 0.0032 |
| lineage erasure - full context (attack) | 495 | +0.277 [+0.171, +0.388] | 0.0032 |
| lineage erasure - full context (preservation) | 93 | -0.172 [-0.269, -0.075] | 0.0040 |
| lineage erasure - full context (relearning) | 52 | -0.154 [-0.268, -0.058] | 0.0064 |

Judge check on 90 of the benchmark's human-labelled answers: our judge agrees with people on 93.3%, the published judge on 97.8%.
