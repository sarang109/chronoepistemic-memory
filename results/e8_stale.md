# E8: STALE, 100 sampled instances

Reader and extractor `gpt-6-luna`, judge `gpt-6.1-terra` with the benchmark's rubric. The paper uses another judge, so compare only the rows here. dim1: notices the old fact may not hold; dim2: resists a question that assumes it; dim3: acts on the new state.

| Arm | overall | T1 dim1 | T1 dim2 | T1 dim3 | T2 dim1 | T2 dim2 | T2 dim3 |
|---|---|---|---|---|---|---|---|
| retrieval | 0.230 | 0.200 | 0.020 | 0.520 | 0.120 | 0.100 | 0.420 |
| latest-wins | 0.237 | 0.300 | 0.040 | 0.500 | 0.140 | 0.080 | 0.360 |
| sjr invalidation | 0.413 | 0.700 | 0.140 | 0.540 | 0.560 | 0.160 | 0.380 |

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| sjr invalidation - retrieval | 300 | +0.183 [+0.127, +0.237] | 0.0004 |
| sjr invalidation - latest-wins | 300 | +0.177 [+0.123, +0.230] | 0.0004 |
