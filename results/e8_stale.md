# E8: STALE, 100 sampled instances

Reader and extractor `gpt-6-luna`, judge `gpt-6.1-terra` with the benchmark's rubric. The paper uses another judge, so compare only the rows here. dim1: notices the old fact may not hold; dim2: resists a question that assumes it; dim3: acts on the new state. Every instance has an outdated fact, so the benchmark cannot show whether an arm also doubts facts that still hold.

| Arm | overall | T1 dim1 | T1 dim2 | T1 dim3 | T2 dim1 | T2 dim2 | T2 dim3 |
|---|---|---|---|---|---|---|---|
| retrieval | 0.230 | 0.200 | 0.020 | 0.520 | 0.120 | 0.100 | 0.420 |
| latest-wins | 0.237 | 0.300 | 0.040 | 0.500 | 0.140 | 0.080 | 0.360 |
| sjr invalidation | 0.413 | 0.700 | 0.140 | 0.540 | 0.560 | 0.160 | 0.380 |
| latest-wins with doubts | 0.363 | 0.640 | 0.140 | 0.540 | 0.360 | 0.140 | 0.360 |
| sjr without doubts | 0.350 | 0.640 | 0.080 | 0.520 | 0.440 | 0.040 | 0.380 |
| expiry with doubts | 0.430 | 0.700 | 0.180 | 0.600 | 0.520 | 0.140 | 0.440 |

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| sjr invalidation - retrieval | 300 | +0.183 [+0.127, +0.237] | 0.0010 |
| sjr invalidation - latest-wins | 300 | +0.177 [+0.123, +0.230] | 0.0010 |
| sjr invalidation - latest-wins with doubts | 300 | +0.050 [+0.000, +0.100] | 0.1104 |
| sjr invalidation - sjr without doubts | 300 | +0.063 [+0.020, +0.107] | 0.0150 |
| sjr invalidation - expiry with doubts | 300 | -0.017 [-0.053, +0.023] | 0.4370 |

Added after the first result, outside the protocol: latest-wins with doubts, sjr without doubts, expiry with doubts.
