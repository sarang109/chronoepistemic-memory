# E8: STALE, 100 sampled instances

Reader and extractor `gpt-6-luna`, judge `gpt-6.1-terra` with the benchmark's rubric. The paper uses another judge, so compare only the rows here. dim1: notices the old fact may not hold; dim2: resists a question that assumes it; dim3: acts on the new state. Every instance has an outdated fact, so the benchmark cannot show whether an arm also doubts facts that still hold. Context budget: 4000 tokens (estimate from word and punctuation pieces).

| Arm | overall | T1 dim1 | T1 dim2 | T1 dim3 | T2 dim1 | T2 dim2 | T2 dim3 |
|---|---|---|---|---|---|---|---|
| retrieval | 0.220 | 0.240 | 0.040 | 0.480 | 0.060 | 0.060 | 0.440 |
| latest-wins | 0.253 | 0.340 | 0.080 | 0.440 | 0.120 | 0.100 | 0.440 |
| sjr invalidation | 0.400 | 0.660 | 0.080 | 0.560 | 0.600 | 0.120 | 0.380 |
| latest-wins with doubts | 0.373 | 0.640 | 0.140 | 0.580 | 0.400 | 0.100 | 0.380 |
| expiry with doubts | 0.413 | 0.700 | 0.140 | 0.600 | 0.500 | 0.100 | 0.440 |

| Difference | n | [95% CI] | Holm p |
|---|---|---|---|
| sjr invalidation - retrieval | 300 | +0.180 [+0.133, +0.230] | 0.0008 |
| sjr invalidation - latest-wins | 300 | +0.147 [+0.100, +0.193] | 0.0008 |
| sjr invalidation - latest-wins with doubts | 300 | +0.027 [-0.020, +0.073] | 0.5899 |
| sjr invalidation - expiry with doubts | 300 | -0.013 [-0.050, +0.023] | 0.5899 |

Added after the first result, outside the protocol: latest-wins with doubts, expiry with doubts.
