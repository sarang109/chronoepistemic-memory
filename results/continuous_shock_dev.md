# P1.1: continuous dependency shock

Split: development. Slot-world seeds 1000-1019; decision-benchmark seeds 0-4 x 6 change processes x 10 users. Brier and NLL over the whole distribution of a slot; decision cost at error cost 10, one question. Intervals are 95% paired bootstrap over runs or episodes.

## Coupled slot worlds

| World | Parameters | Variant | Brier | NLL | Accuracy | Cost, no check | Continuous minus it: Brier [95% CI] |
|---|---|---|---|---|---|---|---|
| strongly coupled chain of two, 4 values | oracle parameters | Original SJR | 0.6010 | 1.1340 | 0.476 | 4.025 | +0.001 [-0.004, +0.005] |
| strongly coupled chain of two, 4 values | oracle parameters | Continuous SJR | 0.6016 | 1.1350 | 0.463 | 4.031 | - |
| strongly coupled chain of two, 4 values | oracle parameters | Joint HMM | 0.5963 | 1.1253 | 0.474 | 3.994 | +0.005 [-0.003, +0.014] |
| strongly coupled chain of two, 4 values | oracle parameters | independent filters | 0.6395 | 1.2057 | 0.463 | 4.425 |  |
| strongly coupled chain of two, 4 values | fitted parameters | Original SJR | 0.6014 | 1.1339 | 0.463 | 4.081 | +0.001 [-0.002, +0.004] |
| strongly coupled chain of two, 4 values | fitted parameters | Continuous SJR | 0.6025 | 1.1359 | 0.463 | 4.081 | - |
| strongly coupled chain of two, 4 values | fitted parameters | Joint HMM | 0.5997 | 1.1310 | 0.460 | 4.075 | +0.003 [-0.001, +0.007] |
| strongly coupled chain of two, 4 values | fitted parameters | independent filters | 0.6025 | 1.1359 | 0.463 | 4.081 |  |
| chain of two, 4 values | oracle parameters | Original SJR | 0.5782 | 1.0818 | 0.579 | 4.000 | -0.009 [-0.020, +0.000] |
| chain of two, 4 values | oracle parameters | Continuous SJR | 0.5694 | 1.0692 | 0.594 | 3.931 | - |
| chain of two, 4 values | oracle parameters | Joint HMM | 0.5604 | 1.0540 | 0.578 | 3.769 | +0.009 [-0.002, +0.020] |
| chain of two, 4 values | oracle parameters | independent filters | 0.5706 | 1.0699 | 0.579 | 3.962 |  |
| chain of two, 4 values | fitted parameters | Original SJR | 0.5653 | 1.0631 | 0.591 | 3.888 | +0.000 [-0.002, +0.001] |
| chain of two, 4 values | fitted parameters | Continuous SJR | 0.5653 | 1.0629 | 0.591 | 3.869 | - |
| chain of two, 4 values | fitted parameters | Joint HMM | 0.5630 | 1.0593 | 0.576 | 3.825 | +0.002 [-0.001, +0.005] |
| chain of two, 4 values | fitted parameters | independent filters | 0.5689 | 1.0690 | 0.591 | 3.888 |  |
| chain of three, 3 values | oracle parameters | Original SJR | 0.5457 | 0.9265 | 0.581 | 3.950 | -0.006 [-0.012, -0.001] |
| chain of three, 3 values | oracle parameters | Continuous SJR | 0.5392 | 0.9184 | 0.580 | 3.842 | - |
| chain of three, 3 values | oracle parameters | Joint HMM | 0.5400 | 0.9176 | 0.583 | 3.975 | -0.001 [-0.016, +0.015] |
| chain of three, 3 values | oracle parameters | independent filters | 0.5413 | 0.9232 | 0.579 | 3.854 |  |
| chain of three, 3 values | fitted parameters | Original SJR | 0.5448 | 0.9241 | 0.581 | 4.017 | +0.000 [+0.000, +0.000] |
| chain of three, 3 values | fitted parameters | Continuous SJR | 0.5448 | 0.9241 | 0.581 | 4.017 | - |
| chain of three, 3 values | fitted parameters | Joint HMM | 0.5434 | 0.9222 | 0.585 | 4.004 | +0.001 [-0.001, +0.004] |
| chain of three, 3 values | fitted parameters | independent filters | 0.5448 | 0.9241 | 0.581 | 4.017 |  |
| fan-out of three, 3 values | oracle parameters | Original SJR | 0.5414 | 0.9185 | 0.562 | 3.946 | +0.001 [-0.006, +0.008] |
| fan-out of three, 3 values | oracle parameters | Continuous SJR | 0.5425 | 0.9201 | 0.562 | 3.979 | - |
| fan-out of three, 3 values | oracle parameters | Joint HMM | 0.5448 | 0.9239 | 0.557 | 4.004 | -0.002 [-0.012, +0.007] |
| fan-out of three, 3 values | oracle parameters | independent filters | 0.5590 | 0.9431 | 0.557 | 4.104 |  |
| fan-out of three, 3 values | fitted parameters | Original SJR | 0.5549 | 0.9389 | 0.560 | 4.125 | +0.000 [-0.002, +0.002] |
| fan-out of three, 3 values | fitted parameters | Continuous SJR | 0.5549 | 0.9390 | 0.560 | 4.133 | - |
| fan-out of three, 3 values | fitted parameters | Joint HMM | 0.5533 | 0.9370 | 0.549 | 4.088 | +0.002 [-0.001, +0.004] |
| fan-out of three, 3 values | fitted parameters | independent filters | 0.5567 | 0.9413 | 0.553 | 4.125 |  |

Pooled over worlds and parameter conditions, continuous minus original, Brier: -0.0016 [-0.0036, +0.0003].

## Decision benchmark

| Arrival | Variant | Cost per decision | Wrong acts | Abstained | Questions | Continuous minus it [95% CI] |
|---|---|---|---|---|---|---|
| as-said | Original SJR | 1.394 | 4.5% | 10.2% | 0.44 | -0.022 [-0.037, -0.007] |
| as-said | Continuous SJR | 1.371 | 4.4% | 9.7% | 0.44 | - |
| as-said | temporal Bayes, no dependencies | 1.515 | 5.4% | 8.9% | 0.53 | -0.144 [-0.178, -0.112] |
| late | Original SJR | 1.514 | 4.9% | 11.1% | 0.47 | -0.021 [-0.040, -0.001] |
| late | Continuous SJR | 1.493 | 4.9% | 10.7% | 0.47 | - |
| late | temporal Bayes, no dependencies | 1.619 | 5.7% | 9.7% | 0.56 | -0.126 [-0.157, -0.099] |
| late-stays | Original SJR | 1.685 | 5.6% | 12.2% | 0.51 | -0.004 [-0.029, +0.021] |
| late-stays | Continuous SJR | 1.681 | 5.7% | 12.0% | 0.51 | - |
| late-stays | temporal Bayes, no dependencies | 1.801 | 6.4% | 11.1% | 0.60 | -0.119 [-0.156, -0.084] |

Pooled over the three arrival conditions, continuous minus original, cost: -0.016 [-0.028, -0.004].

Rule fixed before scoring (see the module's docstring): not both conditions hold, so continuous stays an option and is not recommended on this evidence.
