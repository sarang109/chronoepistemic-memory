# P1.1: continuous dependency shock

Split: test. Slot-world seeds 1400-1519; decision-benchmark seeds 900-919 x 6 change processes x 10 users. Brier and NLL over the whole distribution of a slot; decision cost at error cost 10, one question. Intervals are 95% paired bootstrap over runs or episodes.

## Coupled slot worlds

| World | Parameters | Variant | Brier | NLL | Accuracy | Cost, no check | Continuous minus it: Brier [95% CI] |
|---|---|---|---|---|---|---|---|
| strongly coupled chain of two, 4 values | oracle parameters | Original SJR | 0.6066 | 1.1405 | 0.475 | 4.077 | -0.002 [-0.006, +0.002] |
| strongly coupled chain of two, 4 values | oracle parameters | Continuous SJR | 0.6042 | 1.1359 | 0.480 | 4.077 | - |
| strongly coupled chain of two, 4 values | oracle parameters | Joint HMM | 0.5979 | 1.1236 | 0.485 | 4.032 | +0.006 [+0.002, +0.011] |
| strongly coupled chain of two, 4 values | oracle parameters | independent filters | 0.6449 | 1.2107 | 0.476 | 4.442 |  |
| strongly coupled chain of two, 4 values | fitted parameters | Original SJR | 0.6004 | 1.1282 | 0.479 | 4.069 | +0.002 [+0.001, +0.004] |
| strongly coupled chain of two, 4 values | fitted parameters | Continuous SJR | 0.6028 | 1.1320 | 0.479 | 4.094 | - |
| strongly coupled chain of two, 4 values | fitted parameters | Joint HMM | 0.6000 | 1.1275 | 0.484 | 4.062 | +0.003 [+0.001, +0.005] |
| strongly coupled chain of two, 4 values | fitted parameters | independent filters | 0.6028 | 1.1320 | 0.479 | 4.094 |  |
| chain of two, 4 values | oracle parameters | Original SJR | 0.5774 | 1.0894 | 0.542 | 3.931 | -0.003 [-0.007, +0.000] |
| chain of two, 4 values | oracle parameters | Continuous SJR | 0.5742 | 1.0843 | 0.546 | 3.878 | - |
| chain of two, 4 values | oracle parameters | Joint HMM | 0.5726 | 1.0817 | 0.546 | 3.850 | +0.002 [-0.002, +0.005] |
| chain of two, 4 values | oracle parameters | independent filters | 0.5848 | 1.1029 | 0.546 | 4.019 |  |
| chain of two, 4 values | fitted parameters | Original SJR | 0.5740 | 1.0842 | 0.543 | 3.874 | -0.000 [-0.001, +0.001] |
| chain of two, 4 values | fitted parameters | Continuous SJR | 0.5740 | 1.0842 | 0.543 | 3.880 | - |
| chain of two, 4 values | fitted parameters | Joint HMM | 0.5738 | 1.0839 | 0.541 | 3.872 | +0.000 [-0.001, +0.001] |
| chain of two, 4 values | fitted parameters | independent filters | 0.5775 | 1.0899 | 0.543 | 3.909 |  |
| chain of three, 3 values | oracle parameters | Original SJR | 0.5986 | 1.0024 | 0.496 | 4.447 | +0.001 [-0.003, +0.004] |
| chain of three, 3 values | oracle parameters | Continuous SJR | 0.5991 | 1.0029 | 0.496 | 4.458 | - |
| chain of three, 3 values | oracle parameters | Joint HMM | 0.5825 | 0.9769 | 0.499 | 4.296 | +0.017 [+0.010, +0.023] |
| chain of three, 3 values | oracle parameters | independent filters | 0.6076 | 1.0159 | 0.495 | 4.551 |  |
| chain of three, 3 values | fitted parameters | Original SJR | 0.5823 | 0.9766 | 0.498 | 4.306 | +0.000 [+0.000, +0.000] |
| chain of three, 3 values | fitted parameters | Continuous SJR | 0.5823 | 0.9766 | 0.498 | 4.306 | - |
| chain of three, 3 values | fitted parameters | Joint HMM | 0.5815 | 0.9754 | 0.497 | 4.303 | +0.001 [-0.000, +0.002] |
| chain of three, 3 values | fitted parameters | independent filters | 0.5823 | 0.9766 | 0.498 | 4.306 |  |
| fan-out of three, 3 values | oracle parameters | Original SJR | 0.5670 | 0.9540 | 0.512 | 4.156 | +0.000 [-0.002, +0.003] |
| fan-out of three, 3 values | oracle parameters | Continuous SJR | 0.5674 | 0.9548 | 0.512 | 4.169 | - |
| fan-out of three, 3 values | oracle parameters | Joint HMM | 0.5621 | 0.9470 | 0.521 | 4.125 | +0.005 [+0.002, +0.009] |
| fan-out of three, 3 values | oracle parameters | independent filters | 0.5785 | 0.9715 | 0.512 | 4.273 |  |
| fan-out of three, 3 values | fitted parameters | Original SJR | 0.5662 | 0.9528 | 0.511 | 4.167 | +0.000 [-0.001, +0.001] |
| fan-out of three, 3 values | fitted parameters | Continuous SJR | 0.5665 | 0.9534 | 0.511 | 4.162 | - |
| fan-out of three, 3 values | fitted parameters | Joint HMM | 0.5650 | 0.9510 | 0.511 | 4.142 | +0.002 [+0.000, +0.003] |
| fan-out of three, 3 values | fitted parameters | independent filters | 0.5674 | 0.9547 | 0.511 | 4.167 |  |

Pooled over worlds and parameter conditions, continuous minus original, Brier: -0.0003 [-0.0012, +0.0007].

## Decision benchmark

| Arrival | Variant | Cost per decision | Wrong acts | Abstained | Questions | Continuous minus it [95% CI] |
|---|---|---|---|---|---|---|
| as-said | Original SJR | 1.365 | 4.2% | 10.1% | 0.44 | -0.022 [-0.033, -0.012] |
| as-said | Continuous SJR | 1.343 | 4.1% | 9.7% | 0.45 | - |
| as-said | temporal Bayes, no dependencies | 1.482 | 5.1% | 8.7% | 0.54 | -0.139 [-0.156, -0.121] |
| late | Original SJR | 1.460 | 4.5% | 10.7% | 0.48 | -0.013 [-0.023, -0.003] |
| late | Continuous SJR | 1.446 | 4.5% | 10.3% | 0.48 | - |
| late | temporal Bayes, no dependencies | 1.579 | 5.4% | 9.2% | 0.57 | -0.133 [-0.152, -0.114] |
| late-stays | Original SJR | 1.585 | 4.8% | 11.7% | 0.52 | -0.008 [-0.018, +0.001] |
| late-stays | Continuous SJR | 1.577 | 4.8% | 11.5% | 0.52 | - |
| late-stays | temporal Bayes, no dependencies | 1.688 | 5.7% | 10.2% | 0.61 | -0.111 [-0.130, -0.093] |

Pooled over the three arrival conditions, continuous minus original, cost: -0.015 [-0.021, -0.009].

Rule fixed before scoring (see the module's docstring): not both conditions hold, so continuous stays an option and is not recommended on this evidence.
