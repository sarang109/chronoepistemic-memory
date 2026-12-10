# E5: model-free checks

## H1: current-value accuracy as one source gets less reliable
(the other source is right 95% of the time)

| Weak source right | supersession | SJR, reliability not learned | SJR, reliability learned | SJR, reliability given | learned minus supersession [95% CI] |
|---|---|---|---|---|---|
| 95% | 0.890 | 0.876 | 0.894 | 0.898 | +0.004 [-0.009, +0.016] |
| 80% | 0.809 | 0.860 | 0.871 | 0.875 | +0.063 [+0.046, +0.079] |
| 60% | 0.731 | 0.836 | 0.853 | 0.858 | +0.122 [+0.100, +0.143] |
| 40% | 0.639 | 0.772 | 0.842 | 0.848 | +0.203 [+0.176, +0.230] |
| 20% | 0.528 | 0.669 | 0.808 | 0.822 | +0.280 [+0.254, +0.305] |

## H2a: learned half-life, mean relative error (share of runs within 25%)

| Slot histories per relation | home_city (500 d) | employer (700 d) | manager (250 d) | current_project (50 d) |
|---|---|---|---|---|
| 50 | +20% (70%) | +0% (90%) | +7% (100%) | +10% (100%) |
| 150 | +10% (90%) | +11% (90%) | +6% (100%) | +8% (100%) |
| 500 | +8% (100%) | +11% (100%) | +7% (100%) | +9% (100%) |

## H4: accuracy of questions about the past (1800 queries)

Both methods see only reports dated up to the queried time; SJR's change rates and source
reliabilities are estimated from the whole history. No query is about an erased slot.

- append-only store, latest report by then: 0.827
- SJR as-of query: 0.908
- SJR as-of query after erasing every manager: 0.908

## One fact filed under two keys

| Reports mis-filed | T1 Brier ↓ | T2 accuracy ↑ |
|---|---|---|
| 0% | 0.046 | 0.920 |
| 5% | 0.047 | 0.918 |
| 10% | 0.050 | 0.912 |
| 20% | 0.057 | 0.906 |
| 40% | 0.075 | 0.879 |
