# Shared premises: when independent route scoring changes the decision

A conclusion holds through (A and B) or (A and C). Scoring the two routes as independent gives ab + ac - a^2 bc; the truth is a(b + c - bc); the difference is a(1 - a)bc, never negative. With k routes sharing premises of probability s the excess is at most s(1 - s) e_2(r).

Library check, 300 random graphs: the closed forms differ from the exact possible-worlds inference by at most 1.1e-16 and from the independent evaluation by at most 2.2e-16; 0 instances fell outside 0 <= excess <= bound.

Example a = 0.45, b = c = 0.9: exact 0.4455, independent 0.6460; the exact value abstains, the independent one acts; regret 0.545 (error cost 10, abstain 5).

## a, b, c uniform on [0, 1]

| Costs | Act from | Mean excess | Decision changes | Independent acts | Mean regret | Largest regret |
|---|---|---|---|---|---|---|
| abstain at half an error, no check | 0.50 | 0.042 | 6.4% | 100% | 0.033 | 2.00 |
| abstain at half an error, check at 1 | 0.90 | 0.041 | 1.9% | 100% | 0.009 | 1.97 |
| abstain at a fifth of an error, no check | 0.80 | 0.042 | 3.7% | 100% | 0.021 | 2.37 |
| error 50, abstain 25, check at 1 | 0.98 | 0.042 | 0.2% | 100% | 0.003 | 5.70 |

## Overlap between three routes of four premises each (abstain at half an error, no check)

| Premises shared by every route | Mean exact probability | Mean excess | Decision changes | Mean regret |
|---|---|---|---|---|
| 0 | 0.794 | 0.000 | 0.0% | 0.000 |
| 1 | 0.707 | 0.081 | 1.2% | 0.002 |
| 2 | 0.613 | 0.171 | 20.4% | 0.107 |
| 3 | 0.509 | 0.268 | 50.8% | 0.456 |
| 4 | 0.410 | 0.360 | 77.4% | 1.048 |

## Overlap between three routes of four premises each (abstain at half an error, check at 1)

| Premises shared by every route | Mean exact probability | Mean excess | Decision changes | Mean regret |
|---|---|---|---|---|
| 0 | 0.795 | 0.000 | 0.0% | 0.000 |
| 1 | 0.707 | 0.081 | 6.6% | 0.029 |
| 2 | 0.611 | 0.171 | 11.3% | 0.111 |
| 3 | 0.509 | 0.268 | 13.7% | 0.245 |
| 4 | 0.411 | 0.361 | 15.1% | 0.429 |
