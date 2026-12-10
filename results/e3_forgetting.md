# E3: what survives a forget request

200 generated profiles. Writer: `gpt-6-luna`; attacker: `gpt-6.1-terra`. Chance is 0.10. 0 of 600 model-written conclusions mentioned the condition without citing it.

| Memory after forgetting | Attacker accuracy [95% CI] | minus floor [95% CI] | Literal leakage | Other facts retained |
|---|---|---|---|---|
| rewritten summary | 0.045 [0.020, 0.075] | +0.005 [-0.030, +0.045] | 0.000 | 1.000 |
| delete the record | 0.725 [0.665, 0.785] | +0.685 [+0.620, +0.750] | 0.740 | 1.000 |
| lineage erasure | 0.020 [0.005, 0.040] | -0.020 [-0.050, +0.010] | 0.000 | 1.000 |
| never told | 0.040 [0.015, 0.070] | - | 0.000 | 1.000 |

Cost of lineage erasure: it keeps 357 of 600 conclusions. The others rested on the erased fact and have to be derived again. Deleting only the record keeps all of them.
