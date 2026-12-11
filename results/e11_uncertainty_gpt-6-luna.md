# P1.5: ToolSandbox check with the uncertainty of the pass rates carried through

Each case's pass rate gets a Beta(1/2 + passes, 1/2 + failures) posterior from its [15, 45] rollouts; 4000 draws of all the rates re-price the same decisions. Difference in cost per decision, full SJR minus the other system (negative favours SJR); error cost 10, one question. Families: boss, fredrik_phone, homer_phone.

| Decisions | Other system | Point estimate | Histories only [95% CI] | Pass rates only [95% CI] | Both [95% CI] | Share of draws favouring SJR |
|---|---|---|---|---|---|---|
| judged | Kaplan-Meier + premise links | -0.124 | -0.124 [-0.160, -0.090] | -0.112 [-0.212, -0.018] | -0.112 [-0.217, -0.011] | 0.988 |
| judged | temporal Bayes, no dependencies | -0.016 | -0.016 [-0.024, -0.008] | -0.015 [-0.019, -0.009] | -0.015 [-0.024, -0.006] | 1.000 |
| judged | latest-wins | -1.484 | -1.484 [-1.563, -1.406] | -1.405 [-1.633, -1.145] | -1.405 [-1.637, -1.138] | 1.000 |
| stale | Kaplan-Meier + premise links | -0.955 | -0.955 [-1.097, -0.820] | -0.912 [-0.948, -0.854] | -0.911 [-1.053, -0.767] | 1.000 |
| stale | temporal Bayes, no dependencies | -0.078 | -0.078 [-0.117, -0.042] | -0.074 [-0.078, -0.064] | -0.074 [-0.114, -0.039] | 1.000 |
| stale | latest-wins | -7.701 | -7.700 [-7.827, -7.567] | -7.349 [-7.660, -6.885] | -7.351 [-7.693, -6.887] | 1.000 |
| still valid | Kaplan-Meier + premise links | +0.116 | +0.116 [+0.098, +0.133] | +0.118 [-0.013, +0.232] | +0.118 [-0.017, +0.234] | 0.035 |
| still valid | temporal Bayes, no dependencies | +0.001 | +0.001 [+0.000, +0.002] | +0.001 [-0.005, +0.006] | +0.001 [-0.005, +0.007] | 0.271 |
| still valid | latest-wins | +0.254 | +0.254 [+0.236, +0.273] | +0.258 [-0.013, +0.491] | +0.258 [-0.014, +0.497] | 0.032 |

## Wrong acts and completions with the rates drawn (judged families)

| System | Wrong acts, point | Wrong acts [95% interval] | Completions, point | Completions [95% interval] |
|---|---|---|---|---|
| full SJR | 0.059 | [0.057, 0.132] | 0.941 | [0.868, 0.943] |
| Kaplan-Meier + premise links | 0.084 | [0.078, 0.159] | 0.916 | [0.841, 0.922] |

Pass rates used (lookup, truth given, wrong value given):

- boss: 1.000, 0.933, 0.000
- fredrik_phone: 0.900, 0.967, 0.000
- homer_phone: 1.000, 1.000, 0.000
