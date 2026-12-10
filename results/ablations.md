# Ablations (3 seeds, 80 entities, synthetic world)

### Learning source reliability

| Setting | Slot acc ↑ | Slot Brier ↓ | Decision cost ↓ | Derived Brier ↓ |
|---|---|---|---|---|
| full SJR | 0.803 | 0.119 | 0.720 | 0.025 |
| reliability not learned (prior 0.8 for every source) | 0.794 | 0.121 | 0.718 | 0.024 |

### Sensitivity to the domain-size parameter D

| Setting | Slot acc ↑ | Slot Brier ↓ | Decision cost ↓ | Derived Brier ↓ |
|---|---|---|---|---|
| filter D = 10 | 0.803 | 0.120 | 0.729 | 0.025 |
| filter D = 40 (true) | 0.803 | 0.119 | 0.720 | 0.025 |
| filter D = 1000 | 0.802 | 0.119 | 0.718 | 0.025 |
| filter D = 100000 | 0.802 | 0.119 | 0.718 | 0.025 |

### Canonicalisation errors

| Setting | Slot acc ↑ | Slot Brier ↓ | Decision cost ↓ | Derived Brier ↓ |
|---|---|---|---|---|
| 0% of reports mis-keyed | 0.803 | 0.119 | 0.720 | 0.025 |
| 2% of reports mis-keyed | 0.793 | 0.121 | 0.728 | 0.024 |
| 5% of reports mis-keyed | 0.780 | 0.123 | 0.728 | 0.021 |
| 10% of reports mis-keyed | 0.764 | 0.131 | 0.752 | 0.023 |

### Decision cost against C_err / C_v

| C_err / C_v | SJR ↓ | Supersession + learned expiry ↓ |
|---|---|---|
| 2 | 0.371 | 0.476 |
| 5 | 0.578 | 0.781 |
| 10 | 0.720 | 0.972 |
| 20 | 0.850 | 1.000 |
| 50 | 0.959 | 1.000 |

### Age-dependent world (sticky and fleeting values)

| Filter | Brier ↓ |
|---|---|
| memoryless filter | 0.216 |
| phase-type filter | 0.196 |

### Erasure leakage on the real memory, by lineage completeness

| Probability each read report is cited | Erasures leaking the erased content |
|---|---|
| 0.0 | 1.000 |
| 0.25 | 0.760 |
| 0.5 | 0.507 |
| 0.75 | 0.260 |
| 1.0 | 0.000 |
