# P0.4: calibration benchmark

Confidence in the most probable value of a slot, against whether it is right. Test: slot-world seeds 1200-1319 (never fitted); recalibration (isotonic) fitted on seeds 1500-1539. Costs: wrong act 10, abstain 5, check 1 ("no check": no check offered).

## oracle parameters, raw

| World | System | Brier | NLL | ECE | Accuracy | Mean conf. | Risk at 25% / 50% coverage | Risk-cov. area | Cost, no check (regret) | Cost, with check (regret) |
|---|---|---|---|---|---|---|---|---|---|---|
| strongly coupled chain of two, 4 values | coupled HMM | 0.2007 | 0.588 | 0.018 | 0.474 | 0.480 | 0.196 / 0.340 | 0.324 | 4.175 (0.043) | 0.998 (0.009) |
| strongly coupled chain of two, 4 values | SJR | 0.2000 | 0.587 | 0.025 | 0.465 | 0.486 | 0.206 / 0.340 | 0.332 | 4.186 (0.026) | 0.997 (0.011) |
| strongly coupled chain of two, 4 values | independent filters | 0.2390 | 0.678 | 0.106 | 0.470 | 0.568 | 0.317 / 0.400 | 0.383 | 4.604 (0.151) | 1.050 (0.059) |
| strongly coupled chain of two, 4 values | latest wins | 0.3016 | 0.853 | 0.232 | 0.463 | 0.688 | 0.416 / 0.448 | 0.446 | 4.922 (0.230) | 2.192 (1.192) |
| chain of two, 4 values | coupled HMM | 0.2019 | 0.588 | 0.024 | 0.529 | 0.527 | 0.173 / 0.280 | 0.273 | 3.906 (0.035) | 0.968 (0.003) |
| chain of two, 4 values | SJR | 0.2120 | 0.610 | 0.044 | 0.534 | 0.534 | 0.190 / 0.290 | 0.283 | 3.980 (0.031) | 0.975 (0.005) |
| chain of two, 4 values | independent filters | 0.2168 | 0.620 | 0.065 | 0.533 | 0.583 | 0.190 / 0.306 | 0.286 | 4.107 (0.084) | 0.972 (0.005) |
| chain of two, 4 values | latest wins | 0.2961 | 0.843 | 0.227 | 0.519 | 0.732 | 0.387 / 0.404 | 0.407 | 4.570 (0.075) | 2.259 (1.259) |
| chain of three, 3 values | coupled HMM | 0.2156 | 0.619 | 0.022 | 0.537 | 0.525 | 0.197 / 0.307 | 0.293 | 4.026 (0.003) | 0.995 (0.013) |
| chain of three, 3 values | SJR | 0.2241 | 0.637 | 0.046 | 0.540 | 0.556 | 0.217 / 0.324 | 0.304 | 4.169 (0.060) | 0.994 (0.002) |
| chain of three, 3 values | independent filters | 0.2262 | 0.642 | 0.062 | 0.539 | 0.593 | 0.226 / 0.325 | 0.305 | 4.202 (0.088) | 0.995 (0.003) |
| chain of three, 3 values | latest wins | 0.2855 | 0.816 | 0.196 | 0.536 | 0.731 | 0.417 / 0.389 | 0.407 | 4.399 (0.000) | 2.158 (1.158) |
| fan-out of three, 3 values | coupled HMM | 0.2120 | 0.611 | 0.018 | 0.506 | 0.520 | 0.209 / 0.325 | 0.311 | 4.106 (0.006) | 0.990 (0.006) |
| fan-out of three, 3 values | SJR | 0.2186 | 0.626 | 0.021 | 0.511 | 0.532 | 0.224 / 0.340 | 0.320 | 4.197 (0.022) | 0.998 (0.012) |
| fan-out of three, 3 values | independent filters | 0.2224 | 0.635 | 0.070 | 0.509 | 0.579 | 0.226 / 0.327 | 0.319 | 4.258 (0.133) | 1.001 (0.014) |
| fan-out of three, 3 values | latest wins | 0.2940 | 0.834 | 0.210 | 0.505 | 0.714 | 0.381 / 0.421 | 0.415 | 4.650 (0.112) | 2.163 (1.163) |

## oracle parameters, recalibrated

| World | System | Brier | NLL | ECE | Accuracy | Mean conf. | Risk at 25% / 50% coverage | Risk-cov. area | Cost, no check (regret) | Cost, with check (regret) |
|---|---|---|---|---|---|---|---|---|---|---|
| strongly coupled chain of two, 4 values | coupled HMM | 0.2051 | 0.604 | 0.050 | 0.474 | 0.480 | 0.200 / 0.340 | 0.324 | 4.172 (0.034) | 1.028 (0.036) |
| strongly coupled chain of two, 4 values | SJR | 0.2007 | 0.590 | 0.036 | 0.465 | 0.459 | 0.207 / 0.340 | 0.331 | 4.180 (0.000) | 1.008 (0.016) |
| strongly coupled chain of two, 4 values | independent filters | 0.2285 | 0.651 | 0.043 | 0.470 | 0.459 | 0.318 / 0.403 | 0.385 | 4.491 (0.016) | 0.996 (0.000) |
| strongly coupled chain of two, 4 values | latest wins | 0.2383 | 0.671 | 0.035 | 0.463 | 0.459 | 0.416 / 0.448 | 0.446 | 4.692 (0.000) | 1.000 (0.000) |
| chain of two, 4 values | coupled HMM | 0.2054 | 0.602 | 0.044 | 0.529 | 0.573 | 0.174 / 0.278 | 0.276 | 3.917 (0.040) | 0.994 (0.005) |
| chain of two, 4 values | SJR | 0.2190 | 0.636 | 0.082 | 0.534 | 0.558 | 0.193 / 0.291 | 0.288 | 3.951 (0.000) | 1.012 (0.024) |
| chain of two, 4 values | independent filters | 0.2147 | 0.616 | 0.047 | 0.533 | 0.564 | 0.192 / 0.315 | 0.287 | 4.041 (0.000) | 0.992 (0.023) |
| chain of two, 4 values | latest wins | 0.2400 | 0.673 | 0.025 | 0.519 | 0.543 | 0.387 / 0.404 | 0.407 | 4.495 (0.000) | 1.000 (0.000) |
| chain of three, 3 values | coupled HMM | 0.2163 | 0.623 | 0.022 | 0.537 | 0.520 | 0.196 / 0.310 | 0.295 | 4.028 (0.001) | 0.993 (0.010) |
| chain of three, 3 values | SJR | 0.2242 | 0.642 | 0.044 | 0.540 | 0.508 | 0.218 / 0.326 | 0.310 | 4.141 (0.008) | 0.993 (0.001) |
| chain of three, 3 values | independent filters | 0.2234 | 0.641 | 0.029 | 0.539 | 0.516 | 0.223 / 0.339 | 0.311 | 4.153 (0.000) | 0.994 (0.001) |
| chain of three, 3 values | latest wins | 0.2434 | 0.680 | 0.038 | 0.536 | 0.498 | 0.417 / 0.389 | 0.407 | 4.470 (0.071) | 1.000 (0.000) |
| fan-out of three, 3 values | coupled HMM | 0.2157 | 0.620 | 0.053 | 0.506 | 0.551 | 0.209 / 0.323 | 0.312 | 4.146 (0.036) | 0.989 (0.000) |
| fan-out of three, 3 values | SJR | 0.2211 | 0.633 | 0.039 | 0.511 | 0.545 | 0.229 / 0.338 | 0.322 | 4.274 (0.084) | 1.003 (0.014) |
| fan-out of three, 3 values | independent filters | 0.2213 | 0.633 | 0.056 | 0.509 | 0.549 | 0.231 / 0.350 | 0.324 | 4.213 (0.005) | 0.996 (0.006) |
| fan-out of three, 3 values | latest wins | 0.2413 | 0.675 | 0.019 | 0.505 | 0.523 | 0.381 / 0.421 | 0.415 | 4.650 (0.112) | 1.000 (0.000) |

## fitted parameters, raw

| World | System | Brier | NLL | ECE | Accuracy | Mean conf. | Risk at 25% / 50% coverage | Risk-cov. area | Cost, no check (regret) | Cost, with check (regret) |
|---|---|---|---|---|---|---|---|---|---|---|
| strongly coupled chain of two, 4 values | coupled HMM | 0.2003 | 0.587 | 0.014 | 0.470 | 0.474 | 0.199 / 0.346 | 0.328 | 4.184 (0.040) | 0.994 (0.006) |
| strongly coupled chain of two, 4 values | SJR | 0.2015 | 0.589 | 0.013 | 0.471 | 0.477 | 0.203 / 0.345 | 0.328 | 4.189 (0.019) | 0.994 (0.005) |
| strongly coupled chain of two, 4 values | independent filters | 0.2030 | 0.593 | 0.020 | 0.471 | 0.484 | 0.203 / 0.348 | 0.330 | 4.211 (0.037) | 0.994 (0.005) |
| strongly coupled chain of two, 4 values | latest wins | 0.3016 | 0.853 | 0.232 | 0.463 | 0.688 | 0.416 / 0.448 | 0.446 | 4.922 (0.230) | 2.192 (1.192) |
| chain of two, 4 values | coupled HMM | 0.2034 | 0.591 | 0.021 | 0.530 | 0.515 | 0.177 / 0.281 | 0.274 | 3.899 (0.003) | 0.969 (0.003) |
| chain of two, 4 values | SJR | 0.2055 | 0.596 | 0.031 | 0.532 | 0.521 | 0.178 / 0.280 | 0.275 | 3.902 (0.014) | 0.970 (0.003) |
| chain of two, 4 values | independent filters | 0.2059 | 0.597 | 0.028 | 0.532 | 0.506 | 0.182 / 0.286 | 0.275 | 3.905 (0.014) | 0.969 (0.002) |
| chain of two, 4 values | latest wins | 0.2961 | 0.843 | 0.227 | 0.519 | 0.732 | 0.387 / 0.404 | 0.407 | 4.570 (0.075) | 2.259 (1.259) |
| chain of three, 3 values | coupled HMM | 0.2164 | 0.621 | 0.024 | 0.537 | 0.514 | 0.197 / 0.314 | 0.294 | 4.054 (0.009) | 0.998 (0.016) |
| chain of three, 3 values | SJR | 0.2181 | 0.624 | 0.025 | 0.540 | 0.517 | 0.203 / 0.311 | 0.295 | 4.058 (0.011) | 0.997 (0.013) |
| chain of three, 3 values | independent filters | 0.2181 | 0.624 | 0.025 | 0.540 | 0.517 | 0.203 / 0.311 | 0.295 | 4.058 (0.011) | 0.997 (0.013) |
| chain of three, 3 values | latest wins | 0.2855 | 0.816 | 0.196 | 0.536 | 0.731 | 0.417 / 0.389 | 0.407 | 4.399 (0.000) | 2.158 (1.158) |
| fan-out of three, 3 values | coupled HMM | 0.2130 | 0.614 | 0.025 | 0.505 | 0.530 | 0.212 / 0.332 | 0.314 | 4.145 (0.031) | 0.993 (0.006) |
| fan-out of three, 3 values | SJR | 0.2173 | 0.623 | 0.020 | 0.511 | 0.528 | 0.219 / 0.335 | 0.317 | 4.178 (0.015) | 0.994 (0.007) |
| fan-out of three, 3 values | independent filters | 0.2168 | 0.622 | 0.029 | 0.511 | 0.539 | 0.215 / 0.336 | 0.315 | 4.177 (0.044) | 0.995 (0.007) |
| fan-out of three, 3 values | latest wins | 0.2940 | 0.834 | 0.210 | 0.505 | 0.714 | 0.381 / 0.421 | 0.415 | 4.650 (0.112) | 2.163 (1.163) |

## fitted parameters, recalibrated

| World | System | Brier | NLL | ECE | Accuracy | Mean conf. | Risk at 25% / 50% coverage | Risk-cov. area | Cost, no check (regret) | Cost, with check (regret) |
|---|---|---|---|---|---|---|---|---|---|---|
| strongly coupled chain of two, 4 values | coupled HMM | 0.2018 | 0.595 | 0.025 | 0.470 | 0.474 | 0.196 / 0.347 | 0.328 | 4.171 (0.018) | 1.026 (0.030) |
| strongly coupled chain of two, 4 values | SJR | 0.2048 | 0.603 | 0.040 | 0.471 | 0.464 | 0.198 / 0.350 | 0.330 | 4.182 (0.001) | 1.026 (0.031) |
| strongly coupled chain of two, 4 values | independent filters | 0.2065 | 0.607 | 0.052 | 0.471 | 0.462 | 0.203 / 0.352 | 0.331 | 4.243 (0.042) | 1.026 (0.031) |
| strongly coupled chain of two, 4 values | latest wins | 0.2383 | 0.671 | 0.035 | 0.463 | 0.459 | 0.416 / 0.448 | 0.446 | 4.692 (0.000) | 1.000 (0.000) |
| chain of two, 4 values | coupled HMM | 0.2103 | 0.612 | 0.065 | 0.530 | 0.560 | 0.177 / 0.282 | 0.277 | 4.112 (0.207) | 0.992 (0.005) |
| chain of two, 4 values | SJR | 0.2137 | 0.619 | 0.075 | 0.532 | 0.564 | 0.174 / 0.284 | 0.278 | 4.195 (0.298) | 0.994 (0.009) |
| chain of two, 4 values | independent filters | 0.2141 | 0.619 | 0.075 | 0.532 | 0.567 | 0.174 / 0.289 | 0.279 | 4.138 (0.236) | 0.995 (0.013) |
| chain of two, 4 values | latest wins | 0.2400 | 0.673 | 0.025 | 0.519 | 0.543 | 0.387 / 0.404 | 0.407 | 4.495 (0.000) | 1.000 (0.000) |
| chain of three, 3 values | coupled HMM | 0.2170 | 0.625 | 0.027 | 0.537 | 0.512 | 0.203 / 0.321 | 0.298 | 4.119 (0.071) | 0.985 (0.000) |
| chain of three, 3 values | SJR | 0.2195 | 0.630 | 0.034 | 0.540 | 0.509 | 0.206 / 0.319 | 0.299 | 4.117 (0.064) | 0.990 (0.004) |
| chain of three, 3 values | independent filters | 0.2195 | 0.630 | 0.034 | 0.540 | 0.509 | 0.206 / 0.319 | 0.299 | 4.117 (0.064) | 0.990 (0.004) |
| chain of three, 3 values | latest wins | 0.2434 | 0.680 | 0.038 | 0.536 | 0.498 | 0.417 / 0.389 | 0.407 | 4.470 (0.071) | 1.000 (0.000) |
| fan-out of three, 3 values | coupled HMM | 0.2176 | 0.625 | 0.056 | 0.505 | 0.552 | 0.226 / 0.333 | 0.317 | 4.181 (0.062) | 0.991 (0.000) |
| fan-out of three, 3 values | SJR | 0.2208 | 0.632 | 0.047 | 0.511 | 0.547 | 0.230 / 0.344 | 0.319 | 4.220 (0.039) | 0.993 (0.003) |
| fan-out of three, 3 values | independent filters | 0.2200 | 0.630 | 0.051 | 0.511 | 0.548 | 0.223 / 0.331 | 0.317 | 4.240 (0.100) | 0.993 (0.003) |
| fan-out of three, 3 values | latest wins | 0.2413 | 0.675 | 0.019 | 0.505 | 0.523 | 0.381 / 0.421 | 0.415 | 4.650 (0.112) | 1.000 (0.000) |

## Paired differences in binary Brier (pooled over worlds; 95% bootstrap over episodes)

| Condition and comparison | Difference [95% CI] | p |
|---|---|---|
| oracle parameters: SJR minus independent filters, raw | -0.0124 [-0.0163, -0.0087] | 0.0004 |
| oracle parameters: SJR recalibrated minus raw | +0.0026 [+0.0012, +0.0040] | 0.0008 |
| oracle parameters: SJR minus coupled HMM, raw | +0.0061 [+0.0036, +0.0087] | 0.0004 |
| fitted parameters: SJR minus independent filters, raw | -0.0003 [-0.0010, +0.0003] | 0.2707 |
| fitted parameters: SJR recalibrated minus raw | +0.0041 [+0.0029, +0.0053] | 0.0004 |
| fitted parameters: SJR minus coupled HMM, raw | +0.0023 [+0.0009, +0.0038] | 0.0016 |
