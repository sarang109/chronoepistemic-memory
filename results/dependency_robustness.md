# P0.3: dependency robustness

20 test seeds x 6 change processes x 10 users, error cost 10, one question, oracle extraction. Cost per decision; intervals are 95% paired bootstrap over episodes. The links, their strengths, source reliabilities and the delays are made wrong one factor at a time; "no dependency tracking" and latest-wins get the same wrong reliabilities and delays.

| Factor | Level | SJR cost | Wrong acts | Abstained | Unneeded checks | Questions | vs correct knowledge [95% CI] | vs no dependency tracking [95% CI] | vs latest-wins [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| clean | - | 1.329 | 4.1% | 9.4% | 0.32 | 0.45 | +0.000 [+0.000, +0.000] | -0.124 [-0.141, -0.106] | -1.585 [-1.663, -1.509] |
| missing links | 10% | 1.329 | 4.2% | 9.3% | 0.32 | 0.45 | +0.001 [-0.006, +0.006] | -0.123 [-0.141, -0.106] | -1.584 [-1.663, -1.508] |
| missing links | 25% | 1.331 | 4.2% | 9.2% | 0.32 | 0.45 | +0.003 [-0.004, +0.010] | -0.121 [-0.138, -0.103] | -1.582 [-1.660, -1.506] |
| missing links | 50% | 1.337 | 4.4% | 8.9% | 0.33 | 0.45 | +0.008 [-0.001, +0.017] | -0.116 [-0.130, -0.101] | -1.577 [-1.654, -1.503] |
| incorrect links | 10% | 1.334 | 4.1% | 9.5% | 0.32 | 0.45 | +0.005 [+0.002, +0.009] | -0.118 [-0.137, -0.100] | -1.579 [-1.658, -1.503] |
| incorrect links | 25% | 1.335 | 4.1% | 9.6% | 0.32 | 0.45 | +0.007 [+0.002, +0.012] | -0.117 [-0.135, -0.099] | -1.578 [-1.657, -1.502] |
| incorrect links | 50% | 1.343 | 4.1% | 9.6% | 0.32 | 0.45 | +0.014 [+0.007, +0.022] | -0.109 [-0.128, -0.091] | -1.570 [-1.650, -1.494] |
| shock strength | -50% | 1.322 | 4.2% | 9.1% | 0.32 | 0.45 | -0.007 [-0.013, -0.001] | -0.130 [-0.147, -0.114] | -1.592 [-1.670, -1.515] |
| shock strength | -25% | 1.325 | 4.1% | 9.3% | 0.32 | 0.45 | -0.004 [-0.007, -0.000] | -0.127 [-0.144, -0.110] | -1.588 [-1.667, -1.512] |
| shock strength | -10% | 1.327 | 4.1% | 9.4% | 0.32 | 0.45 | -0.002 [-0.005, +0.000] | -0.125 [-0.142, -0.109] | -1.587 [-1.665, -1.510] |
| shock strength | +10% | 1.329 | 4.1% | 9.5% | 0.32 | 0.45 | +0.000 [-0.001, +0.002] | -0.123 [-0.141, -0.106] | -1.584 [-1.663, -1.508] |
| shock strength | +25% | 1.330 | 4.1% | 9.5% | 0.31 | 0.45 | +0.002 [-0.001, +0.005] | -0.122 [-0.140, -0.104] | -1.583 [-1.662, -1.507] |
| shock strength | +50% | 1.331 | 4.1% | 9.5% | 0.31 | 0.45 | +0.003 [-0.000, +0.006] | -0.121 [-0.139, -0.103] | -1.582 [-1.660, -1.506] |
| source reliability | -20% | 1.412 | 5.3% | 9.3% | 0.28 | 0.41 | +0.083 [+0.057, +0.109] | -0.114 [-0.132, -0.095] | -1.502 [-1.578, -1.425] |
| source reliability | -10% | 1.370 | 4.8% | 9.4% | 0.30 | 0.42 | +0.042 [+0.022, +0.061] | -0.115 [-0.133, -0.098] | -1.543 [-1.618, -1.467] |
| source reliability | +10% | 1.425 | 4.6% | 10.0% | 0.34 | 0.47 | +0.097 [+0.073, +0.120] | -0.102 [-0.118, -0.086] | -1.488 [-1.561, -1.416] |
| source reliability | +20% | 1.440 | 4.6% | 10.2% | 0.34 | 0.47 | +0.112 [+0.086, +0.137] | -0.098 [-0.115, -0.082] | -1.473 [-1.547, -1.399] |
| report delays | 25% late, 60 days | 1.448 | 4.5% | 10.4% | 0.34 | 0.48 | +0.000 [+0.000, +0.000] | -0.118 [-0.137, -0.100] | -1.622 [-1.709, -1.540] |
| report delays | 50% late, 60 days | 1.565 | 4.8% | 11.2% | 0.36 | 0.52 | +0.000 [+0.000, +0.000] | -0.104 [-0.123, -0.086] | -1.718 [-1.795, -1.638] |
| report delays | 25% late, 180 days | 1.486 | 4.4% | 11.1% | 0.35 | 0.49 | +0.000 [+0.000, +0.000] | -0.111 [-0.129, -0.093] | -1.662 [-1.750, -1.575] |
| report delays | 50% late, 180 days | 1.687 | 5.0% | 12.9% | 0.37 | 0.54 | +0.000 [+0.000, +0.000] | -0.087 [-0.107, -0.068] | -1.779 [-1.855, -1.700] |
| report delays | 75% late, 120 days | 1.835 | 5.5% | 14.0% | 0.40 | 0.59 | +0.000 [+0.000, +0.000] | -0.075 [-0.095, -0.055] | -1.855 [-1.935, -1.775] |

## Where SJR stops being reliably cheaper than no dependency tracking

| Factor | First level at which the interval reaches zero |
|---|---|
| missing links | none within the tested range |
| incorrect links | none within the tested range |
| shock strength | none within the tested range |
| source reliability | none within the tested range |
| report delays | none within the tested range |
