# P1.4: generalization to worlds that were not tuned on

Error cost 10, one question, oracle extraction; 20 test seeds x 6 change processes x 10 users per variant. Retuned = tuned on development seeds [0, 1, 2, 3, 4] of the variant itself. Differences are cost per decision with 95% paired bootstrap intervals over episodes; negative favours SJR.

| Variant | Group | Cost: SJR transferred | SJR retuned | no dependency tracking, transferred | latest-wins | SJR minus no tracking, transferred [95% CI] | same, retuned | Cost of transfer [95% CI] |
|---|---|---|---|---|---|---|---|---|
| original world | control | 1.363 | 1.364 | 1.512 | 2.903 | -0.149 [-0.170, -0.128] | -0.148 [-0.169, -0.127] | -0.001 [-0.003, +0.000] |
| no dependencies | structure | 1.193 | 1.193 | 1.307 | 2.660 | -0.114 [-0.126, -0.103] | -0.114 [-0.127, -0.103] | -0.000 [-0.003, +0.003] |
| chain of three | structure | 1.524 | 1.525 | 1.593 | 3.156 | -0.069 [-0.088, -0.050] | -0.079 [-0.098, -0.060] | -0.001 [-0.004, +0.002] |
| one parent, four dependents | structure | 1.425 | 1.423 | 1.580 | 3.066 | -0.155 [-0.177, -0.133] | -0.157 [-0.178, -0.136] | +0.002 [-0.003, +0.007] |
| weaker links (x0.5) | strength | 1.328 | 1.312 | 1.431 | 2.768 | -0.103 [-0.123, -0.083] | -0.117 [-0.135, -0.099] | +0.016 [+0.008, +0.024] |
| certain links (strength 1) | strength | 1.350 | 1.353 | 1.495 | 2.902 | -0.144 [-0.161, -0.128] | -0.144 [-0.160, -0.128] | -0.003 [-0.007, +0.001] |
| facts change 4x faster | dynamics | 2.114 | 2.111 | 2.214 | 4.460 | -0.099 [-0.119, -0.080] | -0.109 [-0.129, -0.091] | +0.003 [+0.001, +0.006] |
| facts change 4x slower | dynamics | 0.694 | 0.693 | 0.823 | 1.952 | -0.129 [-0.146, -0.112] | -0.111 [-0.128, -0.094] | +0.001 [-0.002, +0.004] |
| sources less reliable (-0.15) | sources | 1.851 | 1.625 | 1.879 | 4.049 | -0.028 [-0.053, -0.003] | -0.080 [-0.101, -0.059] | +0.225 [+0.189, +0.262] |
| chain, faster, less reliable | combined | 2.569 | 2.449 | 2.605 | 5.409 | -0.036 [-0.052, -0.019] | -0.053 [-0.071, -0.034] | +0.120 [+0.092, +0.146] |
| unseen combination: change x2 speed, links x0.5, sources -0.15 | combination | 2.251 | 2.018 | 2.287 | 4.708 | -0.035 [-0.058, -0.012] | -0.078 [-0.100, -0.057] | +0.233 [+0.200, +0.267] |
| unseen combination: change x2 speed, links x0.5, sources +0.00 | combination | 1.705 | 1.695 | 1.801 | 3.497 | -0.096 [-0.116, -0.076] | -0.134 [-0.154, -0.113] | +0.009 [-0.001, +0.019] |
| unseen combination: change x2 speed, links certain, sources -0.15 | combination | 2.228 | 2.072 | 2.257 | 4.791 | -0.029 [-0.049, -0.010] | -0.091 [-0.117, -0.066] | +0.156 [+0.123, +0.188] |
| unseen combination: change x2 speed, links certain, sources +0.00 | combination | 1.731 | 1.733 | 1.872 | 3.635 | -0.141 [-0.161, -0.122] | -0.157 [-0.177, -0.137] | -0.002 [-0.006, +0.003] |
| unseen combination: change x0.5 speed, links x0.5, sources -0.15 | combination | 1.525 | 1.226 | 1.512 | 3.642 | +0.013 [-0.011, +0.037] | -0.085 [-0.102, -0.068] | +0.299 [+0.263, +0.334] |
| unseen combination: change x0.5 speed, links x0.5, sources +0.00 | combination | 0.970 | 0.954 | 1.072 | 2.295 | -0.102 [-0.118, -0.086] | -0.099 [-0.114, -0.085] | +0.016 [+0.007, +0.025] |
| unseen combination: change x0.5 speed, links certain, sources -0.15 | combination | 1.553 | 1.305 | 1.576 | 3.673 | -0.023 [-0.047, +0.001] | -0.083 [-0.104, -0.062] | +0.248 [+0.215, +0.280] |
| unseen combination: change x0.5 speed, links certain, sources +0.00 | combination | 1.012 | 1.015 | 1.159 | 2.377 | -0.147 [-0.164, -0.130] | -0.141 [-0.160, -0.122] | -0.003 [-0.006, +0.000] |

SJR carries over (transferred SJR cheaper than the transferred memory without dependency tracking, interval below zero) in 16 of 18 variants.
