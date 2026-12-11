# Model spending by experiment and stage

Calls actually paid for (cached replies are free), at the prices in experiments/prices.json. "other" covers single-stage experiments, probes and the E3 attacker.

| Experiment | Stage | Model | Calls | Prompt tokens | Completion tokens | USD |
|---|---|---|---|---|---|---|
| e1 | other | gpt-6-luna | 3213 | 291762 | 379169 | 0.219 |
| e1 | other | gpt-6.1-terra | 1589 | 129450 | 98956 | 0.624 |
| e10 | extraction | gpt-6-luna | 198 | 62645 | 14635 | 0.014 |
| e2 | other | gpt-6-luna | 16743 | 3706661 | 5210135 | 2.976 |
| e2 | other | gpt-6.1-terra | 1639 | 389333 | 212937 | 1.454 |
| e3 | other | gpt-6-luna | 2038 | 271061 | 261412 | 0.158 |
| e3 | other | gpt-6.1-terra | 755 | 217116 | 30854 | 0.371 |
| e4 | extraction | gpt-6-luna | 26142 | 21672658 | 4510695 | 4.423 |
| e4 | judging | gpt-4o-2024-08-06 | 1656 | 291268 | 2765 | 0.756 |
| e4 | reading | gpt-6-luna | 2188 | 59315415 | 99081 | 5.971 |
| e6 | extraction | gpt-6-luna | 1174 | 6021776 | 1631855 | 1.418 |
| e6 | judging | gpt-6-luna | 5103 | 1243505 | 379032 | 0.314 |
| e6 | judging | gpt-6.1-terra | 90 | 22690 | 3793 | 0.042 |
| e6 | reading | gpt-6-luna | 6369 | 67742716 | 193284 | 6.871 |
| e6 | retrieval | gpt-6-luna | 210 | 580797 | 47589 | 0.082 |
| e7 | extraction | gpt-6-luna | 3162 | 16362193 | 1466306 | 2.368 |
| e7 | judging | gpt-6-luna | 6616 | 1900921 | 452082 | 0.416 |
| e7 | reading | gpt-6-luna | 1356 | 13664332 | 192958 | 1.463 |
| e7 | retrieval | gpt-6-luna | 400 | 2283561 | 64616 | 0.261 |
| e8 | extraction | gpt-6-luna | 5050 | 15181366 | 1543683 | 2.288 |
| e8 | judging | gpt-6.1-terra | 1065 | 1430492 | 194523 | 2.403 |
| e8 | reading | gpt-6-luna | 2910 | 10727278 | 612765 | 1.379 |
| probe | other | gpt-6-luna | 3 | 108819 | 227 | 0.011 |
| probe | other | gpt-6.1-terra | 2 | 150 | 47 | 0.000 |
| smoke | other | gpt-4o-2024-08-06 | 1 | 24 | 2 | 0.000 |
| smoke | other | gpt-6-luna | 1 | 23 | 4 | 0.000 |

| Stage | USD |
|---|---|
| extraction | 10.51 |
| judging | 3.93 |
| other | 5.81 |
| reading | 15.68 |
| retrieval | 0.34 |
| all | 36.28 |
