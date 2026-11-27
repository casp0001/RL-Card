### Panel B: held-out opponents

| algorithm | seeds | chart | trapper | weaktight | panel B min | learned mean | panel min (main) |
|---|---|---|---|---|---|---|---|
| DQN | 3 | -186 (33) | -523 (41) | +218 (43) | -523 (41) | -94 (16) | -1136 (122) |
| PPO | 3 | +29 (65) | -265 (44) | +351 (125) | -265 (44) | +41 (64) | -344 (38) |
| PPO ext. | 3 | +52 (69) | -133 (20) | +368 (83) | -133 (20) | +163 (52) | -251 (48) |
| NFSP | 3 | -504 (37) | -794 (49) | +225 (40) | -794 (49) | -75 (18) | -1120 (45) |
| NFSP ext. | 3 | -515 (23) | -778 (5) | +206 (24) | -778 (5) | +46 (85) | -1036 (106) |
| Deep CFR | 3 | -181 (17) | -382 (24) | +108 (32) | -382 (24) | +112 (20) | -423 (23) |
| Deep CFR ext. | 3 | -12 (25) | -294 (33) | +269 (30) | -294 (33) | +132 (15) | -306 (17) |

mbb/hand, mean (sd over seeds). Rule-based bots: 5000 duplicate deals per match; panel B min = lowest of chart, trapper, weaktight. Learned: the non-winning finalists (seed 1042). Deals from seed 60,000,000.

### Against the learned opponents

| algorithm | dqn_t0 | dqn_t19 | ppo_t0 | ppo_t32 | nfsp_t17 | nfsp_t44 | deepcfr_t0 | deepcfr_t24 |
|---|---|---|---|---|---|---|---|---|
| DQN | +210 (118) | -93 (60) | -28 (39) | -14 (53) | -222 (77) | -94 (18) | -310 (44) | -196 (21) |
| PPO | +198 (136) | -7 (72) | +46 (51) | +60 (101) | -4 (103) | -21 (131) | -5 (64) | +63 (38) |
| PPO ext. | +383 (73) | +150 (51) | +145 (56) | +173 (76) | +78 (111) | +135 (110) | +81 (78) | +159 (29) |
| NFSP | +278 (41) | -42 (6) | -77 (33) | -213 (31) | +24 (33) | -80 (138) | -250 (43) | -239 (49) |
| NFSP ext. | +275 (67) | +67 (79) | -67 (57) | -44 (113) | +231 (175) | +202 (189) | -145 (51) | -154 (105) |
| Deep CFR | +296 (19) | +105 (57) | -17 (22) | +98 (19) | +184 (9) | +261 (64) | -39 (23) | +4 (9) |
| Deep CFR ext. | +432 (60) | +131 (64) | +10 (26) | +114 (29) | +118 (13) | +190 (6) | -29 (11) | +94 (8) |

### Spearman rank correlation over 21 agents

| measure | with | Spearman |
|---|---|---|
| panel B min | panel min | +0.88 |
| panel B min | -LBR | +0.75 |
| learned mean | panel min | +0.71 |
| learned mean | -LBR | +0.84 |
| learned mean | panel B min | +0.61 |
