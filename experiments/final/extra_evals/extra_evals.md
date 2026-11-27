### Limit: variants of the final agents (final protocol)

| algorithm | variant | panel min | panel mean | station | maniac | nit | tag | lag | LBR |
|---|---|---|---|---|---|---|---|---|---|
| deepcfr | final agent | -423 (23) | -80 (23) | +271 (6) | +509 (50) | -340 (18) | -418 (22) | -422 (22) | 588 (37) |
| deepcfr | current0 | -295 (57) | +64 (48) | +405 (39) | +675 (102) | -261 (80) | -277 (45) | -220 (56) | 591 (43) |
| deepcfr | current1 | -342 (30) | +6 (86) | +425 (115) | +406 (370) | -186 (133) | -318 (34) | -296 (79) | 612 (130) |
| deepcfr_ext | final agent | -306 (17) | -41 (8) | +332 (18) | +321 (47) | -261 (7) | -306 (17) | -290 (23) | 523 (19) |
| deepcfr_ext | current0 | -342 (70) | -62 (28) | +411 (173) | +145 (304) | -277 (101) | -342 (70) | -247 (39) | 727 (243) |
| deepcfr_ext | current1 | -330 (81) | -15 (69) | +374 (7) | +317 (231) | -222 (103) | -300 (82) | -243 (147) | 597 (51) |
| ppo | final agent | -344 (38) | -217 (47) | +102 (62) | -314 (45) | -208 (54) | -318 (47) | -344 (38) | 725 (103) |
| ppo | greedy | -200 (37) | -44 (30) | +285 (181) | -73 (56) | -82 (122) | -186 (26) | -163 (52) | 601 (178) |
| ppo_ext | final agent | -251 (48) | -80 (17) | +205 (40) | -1 (165) | -179 (49) | -251 (48) | -172 (29) | 542 (148) |
| ppo_ext | greedy | -140 (66) | +78 (14) | +304 (78) | +356 (170) | -74 (70) | -140 (66) | -56 (34) | 552 (69) |
| nfsp | final agent | -1120 (45) | -385 (40) | +110 (19) | +773 (97) | -659 (52) | -1029 (45) | -1120 (45) | 1567 (94) |
| nfsp | best_response | -765 (122) | -76 (73) | +488 (11) | +1157 (179) | -524 (99) | -757 (119) | -742 (141) | 1215 (148) |
| nfsp_ext | final agent | -1036 (106) | -314 (33) | +271 (30) | +751 (116) | -591 (20) | -963 (53) | -1036 (106) | 1267 (64) |
| nfsp_ext | best_response | -632 (4) | +300 (22) | +525 (63) | +2576 (123) | -395 (28) | -632 (4) | -572 (29) | 1028 (124) |

### Limit: does tuning pay off? Start configuration vs the selected winner

| algorithm | configuration | panel min | panel mean | LBR | winner vs start, head-to-head |
|---|---|---|---|---|---|
| dqn | winner (final agent) | -1136 (122) | -604 (37) | 1359 (9) |  |
| dqn | start configuration (trial 0) | -1390 (815) | -850 (612) | 2367 (1507) | -18 ± 26 (card noise only) |
| ppo | winner (final agent) | -344 (38) | -217 (47) | 725 (103) |  |
| ppo | start configuration (trial 0) | -684 (299) | -399 (113) | 832 (351) | +181 ± 14 (card noise only) |
| deepcfr | winner (final agent) | -423 (23) | -80 (23) | 588 (37) |  |
| deepcfr | start configuration (trial 0) | -463 (40) | -33 (26) | 551 (78) | -91 ± 17 (card noise only) |

### Leduc: exact values of the variants

| algorithm | variant | exploitability | vs CFR+ | vs random |
|---|---|---|---|---|
| deepcfr | final agent | 175 (10) | -27 (3) | +710 (8) |
| deepcfr | current0 | 1033 (609) | -37 (44) | +828 (142) |
| deepcfr | current1 | 1072 (501) | -41 (14) | +683 (121) |
| ppo | final agent | 813 (183) | -165 (89) | +837 (66) |
| ppo | greedy | 1000 (231) | -149 (122) | +879 (80) |
| nfsp | final agent | 315 (16) | -145 (8) | +943 (18) |
| nfsp | best_response | 822 (107) | -81 (43) | +981 (67) |

mbb/hand, mean (sd over the three seeds). Limit: held-out panel 5000 duplicate deals per member, LBR 5000 deals; final agents from experiments/final/results.json (same protocol).
