### Snapshot-pool ablation, PPO (ppo_v2 trial 35), mean (sd) over seeds [1042, 1043, 1044]

| arm | P(fold | check free) | panel min | panel mean | vs random | vs station | vs maniac | vs nit | vs tag | vs lag | LBR | VPIP | PFR | fold facing a bet | AF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A: original (newest snapshot only) | 5.9% (sd 2.1) | -319 (sd 22) | -196 (sd 30) | +1079 (sd 175) | +98 (sd 47) | -261 (sd 34) | -198 (sd 62) | -305 (sd 46) | -313 (sd 16) | +813 (sd 132) | 76% (sd 8) | 45% (sd 13) | 20% (sd 5) | 2.95 (sd 0.98) |
| C: retrained against a pool of the 20 newest snapshots (newest half of the time) | 5.3% (sd 5.4) | -356 (sd 51) | -92 (sd 19) | +1242 (sd 359) | +336 (sd 114) | +132 (sd 103) | -275 (sd 123) | -352 (sd 45) | -304 (sd 35) | +666 (sd 201) | 81% (sd 12) | 24% (sd 15) | 13% (sd 13) | 2.51 (sd 1.43) |

Held-out panel (2000 duplicate deals per bot, FINAL_PANEL_SEED), LBR (1000 deals, lower = less exploitable), style from 500 deals against tag. mbb/hand.

### Paired differences per seed (mean (sd) over seeds)

| difference | panel min | panel mean | LBR (negative = less exploitable) |
|---|---|---|---|
| C - A | -36 (sd 70) | +103 (sd 26) | -147 (sd 332) |

### Head-to-head (2000 duplicate deals per pair, mean over seed pairs)

| match | row wins (mbb/hand) |
|---|---|
| C vs A | -1 ± 44 |
| A vs deepcfr | +65 ± 42 |
| C vs deepcfr | +91 ± 65 |

± counts the training seeds of both sides as the random units plus the card noise.

### Training-time panel score (mean of the last 3 evaluations, tuning deals)

| arm | score | training hours |
|---|---|---|
| A: original (newest snapshot only) | -285 (sd 39) |  |
| C: retrained | -434 (sd 130) | 0.5 (sd 0.0) |

### Spearman correlation of equity (vs a random hand) and P(fold | facing a bet), match against tag

| arm | pre-flop | flop and turn | river |
|---|---|---|---|
| A: original (newest snapshot only) | -0.89 (sd 0.00) | -0.66 (sd 0.01) | -0.63 (sd 0.05) |
| C: retrained against a pool of the 20 newest snapshots (newest half of the time) | -0.36 (sd 0.83) | -0.39 (sd 0.49) | -0.42 (sd 0.32) |

Close to -1: folds weak hands and continues with strong ones.
