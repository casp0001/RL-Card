### Hand-strength observation ablation, PPO (ppo_v2 trial 35), mean (sd) over seeds [1042, 1043, 1044]

| arm | P(fold | check free) | panel min | panel mean | vs random | vs station | vs maniac | vs nit | vs tag | vs lag | LBR | VPIP | PFR | fold facing a bet | AF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A: original (rich observation) | 5.9% (sd 2.1) | -319 (sd 22) | -196 (sd 30) | +1079 (sd 175) | +98 (sd 47) | -261 (sd 34) | -198 (sd 62) | -305 (sd 46) | -313 (sd 16) | +813 (sd 132) | 76% (sd 8) | 45% (sd 13) | 20% (sd 5) | 2.95 (sd 0.98) |
| C: retrained with the hand-strength features (rich_hs) | 2.6% (sd 2.9) | -602 (sd 418) | -105 (sd 54) | +1220 (sd 560) | +109 (sd 257) | +404 (sd 1047) | -209 (sd 214) | -400 (sd 525) | -427 (sd 555) | +1005 (sd 636) | 87% (sd 11) | 54% (sd 13) | 16% (sd 6) | 7.97 (sd 4.72) |

Held-out panel (2000 duplicate deals per bot, FINAL_PANEL_SEED), LBR (1000 deals, lower = less exploitable), style from 500 deals against tag. mbb/hand.

### Paired differences per seed (mean (sd) over seeds)

| difference | panel min | panel mean | LBR (negative = less exploitable) |
|---|---|---|---|
| C - A | -282 (sd 440) | +91 (sd 74) | +193 (sd 583) |

### Head-to-head (2000 duplicate deals per pair, mean over seed pairs)

| match | row wins (mbb/hand) |
|---|---|
| C vs A | +193 ± 47 |
| A vs deepcfr | +65 ± 42 |
| C vs deepcfr | +210 ± 55 |

± counts the training seeds of both sides as the random units plus the card noise.

### Training-time panel score (mean of the last 3 evaluations, tuning deals)

| arm | score | training hours |
|---|---|---|
| A: original (rich observation) | -285 (sd 39) |  |
| C: retrained | -1058 (sd 776) | 2.9 (sd 0.2) |

### Spearman correlation of equity (vs a random hand) and P(fold | facing a bet), match against tag

| arm | pre-flop | flop and turn | river |
|---|---|---|---|
| A: original (rich observation) | -0.89 (sd 0.00) | -0.66 (sd 0.01) | -0.63 (sd 0.05) |
| C: retrained with the hand-strength features (rich_hs) | -0.84 (sd 0.16) | -0.89 (sd 0.02) | -0.88 (sd 0.03) |

Close to -1: folds weak hands and continues with strong ones.
