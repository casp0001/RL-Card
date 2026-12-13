# Deep reinforcement learning for heads-up Texas Hold'em

Experiment code for the bachelor thesis

> Časar, P. (2026). *Performance comparison of deep reinforcement learning
> architectures for Texas hold'em* [Bachelor thesis]. Prague University of
> Economics and Business, Faculty of Informatics and Statistics.
> Supervisor: Ing. Ondřej Vadinský, Ph.D.

The thesis compares four algorithms, **DQN**, **PPO**, **NFSP** and **Deep CFR**,
in RLCard's Leduc Hold'em and heads-up Limit Hold'em. Every algorithm is tuned
with Optuna, and the selected configuration is trained with five seeds. The
agents are evaluated by:

- the exact exploitability (Leduc);
- the local best response (LBR, a lower bound on exploitability; Limit);
- a panel of rule-based opponents;
- a head-to-head round robin on duplicate deals.

This repository contains the agents, the training, tuning and evaluation
scripts, and the result files from which the tables and figures of the thesis
were produced. The trained model checkpoints are archived separately on Zenodo
(see [Data and models](#data-and-models)).

## Requirements

The experiments ran on Windows 11, on the CPU only:

| Package | Version |
|---|---|
| Python | 3.14 |
| PyTorch | 2.14 (CPU) |
| RLCard | 1.2.0 |
| NumPy | 2.5 |
| Optuna | 4.9 |
| SciPy | 1.18 |
| pandas | 3.0 |
| matplotlib | 3.11 |

```
pip install torch==2.14.0 rlcard==1.2.0 numpy scipy pandas matplotlib optuna
```

RLCard 1.2.0 has two bugs in Limit Hold'em that affect the observation and
Deep CFR's tree traversal. `rlcard_patches.py` fixes them, together with a
speed-up of `step_back`. It is imported by `functions.py`, so every training
and evaluation script applies the fixes automatically. The installed RLCard
package itself is not modified.

All scripts are run from the repository root. The tests run with
`python -m pytest`.

## Repository layout

| Path | Content |
|---|---|
| `dqn_agent_relu.py`, `dqn_agent_XPU.py` | DQN agent (double DQN target), derived from RLCard |
| `ppo_agent.py` | PPO agent (clipped objective, GAE, action masking) |
| `nfsp_agent_XPU.py` | NFSP agent, derived from RLCard |
| `deep_cfr_agent_new.py` | Deep CFR agent (PyTorch), derived from RLCard / OpenSpiel |
| `limit_*_selfplay*.py`, `limit_deepcfr_train_custom.py` | training scripts of the four algorithms (both games) |
| `self_play.py`, `functions.py` | frozen-copy self-play, warm-up against the honest agent |
| `obs_encoding.py` | the 153-value observation for Limit Hold'em (Table 4.1 of the thesis) |
| `hand_strength.py` | hand-strength features (ablation) |
| `equity_agent.py` | equity-based rule-based agent (nit, tag, lag) |
| `eval_panel.py` | evaluation panel (random, station, maniac, nit, tag, lag), duplicate deals |
| `panel_b.py` | second panel (chart, trapper, weak-tight) |
| `honest_agent_limited.py` | the honest agent, used only for the warm-up |
| `exploitability.py` | local best response (LBR) for Limit Hold'em |
| `lbr_paper.py` | LBR with the raise rule of the original algorithm, a check on the final agents (results in `experiments/final5/lbr_paper/`) |
| `leduc.py` | exact exploitability, CFR+ and exact head-to-head results in Leduc Hold'em |
| `agent_loading.py` | loads any saved agent as a frozen policy |
| `tune.py`, `tune_spaces.py` | Optuna tuning (TPE, successive halving) and search spaces |
| `heldout_eval.py`, `final_evaluation.py` | held-out evaluation and the final protocol |
| `behaviour_tracker.py` | playing statistics (PFR, 3-bet, fold rates, WTSD, ...) |
| `experiments/run_*.py` | pipelines for finalists, extra seeds, extended runs, ablations, robustness checks |
| `experiments/analysis/` | scripts that compute the numbers in the thesis text |
| `experiments/tune/<study>/` | tuning studies: configuration, Optuna journal, logs and results of every trial |
| `experiments/final5/` | final evaluation (five seeds of the standard runs, three of the extended runs) |
| `experiments/final/`, `experiments/final_configs/` | older three-seed evaluation (cost and tuning-value tables), configuration sensitivity |
| `experiments/ablation_*` | ablation results |
| `legacy/` | early experiments before the bug fixes; not used in the thesis |
| `*_gui.py`, `hand_*.py`, `play_gui.py` | optional tools for watching training and browsing hands (`docs/GUI_GUIDE.md`) |

## Tuning studies used in the thesis

| Algorithm | Limit Hold'em study (winner trial) | Leduc Hold'em study (winner trial) |
|---|---|---|
| DQN | `dqn_v1` (trial 7) | `leduc_dqn_v1` (trial 22) |
| PPO | `ppo_v2` (trial 35) | `leduc_ppo_v1` (trial 27) |
| NFSP | `nfsp_v3` (trial 33) | `leduc_nfsp_v1` (trial 27) |
| Deep CFR | `deepcfr_v1` (trial 27) | `leduc_deepcfr_v1` (trial 15) |

`nfsp_v1` and `nfsp_v2` are the invalid NFSP studies described in Section 4.6.3
(diverged Q-network), and `ppo_v1` is an earlier PPO study. Their results are
not part of the comparison.

Within a study, the runs are stored as follows:

| Folder | Runs |
|---|---|
| `finalists/trial_<n>/seed_<s>/` | three finalist configurations, seeds 1042–1044 |
| `extra_seeds/trial_<n>/seed_<s>/` | the winner, seeds 1045 and 1046 |
| `extended_<budget>/` | extended runs of the winner |
| `<change>_<budget>/` | ablations |

The list of all final agents and their checkpoint paths is in
`experiments/final5/manifest.json`.

## Reproducing the results

The full pipeline took several weeks of CPU time on one laptop. The steps can
be run separately, and every pipeline is resumable (finished runs are
skipped).

```
# 1. Tuning (Limit Hold'em; the Leduc studies add --set game=leduc;
#    the exact settings of every study are in experiments/tune/<study>/config.json)
python tune.py run --algo ppo --study ppo_v2 --trials 50
python tune.py status --study ppo_v2

# 2. Finalists: three best trials x three seeds, held-out evaluation
python experiments/run_finalists.py ppo_v2

# 3. Two more seeds of every winner, and the extended runs
python experiments/run_extra_seeds.py --seeds 1045 1046
python experiments/run_extended.py --run ppo_v2:4000000 --run nfsp_v3:8000000 --run deepcfr_v1:500

# 4. Final evaluation (panel, LBR, round robin; exact evaluation in Leduc)
python experiments/run_five_seeds_eval.py

# LBR check: value a raise against the range that does not fold (Lisy & Bowling)
python lbr_paper.py run --workers 12
python lbr_paper.py report

# 5. Robustness checks and ablations
python experiments/run_config_sensitivity.py run
python experiments/run_config_sensitivity.py leduc
python experiments/final5_tools.py panel_b
python experiments/final5_tools.py panel_style
python experiments/final5_tools.py extra_evals
python experiments/run_ablations.py

# 6. Numbers in the thesis text
python experiments/analysis/five_seeds.py > experiments/final5/five_seeds.txt
python experiments/analysis/five_seeds_extra.py
```

To check a single trained agent without retraining anything, download the
checkpoints from [Zenodo](https://doi.org/10.5281/zenodo.25153694), unpack them into the repository root (they keep their
`experiments/tune/...` paths), and run for example:

```
# evaluation panel of one Limit Hold'em agent
python eval_panel.py --kind ppo --ckpt experiments/tune/ppo_v2/finalists/trial_35/seed_1042 --deals 5000

# LBR lower bound on its exploitability
python exploitability.py measure --kind ppo --ckpt experiments/tune/ppo_v2/finalists/trial_35/seed_1042 --deals 5000

# exact CFR+ reference in Leduc Hold'em
python leduc.py cfr --iterations 1000
```

All evaluations use fixed seeds and duplicate deals with common random numbers,
so they give the same numbers on every rerun on the same software versions.
Training is seeded as well, but it is not bit-for-bit reproducible across
machines and PyTorch versions.

## Data and models

The trained checkpoints of all agents that appear in the thesis are archived on
Zenodo: **[doi:10.5281/zenodo.25153694](https://doi.org/10.5281/zenodo.25153694)**
(the final agents in both games, the extended runs, the three finalist
configurations of every study and the ablations). They are not in this
repository because of their size. The `index.csv` of the record maps every
checkpoint to its algorithm, configuration, seed and role in the thesis.

The raw per-hand records of the playing statistics
(`experiments/*/panel_style/hands/`, about 830 MB) are not archived, as
`experiments/run_panel_style.py` regenerates them.

## Citation

If you use this code, please cite the thesis given at the top of this README.
If you use the trained agents, please also cite the dataset
(doi:10.5281/zenodo.25153694).

## License

MIT, except for the files derived from RLCard and OpenSpiel, which keep their
Apache-2.0 or MIT licenses. See [LICENSE](LICENSE) for the details.
