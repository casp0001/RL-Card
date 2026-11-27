''' How strongly do the agents' decisions depend on hand equity (vs a random hand)?
Uses the hands saved by run_panel_style.py --save_hands, all bots except random;
the tag's own decisions serve as a reference.

usage: python experiments/analysis/equity_use.py [folder with the .jsonl hands] '''
import json, glob, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'final', 'panel_style', 'hands')
ALG = ['dqn', 'ppo', 'ppo_ext', 'nfsp', 'nfsp_ext', 'deepcfr', 'deepcfr_ext']
BUCKETS = [0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01]
fold = defaultdict(lambda: defaultdict(list))   # (algo, street_group) -> list of (equity, p_fold)
raise_ = defaultdict(lambda: defaultdict(list))  # p(raise) when raise legal
ref = defaultdict(lambda: defaultdict(list))
for f in glob.glob(os.path.join(D, '*.jsonl')):
    name, bot = os.path.basename(f)[:-6].split('__')
    if bot in ('random',):
        continue
    algo = name.rsplit('_s', 1)[0]
    for line in open(f):
        h = json.loads(line)
        for d in h['decisions']:
            if not d['probs']:
                continue
            sg = 'pre' if d['street'] == 'preflop' else ('river' if d['street'] == 'river' else 'flop/turn')
            if d['role'] == 'agent':
                tgt = algo
            elif bot == 'tag' and algo == 'dqn':
                tgt = 'tag (bot)'   # the bot's own decisions, collected once
            else:
                continue
            if d['to_call_bb'] > 0 and 'fold' in d['legal']:
                need = d['to_call_bb'] / (d['pot_bb'] + d['to_call_bb'])
                fold[tgt][sg].append((d['equity'], d['probs']['fold'], d['equity'] - need))
            if 'raise' in d['legal']:
                raise_[tgt][sg].append((d['equity'], d['probs']['raise']))

print('Spearman rank correlation between equity and P(fold | facing a bet)  /  P(raise | raise legal)')
print(f"{'':12s}" + ''.join(f'{g:>22s}' for g in ('pre', 'flop/turn', 'river')))
for a in ALG + ['tag (bot)']:
    row = f'{a:12s}'
    for g in ('pre', 'flop/turn', 'river'):
        x = np.array(fold[a][g]); y = np.array(raise_[a][g])
        rf = spearmanr(x[:, 0], x[:, 1])[0] if len(x) > 30 else float('nan')
        rr = spearmanr(y[:, 0], y[:, 1])[0] if len(y) > 30 else float('nan')
        row += f'{rf:+11.2f} /{rr:+6.2f}   '
    print(row)

print('\nP(fold | facing a bet) on the RIVER by equity against a random hand')
print(f"{'':12s}" + ''.join(f'{f"{lo:.2f}-{hi:.2f}":>11s}' for lo, hi in zip(BUCKETS, BUCKETS[1:])))
for a in ALG + ['tag (bot)']:
    x = np.array(fold[a]['river'])
    row = f'{a:12s}'
    for lo, hi in zip(BUCKETS, BUCKETS[1:]):
        m = (x[:, 0] >= lo) & (x[:, 0] < hi)
        row += f'{x[m, 1].mean():11.2f}' if m.sum() >= 20 else f'{"":11s}'
    print(row)

print('\nP(raise | raise legal) on the RIVER by equity')
for a in ALG + ['tag (bot)']:
    y = np.array(raise_[a]['river'])
    row = f'{a:12s}'
    for lo, hi in zip(BUCKETS, BUCKETS[1:]):
        m = (y[:, 0] >= lo) & (y[:, 0] < hi)
        row += f'{y[m, 1].mean():11.2f}' if m.sum() >= 20 else f'{"":11s}'
    print(row)
