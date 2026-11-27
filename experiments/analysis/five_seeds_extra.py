''' Numbers for the thesis from experiments/final5/: playing statistics against
the panel, panel B and runner-ups, other strategies (five seeds of the
standard runs, three of the extended runs).

    python experiments/analysis/five_seeds_extra.py [style] [panel_b] [variants]
'''
import os
import sys
import csv
import glob
import json
import statistics as st

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F5 = os.path.join(REPO, 'experiments', 'final5')
ORDER = ['dqn', 'ppo', 'ppo_ext', 'nfsp', 'nfsp_ext', 'deepcfr', 'deepcfr_ext']
COLS = [('PFR', 'PFR'), ('3-bet', '3-bet'), ('fold flop', 'flop: fold to bet'), ('fold river', 'river: fold to bet'),
        ('fold behind', 'fold when equity < pot odds'), ('bluff', 'bluff rate (bet/raise | weak hand)'),
        ('WTSD', 'WTSD'), ('W$SD', 'W$SD')]
EQUITY = ('nit', 'tag', 'lag')


def ms(x, sign=True):
    return (f'{st.fmean(x):+.0f}' if sign else f'{st.fmean(x):.0f}') + f' ({st.stdev(x):.0f})'


def ranks(x):
    x = np.asarray(x, dtype=float)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def results():
    with open(os.path.join(F5, 'results.json'), encoding='utf-8') as f:
        return json.load(f)['tasks']


def style():
    with open(os.path.join(F5, 'panel_style', 'panel_style_agents.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    T = results()
    print('=== playing statistics against the panel (percent; mean over the seeds)')
    print(f'{"":22s}  n  win rate ' + ' '.join(f'{c:>11s}' for c, _ in COLS))
    for a in ORDER:
        seeds = sorted({r['seed'] for r in rows if r['algo'] == a})
        for group, bots in (('maniac', ('maniac',)), ('equity agents', EQUITY)):
            vals = []
            for c, key in COLS:
                per_seed = [st.fmean(float(r[key]) for r in rows if r['algo'] == a and r['seed'] == s and r['bot'] in bots)
                            for s in seeds]
                vals.append(f'{100 * st.fmean(per_seed):5.0f} ({100 * st.stdev(per_seed):2.0f})')
            names = [f'{a}_s{s}' for s in seeds]
            have = [n for n in names if f'panel:{n}' in T]
            win = st.fmean(st.fmean(T[f'panel:{n}']['members'][b]['mean'] for b in bots) for n in have) if have else float('nan')
            print(f'{a:12s} {group:13s} {len(seeds)} {win:+7.0f}  ' + ' '.join(vals))
        for key in ('fold when equity < pot odds',):
            per_bot = {b: st.fmean(float(r[key]) for r in rows if r['algo'] == a and r['bot'] == b) for b in EQUITY + ('maniac',)}
            ns = [float(r['n: ' + key]) for r in rows if r['algo'] == a and r['bot'] != 'random']
            print(f'{"":12s} fold behind per bot: ' + ', '.join(f'{b} {100 * v:.0f}' for b, v in per_bot.items()) +
                  f' | decisions per match {min(ns):.0f} to {max(ns):.0f}')
        pfr = [st.fmean(float(r['PFR']) for r in rows if r['algo'] == a and r['seed'] == s and r['bot'] != 'random') for s in seeds]
        print(f'{"":12s} PFR sd over the seeds {100 * st.stdev(pfr):.0f} points; maniac win-rate sd '
              + (f'{st.stdev([T[f"panel:{a}_s{s}"]["members"]["maniac"]["mean"] for s in seeds if f"panel:{a}_s{s}" in T]):.0f}'
                 if sum(f'panel:{a}_s{s}' in T for s in seeds) > 1 else 'n/a'))
    # rows of the two LaTeX tables (main text: 8 statistics, appendix: 10)
    label = {'dqn': 'DQN', 'ppo': 'PPO', 'ppo_ext': 'PPO ext.', 'nfsp': 'NFSP', 'nfsp_ext': 'NFSP ext.',
             'deepcfr': 'Deep CFR', 'deepcfr_ext': 'Deep CFR ext.'}
    full = COLS[:5] + [('fold ahead', 'fold when equity >> pot odds')] + COLS[5:6] + \
        [('AF', 'aggression factor (post-flop)')] + COLS[6:]
    for title, cols in (('main table', COLS), ('appendix table', full)):
        print(f'--- LaTeX rows, {title}')
        for a in ORDER:
            names = sorted({r['agent'] for r in rows if r['algo'] == a})
            for group, bots in (('maniac', ('maniac',)), ('equity agents', EQUITY)):
                cells = []
                for c, key in cols:
                    v = st.fmean(float(r[key]) for r in rows if r['algo'] == a and r['bot'] in bots)
                    cells.append(f'{v:.1f}' if c == 'AF' else f'{100 * v:.0f}')
                win = st.fmean(st.fmean(T[f'panel:{n}']['members'][b]['mean'] for b in bots) for n in names if f'panel:{n}' in T)
                first = label[a] if group == 'maniac' else ''
                print(f'{first} & {group} & ${win:+.0f}$ & ' + ' & '.join(cells) + ' \\\\')
            if a != ORDER[-1]:
                print('\\addlinespace')
    print('extremes over the variants:')
    for c, key in COLS:
        for group, bots in (('maniac', ('maniac',)), ('equity agents', EQUITY)):
            v = {a: 100 * st.fmean(float(r[key]) for r in rows if r['algo'] == a and r['bot'] in bots) for a in ORDER}
            print(f'  {c:12s} {group:14s} ' + ' '.join(f'{a} {x:.0f}' for a, x in v.items()))


def panel_b():
    T = results()
    with open(os.path.join(F5, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    m = {}
    for p in glob.glob(os.path.join(F5, 'panel_b', 'matches', '*.json')):
        with open(p, encoding='utf-8') as f:
            r = json.load(f)
        m[r['agent'], r['opponent']] = r
    rule = ['chart', 'trapper', 'weaktight']
    learned = sorted({o for (_, o), r in m.items() if r['group'] == 'learned'})
    print('\n=== panel B and runner-ups:', learned)
    per = {}
    for e in man:
        n = e['name']
        if any((n, o) not in m for o in rule + learned) or f'panel:{n}' not in T or f'lbr:{n}' not in T:
            print('  missing', n)
            continue
        per[n] = {'algo': e['algo'], **{o: m[n, o]['mean'] for o in rule},
                  'learned': st.fmean(m[n, o]['mean'] for o in learned),
                  'bmin': min(m[n, o]['mean'] for o in rule),
                  'pmin': T[f'panel:{n}']['min'], 'lbr': T[f'lbr:{n}']['mean']}
    for a in ORDER:
        ns = [n for n in per if per[n]['algo'] == a]
        print(f'{a:12s} n={len(ns)}  ' + '  '.join(f'{o} {ms([per[n][o] for n in ns])}' for o in rule) +
              f'  runners-up {ms([per[n]["learned"] for n in ns])}  worst rule bot per seed: '
              + str([min(rule, key=lambda o: per[n][o]) for n in ns]))
    ns = list(per)
    col = lambda k: [per[n][k] for n in ns]
    print(f'Spearman over {len(ns)} agents: trapper~panel min {spearman(col("trapper"), col("pmin")):+.2f}, '
          f'trapper~-LBR {spearman(col("trapper"), [-v for v in col("lbr")]):+.2f}, '
          f'panel B min~panel min {spearman(col("bmin"), col("pmin")):+.2f}, '
          f'runners-up~panel min {spearman(col("learned"), col("pmin")):+.2f}, '
          f'runners-up~-LBR {spearman(col("learned"), [-v for v in col("lbr")]):+.2f}, '
          f'runners-up~trapper {spearman(col("learned"), col("trapper")):+.2f}')


def variants():
    T = results()
    with open(os.path.join(F5, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    jobs = {}
    for p in glob.glob(os.path.join(F5, 'extra_evals', 'jobs', 'limit__*.json')):
        with open(p, encoding='utf-8') as f:
            r = json.load(f)
        jobs[r['spec']['variant'], r['spec']['agent']] = r
    print('\n=== other strategies in Limit (panel min, panel mean, LBR)')
    groups = {'ppo': ['greedy'], 'ppo_ext': ['greedy'], 'nfsp': ['best_response'], 'nfsp_ext': ['best_response'],
              'deepcfr': ['current0', 'current1'], 'deepcfr_ext': ['current0', 'current1']}
    for a, vs in groups.items():
        names = [e['name'] for e in man if e['algo'] == a and f'panel:{e["name"]}' in T and f'lbr:{e["name"]}' in T]
        ref = (ms([T[f'panel:{n}']['min'] for n in names]), ms([T[f'panel:{n}']['mean'] for n in names]),
               ms([T[f'lbr:{n}']['mean'] for n in names], False))
        print(f'{a:12s} final agent     n={len(names)}  {ref[0]:14s} {ref[1]:14s} {ref[2]}')
        for v in vs:
            ns = [n for n in names if (v, n) in jobs]
            if len(ns) < 2:
                print(f'{"":12s} {v:15s} n={len(ns)}')
                continue
            print(f'{"":12s} {v:15s} n={len(ns)}  {ms([jobs[v, n]["panel"]["min"] for n in ns]):14s} '
                  f'{ms([jobs[v, n]["panel"]["mean"] for n in ns]):14s} {ms([jobs[v, n]["lbr"]["mean"] for n in ns], False)}'
                  f'   difference to the final agent (same seeds): panel min '
                  f'{st.fmean(jobs[v, n]["panel"]["min"] - T[f"panel:{n}"]["min"] for n in ns):+.0f}, LBR '
                  f'{st.fmean(jobs[v, n]["lbr"]["mean"] - T[f"lbr:{n}"]["mean"] for n in ns):+.0f}')
    path = os.path.join(F5, 'leduc_variants.json')
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            lv = json.load(f)
        print('Leduc, exact exploitability:')
        for algo in ('ppo', 'nfsp', 'deepcfr'):
            for v in sorted({r['variant'] for r in lv.values() if r['algo'] == algo}):
                x = [r['exploitability'] for r in lv.values() if r['algo'] == algo and r['variant'] == v]
                print(f'  {algo:8s} {v:14s} n={len(x)} {ms(x, False)}')


if __name__ == '__main__':
    what = sys.argv[1:] or ['style', 'panel_b', 'variants']
    for w in what:
        {'style': style, 'panel_b': panel_b, 'variants': variants}[w]()
