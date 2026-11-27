''' Tables of the configuration-sensitivity evaluation
(experiments/run_config_sensitivity.py): three finalist configurations per
algorithm, three seeds each, in Limit and Leduc Hold'em.

    python experiments/analysis/config_sensitivity.py

Reads experiments/final_configs/{manifest.json,results.json,leduc.json} and
writes config_*.csv next to them, plus a text summary to stdout.
'''

import os
import sys
import csv
import json
import itertools

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from final_evaluation import _h2h_algo_se  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'experiments', 'final_configs')
ALGOS = ['dqn', 'ppo', 'nfsp', 'deepcfr']
LABEL = {'dqn': 'DQN', 'ppo': 'PPO', 'nfsp': 'NFSP', 'deepcfr': 'Deep CFR'}


def sd(x):
    return float(np.std(x, ddof=1))


def write(name, header, rows):
    with open(os.path.join(OUT, name), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    width = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    print(f'\n== {name}')
    for r in [header] + rows:
        print('  '.join(str(c).ljust(width[i]) for i, c in enumerate(r)))


def configs_of(agents):
    out = {}
    for e in agents:
        out.setdefault(e['config'], []).append(e)
    return out


def analyse(game, agents, value, se, score, score_name, extra=None):
    ''' value(a, b): head-to-head result of agent a against b (names);
    se(a, b): its standard error (0 when exact); score[name]: the
    exploitability measure (lower is better). '''
    cfgs = configs_of(agents)
    by_algo = {a: [c for c in cfgs if cfgs[c][0]['algo'] == a] for a in ALGOS}
    others = {e['name']: [o['name'] for o in agents if o['algo'] != e['algo']] for e in agents}
    mean_h2h = {e['name']: float(np.mean([value(e['name'], o) for o in others[e['name']]])) for e in agents}

    def grid(c1, c2):
        g = np.array([[value(a['name'], b['name']) for b in cfgs[c2]] for a in cfgs[c1]])
        var = [se(a['name'], b['name']) ** 2 for a in cfgs[c1] for b in cfgs[c2]]
        return float(g.mean()), _h2h_algo_se(g, var), g

    rows = []
    for algo in ALGOS:
        for c in by_algo[algo]:
            es = cfgs[c]
            s = [score[e['name']] for e in es]
            h = [mean_h2h[e['name']] for e in es]
            row = [LABEL[algo], f't{es[0]["trial"]}', 'winner' if es[0]['winner'] else '',
                   f'{np.mean(s):.0f} ({sd(s):.0f})', f'{np.mean(h):+.0f} ({sd(h):.0f})']
            if extra:
                for _, values in extra:
                    x = [values[e['name']] for e in es]
                    row.append(f'{np.mean(x):+.0f} ({sd(x):.0f})')
            rows.append(row)
    write(f'config_{game}_configs.csv',
          ['algorithm', 'trial', '', score_name, 'h2h vs other algorithms'] + [n for n, _ in (extra or [])], rows)

    rows = []
    for A, B in itertools.combinations(ALGOS, 2):
        cells, wins, wins2, losses2, lower = [], 0, 0, 0, 0
        agent_wins = 0
        for ca in by_algo[A]:
            for cb in by_algo[B]:
                m, s, g = grid(ca, cb)
                cells.append(f'{m:+.0f}')
                wins += m > 0
                wins2 += m > 2 * s
                losses2 += m < -2 * s
                agent_wins += int((g > 0).sum())
                lower += (np.mean([score[e['name']] for e in cfgs[ca]])
                          < np.mean([score[e['name']] for e in cfgs[cb]]))
        agent_lower = sum(score[a['name']] < score[b['name']] for ca in by_algo[A] for cb in by_algo[B]
                          for a in cfgs[ca] for b in cfgs[cb])
        wm = grid(by_algo[A][0], by_algo[B][0])
        rows.append([f'{LABEL[A]} vs {LABEL[B]}', f'{wm[0]:+.0f} +/- {wm[1]:.0f}', f'{wins}/9', f'{wins2}/9',
                     f'{losses2}/9', f'{agent_wins}/81', f'{lower}/9', f'{agent_lower}/81', ' '.join(cells)])
    write(f'config_{game}_pairs.csv',
          ['pair (first vs second)', 'winners h2h', 'first wins (config pairs)', 'first wins by >2 SE',
           'second wins by >2 SE', 'first wins (agent pairs)', f'first has lower {score_name} (config pairs)',
           f'first has lower {score_name} (agent pairs)', 'h2h of the 9 config pairs'], rows)

    rows = []
    for algo in ALGOS:
        for ca, cb in itertools.combinations(by_algo[algo], 2):
            m, s, g = grid(ca, cb)
            rows.append([LABEL[algo], f't{cfgs[ca][0]["trial"]} vs t{cfgs[cb][0]["trial"]}',
                         f'{m:+.0f} +/- {s:.0f}', f'{int((g > 0).sum())}/9'])
    write(f'config_{game}_within.csv', ['algorithm', 'configurations', 'h2h', 'first wins (agent pairs)'], rows)

    # spread: between algorithms, between configurations of one algorithm, between seeds
    rows = []
    measures = [(score_name, score), ('h2h vs other algorithms', mean_h2h)] + list(extra or [])
    for name, values in measures:
        x = np.array([[[values[e['name']] for e in cfgs[c]] for c in by_algo[a]] for a in ALGOS])
        rows.append([name, f'{sd(x.mean((1, 2))):.0f}',
                     f'{np.sqrt(x.mean(2).var(axis=1, ddof=1).mean()):.0f}',
                     f'{np.sqrt(x.var(axis=2, ddof=1).mean()):.0f}',
                     ' '.join(f'{LABEL[a]} {v:.0f}' for a, v in zip(ALGOS, np.sqrt(x.mean(2).var(axis=1, ddof=1)))),
                     ' '.join(f'{LABEL[a]} {v:.0f}' for a, v in zip(ALGOS, np.sqrt(x.var(axis=2, ddof=1).mean(1))))])
    write(f'config_{game}_spread.csv',
          ['measure', 'SD between algorithms', 'SD between configurations', 'SD between seeds',
           'between configurations, per algorithm', 'between seeds, per algorithm'], rows)

    names = [e['name'] for e in agents]
    cl = list(cfgs)
    rows = []
    for label, sel in (('all configurations', lambda e: True), ('winners only', lambda e: e['winner'])):
        keep = [e['name'] for e in agents if sel(e)]
        mh = {n: float(np.mean([value(n, o) for o in others[n] if o in keep])) for n in keep}
        r = spearmanr([mh[n] for n in keep], [-score[n] for n in keep])
        rows.append([label, 'agents', len(keep), f'{r.statistic:+.2f}'])
        kc = [c for c in cl if cfgs[c][0]['name'] in keep]
        r = spearmanr([np.mean([mh[e['name']] for e in cfgs[c]]) for c in kc],
                      [-np.mean([score[e['name']] for e in cfgs[c]]) for c in kc])
        rows.append([label, 'configurations', len(kc), f'{r.statistic:+.2f}'])
    write(f'config_{game}_agreement.csv', ['set', 'unit', 'n', f'Spearman h2h vs negated {score_name}'], rows)
    return names


def leduc():
    with open(os.path.join(OUT, 'leduc.json'), encoding='utf-8') as f:
        d = json.load(f)
    h = d['h2h']

    def value(a, b):
        return h[f'{a}:{b}'] if f'{a}:{b}' in h else -h[f'{b}:{a}']
    analyse('leduc', d['agents'], value, lambda a, b: 0.0,
            {e['name']: e['exploitability'] for e in d['agents']}, 'exploitability',
            extra=[('vs CFR+', {e['name']: h[f'{e["name"]}:cfr+'] for e in d['agents']})])


def limit():
    with open(os.path.join(OUT, 'manifest.json'), encoding='utf-8') as f:
        agents = json.load(f)
    with open(os.path.join(OUT, 'results.json'), encoding='utf-8') as f:
        t = json.load(f)['tasks']

    def match(a, b):
        return (t[f'h2h:{a}:{b}'], 1) if f'h2h:{a}:{b}' in t else (t[f'h2h:{b}:{a}'], -1)

    def value(a, b):
        r, sign = match(a, b)
        return sign * r['mean']

    def se(a, b):
        return match(a, b)[0]['se']
    lbr = {e['name']: t[f'lbr:{e["name"]}']['mean'] for e in agents}
    pmin = {e['name']: t[f'panel:{e["name"]}']['min'] for e in agents}
    pmean = {e['name']: t[f'panel:{e["name"]}']['mean'] for e in agents}
    analyse('limit', agents, value, se, lbr, 'LBR', extra=[('panel min', pmin), ('panel mean', pmean)])
    rows = []
    for e in agents:
        m = t[f'panel:{e["name"]}']['members']
        rows.append([e['name'], 'winner' if e['winner'] else '', f'{pmin[e["name"]]:+.0f}', f'{pmean[e["name"]]:+.0f}',
                     f'{lbr[e["name"]]:.0f}', f'{t["lbr:" + e["name"]]["se"]:.0f}']
                    + [f'{(v["mean"] if isinstance(v, dict) else v):+.0f}' for v in m.values()])
    write('config_limit_agents.csv', ['agent', '', 'panel min', 'panel mean', 'LBR', 'LBR SE'] + list(m), rows)


if __name__ == '__main__':
    leduc()
    if os.path.isfile(os.path.join(OUT, 'results.json')):
        limit()
