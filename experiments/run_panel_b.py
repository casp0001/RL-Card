''' Panel B: every final Limit hold'em agent against opponents that played no
part in training or selection (evaluation only: nothing is trained).

Two groups of opponents:
  rule-based   the panel_b.py bots (chart, trapper, weaktight): a different
               design from the panel's EquityAgent (starting-hand score and
               made-hand classes instead of equity and pot odds)
  learned      the tuning finalists that did not win: the two runner-up
               configurations of every algorithm's study, seed 1042 each
               (trained exactly like the final agents, but never evaluated
               against them)

Deals: duplicate deals with common random numbers from PANEL_B_SEED, a range
used by no other evaluation (tuning 10M, LBR 20M, style 30M, h2h 40M, held-out
panel 50M).

Per agent: the result against every opponent, the panel B min (the lowest of
the three rule-based bots, as the panel min), the mean against the learned
opponents, and in the report the Spearman correlation of these with the main
panel min and LBR over the 21 agents (does a different set of opponents rank
the agents the same way?).

    python experiments/run_panel_b.py --dry_run      list the matches, play nothing
    python experiments/run_panel_b.py --time_one     time one agent against one bot of each group
    python experiments/run_panel_b.py                the full run (resumable)
    python experiments/run_panel_b.py report         tables from the finished matches

Output (experiments/final/panel_b/):
    matches/<agent>__<opponent>.json   one match (written atomically)
    panel_b_agents.csv                 one row per agent
    panel_b.csv / .md / .tex           per algorithm: mean (sd over seeds)
'''
import os
import sys
import json
import time
import argparse
import statistics
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

OUT = os.path.join(REPO, 'experiments', 'final', 'panel_b')
MANIFEST = os.path.join(REPO, 'experiments', 'final', 'manifest.json')
RESULTS = os.path.join(REPO, 'experiments', 'final', 'results.json')
PANEL_B_SEED = 60_000_000
RULE_BOTS = ('chart', 'trapper', 'weaktight')
LEARNED_STUDIES = (('dqn', 'dqn_v1'), ('ppo', 'ppo_v2'), ('nfsp', 'nfsp_v3'), ('deepcfr', 'deepcfr_v1'))
LEARNED_SEED = 1042
ALGO_ORDER = ('dqn', 'ppo', 'ppo_ext', 'nfsp', 'nfsp_ext', 'deepcfr', 'deepcfr_ext')
ALGO_LABEL = {'dqn': 'DQN', 'ppo': 'PPO', 'ppo_ext': 'PPO ext.', 'nfsp': 'NFSP', 'nfsp_ext': 'NFSP ext.',
              'deepcfr': 'Deep CFR', 'deepcfr_ext': 'Deep CFR ext.'}


def load_agents():
    with open(MANIFEST, encoding='utf-8') as f:
        return json.load(f)


def learned_opponents():
    ''' name -> (kind, checkpoint dir): the non-winning finalists, seed LEARNED_SEED. '''
    out = {}
    for kind, study in LEARNED_STUDIES:
        path = os.path.join(REPO, 'experiments', 'tune', study, 'finalists', 'finalists.json')
        with open(path, encoding='utf-8') as f:
            fin = json.load(f)
        trials = sorted({r['trial'] for r in fin['runs']} - {fin['winner']['trial']})
        for t in trials:
            d = os.path.join('experiments', 'tune', study, 'finalists', f'trial_{t}', f'seed_{LEARNED_SEED}')
            out[f'{kind}_t{t}'] = (kind, d)
    return out


def opponents():
    ''' name -> (group, kind, checkpoint dir or None) '''
    out = {b: ('rule', b, None) for b in RULE_BOTS}
    out.update({n: ('learned', k, d) for n, (k, d) in learned_opponents().items()})
    return out


def match_path(agent, opp):
    return os.path.join(OUT, 'matches', f'{agent}__{opp}.json')


def play(agent_entry, opp_name, deals, threads=1):
    import torch
    from agent_loading import load_policy
    from eval_panel import duplicate_match
    torch.set_num_threads(threads)
    group, kind, ckpt = opponents()[opp_name]
    agent = load_policy(agent_entry['kind'], os.path.join(REPO, agent_entry['ckpt']))
    opp = load_policy(kind, os.path.join(REPO, ckpt) if ckpt else None)
    start = time.time()
    r = duplicate_match(agent, opp, deals, eval_seed=PANEL_B_SEED)
    return {'agent': agent_entry['name'], 'algo': agent_entry['algo'], 'seed': agent_entry['seed'],
            'opponent': opp_name, 'group': group, 'mean': r['mean'], 'se': r['se'], 'deals': deals,
            'seconds': time.time() - start, 'eval_seed': PANEL_B_SEED}


def cmd_one(a):
    ''' All missing matches of one agent (in its own process). '''
    entry = next(e for e in load_agents() if e['name'] == a.agent)
    os.makedirs(os.path.join(OUT, 'matches'), exist_ok=True)
    for opp, (group, _, _) in opponents().items():
        path = match_path(a.agent, opp)
        if os.path.isfile(path):
            continue
        r = play(entry, opp, a.rule_deals if group == 'rule' else a.learned_deals, a.threads)
        with open(path + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(r, f, indent=1)
        os.replace(path + '.tmp', path)
        print(f'{time.strftime("%H:%M:%S")}  {a.agent} vs {opp}: {r["mean"]:+.0f} +/- {r["se"]:.0f} '
              f'({r["seconds"]:.0f}s)', flush=True)


def cmd_run(a):
    agents = load_agents()
    opps = opponents()
    todo = [e for e in agents if any(not os.path.isfile(match_path(e['name'], o)) for o in opps)]
    n = len(agents) * len(opps)
    done = sum(os.path.isfile(match_path(e['name'], o)) for e in agents for o in opps)
    print(f'{len(agents)} agents x {len(opps)} opponents ({", ".join(opps)}) = {n} matches, '
          f'{done} done; {len(todo)} agents to play', flush=True)
    if a.dry_run:
        for name, (group, kind, ckpt) in opps.items():
            ok = ckpt is None or os.path.isdir(os.path.join(REPO, ckpt))
            print(f'  {name:12s} {group:8s} {kind:8s} {ckpt or "-"}  {"" if ok else "MISSING"}')
        missing = [e['name'] for e in agents if not os.path.isdir(os.path.join(REPO, e['ckpt']))]
        print('agent checkpoints missing:', missing or 'none')
        return
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    start = time.time()
    running = []
    for e in todo:
        while len(running) >= a.processes:
            running = [p for p in running if p.poll() is None]
            time.sleep(2)
        log = open(os.path.join(OUT, 'logs', f'{e["name"]}.log'), 'w', encoding='utf-8')
        cmd = [sys.executable, '-u', os.path.abspath(__file__), 'one', '--agent', e['name'],
               '--rule_deals', str(a.rule_deals), '--learned_deals', str(a.learned_deals), '--threads', str(a.threads)]
        running.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO))
        print(f'{time.strftime("%H:%M:%S")}  started {e["name"]}', flush=True)
    for p in running:
        p.wait()
    print(f'all agents done in {(time.time() - start) / 3600:.1f} h; writing the report', flush=True)
    cmd_report(a)


def cmd_time_one(a):
    agent = load_agents()[0]
    learned = next(iter(learned_opponents()))
    for opp, deals in (('trapper', 100), (learned, 100)):
        r = play(agent, opp, deals, a.threads)
        print(f'{agent["name"]} vs {opp}: {r["seconds"]:.0f}s for {deals} deals')
    print('(nothing written to the results folder)')


def _spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = k
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    return 1 - 6 * sum((p - q) ** 2 for p, q in zip(rx, ry)) / (n * (n * n - 1))


def _fmt(xs, sign=True):
    if not xs:
        return ''
    m = statistics.fmean(xs)
    s = f'{m:+.0f}' if sign else f'{m:.0f}'
    return s + (f' ({statistics.stdev(xs):.0f})' if len(xs) > 1 else '')


def cmd_report(a):
    agents = load_agents()
    opps = opponents()
    learned = [o for o, v in opps.items() if v[0] == 'learned']
    with open(RESULTS, encoding='utf-8') as f:
        tasks = json.load(f)['tasks']
    rows = []
    for e in agents:
        res = {}
        for o in opps:
            p = match_path(e['name'], o)
            if os.path.isfile(p):
                with open(p, encoding='utf-8') as f:
                    res[o] = json.load(f)['mean']
        if not all(b in res for b in RULE_BOTS):
            continue
        rows.append({'agent': e['name'], 'algo': e['algo'], **res,
                     'panel_b_min': min(res[b] for b in RULE_BOTS),
                     'panel_b_mean': statistics.fmean(res[b] for b in RULE_BOTS),
                     'learned_mean': statistics.fmean(res[o] for o in learned if o in res) if any(
                         o in res for o in learned) else None,
                     'panel_min': tasks[f'panel:{e["name"]}']['min'],
                     'lbr': tasks[f'lbr:{e["name"]}']['mean']})
    if not rows:
        print('no finished agents yet')
        return
    os.makedirs(OUT, exist_ok=True)
    cols = ['agent', 'algo'] + list(opps) + ['panel_b_min', 'panel_b_mean', 'learned_mean', 'panel_min', 'lbr']
    with open(os.path.join(OUT, 'panel_b_agents.csv'), 'w', encoding='utf-8') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join('' if r.get(c) is None else (f'{r[c]:.1f}' if isinstance(r[c], float) else str(r[c]))
                             for c in cols) + '\n')

    # per algorithm
    header = ['algorithm', 'seeds'] + list(RULE_BOTS) + ['panel B min', 'learned mean', 'panel min (main)']
    table = []
    for algo in ALGO_ORDER:
        rs = [r for r in rows if r['algo'] == algo]
        if not rs:
            continue
        table.append([ALGO_LABEL[algo], str(len(rs))] + [_fmt([r[b] for r in rs]) for b in RULE_BOTS]
                     + [_fmt([r['panel_b_min'] for r in rs]),
                        _fmt([r['learned_mean'] for r in rs if r['learned_mean'] is not None]),
                        _fmt([r['panel_min'] for r in rs])])
    learned_header = ['algorithm'] + learned
    learned_table = []
    for algo in ALGO_ORDER:
        rs = [r for r in rows if r['algo'] == algo]
        if rs:
            learned_table.append([ALGO_LABEL[algo]] + [_fmt([r[o] for r in rs if o in r]) for o in learned])
    corr = []
    if len(rows) >= 5:
        neg_lbr = [-r['lbr'] for r in rows]
        corr = [('panel B min', 'panel min', _spearman([r['panel_b_min'] for r in rows], [r['panel_min'] for r in rows])),
                ('panel B min', '-LBR', _spearman([r['panel_b_min'] for r in rows], neg_lbr))]
        lr = [r for r in rows if r['learned_mean'] is not None]
        if len(lr) >= 5:
            corr += [('learned mean', 'panel min', _spearman([r['learned_mean'] for r in lr], [r['panel_min'] for r in lr])),
                     ('learned mean', '-LBR', _spearman([r['learned_mean'] for r in lr], [-r['lbr'] for r in lr])),
                     ('learned mean', 'panel B min', _spearman([r['learned_mean'] for r in lr], [r['panel_b_min'] for r in lr]))]

    md = ['### Panel B: held-out opponents\n',
          '| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    md += ['| ' + ' | '.join(r) + ' |' for r in table]
    md += ['', f'mbb/hand, mean (sd over seeds). Rule-based bots: {a.rule_deals if hasattr(a, "rule_deals") else ""} '
           f'duplicate deals per match; panel B min = lowest of {", ".join(RULE_BOTS)}. Learned: the non-winning '
           f'finalists (seed {LEARNED_SEED}). Deals from seed {PANEL_B_SEED:,}.', '',
           '### Against the learned opponents\n', '| ' + ' | '.join(learned_header) + ' |',
           '|' + '---|' * len(learned_header)]
    md += ['| ' + ' | '.join(r) + ' |' for r in learned_table]
    if corr:
        md += ['', f'### Spearman rank correlation over {len(rows)} agents\n', '| measure | with | Spearman |', '|---|---|---|']
        md += [f'| {x} | {y} | {c:+.2f} |' for x, y, c in corr]
    text = '\n'.join(md) + '\n'
    with open(os.path.join(OUT, 'panel_b.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    with open(os.path.join(OUT, 'panel_b.csv'), 'w', encoding='utf-8') as f:
        f.write(','.join(header) + '\n')
        for r in table:
            f.write(','.join(r) + '\n')
    tex = ['\\begin{tabular}{l' + 'r' * (len(header) - 1) + '}', '\\toprule',
           ' & '.join(header) + ' \\\\', '\\midrule']
    tex += [' & '.join(c.replace('+', '$+$').replace('-', '$-$') if i > 1 else c for i, c in enumerate(r))
            + ' \\\\' for r in table]
    tex += ['\\bottomrule', '\\end{tabular}']
    with open(os.path.join(OUT, 'panel_b.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(tex) + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', nargs='?', default='run', choices=['run', 'one', 'report'])
    p.add_argument('--agent')
    p.add_argument('--rule_deals', type=int, default=5000)
    p.add_argument('--learned_deals', type=int, default=2000)
    p.add_argument('--processes', type=int, default=4)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--time_one', action='store_true')
    a = p.parse_args()
    if a.command == 'one':
        return cmd_one(a)
    if a.command == 'report':
        return cmd_report(a)
    if a.time_one:
        return cmd_time_one(a)
    cmd_run(a)


if __name__ == '__main__':
    main()
