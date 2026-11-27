''' Numbers for the thesis from experiments/final5/ (final agents with five
seeds of the standard runs, three seeds of the extended runs).

    python experiments/analysis/five_seeds.py > experiments/final5/five_seeds.txt

Sections: Leduc (exact), Limit (panel, LBR, round robin), tests of the two
hypotheses (exact permutation tests over the seeds, pairwise agreement of
exploitability and head-to-head results, Spearman correlation).
'''
import os
import json
import itertools
import statistics as st

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F5 = os.path.join(REPO, 'experiments', 'final5')
STD = ['dqn', 'ppo', 'nfsp', 'deepcfr']
ORDER = ['dqn', 'ppo', 'ppo_ext', 'nfsp', 'nfsp_ext', 'deepcfr', 'deepcfr_ext']
MEMBERS = ['random', 'station', 'maniac', 'nit', 'tag', 'lag']
# (hypothesised less exploitable, more exploitable, sub-claim)
H1 = [('deepcfr', 'ppo', 'a'), ('deepcfr', 'dqn', 'a'), ('nfsp', 'ppo', 'a'), ('nfsp', 'dqn', 'a'),
      ('deepcfr', 'nfsp', 'b'), ('ppo', 'dqn', 'c')]


def ms(x, sign=False):
    m = st.fmean(x)
    s = st.stdev(x) if len(x) > 1 else 0.0
    return (f'{m:+.0f}' if sign else f'{m:.0f}') + f' ({s:.0f})'


def perm_p(x, y):
    ''' Exact two-sided permutation test of the difference of the means. '''
    x, y = list(x), list(y)
    pool = x + y
    obs = abs(st.fmean(x) - st.fmean(y))
    n = 0
    hits = 0
    for idx in itertools.combinations(range(len(pool)), len(x)):
        a = [pool[i] for i in idx]
        b = [pool[i] for i in range(len(pool)) if i not in idx]
        n += 1
        hits += abs(st.fmean(a) - st.fmean(b)) >= obs - 1e-9
    return hits / n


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


def holm(ps):
    ''' Holm-adjusted p-values. '''
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = running
    return adj


def hypothesis_tests(title, value, h2h, agents, lower_is_better=True):
    ''' value: agent -> exploitability measure; h2h(x, y) -> result of x against y;
    agents: algo -> names. '''
    print(f'\n--- {title}: H1 (permutation tests over the seeds, two-sided)')
    ps = []
    rows = []
    for lo, hi, claim in H1:
        x = [value[n] for n in agents[lo]]
        y = [value[n] for n in agents[hi]]
        p = perm_p(x, y)
        ps.append(p)
        less = sum(a < b for a in x for b in y)
        grid = [h2h(a, b) for a in agents[lo] for b in agents[hi]]
        rows.append((claim, lo, hi, st.fmean(x), st.fmean(y), p, less, len(x) * len(y),
                     st.fmean(grid), sum(g > 0 for g in grid), len(grid)))
    for row, pa in zip(rows, holm(ps)):
        claim, lo, hi, mx, my, p, less, n, g, wins, ng = row
        print(f'  ({claim}) {lo:8s} < {hi:8s}: {mx:7.0f} vs {my:7.0f}  diff {mx - my:+7.0f}  p={p:.3f}  holm={pa:.3f}  '
              f'pairs of agents with the expected order {less}/{n} | h2h of the first {g:+.0f}, wins {wins}/{ng}')
    print(f'--- {title}: H2')
    names = [n for a in agents for n in agents[a]]
    algo = {n: a for a in agents for n in agents[a]}
    conc = tot = 0
    by_pair = {}
    for x, y in itertools.combinations(names, 2):
        if algo[x] == algo[y] or value[x] == value[y]:
            continue
        better = x if value[x] < value[y] else y
        other = y if better == x else x
        w = h2h(better, other) > 0
        conc += w
        tot += 1
        k = tuple(sorted((algo[x], algo[y])))
        by_pair.setdefault(k, [0, 0])
        by_pair[k][0] += w
        by_pair[k][1] += 1
    print(f'  pairs in which the less exploitable agent wins: {conc}/{tot} = {100 * conc / tot:.0f} %')
    for k, (c, t) in by_pair.items():
        print(f'    {k[0]:12s} {k[1]:12s} {c}/{t}')
    mean_h2h = [st.fmean([h2h(n, o) for o in names if algo[o] != algo[n]]) for n in names]
    print(f'  Spearman(mean h2h, -measure) over {len(names)} agents: {spearman(mean_h2h, [-value[n] for n in names]):+.2f}')
    # level of the algorithms
    am = {a: st.fmean(value[n] for n in agents[a]) for a in agents}
    ah = {a: st.fmean(h2h(n, o) for n in agents[a] for o in names if algo[o] != a) for a in agents}
    print('  order by the measure:', ' < '.join(sorted(am, key=am.get)), '| order by h2h:',
          ' > '.join(sorted(ah, key=ah.get, reverse=True)))
    print('  mean h2h against the other algorithms:', {a: round(v) for a, v in ah.items()})


def leduc():
    with open(os.path.join(F5, 'leduc.json'), encoding='utf-8') as f:
        d = json.load(f)
    A, H = d['agents'], d['h2h']

    def h(x, y):
        k = f'{x}:{y}'
        return H[k] if k in H else -H[f'{y}:{x}']
    agents = {a: [e['name'] for e in A if e['algo'] == a] for a in STD}
    val = {e['name']: e for e in A}
    print('=== LEDUC (exact, mbb/h)')
    for a in STD:
        es = [val[n] for n in agents[a]]
        others = [st.fmean(h(n, o) for b in STD if b != a for o in agents[b]) for n in agents[a]]
        print(f'{a:8s} n={len(es)} expl {ms([e["exploitability"] for e in es])}  vs cfr {ms([e["vs_cfr"] for e in es], 1)}  '
              f'vs random {ms([e["vs_random"] for e in es], 1)}  h2h vs others {st.fmean(others):+.0f} (sd over seeds {st.stdev(others):.0f})')
        print('         seeds:', ', '.join(f'{e["seed"]}: {e["exploitability"]:.0f}' for e in es),
              '| three original seeds:', ms([e['exploitability'] for e in es[:3]]))
    print('h2h, row against column: mean (sd over the pairs of seeds), wins of the row')
    for a in STD:
        cells = []
        for b in STD:
            if a != b:
                g = [h(x, y) for x in agents[a] for y in agents[b]]
                cells.append(f'{b}: {st.fmean(g):+.0f} ({st.stdev(g):.0f}) {sum(v > 0 for v in g)}/{len(g)}')
        print(f'  {a:8s}', ' | '.join(cells))
    print('dqn seeds against ppo seeds (rows dqn):')
    for x in agents['dqn']:
        print('  ', x, ' '.join(f'{h(x, y):+5.0f}' for y in agents['ppo']))
    hypothesis_tests('Leduc', {n: val[n]['exploitability'] for n in val}, h, agents)


def limit():
    with open(os.path.join(F5, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    with open(os.path.join(F5, 'results.json'), encoding='utf-8') as f:
        T = json.load(f)['tasks']
    agents = {a: [e['name'] for e in man if e['algo'] == a] for a in ORDER}
    algo = {e['name']: e['algo'] for e in man}
    ready = {n for n in algo if f'panel:{n}' in T and f'lbr:{n}' in T}
    missing = sorted(set(algo) - ready)
    if missing:
        print('NOT FINISHED (panel or LBR missing):', missing)
    agents = {a: [n for n in agents[a] if n in ready] for a in ORDER}

    def h(x, y):
        if f'h2h:{x}:{y}' in T:
            return T[f'h2h:{x}:{y}']['mean']
        if f'h2h:{y}:{x}' in T:
            return -T[f'h2h:{y}:{x}']['mean']
        return float('nan')
    pmin = {n: T[f'panel:{n}']['min'] for n in ready}
    pmean = {n: T[f'panel:{n}']['mean'] for n in ready}
    lbr = {n: T[f'lbr:{n}']['mean'] for n in ready}
    print("\n=== LIMIT HOLD'EM (mbb/h)")
    print('variant        n  panel min    ' + '  '.join(f'{m:>8s}' for m in MEMBERS) + '   LBR          panel mean')
    for a in ORDER:
        ns = agents[a]
        mem = {m: [T[f'panel:{n}']['members'][m]['mean'] for n in ns] for m in MEMBERS}
        print(f'{a:13s} {len(ns)}  {ms([pmin[n] for n in ns], 1):12s}  ' +
              '  '.join(f'{st.fmean(mem[m]):+8.0f}' for m in MEMBERS) +
              f'   {ms([lbr[n] for n in ns]):11s}  {ms([pmean[n] for n in ns], 1)}')
        print('              sd of the members: ' + '  '.join(f'{m} {st.stdev(mem[m]):.0f}' for m in MEMBERS))
        print('              seeds: ' + ', '.join(f'{n.rsplit("_s", 1)[1]}: min {pmin[n]:+.0f} lbr {lbr[n]:.0f}' for n in ns))
        worst = [min((m for m in MEMBERS if m != 'random'), key=lambda m: T[f'panel:{n}']['members'][m]['mean']) for n in ns]
        print('              worst member per seed:', worst)
    for a in ('ppo', 'nfsp', 'deepcfr'):
        s, e = agents[a], agents[a + '_ext']
        if s and e:
            print(f'extended - standard {a}: panel min {st.fmean(pmin[n] for n in e) - st.fmean(pmin[n] for n in s):+.0f}, '
                  f'LBR {st.fmean(lbr[n] for n in e) - st.fmean(lbr[n] for n in s):+.0f}; '
                  f'against the three original seeds: panel min {st.fmean(pmin[n] for n in e) - st.fmean(pmin[n] for n in s[:3]):+.0f}, '
                  f'LBR {st.fmean(lbr[n] for n in e) - st.fmean(lbr[n] for n in s[:3]):+.0f}')
    print('permutation tests of the panel min (standard runs):')
    for x, y in itertools.combinations(STD, 2):
        print(f'  {x} vs {y}: {st.fmean(pmin[n] for n in agents[x]):+.0f} vs {st.fmean(pmin[n] for n in agents[y]):+.0f}'
              f'  p={perm_p([pmin[n] for n in agents[x]], [pmin[n] for n in agents[y]]):.3f}')
    print('extended against its standard version (permutation tests): ')
    for a in ('ppo', 'nfsp', 'deepcfr'):
        s, e = agents[a], agents[a + '_ext']
        if s and e:
            print(f'  {a}: LBR p={perm_p([lbr[n] for n in s], [lbr[n] for n in e]):.3f}, '
                  f'panel min p={perm_p([pmin[n] for n in s], [pmin[n] for n in e]):.3f}')

    std_agents = {a: agents[a] for a in STD}
    hypothesis_tests('Limit, standard runs, LBR', lbr, h, std_agents)
    hypothesis_tests('Limit, all seven variants, LBR', lbr, h, agents)
    names = [n for a in ORDER for n in agents[a]]
    mh = [np.nanmean([h(n, o) for o in names if algo[o] != algo[n]]) for n in names]
    print(f'\nSpearman over {len(names)} agents: h2h~panel min {spearman(mh, [pmin[n] for n in names]):+.2f}, '
          f'h2h~-LBR {spearman(mh, [-lbr[n] for n in names]):+.2f}, panel min~-LBR '
          f'{spearman([pmin[n] for n in names], [-lbr[n] for n in names]):+.2f}')
    sn = [n for a in STD for n in agents[a]]
    mhs = [np.nanmean([h(n, o) for o in sn if algo[o] != algo[n]]) for n in sn]
    print(f'Spearman over the {len(sn)} standard agents (h2h among the standard agents): h2h~panel min '
          f'{spearman(mhs, [pmin[n] for n in sn]):+.2f}, h2h~-LBR {spearman(mhs, [-lbr[n] for n in sn]):+.2f}')

    # cycles among the agents of three different variants
    cyc = tot = 0
    for x, y, z in itertools.combinations(names, 3):
        if len({algo[x], algo[y], algo[z]}) < 3:
            continue
        a, b, c = h(x, y) > 0, h(y, z) > 0, h(z, x) > 0
        tot += 1
        cyc += (a and b and c) or (not a and not b and not c)
    print(f'cycles among triples of agents of three variants: {cyc}/{tot} = {100 * cyc / tot:.1f} %')
    # wins of every pair of variants over the pairs of seeds
    print('pairs of variants: mean, pairs of seeds won by the first')
    for x, y in itertools.combinations(ORDER, 2):
        g = [h(a, b) for a in agents[x] for b in agents[y]]
        print(f'  {x:12s} {y:12s} {np.nanmean(g):+6.0f}  {sum(v > 0 for v in g)}/{len(g)}')


if __name__ == '__main__':
    leduc()
    limit()
