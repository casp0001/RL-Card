''' How many perfect-recall information sets of RLCard's Leduc share one
observation (36 values + legal-action mask), how often play reaches them,
and what the merging costs in exploitability.

usage: python experiments/analysis/leduc_infosets.py '''
import sys
import time
from collections import defaultdict

import numpy as np

import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import leduc as L  # noqa: E402

NAMES = {L.CALL: 'c', L.RAISE: 'r', L.FOLD: 'f', L.CHECK: 'k'}
RANK = 'JQK'


def obs_key(state, rank, public):
    info = state.info(rank, public)
    return info.state['obs'].tobytes(), tuple(info.state['legal_actions'])


def pr_key(state, rank, public):
    return (rank, public, state.history)


# 1. enumerate every decision node -> (perfect-recall key, observation key)
infosets = {}          # pr key -> obs key
seat_of = {}


def walk(state, ranks, public):
    if state.is_terminal():
        return
    s = state.pointer
    pub = public if state.round == 1 else None
    k = pr_key(state, ranks[s], pub)
    infosets[k] = obs_key(state, ranks[s], pub)
    seat_of[k] = s
    for a in state.legal_actions():
        walk(state.child(a), ranks, public)


for sb, bb, pub, p in L._deals():
    walk(L.LeducState(), (sb, bb), pub)

groups = defaultdict(list)
for k, o in infosets.items():
    groups[o].append(k)
merged = {k for ks in groups.values() if len(ks) > 1 for k in ks}
print(f'perfect-recall information sets: {len(infosets)}')
print(f'distinct observations (36 values + legal mask): {len(groups)}')
print(f'observations shared by >1 information set: {sum(len(v) > 1 for v in groups.values())}, '
      f'covering {len(merged)} information sets')
by_round = defaultdict(lambda: [0, 0])
for k in infosets:
    r = 0 if k[1] is None else 1
    by_round[r][0] += 1
    by_round[r][1] += k in merged
for r, (n, m) in sorted(by_round.items()):
    print(f'  round {r + 1}: {m} of {n} information sets merged')


def hist(h):
    return ' / '.join(''.join(NAMES[a] for a in rnd) or '-' for rnd in h)


# merge patterns, independent of the cards: group by (seat, histories) per obs, card-free
patterns = defaultdict(set)
for o, ks in groups.items():
    if len(ks) > 1:
        patterns[tuple(sorted({(seat_of[k], hist(k[2])) for k in ks}))].add(o)
print('\nmerge patterns (seat 0 = small blind; c call, r raise, k check, f fold; rounds separated by /):')
for pat, obs in sorted(patterns.items(), key=lambda x: -len(x[1])):
    print(f'  {len(obs):3d} observations: ' + '  ==  '.join(f'{"SB" if s == 0 else "BB"} {h}' for s, h in pat))


# 2. reach of merged information sets under a policy profile (both seats play `table`)
def reach_mass(table):
    mass = defaultdict(float)

    def go(state, ranks, public, reach):
        if state.is_terminal():
            return
        s = state.pointer
        pub = public if state.round == 1 else None
        mass[pr_key(state, ranks[s], pub)] += reach
        probs = table(state, ranks[s], pub)
        for a in state.legal_actions():
            if probs[a] > 0:
                go(state.child(a), ranks, public, reach * probs[a])
    for sb, bb, pub, p in L._deals():
        go(L.LeducState(), (sb, bb), pub, p)
    return mass


t = time.time()
eq = L.equilibrium(1000)
print(f'\nCFR+ equilibrium (perfect recall), 1000 iterations: {time.time() - t:.0f} s, '
      f'exploitability {L.exploitability(eq, by_key=True) * 1000:.2f} mbb/h')
for name, pol, by_key in (('CFR+ equilibrium', eq, True), ('uniform random', L.uniform_policy, False)):
    m = reach_mass(L._Table(pol, by_key))
    total = sum(m.values())
    hands_hit = defaultdict(float)
    print(f'{name}: {sum(v for k, v in m.items() if k in merged) / total:.1%} of decisions are at a merged '
          f'information set')


# 3a. the equilibrium projected onto observations: average the CFR+ strategy
# within each observation, weighted by the player's own reach (what a learner
# that sees only the observation could at best copy), then measure it exactly
def own_reach_mass(pol):
    mass = defaultdict(float)

    def go(state, ranks, public, reach_own):
        if state.is_terminal():
            return
        s = state.pointer
        pub = public if state.round == 1 else None
        info = state.info(ranks[s], pub)
        probs = pol(info)
        k = pr_key(state, ranks[s], pub)
        for seat in (0, 1):
            pass
        mass[k] += reach_own[s]
        for a in state.legal_actions():
            r = list(reach_own)
            r[s] *= probs[a]
            go(state.child(a), ranks, public, r)
    for sb, bb, pub, p in L._deals():
        go(L.LeducState(), (sb, bb), pub, [p, p])
    return mass


own = own_reach_mass(eq)
proj = {}
for o, ks in groups.items():
    acc = np.zeros(L.NUM_ACTIONS)
    for k in ks:
        st_info = None
        acc += own[k] * np.asarray(eq(L.Info({'legal_actions': dict.fromkeys(o[1])}, k)))
    proj[o] = acc / acc.sum() if acc.sum() > 0 else None


def projected(info):
    o = (info.state['obs'].tobytes(), tuple(info.state['legal_actions']))
    p = proj.get(o)
    if p is None:
        legal = list(info.state['legal_actions'])
        p = np.zeros(L.NUM_ACTIONS)
        p[legal] = 1 / len(legal)
    return p


print(f'\nCFR+ equilibrium averaged within each observation: exploitability '
      f'{L.exploitability(projected) * 1000:.1f} mbb/h')


# 3b. CFR+ run directly on the observations (imperfect recall: no convergence
# guarantee, but a tabular best effort for an agent that sees only the 36 values)
class ObsCFR(L.TabularCFR):
    def _cfr(self, state, ranks, public, reach, chance, traverser):
        if state.is_terminal():
            return state.payoff(traverser, ranks, public)
        seat = state.pointer
        pub = public if state.round == 1 else None
        key = obs_key(state, ranks[seat], pub)
        legal = state.legal_actions()
        sigma = self._strategy(key, legal)
        values = np.zeros(L.NUM_ACTIONS)
        for a in legal:
            r = list(reach)
            r[seat] *= sigma[a]
            values[a] = self._cfr(state.child(a), ranks, public, r, chance, traverser)
        node = float(sigma @ values)
        if seat == traverser:
            delta = self._delta.setdefault(key, np.zeros(L.NUM_ACTIONS))
            delta[legal] += chance * reach[1 - seat] * (values[legal] - node)
            avg = self.avg.setdefault(key, np.zeros(L.NUM_ACTIONS))
            avg += self.iterations * chance * reach[seat] * sigma
        return node


def obs_policy(cfr):
    def policy(info):
        o = (info.state['obs'].tobytes(), tuple(info.state['legal_actions']))
        a = cfr.avg.get(o)
        legal = list(info.state['legal_actions'])
        p = np.zeros(L.NUM_ACTIONS)
        if a is None or a[legal].sum() <= 0:
            p[legal] = 1 / len(legal)
        else:
            p[legal] = a[legal] / a[legal].sum()
        return p
    return policy


cfr = ObsCFR()
for n in (100, 300, 1000, 3000):
    cfr.iterate(n - cfr.iterations)
    print(f'CFR+ on the observations, {n:5d} iterations: exploitability '
          f'{L.exploitability(obs_policy(cfr)) * 1000:.1f} mbb/h')
