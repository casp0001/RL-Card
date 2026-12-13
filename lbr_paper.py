''' LBR with the raise rule of the original algorithm, on the final agents.

exploitability.py values a raise with the same win probability as a call.
Lisy & Bowling (2017), Figure 1, first removes the folding hands from the
opponent's range and computes the win probability of a raise against the
rest. This script repeats the final LBR evaluation with that rule, on the same
deals, and leaves the original results untouched.

Run from the repository root:
    python lbr_paper.py run --workers 12     (evaluates the agents not done yet)
    python lbr_paper.py report               (compares with final5/results.json)

Results: experiments/final5/lbr_paper/<agent>.json
'''

import os
import json
import argparse
import itertools
import multiprocessing as mp

import torch

from exploitability import LBR, lbr_values, card_from_str, CALL, RAISE, FOLD, CHECK
from agent_loading import load_policy

FINAL = os.path.join('experiments', 'final5')
OUT = os.path.join(FINAL, 'lbr_paper')
ALGOS = ('dqn', 'ppo', 'nfsp', 'deepcfr')
DEALS = 5000      # as in final5/results.json
SAMPLES = 500


class PaperLBR(LBR):
    ''' LBR whose raise is valued against the range that does not fold. '''

    def _decide(self, state, weights):
        raw = state['raw_obs']
        legal = state['legal_actions']
        hole = [card_from_str(c) for c in raw['hand']]
        board = [card_from_str(c) for c in raw['public_cards']]
        w = weights * self._live(hole + board)
        if w.sum() <= 0:
            w = self._live(hole + board).astype(float)
        wp = self._win_probability(hole, board, w)
        pot = sum(raw['all_chips'])
        to_call = max(raw['all_chips']) - raw['my_chips']
        values = lbr_values([a for a in legal if a != RAISE], wp, pot, to_call)

        if RAISE in legal:
            r = self.env.game.round.raise_amount
            after, _ = self.env.step(RAISE)
            probs = self._opponent_probs(after, w > 0)
            self.env.step_back()
            # Env.step_back does not undo the env's own bookkeeping
            self.env.action_recorder.pop()
            self.env.timestep -= 1
            fp = float((w * probs[:, FOLD]).sum() / w.sum())
            rest = w * (1.0 - probs[:, FOLD])
            wp_rest = self._win_probability(hole, board, rest) if rest.sum() > 1e-12 else 0.0
            values[RAISE] = fp * pot + (1 - fp) * (wp_rest * (pot + r) - (1 - wp_rest) * (to_call + r))

        order = [CHECK, CALL, RAISE, FOLD]
        return max(values, key=lambda a: (values[a], -order.index(a)))


def load_json(*path):
    with open(os.path.join(*path), encoding='utf-8') as f:
        return json.load(f)


def final_agents():
    ''' Manifest entries that have an LBR result in the final evaluation. '''
    tasks = load_json(FINAL, 'results.json')['tasks']
    return [e for e in load_json(FINAL, 'manifest.json') if 'lbr:' + e['name'] in tasks]


def evaluate_agent(job):
    entry, deals, out = job
    torch.set_num_threads(1)
    policy = load_policy(entry['kind'], entry.get('ckpt'), device='cpu')
    result = PaperLBR(policy, samples=SAMPLES).evaluate(deals, return_per_deal=True)
    with open(os.path.join(out, entry['name'] + '.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f)
    print(f'{entry["name"]:18s} {result["mean"]:8.1f} +/- {result["se"]:5.1f} mbb/h', flush=True)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    jobs = [(e, args.deals, args.out) for e in final_agents()
            if (not args.agent or e['name'] in args.agent)
            and not os.path.exists(os.path.join(args.out, e['name'] + '.json'))]
    print(f'{len(jobs)} agents to evaluate', flush=True)
    with mp.Pool(args.workers) as pool:
        for _ in pool.imap_unordered(evaluate_agent, jobs):
            pass


def permutation_p(x, y):
    ''' Two-sided exact permutation test of the difference of the means. '''
    both = x + y
    observed = abs(sum(x) / len(x) - sum(y) / len(y))
    count = total = 0
    for first in itertools.combinations(range(len(both)), len(x)):
        a = sum(both[i] for i in first)
        diff = abs(a / len(x) - (sum(both) - a) / len(y))
        count += diff >= observed - 1e-9
        total += 1
    return count / total


def holm(pvalues):
    adjusted, previous = {}, 0.0
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        previous = max(previous, min(1.0, (len(pvalues) - i) * p))
        adjusted[key] = previous
    return adjusted


def report(args):
    tasks = load_json(FINAL, 'results.json')['tasks']
    names = [e['name'] for e in final_agents()]
    old = {n: tasks['lbr:' + n]['mean'] for n in names}
    new = {n: load_json(args.out, n + '.json')['mean'] for n in names}

    print('mean LBR (mbb/h)     original rule   this repository')
    for variant in [a + s for s in ('', '_ext') for a in ALGOS]:
        members = [n for n in names if n.rsplit('_s', 1)[0] == variant]
        if members:
            mean = lambda values: sum(values[n] for n in members) / len(members)
            print(f'  {variant:14s} {len(members)} seeds {mean(new):8.0f} {mean(old):14.0f}')

    standard = [n for n in names if n.rsplit('_s', 1)[0] in ALGOS]
    for label, lbr in (('original rule', new), ('this repository', old)):
        by_algo = {a: [lbr[n] for n in standard if n.rsplit('_s', 1)[0] == a] for a in ALGOS}
        p = {(a, b): permutation_p(by_algo[a], by_algo[b]) for a, b in itertools.combinations(ALGOS, 2)}
        print(f'\npermutation tests, {label}:')
        for (a, b), value in holm(p).items():
            print(f'  {a:8s} {b:8s} p = {p[(a, b)]:.3f}   Holm {value:.3f}')

        wins = pairs = 0
        for a, b in itertools.combinations(standard, 2):
            if a.rsplit('_s', 1)[0] == b.rsplit('_s', 1)[0]:
                continue
            better, worse = (a, b) if lbr[a] < lbr[b] else (b, a)
            if f'h2h:{better}:{worse}' in tasks:
                result = tasks[f'h2h:{better}:{worse}']['mean']
            else:
                result = -tasks[f'h2h:{worse}:{better}']['mean']
            pairs += 1
            wins += result > 0
        print(f'  the agent with the lower LBR value wins {wins} of {pairs} matches')


def main():
    p = argparse.ArgumentParser(description='LBR with the raise rule of Lisy & Bowling (2017)')
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='evaluate the final agents')
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--deals', type=int, default=DEALS)
    r.add_argument('--agent', nargs='*', help='only these agents')
    r.add_argument('--out', default=OUT)
    s = sub.add_parser('report', help='compare with the original results')
    s.add_argument('--out', default=OUT)
    args = p.parse_args()
    (run if args.command == 'run' else report)(args)


if __name__ == '__main__':
    main()
