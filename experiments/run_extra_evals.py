''' Evaluation-only follow-ups to the final evaluation (nothing is trained).

Variants of the final agents, each measured with the final protocol (held-out
panel: 5000 duplicate deals per member from FINAL_PANEL_SEED; LBR: 5000 deals
from its default seed) in Limit hold'em, and exactly in Leduc hold'em:

  deepcfr_current  Deep CFR's current strategy instead of its average strategy:
                   regret matching on the advantage network of one player (the
                   blinds are assigned at random every hand, so each player's
                   network covers both positions; both networks are measured,
                   'current0' and 'current1'). CFR guarantees convergence only
                   for the average strategy.
  ppo_greedy       PPO playing the most likely action instead of sampling from
                   its policy (a deterministic strategy).
  nfsp_br          NFSP's best response (greedy Q-network) instead of its
                   average policy.
  tuning           the start configuration of each study (trial 0, a finalist
                   in dqn_v1, ppo_v2 and deepcfr_v1) against the winner: the
                   same protocol plus duplicate head-to-head matches (2000 deals,
                   the h2h seed range) between every winner and start seed.

The reference values of the final agents themselves come from
experiments/final/results.json (Limit) and are recomputed exactly (Leduc).

    python experiments/run_extra_evals.py --dry_run    list the jobs
    python experiments/run_extra_evals.py              run everything missing (resumable)
    python experiments/run_extra_evals.py report       tables

Output: experiments/final/extra_evals/jobs/<job>.json, extra_evals.md
'''
import os
import sys
import json
import time
import argparse
import statistics
import subprocess

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

OUT = os.path.join(REPO, 'experiments', 'final', 'extra_evals')
MANIFEST = os.path.join(REPO, 'experiments', 'final', 'manifest.json')
RESULTS = os.path.join(REPO, 'experiments', 'final', 'results.json')
LEDUC_STUDIES = {'dqn': 'leduc_dqn_v1', 'ppo': 'leduc_ppo_v1', 'nfsp': 'leduc_nfsp_v1', 'deepcfr': 'leduc_deepcfr_v1'}
TUNING_STUDIES = {'dqn': 'dqn_v1', 'ppo': 'ppo_v2', 'deepcfr': 'deepcfr_v1'}
H2H_SEED = 40_000_000


def finalists(study):
    with open(os.path.join(REPO, 'experiments', 'tune', study, 'finalists', 'finalists.json'), encoding='utf-8') as f:
        return json.load(f)


def run_dir(study, trial, seed):
    return os.path.join('experiments', 'tune', study, 'finalists', f'trial_{trial}', f'seed_{seed}')


# --------------------------------------------------------------------------- #
# Policies of the variants
# --------------------------------------------------------------------------- #

def deepcfr_current(ckpt_dir, player):
    ''' Regret matching on one player's advantage network (as Deep CFR's traversal). '''
    import torch
    from agent_loading import load_policy, Policy, _load, _resolve
    base = load_policy('deepcfr', ckpt_dir)
    agent = base.agent
    checkpoint = _load(_resolve(ckpt_dir, 'model.ckpt'))
    net = agent._advantage_networks[player]
    net.load_state_dict(checkpoint[f'advantage_network_{player}'])
    net.eval()

    class DeepCFRCurrentPolicy(Policy):
        batched = True
        kind = 'deepcfr'

        def __init__(self):
            self.agent = agent
            self._set_input_dim(agent._info_state_dim)

        def probs_batch_obs(self, obs, legal):
            from deep_cfr_agent_new import _DEVICE
            with torch.no_grad():
                adv = net(torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(_DEVICE)).cpu().numpy()
            legal = list(legal)
            pos = np.zeros_like(adv)
            pos[:, legal] = np.maximum(adv[:, legal], 0.0)
            total = pos.sum(axis=1, keepdims=True)
            out = np.where(total > 0, pos / np.where(total > 0, total, 1), 0.0)
            # no positive regret: the legal action with the largest advantage (as in training)
            none = total[:, 0] <= 0
            if none.any():
                masked = np.full_like(adv, -np.inf)
                masked[:, legal] = adv[:, legal]
                best = masked.argmax(axis=1)
                out[none] = 0.0
                out[np.flatnonzero(none), best[none]] = 1.0
            return out
    return DeepCFRCurrentPolicy()


def ppo_greedy(ckpt_dir):
    from agent_loading import load_policy
    p = load_policy('ppo', ckpt_dir)
    p.agent.evaluate_with = 'greedy'
    return p


def nfsp_best_response(ckpt_dir):
    from agent_loading import load_policy, DQNPolicy
    p = load_policy('nfsp', ckpt_dir)
    rl = p.agent._rl_agent
    qnet = getattr(rl.q_estimator, 'qnet', None)
    if qnet is not None:
        qnet.eval()
    return DQNPolicy(rl)


def build(variant, kind, ckpt_dir):
    from agent_loading import load_policy
    if variant == 'reference':
        return load_policy(kind, ckpt_dir)
    if variant in ('current0', 'current1'):
        return deepcfr_current(ckpt_dir, int(variant[-1]))
    if variant == 'greedy':
        return ppo_greedy(ckpt_dir)
    if variant == 'best_response':
        return nfsp_best_response(ckpt_dir)
    if variant == 'start':
        return load_policy(kind, ckpt_dir)
    raise ValueError(variant)


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #

def jobs():
    ''' job name -> spec dict '''
    out = {}
    with open(MANIFEST, encoding='utf-8') as f:
        manifest = json.load(f)
    limit_variants = {'deepcfr': ['current0', 'current1'], 'deepcfr_ext': ['current0', 'current1'],
                      'ppo': ['greedy'], 'ppo_ext': ['greedy'], 'nfsp': ['best_response'], 'nfsp_ext': ['best_response']}
    for e in manifest:
        for v in limit_variants.get(e['algo'], []):
            out[f'limit__{v}__{e["name"]}'] = {'game': 'limit', 'variant': v, 'kind': e['kind'], 'algo': e['algo'],
                                               'agent': e['name'], 'seed': e['seed'], 'ckpt': e['ckpt']}
    for algo, study in TUNING_STUDIES.items():
        for s in finalists(study)['winner']['seeds']:
            out[f'limit__start__{algo}_s{s}'] = {'game': 'limit', 'variant': 'start', 'kind': algo, 'algo': algo,
                                                 'agent': f'{algo}_start_s{s}', 'seed': s,
                                                 'ckpt': run_dir(study, 0, s)}
    leduc_variants = {'deepcfr': ['reference', 'current0', 'current1'], 'ppo': ['reference', 'greedy'],
                      'nfsp': ['reference', 'best_response']}
    for algo, variants in leduc_variants.items():
        fin = finalists(LEDUC_STUDIES[algo])
        for s in fin['winner']['seeds']:
            for v in variants:
                out[f'leduc__{v}__{algo}_s{s}'] = {'game': 'leduc', 'variant': v, 'kind': algo, 'algo': algo,
                                                   'agent': f'leduc_{algo}_s{s}', 'seed': s,
                                                   'ckpt': run_dir(LEDUC_STUDIES[algo], fin['winner']['trial'], s)}
    for algo, study in TUNING_STUDIES.items():
        out[f'h2h__tuning__{algo}'] = {'game': 'h2h', 'variant': 'tuning', 'algo': algo, 'study': study}
    return out


def job_path(name):
    return os.path.join(OUT, 'jobs', f'{name}.json')


def run_job(name, spec, a):
    import torch
    torch.set_num_threads(a.threads)
    start = time.time()
    if spec['game'] == 'limit':
        from eval_panel import Panel, DEFAULT_MEMBERS
        from exploitability import LBR
        from final_evaluation import FINAL_PANEL_SEED
        policy = build(spec['variant'], spec['kind'], os.path.join(REPO, spec['ckpt']))
        panel = Panel(DEFAULT_MEMBERS, num_deals=a.panel_deals, eval_seed=FINAL_PANEL_SEED).evaluate(policy)
        lbr = LBR(policy, samples=500).evaluate(a.lbr_deals)
        result = {'panel': {'min': panel['min'], 'mean': panel['mean'],
                            'members': {k: v['mean'] for k, v in panel['members'].items()},
                            'actions': panel['actions']},
                  'lbr': {'mean': lbr['mean'], 'se': lbr['se']}}
    elif spec['game'] == 'leduc':
        from leduc import LeducPanel
        policy = build(spec['variant'], spec['kind'], os.path.join(REPO, spec['ckpt']))
        r = LeducPanel().evaluate(policy)
        result = {'exploitability': r['exploitability'], 'vs_equilibrium': r['mean'],
                  'vs_random': r['members']['random']['mean'], 'actions': r['actions']}
    else:
        from agent_loading import load_policy
        from eval_panel import duplicate_match
        study = spec['study']
        seeds = finalists(study)['winner']['seeds']
        win_trial = finalists(study)['winner']['trial']
        matches = {}
        for s in seeds:
            w = load_policy(spec['algo'], os.path.join(REPO, run_dir(study, win_trial, s)))
            for t in seeds:
                st = load_policy(spec['algo'], os.path.join(REPO, run_dir(study, 0, t)))
                r = duplicate_match(w, st, a.h2h_deals, eval_seed=H2H_SEED)
                matches[f'{s}:{t}'] = {'mean': r['mean'], 'se': r['se']}
                print(f'  {spec["algo"]} winner s{s} vs start s{t}: {r["mean"]:+.0f} +/- {r["se"]:.0f}', flush=True)
        result = {'matches': matches, 'deals': a.h2h_deals}
    result.update(spec=spec, seconds=time.time() - start)
    os.makedirs(os.path.join(OUT, 'jobs'), exist_ok=True)
    path = job_path(name)
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    os.replace(path + '.tmp', path)


def cmd_run(a):
    js = jobs()
    todo = [n for n in js if not os.path.isfile(job_path(n))]
    print(f'{len(js)} jobs, {len(js) - len(todo)} done, {len(todo)} to run', flush=True)
    if a.dry_run:
        for n in js:
            spec = js[n]
            ok = 'ckpt' not in spec or os.path.isdir(os.path.join(REPO, spec['ckpt']))
            print(f'  {n:45s} {"" if ok else "MISSING " + spec["ckpt"]}')
        return
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    # Limit jobs first (the longest), Leduc ones are seconds to minutes
    todo.sort(key=lambda n: (not n.startswith('limit'), n))
    running = []
    for n in todo:
        while len(running) >= a.processes:
            running = [p for p in running if p.poll() is None]
            time.sleep(2)
        log = open(os.path.join(OUT, 'logs', f'{n}.log'), 'w', encoding='utf-8')
        cmd = [sys.executable, '-u', os.path.abspath(__file__), 'one', '--job', n, '--threads', str(a.threads),
               '--panel_deals', str(a.panel_deals), '--lbr_deals', str(a.lbr_deals), '--h2h_deals', str(a.h2h_deals)]
        running.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO))
        print(f'{time.strftime("%H:%M:%S")}  started {n}', flush=True)
    for p in running:
        p.wait()
    missing = [n for n in js if not os.path.isfile(job_path(n))]
    print(f'done; {len(missing)} jobs failed: {missing}' if missing else 'all jobs done', flush=True)
    cmd_report(a)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _ms(xs, sign=True, digits=0):
    xs = [x for x in xs if x is not None]
    if not xs:
        return ''
    m = statistics.fmean(xs)
    s = f'{m:+.{digits}f}' if sign else f'{m:.{digits}f}'
    return s + (f' ({statistics.stdev(xs):.{digits}f})' if len(xs) > 1 else '')


def cmd_report(a):
    js = jobs()
    res = {}
    for n in js:
        if os.path.isfile(job_path(n)):
            with open(job_path(n), encoding='utf-8') as f:
                res[n] = json.load(f)
    with open(RESULTS, encoding='utf-8') as f:
        tasks = json.load(f)['tasks']
    with open(MANIFEST, encoding='utf-8') as f:
        manifest = json.load(f)
    md = []

    # Limit: variants of the final agents vs the final agents themselves
    members = ['station', 'maniac', 'nit', 'tag', 'lag']
    header = ['algorithm', 'variant', 'panel min', 'panel mean'] + members + ['LBR']
    rows = []
    groups = [('deepcfr', ['current0', 'current1']), ('deepcfr_ext', ['current0', 'current1']),
              ('ppo', ['greedy']), ('ppo_ext', ['greedy']), ('nfsp', ['best_response']),
              ('nfsp_ext', ['best_response'])]
    for algo, variants in groups:
        agents = [e['name'] for e in manifest if e['algo'] == algo]
        ref = [tasks[f'panel:{n}'] for n in agents]
        ref_lbr = [tasks[f'lbr:{n}']['mean'] for n in agents]
        rows.append([algo, 'final agent', _ms([r['min'] for r in ref]), _ms([r['mean'] for r in ref])]
                    + [_ms([r['members'][m]['mean'] for r in ref]) for m in members] + [_ms(ref_lbr, sign=False)])
        for v in variants:
            rs = [res[f'limit__{v}__{n}'] for n in agents if f'limit__{v}__{n}' in res]
            if rs:
                rows.append([algo, v, _ms([r['panel']['min'] for r in rs]), _ms([r['panel']['mean'] for r in rs])]
                            + [_ms([r['panel']['members'][m] for r in rs]) for m in members]
                            + [_ms([r['lbr']['mean'] for r in rs], sign=False)])
    md += ['### Limit: variants of the final agents (final protocol)\n', '| ' + ' | '.join(header) + ' |',
           '|' + '---|' * len(header)] + ['| ' + ' | '.join(r) + ' |' for r in rows]

    # Limit: start configuration vs winner
    rows = []
    for algo, study in TUNING_STUDIES.items():
        agents = [e['name'] for e in manifest if e['algo'] == algo]
        ref = [tasks[f'panel:{n}'] for n in agents]
        rows.append([algo, 'winner (final agent)', _ms([r['min'] for r in ref]), _ms([r['mean'] for r in ref]),
                     _ms([tasks[f'lbr:{n}']['mean'] for n in agents], sign=False), ''])
        rs = [v for n, v in res.items() if n.startswith(f'limit__start__{algo}_')]
        h = res.get(f'h2h__tuning__{algo}')
        h2h = ''
        if h:
            ms = [m['mean'] for m in h['matches'].values()]
            se = (sum(m['se'] ** 2 for m in h['matches'].values()) ** 0.5) / len(ms)
            h2h = f'{statistics.fmean(ms):+.0f} ± {se:.0f} (card noise only)'
        if rs:
            rows.append([algo, 'start configuration (trial 0)', _ms([r['panel']['min'] for r in rs]),
                         _ms([r['panel']['mean'] for r in rs]), _ms([r['lbr']['mean'] for r in rs], sign=False), h2h])
    md += ['', '### Limit: does tuning pay off? Start configuration vs the selected winner\n',
           '| algorithm | configuration | panel min | panel mean | LBR | winner vs start, head-to-head |',
           '|---|---|---|---|---|---|'] + ['| ' + ' | '.join(r) + ' |' for r in rows]

    # Leduc exact
    rows = []
    for algo, variants in (('deepcfr', ['reference', 'current0', 'current1']), ('ppo', ['reference', 'greedy']),
                           ('nfsp', ['reference', 'best_response'])):
        for v in variants:
            rs = [r for n, r in res.items() if n.startswith(f'leduc__{v}__{algo}_')]
            if rs:
                rows.append([algo, 'final agent' if v == 'reference' else v,
                             _ms([r['exploitability'] for r in rs], sign=False),
                             _ms([r['vs_equilibrium'] for r in rs]), _ms([r['vs_random'] for r in rs])])
    md += ['', '### Leduc: exact values of the variants\n',
           '| algorithm | variant | exploitability | vs CFR+ | vs random |', '|---|---|---|---|---|']
    md += ['| ' + ' | '.join(r) + ' |' for r in rows]
    md += ['', 'mbb/hand, mean (sd over the three seeds). Limit: held-out panel 5000 duplicate deals per member, '
           'LBR 5000 deals; final agents from experiments/final/results.json (same protocol).']
    text = '\n'.join(md) + '\n'
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'extra_evals.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', nargs='?', default='run', choices=['run', 'one', 'report'])
    p.add_argument('--job')
    p.add_argument('--processes', type=int, default=4)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--panel_deals', type=int, default=5000)
    p.add_argument('--lbr_deals', type=int, default=5000)
    p.add_argument('--h2h_deals', type=int, default=2000)
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args()
    if a.command == 'one':
        return run_job(a.job, jobs()[a.job], a)
    if a.command == 'report':
        return cmd_report(a)
    cmd_run(a)


if __name__ == '__main__':
    main()
