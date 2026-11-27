''' Evaluation of the additional seeds (experiments/run_extra_seeds.py)
together with the final agents.

Limit Hold'em: copies experiments/final/{manifest.json,results.json} to
experiments/final5/, adds the extra-seed agents of the four winners to the
manifest and runs final_evaluation.py there. Finished tasks are reused, so
only the tasks of the new agents are computed. experiments/final/ is not
changed.

Leduc Hold'em: exact exploitability, result against CFR+ and against the
random policy, and the exact round robin of the five seeds of every winner
-> experiments/final5/leduc.json.

    python experiments/run_five_seeds_eval.py [--threads 8] [--seeds 1045 1046]
'''
import os
import sys
import json
import time
import shutil
import argparse
import itertools
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

FINAL = os.path.join('experiments', 'final')
OUT = os.path.join('experiments', 'final5')
LIMIT = {'dqn': 'dqn_v1', 'ppo': 'ppo_v2', 'nfsp': 'nfsp_v3', 'deepcfr': 'deepcfr_v1'}
LEDUC = {'dqn': 'leduc_dqn_v1', 'ppo': 'leduc_ppo_v1', 'nfsp': 'leduc_nfsp_v1', 'deepcfr': 'leduc_deepcfr_v1'}


def winner(study):
    with open(os.path.join('experiments', 'tune', study, 'finalists', 'finalists.json'), encoding='utf-8') as f:
        return json.load(f)['winner']


def extra_dir(study, trial, seed):
    return f'experiments/tune/{study}/extra_seeds/trial_{trial}/seed_{seed}'


def limit(a):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(FINAL, 'manifest.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    names = {e['name'] for e in manifest}
    for algo, study in LIMIT.items():
        w = winner(study)
        for seed in a.seeds:
            d = extra_dir(study, w['trial'], seed)
            if not os.path.isfile(os.path.join(d, 'extra.json')):
                print(f'{d}: not trained, skipped', flush=True)
                continue
            name = f'{algo}_s{seed}'
            if name not in names:
                # after the last agent of the same algorithm, so that the tables keep their order
                last = max(i for i, e in enumerate(manifest) if e['algo'] == algo)
                manifest.insert(last + 1, {'name': name, 'algo': algo, 'kind': algo, 'ckpt': d, 'seed': seed,
                                           'study': study, 'trial': w['trial'], 'params': w['params']})
                names.add(name)
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=1)
    if not os.path.isfile(os.path.join(OUT, 'results.json')):
        shutil.copyfile(os.path.join(FINAL, 'results.json'), os.path.join(OUT, 'results.json'))
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    subprocess.run([sys.executable, '-u', 'final_evaluation.py', 'run', '--manifest',
                    os.path.join(OUT, 'manifest.json'), '--out', OUT], check=True, env=env)


def leduc(a):
    import torch
    from agent_loading import load_policy
    from leduc import match_value, policy_of, equilibrium, exploitability, uniform_policy
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    agents = []
    for algo, study in LEDUC.items():
        w = winner(study)
        for seed in list(w['seeds']) + list(a.seeds):
            d = (f'experiments/tune/{study}/finalists/trial_{w["trial"]}/seed_{seed}' if seed in w['seeds']
                 else extra_dir(study, w['trial'], seed))
            if seed not in w['seeds'] and not os.path.isfile(os.path.join(d, 'extra.json')):
                print(f'{d}: not trained, skipped', flush=True)
                continue
            agents.append({'name': f'{algo}_s{seed}', 'algo': algo, 'seed': seed, 'ckpt': d})
    eq = equilibrium()
    probs = {e['name']: policy_of(load_policy(e['algo'], os.path.join(REPO, e['ckpt']))) for e in agents}
    start = time.perf_counter()
    for e in agents:
        p = probs[e['name']]
        e['exploitability'] = exploitability(p) * 1000
        e['vs_cfr'] = match_value(p, eq, b_by_key=True) * 1000
        e['vs_random'] = match_value(p, uniform_policy) * 1000
    h2h = {}
    for x, y in itertools.combinations(agents, 2):
        if x['algo'] != y['algo']:
            h2h[f'{x["name"]}:{y["name"]}'] = match_value(probs[x['name']], probs[y['name']]) * 1000
    with open(os.path.join(OUT, 'leduc.json'), 'w', encoding='utf-8') as f:
        json.dump({'agents': agents, 'h2h': h2h}, f, indent=1)
    print(f'leduc: {len(agents)} agents, {len(h2h)} exact matches in {time.perf_counter() - start:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seeds', nargs='*', type=int, default=[1045, 1046])
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--only', choices=['limit', 'leduc'])
    a = p.parse_args()
    if a.only != 'limit':
        leduc(a)
    if a.only != 'leduc':
        limit(a)


if __name__ == '__main__':
    main()
