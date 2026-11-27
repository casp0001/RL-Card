''' Sensitivity of the algorithm comparison to the configuration.

The final evaluation compares one configuration per algorithm (the winner of
its tuning study). This script evaluates all three finalist configurations
of every study (three seeds each, 36 agents per game) with the protocol of
final_evaluation.py, so the spread between the configurations of one
algorithm can be compared with the differences between the algorithms.

No agent is trained: the checkpoints are the finalist runs of `tune.py
finalists`. Results that the final evaluation already contains (the winners'
panel, LBR and head-to-head matches) are copied, since all evaluations use
fixed deals and are deterministic.

    python experiments/run_config_sensitivity.py run --shard 0/4   (one process per shard)
    python experiments/run_config_sensitivity.py leduc
    python experiments/run_config_sensitivity.py merge

Output: experiments/final_configs/ (manifest.json, results.json, leduc.json).
'''

import os
import sys
import json
import time
import argparse
import itertools

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import final_evaluation as fe  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'experiments', 'final_configs')
TUNE = os.path.join(REPO_ROOT, 'experiments', 'tune')
LIMIT_STUDIES = {'dqn': 'dqn_v1', 'ppo': 'ppo_v2', 'nfsp': 'nfsp_v3', 'deepcfr': 'deepcfr_v1'}
LEDUC_STUDIES = {'dqn': 'leduc_dqn_v1', 'ppo': 'leduc_ppo_v1', 'nfsp': 'leduc_nfsp_v1',
                 'deepcfr': 'leduc_deepcfr_v1'}
SETTINGS = {'h2h_deals': 2000, 'panel_deals': 5000, 'lbr_deals': 5000, 'lbr_samples': 500,
            'panel_seed': fe.FINAL_PANEL_SEED}


def manifest(studies):
    entries = []
    for algo, study in studies.items():
        with open(os.path.join(TUNE, study, 'finalists', 'finalists.json'), encoding='utf-8') as f:
            record = json.load(f)
        win = record['winner']['trial']
        for r in sorted(record['runs'], key=lambda r: (r['trial'] != win, r['trial'], r['seed'])):
            if 'failed' in r:
                raise SystemExit(f'{study}: failed finalist run {r}')
            entries.append({'name': f'{algo}_t{r["trial"]}_s{r["seed"]}', 'algo': algo, 'kind': algo,
                            'config': f'{algo}_t{r["trial"]}', 'trial': r['trial'], 'seed': r['seed'],
                            'winner': r['trial'] == win, 'study': study,
                            'ckpt': r['log_dir'].replace('\\', '/'),
                            'final_name': f'{algo}_s{r["seed"]}' if r['trial'] == win else None,
                            'selection_min': r['final_min'], 'selection_mean': r['final_mean']})
    return entries


def tasks_of(entries):
    tasks = [('h2h', a, b) for a, b in itertools.combinations(entries, 2) if a['config'] != b['config']]
    for e in entries:
        tasks += [('panel', e, None), ('lbr', e, None)]
    return tasks


def reused(entries):
    ''' Tasks of the winners that experiments/final/results.json already holds. '''
    with open(os.path.join(REPO_ROOT, 'experiments', 'final', 'results.json'), encoding='utf-8') as f:
        final = json.load(f)
    for k in SETTINGS:
        if final['settings'][k] != SETTINGS[k]:
            raise SystemExit(f'final evaluation used a different {k}')
    old = final['tasks']
    out = {}
    for kind, a, b in tasks_of([e for e in entries if e['winner']]):
        new_key = fe._key(kind, a, b)
        if kind == 'h2h':
            fwd, rev = f'h2h:{a["final_name"]}:{b["final_name"]}', f'h2h:{b["final_name"]}:{a["final_name"]}'
            if fwd in old:
                out[new_key] = dict(old[fwd], reused=fwd)
            elif rev in old:
                out[new_key] = dict(fe._flip(old[rev]), reused=rev)
        else:
            key = f'{kind}:{a["final_name"]}'
            if key in old:
                out[new_key] = dict(old[key], reused=key)
    return out


def cmd_run(a):
    import torch
    from agent_loading import load_policy
    from eval_panel import Panel, DEFAULT_MEMBERS, duplicate_match
    from exploitability import LBR
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    entries = manifest(LIMIT_STUDIES)
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(entries, f, indent=1)
    base = {} if a.no_reuse else reused(entries)
    shard, shards = (int(x) for x in a.shard.split('/'))
    results = fe.Results(os.path.join(OUT, f'results_shard{shard}.json'), SETTINGS)
    todo = [t for t in tasks_of(entries) if fe._key(*t) not in base]
    if a.only:
        todo = [t for t in todo if fe._key(*t) in a.only]
    else:
        # LBR and panel first (longest), spread evenly over the shards
        todo.sort(key=lambda t: {'lbr': 0, 'panel': 1, 'h2h': 2}[t[0]])
        todo = todo[shard::shards]
    todo = [t for t in todo if not results.has(fe._key(*t))]
    print(f'shard {shard}/{shards}: {len(base)} reused, {len(todo)} to run', flush=True)
    policies = {}

    def policy(e):
        if e['name'] not in policies:
            policies[e['name']] = load_policy(e['kind'], os.path.join(REPO_ROOT, e['ckpt']))
        return policies[e['name']]

    for i, (kind, x, y) in enumerate(todo, 1):
        start = time.perf_counter()
        key = fe._key(kind, x, y)
        if kind == 'h2h':
            r = duplicate_match(policy(x), policy(y), SETTINGS['h2h_deals'], details=True)
            text = f'{r["mean"]:+.1f} +/- {r["se"]:.1f}'
        elif kind == 'panel':
            p = Panel(DEFAULT_MEMBERS, num_deals=SETTINGS['panel_deals'],
                      eval_seed=SETTINGS['panel_seed']).evaluate(policy(x))
            r = {'members': p['members'], 'min': p['min'], 'mean': p['mean'], 'actions': p['actions']}
            text = f'min {r["min"]:+.1f}'
        else:
            r = fe._lbr_chunked(results, key, policy(x), SETTINGS['lbr_deals'], SETTINGS['lbr_samples'],
                                LBR, x['name'])
            text = f'{r["mean"]:+.1f} +/- {r["se"]:.1f}'
        r['seconds'] = r.get('seconds_total', time.perf_counter() - start)
        results.put(key, r)
        print(f'[{i}/{len(todo)}] {key}: {text}  ({r["seconds"]:.0f}s)', flush=True)


def cmd_merge(a):
    entries = manifest(LIMIT_STUDIES)
    tasks = reused(entries)
    for name in sorted(os.listdir(OUT)):
        if name.startswith('results_shard') and name.endswith('.json'):
            with open(os.path.join(OUT, name), encoding='utf-8') as f:
                part = json.load(f)
            if part['settings'] != SETTINGS:
                raise SystemExit(f'{name}: different settings')
            tasks.update({k: v for k, v in part['tasks'].items() if not k.startswith('partial:')})
    missing = [fe._key(*t) for t in tasks_of(entries) if fe._key(*t) not in tasks]
    with open(os.path.join(OUT, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump({'settings': SETTINGS, 'tasks': tasks}, f, indent=1)
    print(f'{len(tasks)} tasks merged, {len(missing)} missing', missing[:10])


def cmd_leduc(a):
    ''' Exact Leduc round robin of all finalist configurations. '''
    import torch
    from agent_loading import load_policy
    from leduc import match_value, policy_of, equilibrium
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    entries = manifest(LEDUC_STUDIES)
    eq = equilibrium()
    probs = {e['name']: policy_of(load_policy(e['kind'], os.path.join(REPO_ROOT, e['ckpt']))) for e in entries}
    start = time.perf_counter()
    value = {}
    for e in entries:
        value[f'{e["name"]}:cfr+'] = match_value(probs[e['name']], eq, b_by_key=True) * 1000
    for x, y in itertools.combinations(entries, 2):
        if x['config'] != y['config']:
            value[f'{x["name"]}:{y["name"]}'] = match_value(probs[x['name']], probs[y['name']]) * 1000
    print(f'{len(value)} exact matches in {time.perf_counter() - start:.0f}s')
    for e in entries:
        e['exploitability'] = -e.pop('selection_min')
        e.pop('selection_mean')
    with open(os.path.join(OUT, 'leduc.json'), 'w', encoding='utf-8') as f:
        json.dump({'agents': entries, 'h2h': value}, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--shard', default='0/1', help='i/n: run every n-th task starting at i')
    r.add_argument('--threads', type=int, default=4)
    r.add_argument('--no_reuse', action='store_true', help='do not copy results of the final evaluation')
    r.add_argument('--only', nargs='*', help='run exactly these task keys (to check the copied results)')
    sub.add_parser('merge')
    le = sub.add_parser('leduc')
    le.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    {'run': cmd_run, 'merge': cmd_merge, 'leduc': cmd_leduc}[a.cmd](a)


if __name__ == '__main__':
    main()
