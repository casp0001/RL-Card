''' Additional seeds of the studies' winners: the winning configuration of
every tuning study, trained again with the standard budget and new seeds
(default 1045 and 1046, after the finalists' 1042-1044), so that the final
comparison has five seeds per algorithm instead of three.

    python experiments/run_extra_seeds.py [--processes 4] [--threads 4] [--seeds 1045 1046]

Each run is trained in its own process, --processes at a time, longest
studies first. Resumable: a finished run (extra.json present) is skipped, an
unfinished one restarts from scratch. finalists.json is not touched.
Output: experiments/tune/<study>/extra_seeds/trial_<n>/seed_<s>/
'''
import os
import sys
import json
import time
import shutil
import argparse
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

# longest runs first, so that the short ones fill the remaining time
STUDIES = ['dqn_v1', 'deepcfr_v1', 'nfsp_v3', 'leduc_dqn_v1', 'ppo_v2', 'leduc_nfsp_v1',
           'leduc_ppo_v1', 'leduc_deepcfr_v1']


def winner(study):
    with open(os.path.join('experiments', 'tune', study, 'finalists', 'finalists.json'), encoding='utf-8') as f:
        return json.load(f)['winner']


def run_dir(study, trial, seed):
    return os.path.join('experiments', 'tune', study, 'extra_seeds', f'trial_{trial}', f'seed_{seed}')


def cmd_one(a):
    ''' Train one run (called in a subprocess by cmd_all). '''
    import torch
    import tune
    torch.set_num_threads(a.threads)
    cfg = tune.load_config(a.study)
    w = winner(a.study)
    log_dir = run_dir(a.study, w['trial'], a.seed)
    module, args = tune.build_args(cfg, w['params'], log_dir, a.seed, save_model=True)
    history = []

    def track(episode, results):
        history.append(results['min'])
        return False

    start = time.time()
    module.train(args, track)
    with open(os.path.join(log_dir, 'extra.json'), 'w', encoding='utf-8') as f:
        json.dump({'study': a.study, 'trial': w['trial'], 'seed': a.seed, 'budget': cfg['budget'],
                   'params': w['params'], 'history': history, 'hours': (time.time() - start) / 3600}, f, indent=1)


def keep_awake():
    ''' Ask Windows not to go to sleep on idle while this process runs (the
    request ends with the process; closing the lid still suspends). '''
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def cmd_all(a):
    keep_awake()
    queue = []
    for study in a.studies:
        w = winner(study)
        for seed in a.seeds:
            if seed in w['seeds']:
                raise SystemExit(f'{study}: seed {seed} is already a finalist seed')
            d = run_dir(study, w['trial'], seed)
            if os.path.isfile(os.path.join(d, 'extra.json')):
                print(f'{d}: already done', flush=True)
                continue
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            queue.append((study, seed, d))
    running = []
    while queue or running:
        running = [(p, d) for p, d in running if p.poll() is None]
        while queue and len(running) < a.processes:
            study, seed, d = queue.pop(0)
            log = open(os.path.join(d, 'run.log'), 'w', encoding='utf-8')
            p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), '--one', '--study', study,
                                  '--seed', str(seed), '--threads', str(a.threads)],
                                 stdout=log, stderr=subprocess.STDOUT)
            running.append((p, d))
            print(f'{time.strftime("%H:%M:%S")} started {d}', flush=True)
        time.sleep(30)
    print(f'{time.strftime("%H:%M:%S")} all runs finished', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--studies', nargs='*', default=STUDIES)
    p.add_argument('--seeds', nargs='*', type=int, default=[1045, 1046])
    p.add_argument('--processes', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--one', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--study', help=argparse.SUPPRESS)
    p.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        cmd_one(a)
    else:
        cmd_all(a)


if __name__ == '__main__':
    main()
