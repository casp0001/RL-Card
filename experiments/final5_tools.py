''' Runs the evaluation scripts that are written for experiments/final/ on
experiments/final5/ (the final agents plus the additional seeds 1045 and 1046
of the standard runs, see run_extra_seeds.py and run_five_seeds_eval.py).
experiments/final/ is only read.

    python experiments/final5_tools.py prepare
        copies the finished matches / jobs of experiments/final/ (and links
        the saved hands), so that only the new agents are computed
    python experiments/final5_tools.py panel_b [arguments of run_panel_b.py]
    python experiments/final5_tools.py panel_style [arguments of run_panel_style.py]
    python experiments/final5_tools.py extra_evals [arguments of run_extra_evals.py]
    python experiments/final5_tools.py curves
        learning curves with all seeds of the standard runs
        -> experiments/final5/figures/

The scripts start themselves again for every match ('one' command); the
module is passed on in the environment variable FINAL5_MODULE.
'''
import os
import sys
import glob
import shutil
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FINAL = os.path.join(REPO, 'experiments', 'final')
FINAL5 = os.path.join(REPO, 'experiments', 'final5')
MODULES = {'panel_b': 'run_panel_b', 'panel_style': 'run_panel_style', 'extra_evals': 'run_extra_evals'}
SEEDS = (1045, 1046)


def prepare():
    for sub in ('panel_b/matches', 'panel_style/matches', 'extra_evals/jobs'):
        dst = os.path.join(FINAL5, sub)
        os.makedirs(dst, exist_ok=True)
        for p in glob.glob(os.path.join(FINAL, sub, '*.json')):
            q = os.path.join(dst, os.path.basename(p))
            if not os.path.isfile(q):
                shutil.copyfile(p, q)
    dst = os.path.join(FINAL5, 'panel_style', 'hands')
    os.makedirs(dst, exist_ok=True)
    for p in glob.glob(os.path.join(FINAL, 'panel_style', 'hands', '*.jsonl')):
        q = os.path.join(dst, os.path.basename(p))
        if not os.path.isfile(q):
            os.link(p, q)
    print('prepared', FINAL5)


def run_module(key, argv):
    sys.path.insert(0, HERE)
    sys.path.insert(0, REPO)
    os.environ['FINAL5_MODULE'] = key
    mod = importlib.import_module(MODULES[key])
    mod.OUT = os.path.join(FINAL5, key)
    mod.MANIFEST = os.path.join(FINAL5, 'manifest.json')
    if hasattr(mod, 'RESULTS'):
        mod.RESULTS = os.path.join(FINAL5, 'results.json')
    mod.__file__ = os.path.abspath(__file__)      # the 'one' subprocesses come back here
    sys.argv = [os.path.abspath(__file__)] + argv
    mod.main()


def curves():
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.figure
    import matplotlib.axes
    import final_report as fr

    plain_runs = fr.runs

    def runs(study, extended_budget=None):
        dirs = plain_runs(study, extended_budget)
        if not extended_budget:
            w = fr.winner(study)
            extra = [os.path.join(fr.TUNE, study, 'extra_seeds', f'trial_{w["trial"]}', f'seed_{s}') for s in SEEDS]
            dirs += [d for d in extra if os.path.isfile(os.path.join(d, 'panel.csv'))]
        return dirs

    # the time axis is not used by the figures of the thesis; the extra seeds were trained
    # with other runs in parallel, so only the original runs define the hours
    plain_hours = fr.wall_hours
    fr.wall_hours = lambda d: None if 'extra_seeds' in d else plain_hours(d)
    fr.runs = runs
    fr.OUT = FINAL5

    def fixed(f):
        def g(self, text, *a, **k):
            return f(self, text.replace('mean over 3 seeds', 'mean over the seeds'), *a, **k)
        return g
    matplotlib.figure.Figure.suptitle = fixed(matplotlib.figure.Figure.suptitle)
    matplotlib.axes.Axes.set_title = fixed(matplotlib.axes.Axes.set_title)
    fr.cmd_curves(None)


def figures():
    ''' The two figures of the thesis that show the final agents (thesis_assets.py), with all seeds. '''
    import json
    import csv
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.figure
    import matplotlib.axes
    import thesis_assets as ta
    plt.rcParams['font.family'] = 'DejaVu Sans'
    with open(os.path.join(FINAL5, 'leduc.json'), encoding='utf-8') as f:
        leduc = json.load(f)
    names = [e['name'] for e in leduc['agents']]

    def h(x, y):
        k = f'{x}:{y}'
        return leduc['h2h'][k] if k in leduc['h2h'] else -leduc['h2h'].get(f'{y}:{x}', float('nan'))
    with open(os.path.join(FINAL5, 'leduc_h2h_agents.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['agent'] + names + ['CFR+'])
        for e in leduc['agents']:
            w.writerow([e['name']] + ['--' if e['algo'] == o['algo'] else f'{h(e["name"], o["name"]):.1f}'
                                      for o in leduc['agents']] + [f'{e["vs_cfr"]:.1f}'])
    ta.FINAL = FINAL5
    ta.FIGURES = os.path.join(FINAL5, 'figures')
    os.makedirs(ta.FIGURES, exist_ok=True)
    ta._leduc_agents = lambda: [(e['algo'], e['seed'], e['ckpt'], e['exploitability']) for e in leduc['agents']]

    def fixed(f):
        def g(self, text, *a, **k):
            text = text.replace(': the measures agree (', ' (').replace('Leduc: they agree only weakly (', "Leduc hold'em (")
            return f(self, text, *a, **k)
        return g
    matplotlib.axes.Axes.set_title = fixed(matplotlib.axes.Axes.set_title)
    ta.figure_opponent_profile(plt)
    ta.figure_measures_games(plt)
    print('figures ->', ta.FIGURES)


def leduc_variants():
    ''' Exact exploitability of the other strategies (run_extra_evals.py) of all Leduc seeds
    -> experiments/final5/leduc_variants.json '''
    import json
    import statistics
    sys.path.insert(0, HERE)
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import run_extra_evals as ee
    from leduc import LeducPanel
    with open(os.path.join(FINAL5, 'leduc.json'), encoding='utf-8') as f:
        agents = json.load(f)['agents']
    variants = {'deepcfr': ['reference', 'current0', 'current1'], 'ppo': ['reference', 'greedy'],
                'nfsp': ['reference', 'best_response']}
    out = {}
    for e in agents:
        for v in variants.get(e['algo'], []):
            r = LeducPanel().evaluate(ee.build(v, e['algo'], os.path.join(REPO, e['ckpt'])))
            out[f'{v}__{e["name"]}'] = {'algo': e['algo'], 'variant': v, 'seed': e['seed'],
                                        'exploitability': r['exploitability']}
    with open(os.path.join(FINAL5, 'leduc_variants.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    for algo, vs in variants.items():
        for v in vs:
            x = [r['exploitability'] for r in out.values() if r['algo'] == algo and r['variant'] == v]
            print(f'{algo:8s} {v:14s} n={len(x)} {statistics.fmean(x):7.1f} ({statistics.stdev(x):.1f})  '
                  + ' '.join(f'{q:.0f}' for q in x))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'figures':
        return figures()
    if len(sys.argv) > 1 and sys.argv[1] == 'leduc_variants':
        return leduc_variants()
    key =sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') and sys.argv[1] not in ('run', 'one', 'report') \
        else os.environ.get('FINAL5_MODULE')
    argv = sys.argv[2:] if len(sys.argv) > 1 and sys.argv[1] == key else sys.argv[1:]
    if key == 'prepare':
        prepare()
    elif key == 'curves':
        curves()
    elif key in MODULES:
        run_module(key, argv)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
