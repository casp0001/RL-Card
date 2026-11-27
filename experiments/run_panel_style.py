''' Playing style of every final Limit hold'em agent against every member of
the evaluation panel (evaluation only: the final checkpoints are loaded and
played, nothing is trained).

The held-out panel (final_evaluation.py) gives each agent's win rate against
every bot, but records no playing statistics; the style statistics so far
come only from the head-to-head matches between trained agents and from 500
deals against tag in the ablations. This script plays every agent of
experiments/final/manifest.json against every panel bot with
behaviour_tracker.play_match, which logs every decision with its context
(cards, position, pot, the agent's action probabilities, hand equity), and
stores the full behaviour_tracker statistics of both players per match:
VPIP, PFR, 3-bet, c-bet, per-street bet / fold / raise rates, aggression
factor, WTSD, W$SD, bluff rate, fold when behind / well ahead (relative to the
pot odds), the free-fold rate, and the win rate of the match.

Deals: duplicate deals from FINAL_PANEL_SEED (the held-out panel's seed
range), so the statistics come from the start of the same range of deals as
the held-out panel results; no tuning deals are used.

    python experiments/run_panel_style.py --dry_run          list the matches, play nothing
    python experiments/run_panel_style.py --time_one         time one match against tag and one
                                                             against station (50 deals each) and
                                                             estimate the full run
    python experiments/run_panel_style.py                    the full run (resumable)
    python experiments/run_panel_style.py --first_seed_only  one seed per algorithm (7 x 6 matches)
    python experiments/run_panel_style.py report             tables from the finished matches

Output (experiments/final/panel_style/):
    matches/<agent>__<bot>.json      statistics of one match (written atomically)
    hands/<agent>__<bot>.jsonl       the recorded hands (with --save_hands), for replays
    panel_style_agents.csv           one row per agent and bot, every statistic
    panel_style.csv / .md / .tex     per algorithm and bot: mean (sd over seeds) of the key statistics
'''
import os
import sys
import json
import time
import argparse
import statistics
import subprocess
from collections import OrderedDict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

OUT = os.path.join(REPO, 'experiments', 'final', 'panel_style')
MANIFEST = os.path.join(REPO, 'experiments', 'final', 'manifest.json')
BOTS = ('random', 'station', 'maniac', 'nit', 'tag', 'lag')
EQUITY_BOTS = ('nit', 'tag', 'lag')

# statistics in the summary tables (behaviour_tracker / heldout_eval name -> column label)
KEY_STATS = OrderedDict([
    ('win rate (mbb/h)', 'win rate'),
    ('VPIP', 'VPIP'), ('PFR', 'PFR'), ('3-bet', '3-bet'),
    ('preflop fold to raise', 'pre-flop fold to raise'),
    ('c-bet', 'c-bet'),
    ('aggression factor (post-flop)', 'AF'),
    ('fold facing a bet', 'fold facing bet'),
    ('fold when equity < pot odds', 'fold when behind'),
    ('fold when equity >> pot odds', 'fold when well ahead'),
    ('bluff rate (bet/raise | weak hand)', 'bluff rate'),
    ('WTSD', 'WTSD'), ('W$SD', 'W$SD'),
    ('free fold', 'free fold'),
])
NOT_PERCENT = {'win rate (mbb/h)', 'aggression factor (post-flop)'}


def load_entries(first_seed_only=False):
    with open(MANIFEST, encoding='utf-8') as f:
        entries = json.load(f)
    if first_seed_only:
        seen, out = set(), []
        for e in entries:
            if e['algo'] not in seen:
                seen.add(e['algo'])
                out.append(e)
        entries = out
    return entries


def task_name(entry, bot):
    return f'{entry["name"]}__{bot}'


def match_path(name):
    return os.path.join(OUT, 'matches', f'{name}.json')


def tasks(a):
    bots = [b.strip() for b in a.bots.split(',') if b.strip()]
    unknown = [b for b in bots if b not in BOTS]
    if unknown:
        raise SystemExit(f'unknown bots {unknown}; choose from {BOTS}')
    # equity bots first: they are the slow matches, so a parallel run finishes evenly
    order = sorted(bots, key=lambda b: b not in EQUITY_BOTS)
    return [(e, b) for b in order for e in load_entries(a.first_seed_only)]


# --------------------------------------------------------------------------- #
# One match (runs in its own process)
# --------------------------------------------------------------------------- #

def play_one(entry, bot, deals, seed, save_hands=False, threads=1):
    import torch
    import behaviour_tracker as bt
    from agent_loading import load_policy
    from heldout_eval import fold_stats
    torch.set_num_threads(threads)
    ckpt = entry['ckpt'] if os.path.isabs(entry['ckpt']) else os.path.join(REPO, entry['ckpt'])
    agent, opponent = load_policy(entry['kind'], ckpt), load_policy(bot)
    start = time.perf_counter()
    hands = bt.play_match(agent, opponent, deals, names=(entry['name'], bot), seed=seed)
    seconds = time.perf_counter() - start

    def stats_of(role):
        stats = bt.compute_stats(hands, role=role)
        stats.update(fold_stats(hands, role=role))
        free = [d['probs']['fold'] if d.get('probs') else float(d['action'] == 'fold')
                for h in hands for d in h['decisions'] if d['role'] == role and 'check' in d['legal']]
        stats['free fold'] = (statistics.fmean(free) if free else None, len(free))
        return {k: {'value': v[0], 'n': v[1]} for k, v in stats.items()}

    out = {'agent': entry['name'], 'algo': entry['algo'], 'seed': entry.get('seed'), 'bot': bot,
           'stats': stats_of('agent'), 'bot_stats': stats_of('opponent'),
           'seconds': seconds, 'settings': {'deals': deals, 'seed': seed}}
    if save_hands:
        bt.save_hands(hands, os.path.join(OUT, 'hands', f'{task_name(entry, bot)}.jsonl'))
    return out


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def cmd_one(a):
    entry = next(e for e in load_entries() if e['name'] == a.agent)
    out = play_one(entry, a.bot, a.deals, a.seed, a.save_hands, a.threads)
    write_json(match_path(task_name(entry, a.bot)), out)
    s = out['stats']
    print(f'{entry["name"]} vs {a.bot}: {s["win rate (mbb/h)"]["value"]:+.0f} mbb/h, '
          f'fold facing bet {s["fold facing a bet"]["value"]:.1%}  ({out["seconds"]:.0f}s)', flush=True)


# --------------------------------------------------------------------------- #
# Full run, dry run and timing
# --------------------------------------------------------------------------- #

def cmd_run(a):
    todo_all = tasks(a)
    if a.dry_run:
        for e, b in todo_all:
            done = os.path.isfile(match_path(task_name(e, b)))
            print(f'{"done " if done else "todo "} {e["name"]:20s} vs {b:8s}  {e["ckpt"]}')
        print(f'{len(todo_all)} matches of {a.deals} duplicate deals ({2 * a.deals} hands), '
              f'deal seed {a.seed}; {sum(os.path.isfile(match_path(task_name(e, b))) for e, b in todo_all)} done')
        return
    if a.time_one:
        return time_one(a, todo_all)

    todo = [(e, b) for e, b in todo_all if not os.path.isfile(match_path(task_name(e, b)))]
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {len(todo_all)} matches, {len(todo_all) - len(todo)} already done, '
          f'{a.processes} at once', flush=True)
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    running, failed, start = [], [], time.time()
    queue = list(todo)
    while queue or running:
        while queue and len(running) < a.processes:
            e, b = queue.pop(0)
            name = task_name(e, b)
            log = open(os.path.join(OUT, 'logs', f'{name}.log'), 'w', encoding='utf-8')
            cmd = [sys.executable, '-u', os.path.abspath(__file__), 'one', '--agent', e['name'], '--bot', b,
                   '--deals', str(a.deals), '--seed', str(a.seed), '--threads', str(a.threads)]
            if a.save_hands:
                cmd.append('--save_hands')
            running.append((name, log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)))
        time.sleep(2)
        still = []
        for name, log, p in running:
            if p.poll() is None:
                still.append((name, log, p))
                continue
            log.close()
            ok = p.returncode == 0 and os.path.isfile(match_path(name))
            if not ok:
                failed.append(name)
            print(f'{time.strftime("%H:%M:%S")}  {"done  " if ok else "FAILED"} {name}  '
                  f'({(time.time() - start) / 60:.0f} min so far)', flush=True)
        running = still
    if failed:
        raise SystemExit(f'{len(failed)} matches failed (see {OUT}/logs/<name>.log): {failed}')
    print(f'all matches done in {(time.time() - start) / 3600:.1f} h; writing the report', flush=True)
    cmd_report(a)


def time_one(a, todo_all):
    ''' One match against tag (an equity bot, the slow kind) and one against
    station, 50 deals each, with the first agent; extrapolates to the run.
    Nothing is written to the results folder. '''
    entry = todo_all[0][0]
    deals = 50
    per_deal = {}
    for bot in ('tag', 'station'):
        out = play_one(entry, bot, deals, a.seed, threads=a.threads)
        per_deal[bot] = out['seconds'] / deals
        print(f'{entry["name"]} vs {bot}: {out["seconds"]:.0f}s for {deals} deals '
              f'({per_deal[bot]:.2f}s per deal)', flush=True)
    total = sum(per_deal['tag' if b in EQUITY_BOTS else 'station'] * a.deals for _, b in todo_all)
    print(f'estimate for {len(todo_all)} matches of {a.deals} deals: {total / 3600:.1f} CPU-hours, '
          f'about {total / 3600 / a.processes:.1f} h with {a.processes} processes '
          f'(agents differ in speed, and so do the Monte Carlo equities of different hands)')


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _fmt(key, values):
    values = [v for v in values if v is not None]
    if not values:
        return ''
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    if key == 'win rate (mbb/h)':
        text = f'{mean:+.0f}'
        return text + (f' ({sd:.0f})' if sd is not None else '')
    if key in NOT_PERCENT:
        return f'{mean:.2f}' + (f' ({sd:.2f})' if sd is not None else '')
    return f'{100 * mean:.0f}%' + (f' ({100 * sd:.0f})' if sd is not None else '')


def cmd_report(a):
    import csv
    rows = []
    folder = os.path.join(OUT, 'matches')
    for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if fn.endswith('.json'):
            with open(os.path.join(folder, fn), encoding='utf-8') as f:
                rows.append(json.load(f))
    if not rows:
        raise SystemExit(f'no finished matches in {folder}')
    settings = {json.dumps(r['settings'], sort_keys=True) for r in rows}
    if len(settings) > 1:
        print(f'WARNING: the matches use different settings: {sorted(settings)}')

    # every statistic of every match
    names = list(rows[0]['stats'])
    with open(os.path.join(OUT, 'panel_style_agents.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['agent', 'algo', 'seed', 'bot'] + names + [f'n: {k}' for k in names] + ['seconds'])
        for r in rows:
            w.writerow([r['agent'], r['algo'], r['seed'], r['bot']]
                       + [r['stats'].get(k, {}).get('value') for k in names]
                       + [r['stats'].get(k, {}).get('n') for k in names] + [round(r['seconds'])])

    # per algorithm and bot: mean (sd over seeds)
    algos = list(OrderedDict.fromkeys(e['algo'] for e in load_entries()))
    table = []
    for algo in algos:
        for bot in BOTS:
            ms = [r for r in rows if r['algo'] == algo and r['bot'] == bot]
            if ms:
                table.append([algo, bot, str(len(ms))]
                             + [_fmt(k, [m['stats'].get(k, {}).get('value') for m in ms]) for k in KEY_STATS])
    header = ['algorithm', 'bot', 'seeds'] + list(KEY_STATS.values())
    with open(os.path.join(OUT, 'panel_style.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)
    deals = sorted({r['settings']['deals'] for r in rows})
    note = (f'Each match: {"/".join(map(str, deals))} duplicate deals from the held-out panel seed range; '
            f'mean (sd over seeds). Rates use the policy action probabilities where available. '
            f'Fold when behind / well ahead: equity against a random hand below the pot odds - 0.05 / above '
            f'them + 0.15. Bluff rate: bet or raise with equity < 0.35 (no draw). Free fold: fold when a check '
            f'was legal. The win rates are noisier than the held-out panel (5000 deals).')
    with open(os.path.join(OUT, 'panel_style.md'), 'w', encoding='utf-8') as f:
        f.write('### Playing style against each panel bot\n\n')
        f.write('| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n')
        for row in table:
            f.write('| ' + ' | '.join(row) + ' |\n')
        f.write('\n' + note + '\n')
    esc = lambda s: s.replace('%', '\\%').replace('_', '\\_').replace('$', '\\$')
    with open(os.path.join(OUT, 'panel_style.tex'), 'w', encoding='utf-8') as f:
        f.write('% Playing style against each panel bot (run_panel_style.py)\n')
        f.write('\\begin{tabular}{ll' + 'r' * (len(header) - 2) + '}\n\\toprule\n')
        f.write(' & '.join(esc(h) for h in header) + ' \\\\\n\\midrule\n')
        for row in table:
            f.write(' & '.join(esc(c) for c in row) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f'{len(rows)} matches -> {OUT}/panel_style.md, .csv, .tex and panel_style_agents.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', nargs='?', default='run', choices=['run', 'one', 'report'])
    p.add_argument('--bots', default=','.join(BOTS), help='comma-separated panel bots (default: all six)')
    p.add_argument('--deals', type=int, default=500, help='duplicate deals (2 hands each) per match')
    p.add_argument('--seed', type=int, default=None, help='seed of deal 0 (default: FINAL_PANEL_SEED)')
    p.add_argument('--first_seed_only', action='store_true', help='one agent per algorithm instead of all 21')
    p.add_argument('--processes', type=int, default=4, help='matches at once')
    p.add_argument('--threads', type=int, default=1, help='torch threads per match')
    p.add_argument('--save_hands', action='store_true', help='also store the recorded hands (for replays)')
    p.add_argument('--dry_run', action='store_true', help='list the matches and exit')
    p.add_argument('--time_one', action='store_true', help='time two short matches and estimate the run')
    p.add_argument('--agent', help=argparse.SUPPRESS)       # for the 'one' command
    p.add_argument('--bot', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.seed is None:
        from final_evaluation import FINAL_PANEL_SEED
        a.seed = FINAL_PANEL_SEED
    {'run': cmd_run, 'one': cmd_one, 'report': cmd_report}[a.command](a)


if __name__ == '__main__':
    main()
