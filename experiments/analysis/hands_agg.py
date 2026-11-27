''' Summaries of the per-decision EV-loss analyses (*.analysis.json): Leduc
decisions against CFR+ and Limit decisions against the tag.

usage: python experiments/analysis/hands_agg.py <folder with the .analysis.json files> '''
import json, glob, os, sys, math, statistics as st
from collections import defaultdict
os.chdir(sys.argv[1])
print('=== Leduc (exact vs CFR+) summaries over 400 deals')
for f in sorted(glob.glob('leduc_*.analysis.json')):
    a = json.load(open(f)); s = a['summary']
    print(f"{f[6:-21]:10s} decisions {s['decisions']:4d}  mean EV loss {s['mean_ev_loss']:.3f} BB  share >0.05 BB {s['share_with_loss_over_0.05bb']:.0%}")

def agg(files, tag):
    print(f'\n=== {tag}')
    for f in files:
        a = json.load(open(f))
        name = os.path.basename(f).split('.analysis')[0]
        bystreet = defaultdict(list); byact = defaultdict(list); bybest = defaultdict(list)
        n = 0; L = []; sig = []; folds_free = 0; worst = []
        for h in a['hands']:
            for d in h['decisions']:
                an = d.get('analysis')
                if d['role'] != 'agent' or not an: continue
                n += 1; l = an['ev_loss']; L.append(l)
                L[-1] = l
                bystreet[d['street']].append(l); byact[d['action']].append(l); bybest[an['best']].append(l)
                se = an.get('ev_loss_se', 0) or 0
                if l > 2 * se and l > 0.05: sig.append((l, h['deal'], d['street'], d['action'], an['best']))
                if d['action'] == 'fold' and 'check' in d['legal']: folds_free += 1
                worst.append((l, se, h['deal'], d['street'], d['action'], an['best'], round(d.get('equity', float('nan')), 2) if 'equity' in d else None, {k: round(v, 2) for k, v in an['values'].items()}))
        m = st.mean(L); se = st.stdev(L) / math.sqrt(len(L))
        print(f'{name:22s} n={n:3d} mean loss {m:+.3f} (se {se:.3f}) BB   clear mistakes {len(sig):2d}   free folds {folds_free}')
        print('    by street: ' + ', '.join(f'{k} {st.mean(v):+.2f} (n={len(v)})' for k, v in bystreet.items()))
        print('    by action: ' + ', '.join(f'{k} {st.mean(v):+.2f} (n={len(v)})' for k, v in byact.items()))
        for w in sorted(worst, key=lambda w: w[0], reverse=True)[:3]:
            print(f'    worst: loss {w[0]:.2f}±{w[1]:.2f} deal {w[2]} {w[3]} chose {w[4]} best {w[5]} eq {w[6]} values {w[7]}')
agg(sorted(glob.glob('*_vs_tag.analysis.json')), 'Limit vs TAG (Monte Carlo, positive = loss)')
agg(sorted(glob.glob('leduc_*.analysis.json')), 'Leduc example hands (exact, positive = loss)')
