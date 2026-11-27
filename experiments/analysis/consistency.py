''' Consistency check: final evaluation (5000 panel deals, 5000 LBR deals) vs the
earlier held-out evaluation (heldout.json: 2000 panel deals, 1000 LBR deals) and,
for ppo/nfsp standard agents, the ablations' arm A (2000 / 1000). '''
import json, os, math, statistics as st, sys
os.chdir(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
man = json.load(open('experiments/final/manifest.json'))
T = json.load(open('experiments/final/results.json'))['tasks']
abl = {}
for name, algo in [('ppo_free_fold', 'ppo'), ('nfsp_batchnorm', 'nfsp')]:
    m = json.load(open(f'experiments/ablation_{name}.json'))['measurements']
    for k, v in m.items():
        if k.startswith('A_s'):
            abl[f'{algo}_s{k[3:]}'] = v
MEM = ['random', 'station', 'maniac', 'nit', 'tag', 'lag']
rows, zs_lbr, zs_mem, worst = [], [], [], []
for a in man:
    n = a['name']
    f = T[f'panel:{n}']; fl = T[f'lbr:{n}']
    h = json.load(open(os.path.join(a['ckpt'], 'heldout.json')))
    hp, hl = h['panel'], h['lbr']
    # LBR: independent? z of the difference
    z_l = (fl['mean'] - hl['mean']) / math.hypot(fl['se'], hl['se'])
    zs_lbr.append(z_l)
    for b in MEM:
        fm, hm = f['members'][b], hp['members'][b]
        z = (fm['mean'] - hm['mean']) / math.hypot(fm['se'], hm['se'])
        zs_mem.append(z); worst.append((abs(z), n, b, fm['mean'], hm['mean']))
    ab = abl.get(n)
    rows.append((n, f['min'], hp['min'], ab['panel']['min'] if ab else None,
                 f['mean'], hp['mean'], fl['mean'], hl['mean'], ab['lbr']['mean'] if ab else None, z_l,
                 min(f['members'], key=lambda b: f['members'][b]['mean']),
                 min(hp['members'], key=lambda b: hp['members'][b]['mean'])))
fmt = lambda x: '' if x is None else f'{x:+.0f}'
print('| agent | panel min final / held-out / abl A | panel mean final / held-out | LBR final / held-out / abl A | LBR z | worst bot final / held-out |')
print('|---|---|---|---|---|---|')
for r in rows:
    print(f'| {r[0]} | {fmt(r[1])} / {fmt(r[2])} / {fmt(r[3])} | {fmt(r[4])} / {fmt(r[5])} | '
          f'{r[6]:.0f} / {r[7]:.0f} / {fmt(r[8])} | {r[9]:+.2f} | {r[10]} / {r[11]} |')
print()
print(f'LBR z: mean {st.mean(zs_lbr):+.2f}, sd {st.stdev(zs_lbr):.2f}, |z|>2: {sum(abs(z)>2 for z in zs_lbr)}/{len(zs_lbr)}')
print(f'panel member z (naive, ignores shared deals): mean {st.mean(zs_mem):+.2f}, sd {st.stdev(zs_mem):.2f}, '
      f'|z|>2: {sum(abs(z)>2 for z in zs_mem)}/{len(zs_mem)}, |z|>3: {sum(abs(z)>3 for z in zs_mem)}')
print('largest member differences:')
for w in sorted(worst, reverse=True)[:6]:
    print(f'  {w[1]} vs {w[2]}: final {w[3]:+.0f}, held-out {w[4]:+.0f}, z {w[0]:.1f}')
# algorithm-level means
alg = {}
for r in rows:
    alg.setdefault(r[0].rsplit('_s', 1)[0], []).append(r)
print()
print('| algorithm | panel min final / held-out | LBR final / held-out |')
print('|---|---|---|')
for k, rs in alg.items():
    print(f'| {k} | {st.mean(r[1] for r in rs):+.0f} / {st.mean(r[2] for r in rs):+.0f} | '
          f'{st.mean(r[6] for r in rs):.0f} / {st.mean(r[7] for r in rs):.0f} |')
# rank agreement
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v)
    for k, i in enumerate(o): r[i] = k
    return r
def spear(x, y):
    rx, ry = ranks(x), ranks(y); n = len(x)
    return 1 - 6*sum((a-b)**2 for a, b in zip(rx, ry))/(n*(n*n-1))
print()
print(f'Spearman final vs held-out over {len(rows)} agents: panel min {spear([r[1] for r in rows],[r[2] for r in rows]):+.2f}, '
      f'LBR {spear([r[6] for r in rows],[r[7] for r in rows]):+.2f}')
