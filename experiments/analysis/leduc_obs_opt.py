''' Search for the least exploitable policy that depends only on the
observation: start from the projected equilibrium, then minimise the exact
exploitability over softmax logits per observation (random perturbations
of one observation at a time, kept when they lower the exploitability).

usage: python experiments/analysis/leduc_obs_opt.py [seed] [iterations] '''
import sys, time
import numpy as np
import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import runpy
ns = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'leduc_infosets.py'), run_name='lib')   # reuses groups / proj from the analysis
L, groups, proj = ns['L'], ns['groups'], ns['proj']
obs = list(groups)
legal = [list(o[1]) for o in obs]
idx = {o: i for i, o in enumerate(obs)}
logits = []
for o, lg in zip(obs, legal):
    p = proj[o] if proj[o] is not None else np.ones(L.NUM_ACTIONS)
    logits.append(np.log(np.maximum(p[lg], 1e-6)))

def policy_from(lgts):
    table = {}
    for o, lg, z in zip(obs, legal, lgts):
        e = np.exp(z - z.max()); p = np.zeros(L.NUM_ACTIONS); p[lg] = e / e.sum(); table[o] = p
    return lambda info: table[(info.state['obs'].tobytes(), tuple(info.state['legal_actions']))]

def expl(lgts):
    return L.exploitability(policy_from(lgts)) * 1000

best = expl(logits); t = time.time()
print(f'start (projected equilibrium): {best:.1f} mbb/h, one evaluation {time.time()-t:.2f} s', flush=True)
rng = np.random.default_rng((int(sys.argv[1]) if len(sys.argv) > 1 else 0))
step = 1.0
for it in range((int(sys.argv[2]) if len(sys.argv) > 2 else 50000)):
    i = rng.integers(len(obs))
    if len(legal[i]) < 2: continue
    old = logits[i].copy()
    logits[i] = old + rng.normal(0, step, size=old.shape)
    v = expl(logits)
    if v < best:
        best = v
    else:
        logits[i] = old
    if it % 5000 == 4999:
        step = max(0.1, step * 0.8)
        print(f'iteration {it+1}: {best:.1f} mbb/h', flush=True)
print(f'best observation-only policy found: {best:.1f} mbb/h')
