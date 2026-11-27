''' Panel results of the NFSP average policy vs its greedy best response
(Q-network), nfsp_v3 trial 33, 500 held-out deals per member.

usage: python experiments/analysis/nfsp_br_eval.py 1042   (seed 1042 / 1043 / 1044) '''
import sys, torch
import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from nfsp_agent_XPU import NFSPAgent
from eval_panel import Panel
seed = sys.argv[1]
path = os.path.join(REPO, 'experiments', 'tune', 'nfsp_v3', 'finalists', 'trial_33', f'seed_{seed}', 'checkpoint_nfsp.pt')
ck = torch.load(path, weights_only=False, map_location='cpu')
ag = NFSPAgent.from_checkpoint(ck)
ag._rl_agent.q_estimator.qnet.eval() if hasattr(ag._rl_agent.q_estimator,'qnet') else None
p = Panel(num_deals=500, eval_seed=50_000_000, obs='rich')
for pol in ('average_policy', 'best_response'):
    r = p.evaluate(ag, nfsp_policy=pol)
    print(seed, pol, 'min', round(r['min']), 'mean', round(r['mean']),
          {k: round(v['mean']) for k, v in r['members'].items()},
          {k: round(v, 3) for k, v in r['actions'].items()}, flush=True)
