''' Tests for hand_strength.py and the 'rich_hs' observation.   Run:  python test_hand_strength.py [-k name] '''

import sys
import time
import random
import argparse
import traceback

import numpy as np

import rlcard_patches  # noqa: F401
import rlcard
import hand_strength as hs
import behaviour_tracker as bt
from equity_agent import ALL_COMBOS, FULL_DECK, card_to_str, card_from_str, evaluate
from obs_encoding import RICH_DIM, RICH_HS_DIM, ENV_IDS, encoding_of_dim, observation


def play(rng, legal):
    ''' A random action that rarely folds, so that most hands reach the later streets. '''
    legal = list(legal)
    no_fold = [a for a in legal if a != 2]
    return rng.choice(no_fold) if no_fold and rng.random() < 0.95 else rng.choice(legal)


def brute_strength(hole, board):
    ''' Share of the live opponent combos beaten now, by plain enumeration. '''
    dead = set(hole) | set(board)
    mine = evaluate(hole + board)
    total = n = 0
    for a, b in ALL_COMBOS:
        if a in dead or b in dead:
            continue
        v = evaluate([a, b] + board)
        total += 1.0 if mine > v else (0.5 if mine == v else 0.0)
        n += 1
    return total / n


def test_strength_now_matches_enumeration():
    rng = random.Random(1)
    for _ in range(60):
        cards = rng.sample(FULL_DECK, 7)
        for k in (3, 4, 5):
            hole, board = cards[:2], cards[2:2 + k]
            assert abs(hs.strength_now(hole, board) - brute_strength(hole, board)) < 1e-12
    # behaviour_tracker computes the same quantity from card strings
    for _ in range(20):
        cards = rng.sample(FULL_DECK, 7)
        s = [card_to_str(c) for c in cards]
        assert abs(hs.strength_now(cards[:2], cards[2:]) - bt.hand_strength_now(s[:2], s[2:])) < 1e-12


def test_preflop_is_the_table_equity():
    rng = random.Random(2)
    for _ in range(50):
        hole = rng.sample(FULL_DECK, 2)
        f = hs.features(hole, [])
        assert f[0] == f[1] == bt.hand_equity([card_to_str(c) for c in hole], [])


def test_all_combos_match_single():
    rng = random.Random(3)
    for k in (0, 3, 4, 5):
        board = rng.sample(FULL_DECK, k)
        allf = hs.features_all(board)
        assert allf.shape == (len(ALL_COMBOS), hs.NUM_FEATURES)
        for i in rng.sample(range(len(ALL_COMBOS)), 200):
            a, b = ALL_COMBOS[i]
            if a in board or b in board:
                assert np.isnan(allf[i, 0])
                continue
            assert np.allclose(allf[i], hs.features([a, b], board)), (i, board)


def test_env_and_observation_agree():
    ''' The training env's state['obs'] equals what a policy builds in a default env. '''
    assert encoding_of_dim(RICH_HS_DIM) == 'rich_hs'
    env_hs = rlcard.make(ENV_IDS['rich_hs'], config={'seed': 5})
    env_df = rlcard.make('limit-holdem', config={'seed': 5})
    assert env_hs.state_shape[0] == [RICH_HS_DIM]
    rng = random.Random(5)
    n = river = 0
    for _ in range(300):
        sa, _ = env_hs.reset()
        sb, _ = env_df.reset()
        while not env_hs.is_over():
            assert sa['obs'].shape == (RICH_HS_DIM,)
            assert np.array_equal(sa['obs'][:RICH_DIM], sb['obs_rich'])
            assert np.allclose(sa['obs'], observation('rich_hs', sb))
            raw = sa['raw_obs']
            assert np.isclose(sa['obs'][RICH_DIM], hs.strength_now([card_from_str(c) for c in raw['hand']],
                                                                    [card_from_str(c) for c in raw['public_cards']]))
            act = play(rng, sa['legal_actions'])
            sa, _ = env_hs.step(act)
            sb, _ = env_df.step(act)
            n += 1
            river += len(raw['public_cards']) == 5
    assert n > 1000 and river > 200, (n, river)


def _untrained_ppo_policy(seed=0):
    import torch
    from ppo_agent import PPOAgent
    from agent_loading import PPOPolicy
    torch.manual_seed(seed)
    agent = PPOAgent(num_actions=4, state_shape=[RICH_HS_DIM], mlp_layers=[64, 64])
    with torch.no_grad():                      # make the output depend strongly on the inputs
        for p in agent.network.parameters():
            p.mul_(5.0)
    return PPOPolicy(agent)


def test_checkpoint_round_trip():
    import os
    import tempfile
    import torch
    from ppo_agent import PPOAgent
    from agent_loading import load_policy
    pol = _untrained_ppo_policy()
    with tempfile.TemporaryDirectory() as d:
        torch.save(pol.agent.checkpoint_attributes(), os.path.join(d, 'checkpoint_ppo.pt'))
        loaded = load_policy('ppo', d)
    assert loaded.encoding == 'rich_hs'
    env = rlcard.make('limit-holdem', config={'seed': 1})
    state, _ = env.reset()
    assert np.allclose(loaded.probs(state), pol.probs(state))


def test_lbr_batched_observations():
    ''' LBR's batched probabilities of every hypothetical hand equal the
    policy's own probabilities in a state with that hand. '''
    from exploitability import LBR
    pol = _untrained_ppo_policy(1)
    lbr = LBR(pol, samples=50)
    env = rlcard.make('limit-holdem', config={'seed': 7})
    rng = random.Random(7)
    checked = 0
    for _ in range(30):
        state, _ = env.reset()
        while not env.is_over():
            raw = state['raw_obs']
            known = [card_from_str(c) for c in raw['public_cards']]
            live = np.array([a not in known and b not in known for a, b in ALL_COMBOS])
            out = lbr._opponent_probs(state, live)
            for i in rng.sample(list(np.flatnonzero(live)), 5):
                a, b = ALL_COMBOS[i]
                hyp = dict(state, raw_obs=dict(raw, hand=[card_to_str(a), card_to_str(b)]))
                hyp['obs_rich'] = state['obs_rich'].copy()
                for c in raw['hand']:
                    hyp['obs_rich'][env.card2index[c]] = 0.0
                hyp['obs_rich'][env.card2index[card_to_str(a)]] = 1.0
                hyp['obs_rich'][env.card2index[card_to_str(b)]] = 1.0
                assert np.allclose(out[i], pol.probs(hyp), atol=1e-5), (out[i], pol.probs(hyp))
                checked += 1
            state, _ = env.step(play(rng, state['legal_actions']))
    assert checked > 100


def test_speed():
    ''' Random play in the training env vs the rich env, and one LBR / panel call. '''
    import torch
    torch.set_num_threads(1)
    for env_id in (ENV_IDS['rich'], ENV_IDS['rich_hs']):
        env = rlcard.make(env_id, config={'seed': 0})
        rng = random.Random(0)
        t = time.perf_counter()
        steps = 0
        for _ in range(2000):
            state, _ = env.reset()
            while not env.is_over():
                state, _ = env.step(play(rng, state['legal_actions']))
                steps += 1
        dt = time.perf_counter() - t
        print(f'    {env_id:22s} {dt / 2000 * 1000:.2f} ms per hand of random play ({steps / 2000:.1f} steps)')
    from exploitability import LBR
    pol = _untrained_ppo_policy(2)
    t = time.perf_counter()
    LBR(pol, samples=500).evaluate(20)
    print(f'    LBR: {(time.perf_counter() - t) / 20:.2f} s per deal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-k', default='')
    a = parser.parse_args()
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith('test_') and callable(f) and a.k in n]
    failed = 0
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
            print(f'PASS {name} ({time.perf_counter() - t:.1f}s)', flush=True)
        except Exception:
            failed += 1
            print(f'FAIL {name} ({time.perf_counter() - t:.1f}s)', flush=True)
            traceback.print_exc()
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
