''' Tests for panel_b.py (the held-out rule-based bots).   Run:  python test_panel_b.py [-k name] '''

import sys
import time
import random
import argparse
import traceback

import numpy as np

import rlcard_patches  # noqa: F401
import rlcard
import panel_b
from panel_b import chen_score, hand_class
from equity_agent import card_from_str, CALL, RAISE, FOLD, CHECK


def cards(text):
    ''' 'As Kd' -> ints (rank + lower-case suit, as poker texts write them). '''
    return [card_from_str(c[1].upper() + c[0]) for c in text.split()]


def test_chen_scores():
    # reference values of the Chen formula
    for hand, score in [('As Ah', 20), ('Ks Kh', 16), ('2s 2h', 5), ('As Ks', 12), ('Ad Kc', 10),
                        ('Js Ts', 9), ('7s 2d', -1), ('5s 4s', 6), ('Qd Jd', 9), ('Ts 8d', 5), ('9h 5h', 3)]:
        assert chen_score(cards(hand)) == score, (hand, chen_score(cards(hand)), score)


def test_hand_classes():
    cases = [
        ('As Kd', 'Ah 7c 2s', 'strong'),        # top pair, good kicker
        ('7s 6d', 'Ah 7c 2s', 'medium'),        # middle pair
        ('Qs Qd', 'Jh 7c 2s', 'strong'),        # overpair
        ('5s 5d', 'Jh 7c 2s', 'medium'),        # underpair
        ('Ks Qs', 'As 7s 2d', 'draw'),          # flush draw
        ('9s 8d', 'Th 7c 2s', 'draw'),          # open-ended straight draw
        ('9s 8d', 'Th 7c 2s Kd 3h', 'air'),     # missed draw on the river
        ('Ks Qd', 'Th 7c 2s', 'air'),
        ('7s 2d', 'Ah 7c 2s', 'strong'),        # two pair with both hole cards
        ('Ks Qd', 'Ah Ac 7s 7d', 'air'),        # two pair on the board only
        ('3s 4d', '5h 6c 7s', 'strong'),        # straight with hole cards
        ('Ks Qd', '5h 6c 7s 8d 9h', 'air'),     # straight on the board only
        ('8s 8d', '8h Kc 2s', 'strong'),        # set
    ]
    for hole, board, cls in cases:
        assert hand_class(cards(hole), cards(board)) == cls, (hole, board, hand_class(cards(hole), cards(board)), cls)


def _states(n=3000, seed=0):
    env = rlcard.make('limit-holdem', config={'seed': seed})
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        state, _ = env.reset()
        while not env.is_over():
            out.append(state)
            legal = list(state['legal_actions'])
            no_fold = [a for a in legal if a != FOLD]
            state, _ = env.step(rng.choice(no_fold) if rng.random() < 0.9 else rng.choice(legal))
    return out


def test_probabilities_are_legal():
    states = _states()
    for name in panel_b.BOTS:
        bot = panel_b.make(name, seed=1)
        for st in states:
            p = np.array(bot.action_probs(st['raw_obs'], st['action_record']))
            legal = list(st['legal_actions'])
            assert abs(p.sum() - 1) < 1e-9 and (p >= 0).all()
            assert p[[a for a in range(4) if a not in legal]].sum() == 0, (name, st['raw_obs'], p)
            if CHECK in legal:
                assert p[FOLD] == 0, (name, 'folded for free')
            a, _ = bot.decide(st['raw_obs'], st['action_record'])
            assert a in legal and p[a] > 0


def test_trapper_check_raises_late():
    ''' A set: called on the flop, raised on the turn. '''
    bot = panel_b.make('trapper', seed=0)
    raw = {'hand': ['S8', 'D8'], 'public_cards': ['H8', 'CK', 'S2'], 'all_chips': [6, 4], 'my_chips': 4,
           'legal_actions': ['call', 'raise', 'fold'], 'raise_nums': [1, 1, 0, 0], 'player_id': 0}
    assert bot.action_probs(raw)[CALL] == 1.0
    raw = dict(raw, public_cards=['H8', 'CK', 'S2', 'D5'], raise_nums=[1, 0, 1, 0])
    assert bot.action_probs(raw)[RAISE] == 1.0


def test_matches_against_the_panel():
    ''' Sanity: every bot beats random and the station; chart and trapper are
    competent (beat the maniac, lose less than 400 to tag), weaktight is meant
    to lose to aggression. '''
    from agent_loading import load_policy
    from eval_panel import duplicate_match
    for name in panel_b.BOTS:
        bot = load_policy(name)
        row = {}
        for opp in ('random', 'station', 'maniac', 'tag'):
            row[opp] = duplicate_match(bot, load_policy(opp), 300, eval_seed=123_000)['mean']
        print(f'    {name:9s} ' + '  '.join(f'vs {k} {v:+6.0f}' for k, v in row.items()))
        assert row['random'] > 0 and row['station'] > 300, (name, row)
        if name != 'weaktight':
            assert row['maniac'] > 0 and row['tag'] > -400, (name, row)
        else:
            assert row['maniac'] < 0, (name, row)


def test_style():
    ''' The intended styles show up in the statistics (500 deals against tag). '''
    import behaviour_tracker as bt
    from agent_loading import load_policy
    from heldout_eval import fold_stats
    got = {}
    for name in panel_b.BOTS:
        hands = bt.play_match(load_policy(name), load_policy('tag'), 300, names=(name, 'tag'), seed=77_000)
        s = bt.compute_stats(hands)
        s.update(fold_stats(hands))
        keys = ('VPIP', 'PFR', 'fold facing a bet', 'aggression factor (post-flop)', 'WTSD')
        got[name] = {k: s[k][0] for k in keys}
        print(f'    {name:9s} ' + '  '.join(f'{k} {v:.2f}' for k, v in got[name].items()))
    assert got['weaktight']['fold facing a bet'] > got['chart']['fold facing a bet']
    assert got['trapper']['PFR'] < got['chart']['PFR']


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
