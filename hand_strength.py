''' Hand-strength features for the 'rich_hs' observation (obs_encoding.py).

Two values are appended to the 153 values of the rich observation:

    153   hand strength now: the share of the opponent's possible hole cards
          (uniform over all live combos, ties count half) that the agent's best
          hand beats with the current board; before the flop, the equity of the
          starting hand against a random hand (preflop_equity.json)
    154   pre-flop equity of the hole cards against a random hand (the same
          table), so the quality of the starting hand stays visible after the flop

Both are deterministic functions of the hole cards and the board. They ignore
draws and the opponent's betting: the agent still has to learn those from the
rest of the observation.

Speed: the values of all 1326 hole-card combos on a board are computed once and
cached per board (about 2-3 ms), after which the strength of any hand on that
board, or of all 1326 hands at once (needed by LBR), is a few numpy operations.
'''

from collections import OrderedDict

import numpy as np

from equity_agent import (ALL_COMBOS, FULL_DECK, evaluate, card_from_str, hand_class,
                          preflop_equity_table)

NUM_FEATURES = 2
NUM_COMBOS = len(ALL_COMBOS)                                   # 1326
COMBO_A = np.array([a for a, _ in ALL_COMBOS])
COMBO_B = np.array([b for _, b in ALL_COMBOS])
COMBO_INDEX = {}
for _i, (_a, _b) in enumerate(ALL_COMBOS):
    COMBO_INDEX[(_a, _b)] = COMBO_INDEX[(_b, _a)] = _i

# CARD_COMBOS[c]: indices of the combos that contain card c
_CONTAINS = np.zeros((52, NUM_COMBOS), dtype=bool)
_CONTAINS[COMBO_A, np.arange(NUM_COMBOS)] = True
_CONTAINS[COMBO_B, np.arange(NUM_COMBOS)] = True
# _SHARE[i, j]: combos i and j have a card in common (they cannot both be dealt)
_SHARE = (_CONTAINS[COMBO_A] | _CONTAINS[COMBO_B])

_PREFLOP = None
_BOARD_CACHE = OrderedDict()
_CACHE_SIZE = 4096


def _preflop_all():
    ''' Pre-flop equity against a random hand of every combo, (1326,). '''
    global _PREFLOP
    if _PREFLOP is None:
        table = preflop_equity_table()
        _PREFLOP = np.array([table[hand_class(a, b)] for a, b in ALL_COMBOS])
    return _PREFLOP


def _board_values(board):
    ''' (values, live) of every combo on `board` (sorted tuple of ints, 3-5
    cards): the value of its best hand, and whether it avoids the board. '''
    hit = _BOARD_CACHE.get(board)
    if hit is not None:
        _BOARD_CACHE.move_to_end(board)
        return hit
    on_board = np.zeros(52, dtype=bool)
    on_board[list(board)] = True
    live = ~(on_board[COMBO_A] | on_board[COMBO_B])
    values = np.full(NUM_COMBOS, -1, dtype=np.int64)
    cards = list(board)
    for i in np.flatnonzero(live):
        values[i] = evaluate([int(COMBO_A[i]), int(COMBO_B[i])] + cards)
    hit = (values, live)
    _BOARD_CACHE[board] = hit
    if len(_BOARD_CACHE) > _CACHE_SIZE:
        _BOARD_CACHE.popitem(last=False)
    return hit


def strength_now(hole, board):
    ''' Hand strength now of `hole` (2 ints) on `board` (0-5 ints). '''
    if len(board) < 3:
        return float(_preflop_all()[COMBO_INDEX[tuple(hole)]])
    values, live = _board_values(tuple(sorted(board)))
    h = COMBO_INDEX[tuple(hole)]
    opp = live & ~_SHARE[h]
    v = values[opp]
    mine = values[h]
    return float(((v < mine).sum() + 0.5 * (v == mine).sum()) / len(v))


def strength_now_all(board):
    ''' Hand strength now of every combo on `board`, (1326,); combos that
    overlap the board get nan. '''
    if len(board) < 3:
        return _preflop_all().copy()
    values, live = _board_values(tuple(sorted(board)))
    opp = live[None, :] & ~_SHARE                                  # (1326, 1326)
    mine = values[:, None]
    wins = ((values[None, :] < mine) & opp).sum(axis=1)
    ties = ((values[None, :] == mine) & opp).sum(axis=1)
    out = (wins + 0.5 * ties) / np.maximum(opp.sum(axis=1), 1)
    out[~live] = np.nan
    return out


def features(hole, board):
    ''' The NUM_FEATURES values for one hand (ints). '''
    return np.array([strength_now(hole, board), _preflop_all()[COMBO_INDEX[tuple(hole)]]])


def features_all(board):
    ''' (1326, NUM_FEATURES) values for every hole-card combo on `board`, in
    equity_agent.ALL_COMBOS order (as exploitability.LBR enumerates them). '''
    return np.stack([strength_now_all(board), _preflop_all()], axis=1)


def features_from_raw(raw_obs):
    ''' The features of an RLCard raw observation ('hand', 'public_cards'). '''
    return features([card_from_str(c) for c in raw_obs['hand']],
                    [card_from_str(c) for c in raw_obs['public_cards']])


assert len(FULL_DECK) == 52
