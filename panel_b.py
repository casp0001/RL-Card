''' Panel B: a second, held-out set of rule-based limit hold'em opponents.

The evaluation panel (eval_panel.py) selected the hyper-parameters of every
algorithm, and three of its members are versions of one design (EquityAgent).
The honest agent is the self-play warm-up opponent, so it is not held out
either. Panel B is a set of bots that no agent trained against or was selected
on, and that decide in a different way from EquityAgent: by a starting-hand
score and simple made-hand / draw categories (no equity estimate, no pot odds,
no opponent range), like a player who follows rules of thumb.

    chart      tight-aggressive "fit or fold" player: plays a fixed chart of
               starting hands, bets and raises its made hands, semi-bluffs some
               draws, gives up without a pair or a draw
    trapper    plays strong hands passively early (calls the flop, never raises
               it) and raises them on the turn and river (check-raise), never
               bluffs; punishes betting every street and calling down
    weaktight  plays reasonable hands but continues against bets and raises only
               with strong ones; exploitable by aggression (a test of whether an
               agent can win more, where the station punishes bluffing)

Pre-flop thresholds (share of the 1326 starting hands at or above the score):
    chart      small blind raises 67 % (folds the rest); big blind raises 25 %
               after a limp, calls a raise with 67 % and re-raises 11 %, calls a
               re-raise with 43 % and caps with 4 %
    trapper    small blind limps 88 %; big blind raises after a limp only with
               the top 2 %, calls a raise with 79 % (re-raises half of the top 2 %)
    weaktight  small blind raises 18 % and limps to 52 %; big blind raises 11 %
               after a limp, calls a raise with 25 % and re-raises 4 %

Starting hands are scored with the Chen formula (Chen & Ankenman's quick
hand-strength rule: points for the high card, doubled for pairs, +2 suited,
minus the gap, +1 for connected cards below a queen), a ranking that differs
from the equity table EquityAgent uses.

After the flop a hand is put into one class:
    strong   two pair or better made with at least one hole card (or a straight
             or flush that needs a hole card), an overpair, or top pair with a
             kicker of ten or better
    medium   any other pair that uses a hole card
    draw     (flop and turn only) a flush draw with a hole card, or a straight
             draw that at least two ranks complete
    air      everything else

Every bot exposes its exact action probabilities (action_probs, as
EquityAgent), samples its action from them with its own RNG (seed() is called
by the duplicate-deal protocol), and never folds when it can check.
'''

import random

from equity_agent import (evaluate, card_from_str, CALL, RAISE, FOLD, CHECK, ACTION_IDS,
                          HIGH_CARD, PAIR, TWO_PAIR, STRAIGHT, FLUSH, _STRAIGHT_HIGH)

BOTS = ('chart', 'trapper', 'weaktight')
_STREET_OF_BOARD = {0: 0, 3: 1, 4: 2, 5: 3}
_CHEN_HIGH = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10]   # ranks 2 .. A
_TEN = 8                                                          # rank index of a ten


def chen_score(hole):
    ''' Chen formula score of two hole cards (ints), rounded up. '''
    r1, r2 = sorted((c >> 2 for c in hole), reverse=True)
    if r1 == r2:
        score = max(5.0, 2 * _CHEN_HIGH[r1])
    else:
        score = _CHEN_HIGH[r1]
        if (hole[0] & 3) == (hole[1] & 3):
            score += 2
        gap = r1 - r2 - 1
        score -= (0, 1, 2, 4)[gap] if gap < 4 else 5
        if gap <= 1 and r1 < 10:            # both cards below a queen
            score += 1
    return int(-(-score // 1))               # round up


def _rank_mask(cards):
    m = 0
    for c in cards:
        m |= 1 << (c >> 2)
    return m


def hand_class(hole, board):
    ''' 'strong', 'medium', 'draw' or 'air' (see the module docstring). '''
    cards = hole + board
    value = evaluate(cards)
    cat = value >> 20
    hole_ranks = [c >> 2 for c in hole]
    board_ranks = [c >> 2 for c in board]
    top = max(board_ranks)
    pocket = hole_ranks[0] == hole_ranks[1]
    paired_hole = [r for r in hole_ranks if r in board_ranks]
    uses_hole = pocket or bool(paired_hole)

    if cat in (STRAIGHT, FLUSH) or cat > FLUSH:
        if cat == STRAIGHT and _STRAIGHT_HIGH[_rank_mask(board)] >= 0:
            pass                                       # the straight is on the board
        elif cat == FLUSH and sum(1 for c in board if (c & 3) == _flush_suit(cards)) >= 5 \
                and not any((c & 3) == _flush_suit(cards) for c in hole):
            pass                                       # the flush is on the board
        elif cat > FLUSH and not uses_hole:
            pass                                       # full house or quads on the board
        else:
            return 'strong'
    if cat >= TWO_PAIR and uses_hole:
        return 'strong'
    if pocket and hole_ranks[0] > top:
        return 'strong'                                # overpair
    if paired_hole:
        r = paired_hole[0]
        kicker = hole_ranks[1] if hole_ranks[0] == r else hole_ranks[0]
        if r == top and (kicker >= _TEN or r >= 11):
            return 'strong'                            # top pair, good kicker (or top pair K / A)
        return 'medium'
    if pocket:
        return 'medium'                                # underpair
    if len(board) < 5 and _has_draw(hole, board):
        return 'draw'
    return 'air'


def _flush_suit(cards):
    counts = [0, 0, 0, 0]
    for c in cards:
        counts[c & 3] += 1
    return max(range(4), key=lambda s: counts[s])


def _has_draw(hole, board):
    cards = hole + board
    for s in range(4):
        if sum(1 for c in cards if (c & 3) == s) == 4 and any((c & 3) == s for c in hole):
            return True
    mask, board_mask = _rank_mask(cards), _rank_mask(board)
    outs = 0
    for r in range(13):
        if not mask >> r & 1 and _STRAIGHT_HIGH[mask | 1 << r] >= 0 and _STRAIGHT_HIGH[board_mask | 1 << r] < 0:
            outs += 1
    return outs >= 2


def _legalize(wanted, legal):
    ''' Map a wish {action: probability} onto the legal actions: a raise that is
    not legal (betting capped) becomes a call, or a check; a call that is not
    legal (nothing to call) becomes a check; never fold when checking is legal. '''
    out = [0.0, 0.0, 0.0, 0.0]
    for a, p in wanted.items():
        if a == RAISE and RAISE not in legal:
            a = CALL if CALL in legal else CHECK
        if a == CALL and CALL not in legal:
            a = CHECK
        if a == FOLD and CHECK in legal:
            a = CHECK
        if a == CHECK and CHECK not in legal:
            a = FOLD
        out[a] += p
    total = sum(out)
    return [p / total for p in out]


class RuleBot(object):
    ''' Base class: subclasses implement wish(situation) -> {action: probability}. '''
    use_raw = False
    name = None

    def __init__(self, num_actions=4, seed=None):
        self.num_actions = num_actions
        self.rng = random.Random(seed)

    def seed(self, seed):
        self.rng.seed(seed)

    def action_probs(self, raw_obs, action_record=None):
        legal = {ACTION_IDS[a] for a in raw_obs['legal_actions']}
        hole = [card_from_str(c) for c in raw_obs['hand']]
        board = [card_from_str(c) for c in raw_obs['public_cards']]
        street = _STREET_OF_BOARD[len(board)]
        to_call = max(raw_obs['all_chips']) - raw_obs['my_chips']
        s = {'street': street, 'raises': raw_obs['raise_nums'][street], 'facing': to_call > 0,
             'hole': hole, 'board': board,
             'score': chen_score(hole) if street == 0 else None,
             'cls': hand_class(hole, board) if street > 0 else None}
        return _legalize(self.wish(s), legal)

    def wish(self, s):
        raise NotImplementedError

    def decide(self, raw_obs, action_record=None):
        p = self.action_probs(raw_obs, action_record)
        x = self.rng.random()
        for a in range(4):
            x -= p[a]
            if x < 0 and p[a] > 0:
                return a, {'probs': {i: p[i] for i in range(4)}}
        return max(range(4), key=lambda a: p[a]), {'probs': {i: p[i] for i in range(4)}}

    def step(self, state):
        return self.decide(state['raw_obs'], state.get('action_record', []))[0]

    def eval_step(self, state):
        return self.decide(state['raw_obs'], state.get('action_record', []))


class ChartBot(RuleBot):
    ''' Tight-aggressive "fit or fold". '''
    name = 'chart'

    def wish(self, s):
        if s['street'] == 0:
            sc, r = s['score'], s['raises']
            if not s['facing']:                       # big blind after a limp
                return {RAISE: 1.0} if sc >= 6 else {CHECK: 1.0}
            if r == 0:                                # small blind, first in
                return {RAISE: 1.0} if sc >= 3 else {FOLD: 1.0}
            if r == 1:
                return {RAISE: 1.0} if sc >= 8 else ({CALL: 1.0} if sc >= 3 else {FOLD: 1.0})
            return {RAISE: 1.0} if sc >= 10 else ({CALL: 1.0} if sc >= 5 else {FOLD: 1.0})
        cls, r, river = s['cls'], s['raises'], s['street'] == 3
        if cls == 'strong':
            return {RAISE: 1.0}
        if cls == 'medium':
            if not s['facing']:
                return {RAISE: 0.8, CHECK: 0.2}
            return {CALL: 1.0} if r <= 1 or not river else {FOLD: 1.0}
        if cls == 'draw':
            if not s['facing']:
                return {RAISE: 0.3, CHECK: 0.7}
            return {CALL: 1.0} if r <= 1 else {FOLD: 1.0}
        if not s['facing']:
            return {RAISE: 0.25, CHECK: 0.75} if s['street'] == 1 else {CHECK: 1.0}
        return {FOLD: 1.0}


class TrapperBot(RuleBot):
    ''' Slow-plays strong hands, raises them late, never bluffs. '''
    name = 'trapper'

    def wish(self, s):
        if s['street'] == 0:
            sc, r = s['score'], s['raises']
            if not s['facing']:
                return {RAISE: 1.0} if sc >= 12 else {CHECK: 1.0}
            if r == 0:
                return {CALL: 1.0} if sc >= 1 else {FOLD: 1.0}
            if r == 1:
                if sc >= 12:
                    return {RAISE: 0.5, CALL: 0.5}
                return {CALL: 1.0} if sc >= 2 else {FOLD: 1.0}
            return {RAISE: 1.0} if sc >= 14 else ({CALL: 1.0} if sc >= 4 else {FOLD: 1.0})
        cls, r, flop = s['cls'], s['raises'], s['street'] == 1
        if cls == 'strong':
            if flop:
                return {CALL: 1.0} if s['facing'] else {CHECK: 1.0}
            if not s['facing']:
                return {RAISE: 1.0}
            return {RAISE: 1.0} if r <= 2 else {CALL: 1.0}
        if cls == 'medium':
            if not s['facing']:
                return {CHECK: 1.0}
            return {CALL: 1.0} if r <= 1 else {FOLD: 1.0}
        if cls == 'draw':
            if not s['facing']:
                return {CHECK: 1.0}
            return {CALL: 1.0} if r <= 1 else {FOLD: 1.0}
        return {CHECK: 1.0} if not s['facing'] else {FOLD: 1.0}


class WeakTightBot(RuleBot):
    ''' Plays reasonable hands, gives up against aggression without a strong one. '''
    name = 'weaktight'

    def wish(self, s):
        if s['street'] == 0:
            sc, r = s['score'], s['raises']
            if not s['facing']:
                return {RAISE: 1.0} if sc >= 8 else {CHECK: 1.0}
            if r == 0:
                return {RAISE: 1.0} if sc >= 7 else ({CALL: 1.0} if sc >= 4 else {FOLD: 1.0})
            if r == 1:
                return {RAISE: 1.0} if sc >= 10 else ({CALL: 1.0} if sc >= 6 else {FOLD: 1.0})
            return {RAISE: 1.0} if sc >= 12 else ({CALL: 1.0} if sc >= 8 else {FOLD: 1.0})
        cls, r = s['cls'], s['raises']
        if cls == 'strong':
            if not s['facing']:
                return {RAISE: 1.0}
            return {CALL: 1.0}
        if cls == 'medium':
            if not s['facing']:
                return {RAISE: 0.5, CHECK: 0.5}
            return {CALL: 1.0} if r == 1 and s['street'] == 1 else {FOLD: 1.0}
        return {CHECK: 1.0} if not s['facing'] else {FOLD: 1.0}


CLASSES = {'chart': ChartBot, 'trapper': TrapperBot, 'weaktight': WeakTightBot}


def make(name, seed=None):
    return CLASSES[name](seed=seed)
