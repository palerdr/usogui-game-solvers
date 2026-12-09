from collections import deque

import pytest

from hand_chopper import DEAD, START, Cut, Hand, Move, Position, Touch, reachable


@pytest.fixture(scope="module")
def positions() -> set[Position]:
    return set(reachable(START))


def test_first_touch_gives_two():
    assert Hand(1, 5).touched_by(Hand(1, 5)) == Hand(2, 5)


def test_exactly_all_fingers_kills():
    assert Hand(2, 5).touched_by(Hand(3, 5)) == DEAD


def test_a_larger_sum_keeps_the_excess():
    assert Hand(3, 5).touched_by(Hand(3, 5)) == Hand(1, 5)


def test_start_has_one_cut_and_one_touch():
    one = Hand(1, 5)
    assert {move for move, _ in START.moves()} == {Cut(one), Touch(one, one)}


@pytest.mark.parametrize("count", range(7))
@pytest.mark.parametrize("total", range(7))
def test_a_hand_exists_only_live_or_dead(count, total):
    if (count, total) == (0, 0) or 1 <= count < total <= 5:
        hand = Hand(count, total)
        assert (hand.count, hand.total) == (count, total)
    else:
        with pytest.raises(ValueError):
            Hand(count, total)


HANDS = [DEAD] + [Hand(c, t) for t in range(2, 6) for c in range(1, t)]


@pytest.mark.parametrize("hand", HANDS)
def test_every_hand_but_dead_is_live(hand):
    assert hand.live == (hand != DEAD)


@pytest.mark.parametrize("hand", HANDS)
def test_only_a_live_hand_is_cut(hand):
    if hand != DEAD:
        left = hand.total - 1
        expected = DEAD if hand.count == left else Hand(hand.count, left)
        assert hand.cut() == expected
    else:
        with pytest.raises(ValueError):
            hand.cut()


@pytest.mark.parametrize("hand", HANDS)
def test_only_live_hands_touch(hand):
    for target in HANDS:
        if DEAD not in (hand, target):
            count = target.count + hand.count
            while count > target.total:
                count -= target.total
            expected = DEAD if count == target.total else Hand(count, target.total)
            assert target.touched_by(hand) == expected
        else:
            with pytest.raises(ValueError):
                target.touched_by(hand)


def test_the_order_of_a_pair_does_not_matter(positions):
    for position in positions:
        flipped = Position(position.mover[::-1], position.opponent[::-1])
        assert flipped == position
        assert hash(flipped) == hash(position)


def test_a_position_whose_opponent_has_no_live_hand_is_rejected():
    with pytest.raises(ValueError):
        Position((DEAD, Hand(1, 5)), (DEAD, DEAD))


def test_cut_lowers_the_total_and_keeps_the_count():
    assert Hand(2, 5).cut() == Hand(2, 4)


def test_cut_kills_a_hand_one_short_of_all_fingers():
    assert Hand(3, 4).cut() == DEAD


def test_sum_wraps_twice_on_a_short_hand():
    assert Hand(1, 2).touched_by(Hand(4, 5)) == Hand(1, 2)
    assert Hand(1, 2).touched_by(Hand(3, 5)) == DEAD


BAKU = (DEAD, Hand(2, 5))
BAKU_CUT = (DEAD, Hand(2, 4))
NERONE = (DEAD, Hand(1, 5))


def touches_until_lost(position: Position) -> int:
    for count in range(50):
        if position.lost:
            return count
        (position,) = [
            after for move, after in position.moves() if isinstance(move, Touch)
        ]
    raise AssertionError("no result in 50 touches")


def test_baku_loses_in_two_touches_without_the_cut():
    assert touches_until_lost(Position(BAKU, NERONE)) == 2


def test_baku_wins_in_five_touches_when_he_cuts_then_touches():
    after_cut = dict(Position(BAKU, NERONE).moves())[Cut(Hand(2, 5))]
    assert after_cut == Position(BAKU_CUT, NERONE)
    assert touches_until_lost(after_cut) == 5


def test_baku_loses_in_seven_touches_when_the_cut_uses_the_turn():
    assert touches_until_lost(Position(NERONE, BAKU_CUT)) == 7


NaiveHands = tuple[tuple[int, int], tuple[int, int]]
Naive = tuple[tuple[NaiveHands, NaiveHands], int]
NAIVE_START: Naive = ((((1, 5), (1, 5)), ((1, 5), (1, 5))), 0)


def naive_moves(state: Naive) -> list[tuple[Move, Naive]]:
    players, side = state
    if any(all(count == total for count, total in hands) for hands in players):
        return []
    out: list[tuple[Move, Naive]] = []
    for i, (count, total) in enumerate(players[side]):
        if count == total:
            continue
        cut = with_hand(players, side, i, (count, total - 1))
        out.append((Cut(Hand(count, total)), (cut, side)))
        for j, (other_count, other_total) in enumerate(players[1 - side]):
            if other_count == other_total:
                continue
            new = other_count + count
            while new > other_total:
                new -= other_total
            touched = with_hand(players, 1 - side, j, (new, other_total))
            touch = Touch(Hand(count, total), Hand(other_count, other_total))
            out.append((touch, (touched, 1 - side)))
    return out


def with_hand(players, player: int, index: int, hand: tuple[int, int]):
    hands = list(players[player])
    hands[index] = hand
    changed = list(players)
    changed[player] = tuple(hands)
    return tuple(changed)


def canonical(state: Naive) -> Position:
    players, side = state
    mover, opponent = (
        tuple(
            sorted(
                DEAD if count == total else Hand(count, total)
                for count, total in players[player]
            )
        )
        for player in (side, 1 - side)
    )
    return Position(mover, opponent)


def test_generator_agrees_with_the_naive_generator(positions):
    seen = {NAIVE_START}
    queue = deque([NAIVE_START])
    while queue:
        state = queue.popleft()
        after = naive_moves(state)
        expected = {(move, canonical(s)) for move, s in after}
        assert expected == set(canonical(state).moves())
        for _, s in after:
            if s not in seen:
                seen.add(s)
                queue.append(s)
    assert {canonical(s) for s in seen} == positions


def test_state_space_counts(positions):
    assert len(positions) == 4064
    assert sum(p.lost for p in positions) == 65
    assert max(len(p.moves()) for p in positions) == 6


def test_no_position_lists_a_move_twice(positions):
    for position in positions:
        moves = position.moves()
        assert len({move for move, _ in moves}) == len(moves)
