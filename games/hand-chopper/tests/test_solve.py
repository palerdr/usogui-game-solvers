import pytest

from hand_chopper import (
    DEAD,
    START,
    Cut,
    Hand,
    Outcome,
    Position,
    Result,
    Touch,
    best_move,
    reachable,
    solve,
)


@pytest.fixture(scope="module")
def table() -> dict[Position, Result]:
    return solve()


def naive_results(positions: list[Position]) -> dict[Position, Result]:
    decided: dict[Position, Result] = {}
    depth = 0
    while True:
        layer = {}
        for position in positions:
            if position in decided:
                continue
            mine = [
                (
                    decided[after].outcome.value * (1 if isinstance(move, Cut) else -1),
                    decided[after].depth,
                )
                if after in decided
                else None
                for move, after in position.moves()
            ]
            if (1, depth - 1) in mine:
                layer[position] = Result(Outcome.WIN, depth)
            elif None not in mine and all(value == -1 for value, _ in mine):
                layer[position] = Result(Outcome.LOSS, depth)
        if not layer:
            return {p: decided.get(p, Result(Outcome.DRAW, None)) for p in positions}
        decided |= layer
        depth += 1


@pytest.fixture(scope="module")
def oracle() -> dict[Position, Result]:
    return naive_results(reachable(START))


def test_results_agree_with_the_naive_solver(table, oracle):
    assert table == oracle


@pytest.mark.parametrize("step", range(8))
def test_solving_from_another_start_gives_its_subgame(oracle, step):
    start = list(oracle)[step * 500]
    subgame, frontier = {start}, [start]
    while frontier:
        for _, after in frontier.pop().moves():
            if after not in subgame:
                subgame.add(after)
                frontier.append(after)
    assert set(reachable(start)) == subgame
    assert solve(start) == {position: oracle[position] for position in subgame}


def test_best_moves_end_the_game_in_exactly_depth_moves(oracle):
    for start, result in oracle.items():
        if result.depth is None:
            continue
        position, first_player_to_move = start, True
        for _ in range(result.depth):
            move = best_move(oracle, position)
            position = dict(position.moves())[move]
            first_player_to_move ^= isinstance(move, Touch)
        assert position.lost
        assert first_player_to_move == (result.outcome is Outcome.LOSS)


def test_a_draw_has_a_move_to_a_draw_and_no_winning_move(table, oracle):
    draws = [p for p, r in oracle.items() if r.outcome is Outcome.DRAW]
    assert len(draws) == 39
    for position in draws:
        assert table[position] == Result(Outcome.DRAW, None)
        mine = [
            table[after].outcome.value * (1 if isinstance(move, Cut) else -1)
            for move, after in position.moves()
        ]
        assert max(mine) == 0


def test_headline(table):
    assert table[START] == Result(Outcome.WIN, 24)
    counts = {o: sum(r.outcome is o for r in table.values()) for o in Outcome}
    assert counts == {Outcome.WIN: 2940, Outcome.DRAW: 39, Outcome.LOSS: 1085}


def test_baku_wins_only_through_the_cut(table):
    baku = Position((DEAD, Hand(2, 5)), (DEAD, Hand(1, 5)))
    assert table[baku] == Result(Outcome.WIN, 6)
    assert best_move(table, baku) == Cut(Hand(2, 5))
    for move, after in baku.moves():
        if isinstance(move, Touch):
            assert table[after].outcome is Outcome.WIN


@pytest.mark.parametrize("outcome", Outcome)
@pytest.mark.parametrize("depth", [None, -1, 0, 5])
def test_a_result_has_a_depth_exactly_when_decided(outcome, depth):
    if outcome is Outcome.DRAW:
        valid = depth is None
    else:
        valid = depth is not None and depth >= 0
    if valid:
        result = Result(outcome, depth)
        assert (result.outcome, result.depth) == (outcome, depth)
    else:
        with pytest.raises(ValueError):
            Result(outcome, depth)
