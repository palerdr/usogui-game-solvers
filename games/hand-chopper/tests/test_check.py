import pytest

from hand_chopper import START, Outcome, Position, Result, certify, check, solve


@pytest.fixture(scope="module")
def table() -> dict[Position, Result]:
    return solve()


def named(errors: list[str], position: Position) -> bool:
    return any(error.startswith(f"{position}: ") for error in errors)


def test_the_solved_table_has_no_errors(table):
    assert check(table) == []


def test_a_wrong_depth_at_the_start_is_an_error(table):
    assert named(check(table | {START: Result(Outcome.WIN, 25)}), START)


def test_a_missing_position_is_an_error(table):
    _, after = START.moves()[0]
    wrong = {p: r for p, r in table.items() if p != after}
    assert named(check(wrong), START)


def test_a_missing_start_is_an_error(table):
    wrong = {p: r for p, r in table.items() if p != START}
    assert "the start position is missing" in check(wrong)


def test_a_lost_position_labelled_a_win_is_an_error(table):
    for lost in [p for p in table if p.lost][::13]:
        assert named(check(table | {lost: Result(Outcome.WIN, 0)}), lost)


def test_a_lost_position_at_a_wrong_depth_is_an_error(table):
    for lost in [p for p in table if p.lost][::13]:
        assert named(check(table | {lost: Result(Outcome.LOSS, 1)}), lost)


def test_draws_relabelled_as_wins_are_an_error(table):
    wrong = dict(table)
    for position, result in table.items():
        if result.outcome is Outcome.DRAW:
            wrong[position] = Result(Outcome.WIN, 7)
    assert check(wrong)


@pytest.mark.parametrize("step", range(20))
def test_a_changed_outcome_is_an_error(table, step):
    position = list(table)[step * 200]
    for outcome in Outcome:
        if outcome is table[position].outcome:
            continue
        depth = None if outcome is Outcome.DRAW else table[position].depth or 1
        assert named(check(table | {position: Result(outcome, depth)}), position)


def test_certify_accepts_the_solved_game(table, capsys):
    certify(table)
    assert capsys.readouterr().out.splitlines() == [
        "certified: 4064 positions, no errors",
        "start position: WIN for the first player, depth 24",
    ]


@pytest.mark.parametrize("removed", [1, 4, 40])
def test_certify_exits_with_the_error_count_on_a_corrupted_table(
    table, capsys, removed
):
    gone = set(list(table)[1::97][:removed])
    wrong = {p: r for p, r in table.items() if p not in gone}
    broken = {p for p in wrong if any(after in gone for _, after in p.moves())}
    with pytest.raises(SystemExit) as raised:
        certify(wrong)
    assert raised.value.code == f"{len(broken)} errors in {len(wrong)} positions"
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == min(len(broken), 20)
    assert len({p for p in broken if named(printed, p)}) == len(printed)
