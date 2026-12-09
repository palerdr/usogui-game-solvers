import re
import subprocess
import sys

import pytest

from hand_chopper import DEAD, START, Cut, Hand, Touch

PLAYED = re.compile(
    r"  P([01]) \[(\S+) (\S+)\] vs \[(\S+) (\S+)\]: "
    r"(?:cuts (\S+)|touches (\S+) with (\S+))"
)


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hand_chopper", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def parse_hand(text: str) -> Hand:
    return DEAD if text == "dead" else Hand(*map(int, text.split("/")))


def test_solve_prints_the_result_and_a_legal_best_line():
    done = run("solve")
    assert done.returncode == 0
    lines = done.stdout.splitlines()
    assert lines[:5] == [
        "start position: WIN for the first player, depth 24",
        "  WIN   2940 positions",
        "  DRAW    39 positions",
        "  LOSS  1085 positions",
        "positions: 29282 raw, 4064 reachable (7.2x)",
    ]
    assert re.fullmatch(r"wall time: \d+ ms", lines[5])
    played = lines[6:]
    assert len(played) == 24
    position, player = START, 0
    for line in played:
        match = PLAYED.fullmatch(line)
        assert match, line
        assert int(match[1]) == player
        assert (parse_hand(match[2]), parse_hand(match[3])) == position.mover
        assert (parse_hand(match[4]), parse_hand(match[5])) == position.opponent
        if match[6]:
            move = Cut(parse_hand(match[6]))
        else:
            move = Touch(parse_hand(match[8]), parse_hand(match[7]))
        position = dict(position.moves())[move]
        player ^= isinstance(move, Touch)
    assert position.lost
    assert player == 1


def test_check_certifies_the_solved_game():
    done = run("check")
    assert done.returncode == 0
    assert done.stdout.splitlines() == [
        "certified: 4064 positions, no errors",
        "start position: WIN for the first player, depth 24",
    ]


@pytest.mark.parametrize("args", [(), ("solved",), ("certify",), ("solve", "check")])
def test_an_unknown_command_is_a_usage_error(args):
    done = run(*args)
    assert done.returncode == 2
    assert done.stderr.startswith("usage: python -m hand_chopper")
    assert done.stdout == ""
