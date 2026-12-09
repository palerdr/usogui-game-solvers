"""The command line: `python -m hand_chopper solve` or `python -m hand_chopper check`.

`solve` prints the start position's result, the outcome counts, the wall time in
milliseconds and one best line of play. `check` certifies the solved table, as
`certify` states. An unknown command exits with status 2 and the usage.
"""

import argparse
import time

from hand_chopper import DEAD, START, Cut, Hand, Outcome, best_move, certify, solve


def main() -> None:
    """Run the command that the first argument names."""
    parser = argparse.ArgumentParser(prog="python -m hand_chopper")
    parser.add_argument("command", choices=["solve", "check"])
    if parser.parse_args().command == "check":
        certify(solve())
    else:
        _print_solution()


def _print_solution() -> None:
    began = time.perf_counter()
    table = solve()
    seconds = time.perf_counter() - began

    root = table[START]
    print(
        f"start position: {root.outcome.name} for the first player, depth {root.depth}"
    )
    for outcome in Outcome:
        count = sum(result.outcome is outcome for result in table.values())
        print(f"  {outcome.name:4} {count:5} positions")
    raw = 11**4 * 2
    print(f"positions: {raw} raw, {len(table)} reachable ({raw / len(table):.1f}x)")
    print(f"wall time: {seconds * 1000:.0f} ms")

    player = 0
    position = START
    while root.depth is not None and (move := best_move(table, position)):
        mover, opponent = (
            " ".join(map(_show, hands)) for hands in (position.mover, position.opponent)
        )
        if isinstance(move, Cut):
            action = f"cuts {_show(move.hand)}"
        else:
            action = f"touches {_show(move.target)} with {_show(move.hand)}"
        print(f"  P{player} [{mover}] vs [{opponent}]: {action}")
        position = dict(position.moves())[move]
        player ^= not isinstance(move, Cut)


def _show(hand: Hand) -> str:
    return "dead" if hand == DEAD else f"{hand.count}/{hand.total}"


if __name__ == "__main__":
    main()
