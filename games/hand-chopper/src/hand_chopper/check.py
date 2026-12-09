"""Certify a solved Hand Chopper table against the rules.

`check` accepts a table that holds every position reachable from the start and
whose labels follow from the labels one move later. A win at depth d has a good
move to depth d - 1. A loss at depth d has only bad moves, the deepest at d - 1.
Only a lost position has depth 0, so no accepted win or loss rests on a cycle.
A draw has a move to a draw and no good move.
"""

import sys

from hand_chopper.game import START, Cut, Position
from hand_chopper.solve import Outcome, Result


def check(table: dict[Position, Result], start: Position = START) -> list[str]:
    """Every way `table` fails to solve the game from `start`. Empty when it holds."""
    errors = [] if start in table else ["the start position is missing"]
    for position in table:
        if any(after not in table for _, after in position.moves()):
            errors.append(f"{position}: a move leads outside the table")
    if errors:
        return errors
    return [
        f"{position}: {error}"
        for position, result in table.items()
        if (error := _error(table, position, result))
    ]


def _error(
    table: dict[Position, Result], position: Position, result: Result
) -> str | None:
    moves = position.moves()
    if not moves:
        if result == Result(Outcome.LOSS, 0):
            return None
        return "a lost position is a loss at depth 0"

    for_mover = [
        (
            table[to].outcome.value * (1 if isinstance(move, Cut) else -1),
            table[to].depth,
        )
        for move, to in moves
    ]
    best = max(value for value, _ in for_mover)
    if result.outcome.value != best:
        return (
            f"labelled {result.outcome.name}, the best move gives {Outcome(best).name}"
        )
    if result.outcome is Outcome.DRAW:
        return None
    depths = [depth for value, depth in for_mover if value == best]
    depth = (min(depths) if result.outcome is Outcome.WIN else max(depths)) + 1
    if result.depth != depth:
        return f"labelled depth {result.depth}, the moves give {depth}"
    return None


def certify(table: dict[Position, Result]) -> None:
    """Print the verdict on `table` as a solution from `START`. On a failure,
    print up to 20 errors and exit with status 1 and the error count."""
    errors = check(table)
    for error in errors[:20]:
        print(error)
    if errors:
        sys.exit(f"{len(errors)} errors in {len(table)} positions")
    root = table[START]
    print(f"certified: {len(table)} positions, no errors")
    print(
        f"start position: {root.outcome.name} for the first player, depth {root.depth}"
    )
