"""The result of every Hand Chopper position, by retrograde analysis."""

from collections import deque
from dataclasses import dataclass
from enum import Enum

from hand_chopper.game import START, Cut, Move, Position


class Outcome(Enum):
    """The result for the player to move, with best play by both players."""

    WIN = 1
    DRAW = 0
    LOSS = -1


@dataclass(frozen=True)
class Result:
    """A position's outcome and the moves until the game ends.

    `depth` counts cuts and touches. The winner plays for the smallest depth
    and the loser for the largest. A draw has no depth. Raises ValueError for a
    draw with a depth, or a win or loss without a depth of 0 or more.
    """

    outcome: Outcome
    depth: int | None

    def __post_init__(self) -> None:
        if self.outcome is Outcome.DRAW:
            valid = self.depth is None
        else:
            valid = self.depth is not None and self.depth >= 0
        if not valid:
            raise ValueError(
                f"no result is a {self.outcome.name} at depth {self.depth}"
            )


def reachable(start: Position) -> list[Position]:
    """Every position that play from `start` can reach, `start` included."""
    seen = {start: None}
    queue = deque([start])
    while queue:
        for _, after in queue.popleft().moves():
            if after not in seen:
                seen[after] = None
                queue.append(after)
    return list(seen)


def solve(start: Position = START) -> dict[Position, Result]:
    """The result of every position reachable from `start`, with best play.

    A win carries the fewest moves its mover can force the end in, and a loss
    the most moves its mover can delay the end by. A position from which
    neither player can force the end is a draw.
    """
    positions = reachable(start)
    before: dict[Position, list[tuple[Position, bool]]] = {p: [] for p in positions}
    undecided_moves: dict[Position, int] = {}
    for position in positions:
        moves = position.moves()
        undecided_moves[position] = len(moves)
        for move, after in moves:
            before[after].append((position, isinstance(move, Cut)))

    table = {p: Result(Outcome.LOSS, 0) for p in positions if p.lost}
    queue = deque(table)
    while queue:
        after = queue.popleft()
        result = table[after]
        assert result.depth is not None, "only wins and losses enter the queue"
        depth = result.depth + 1
        for position, same_mover in before[after]:
            if position in table:
                continue
            if (result.outcome is Outcome.WIN) == same_mover:
                table[position] = Result(Outcome.WIN, depth)
                queue.append(position)
            else:
                undecided_moves[position] -= 1
                if undecided_moves[position] == 0:
                    table[position] = Result(Outcome.LOSS, depth)
                    queue.append(position)

    for position in positions:
        table.setdefault(position, Result(Outcome.DRAW, None))
    return table


def best_move(table: dict[Position, Result], position: Position) -> Move | None:
    """A move that keeps the position's outcome and brings the end one move closer.

    Returns None for a lost position, which has no moves.
    """
    wanted = table[position]
    for move, after in position.moves():
        result = table[after]
        sign = 1 if isinstance(move, Cut) else -1
        if sign * result.outcome.value == wanted.outcome.value and (
            wanted.depth is None or result.depth == wanted.depth - 1
        ):
            return move
    return None
