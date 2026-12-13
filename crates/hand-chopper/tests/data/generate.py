"""Write table.txt and solve.txt beside this file from the Python solver.

README.md gives the command and the encoding.
"""

import subprocess
import sys
from pathlib import Path

from hand_chopper import START, Cut, Hand, Move, Position, Result, reachable, solve

HERE = Path(__file__).parent


def hand(h: Hand) -> str:
    return f"{h.count}{h.total}"


def position(p: Position) -> str:
    return "".join(map(hand, p.mover + p.opponent))


def move(m: Move) -> str:
    if isinstance(m, Cut):
        return f"c{hand(m.hand)}"
    return f"t{hand(m.hand)}{hand(m.target)}"


def result(r: Result) -> str:
    return "D" if r.depth is None else f"{r.outcome.name[0]}{r.depth}"


table = solve()
lines = [
    " ".join(
        [
            position(p),
            result(table[p]),
            *(f"{move(m)}>{position(a)}" for m, a in p.moves()),
        ]
    )
    for p in reachable(START)
]
(HERE / "table.txt").write_text("\n".join(lines) + "\n")

report = subprocess.run(
    [sys.executable, "-m", "hand_chopper", "solve"],
    capture_output=True,
    text=True,
    check=True,
).stdout
(HERE / "solve.txt").write_text(
    "".join(
        line
        for line in report.splitlines(keepends=True)
        if not line.startswith("wall time")
    )
)
