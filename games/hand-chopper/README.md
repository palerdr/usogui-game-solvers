# Hand Chopper

## What it does

A complete solution of Hand Chopper from Toshio Sako's *Usogui* (chapter 391), the manga's
version of the hand game chopsticks. [`RULES.md`](RULES.md) fixes the game: the rules page as
written, plus the finger cut that the referee allowed in the match.

| Result | Value |
| --- | --- |
| Start position | A win for the first player in 24 moves (cuts and touches) |
| Positions | 4,064 reachable: 2,940 wins for the player to move, 1,085 losses, 39 draws |
| Reduction | 29,282 raw positions to 4,064 reachable (7.2x) |
| Wall time | About 70 ms in pure Python |
| Certificate | `check.py` confirms every label: 4,064 positions, no errors |

Without the cut the same game is a draw. The cut is what gives the first player the win. That
figure comes from one run of the solver with the cut moves removed; the code does not keep that
variant.

In the match position that one recap gives (one live hand each, Baku shows 2, Nerone shows 1,
Baku to move), Baku wins in 6 moves, and the cut is his only winning move.

| File | Content |
| --- | --- |
| `src/hand_chopper/__init__.py` | The public API: import every name from `hand_chopper` |
| `src/hand_chopper/__main__.py` | The command line: `solve` and `check` |
| `src/hand_chopper/game.py` | `Hand`, `Position`, the moves `Cut` and `Touch`, and `Position.moves()` |
| `src/hand_chopper/solve.py` | Retrograde analysis: the outcome and depth of every reachable position |
| `src/hand_chopper/check.py` | The checker: confirms a solved table against the rules, one position at a time |

## How to run

Use `uv`. It installs Python 3.14 and the development tools. `solve` prints the result, the
counts and the 24-move best line. `check` solves the game, then certifies the table.

```sh
uv run python -m hand_chopper solve
uv run python -m hand_chopper check
```

## How to test

```sh
uv run ruff check
uv run ruff format --check
uv run pytest
```

The suite has 159 tests and takes about 7 seconds.

- `tests/test_game.py` compares the moves and successors of `game.py` with a naive second move
  generator on every reachable state. The naive generator keeps left and right hands, an
  explicit side to move, and the page's subtraction in place of `mod`. The file also plays the
  three forced lines in `RULES.md`, tries every pair from `(0, 0)` to `(6, 6)` as a hand, cuts
  and touches with every hand, and flips each pair of every reachable position.
- `tests/test_solve.py` compares every outcome and depth with a naive solver that labels the
  positions one depth at a time. It plays the best move from every decided position and requires
  the game to end in exactly `depth` moves. It solves from 8 other starts and requires each
  table to equal that start's subgame. It also requires `Result` to reject a draw with a depth
  and a win or loss without one.
- `tests/test_check.py` gives the checker corrupted tables. It requires an error that names each
  corrupted position, and requires `certify` to exit with the exact error count.
- `tests/test_main.py` runs both commands. It replays the best line that `solve` prints, and
  requires an unknown command to exit with status 2.
- `spec/HandChopper.tla` models the rules in TLA+. TLC checks the properties in
  `spec/HandChopper.cfg` over 83,385 states: a cut keeps the turn, a touch passes it, a dead
  hand stays dead, no total grows, and the player not to move always has a live hand.
- `spec/Retrograde.tla` models the solver's queue on every graph of 3 positions whose moves are
  cuts or touches, 37,935 states. TLC checks that the queue stays in depth order, that each
  label is set once, and that the final labels equal a layer-by-layer reference.

## Design decisions

- **A hand is `(count, total)`.** `count` fingers point out of the `total` fingers the hand
  has. A cut lowers `total`, so two hands with the same `count` can behave differently. A live
  hand has `1 <= count < total <= 5`, and `Hand` rejects every other pair but `DEAD`. A dead
  hand cannot cut, touch or be touched.
- **A position is stored from the mover's side.** It holds the mover's hands and the opponent's
  hands. `Position` sorts each pair, because the rules do not tell left from right. The
  opponent always has a live hand, because the player who loses their last hand moves next.
  `Position` rejects any other state.
- **A cut is its own move and keeps the mover.** A position then has at most 6 moves. The
  solver flips the outcome after a touch and keeps it after a cut.
- **Retrograde analysis.** 2,609 of the positions lie on a cycle of touches, so a search forward
  from the start does not end. The solver labels the lost positions first and works backward.
  A position that it cannot label is a draw.
- **`depth` counts cuts and touches.** The winner plays for the smallest depth and the loser for
  the largest. `RULES.md` counts touches alone, so its line lengths are smaller by the cuts.
- **The checker shares no bookkeeping with the solver.** It reads the labels and calls
  `Position.moves()`. Depth falls by one along the moves that justify a win or a loss, so no
  label can rest on a cycle.
- **Frozen dataclasses, no dependencies.** The state space is small enough that readable,
  validated types keep a full solve under 0.1 seconds.

## Status

The game is solved and certified under `RULES.md`.

- The finger cut and the match position come from fan recaps of volume 36. The chapter pages
  are not in this repository. `RULES.md` lists the recaps.
- The Rust port is `crates/hand-chopper`. Its tests compare every position, move, result and
  depth with this solver. One solve takes about 3 ms in Rust.
