# Golden fixtures for `hand-chopper`

Source: the Python Hand Chopper solver in `games/hand-chopper`, commit `8877081`
("Solve and certify Hand Chopper").

Generator: `generate.py` in this directory. Run it from `games/hand-chopper`:

```sh
cd games/hand-chopper
uv run python <this directory>/generate.py
```

The `hand-chopper` CI job runs the generator and fails when either file changes.

| File | Python source | Content | Rust test in `parity.rs` |
| --- | --- | --- | --- |
| `table.txt` | `reachable`, `solve`, `Position.moves` | One line per reachable position, in the order of `reachable(START)`: the position, its result, then each legal move with the position it leads to | `every_position_has_the_python_moves_and_result` |
| `solve.txt` | `python -m hand_chopper solve` | The report without its wall-time line | `solve_prints_the_python_report` |

## Encoding of `table.txt`

| Item | Text |
| --- | --- |
| Hand | `<count><total>`, and `00` when dead |
| Position | The mover's two hands, then the opponent's two hands: 8 digits |
| Result | `W<depth>`, `L<depth>` or `D` |
| Move | `c<hand>` for a cut or `t<hand><target>` for a touch, then `>` and the position it leads to |

The first line is the start position: `15151515 W24 c15>14151515 t1515>15251515`.

## Values written into the tests

- `check_certifies_the_start_position`: the two lines that `python -m hand_chopper check` prints.
- `baku_wins_in_six_moves_only_through_the_cut`: the match position in
  `games/hand-chopper/README.md`, a win in 6 moves with the cut as the only winning move.
