use std::collections::BTreeMap;
use std::process::Command;

use hand_chopper::Error;
use hand_chopper::check::check;
use hand_chopper::game::{Hand, Move, Position};
use hand_chopper::solve::{Outcome, best_move, reachable, solve};

fn hand(text: &str) -> Hand {
    let digit = |i: usize| text.as_bytes()[i] - b'0';
    Hand::new(digit(0), digit(1)).expect("a fixture hand is legal")
}

fn position(text: &str) -> Position {
    Position::new(
        [hand(&text[0..2]), hand(&text[2..4])],
        [hand(&text[4..6]), hand(&text[6..8])],
    )
    .expect("a fixture position is legal")
}

fn outcome(text: &str) -> Outcome {
    let depth = || text[1..].parse().expect("a fixture depth is a number");
    match &text[..1] {
        "W" => Outcome::Win { depth: depth() },
        "L" => Outcome::Loss { depth: depth() },
        _ => Outcome::Draw,
    }
}

fn played(text: &str) -> (Move, Position) {
    let (step, after) = text
        .split_once('>')
        .expect("a fixture move names its position");
    let step = match step.split_at(1) {
        ("c", cut) => Move::Cut { hand: hand(cut) },
        (_, touch) => Move::Touch {
            hand: hand(&touch[..2]),
            target: hand(&touch[2..]),
        },
    };
    (step, position(after))
}

struct Line {
    at: Position,
    result: Outcome,
    moves: Vec<(Move, Position)>,
}

fn reference() -> Vec<Line> {
    let line = |line: &str| {
        let mut fields = line.split(' ');
        let at = position(fields.next().expect("a fixture line has a position"));
        let result = outcome(fields.next().expect("a fixture line has a result"));
        Line {
            at,
            result,
            moves: fields.map(played).collect(),
        }
    };
    include_str!("data/table.txt").lines().map(line).collect()
}

fn run(command: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_hand-chopper"))
        .arg(command)
        .output()
        .expect("the binary runs");
    assert!(
        output.status.success(),
        "{command} exits with {}",
        output.status
    );
    String::from_utf8(output.stdout).expect("the output is UTF-8")
}

#[test]
fn every_position_has_the_python_moves_and_result() {
    let reference = reference();
    let table = solve(Position::START);
    let order: Vec<Position> = reference.iter().map(|line| line.at).collect();
    assert_eq!(reachable(Position::START), order);
    assert_eq!(table.len(), reference.len());
    for Line { at, result, moves } in reference {
        assert_eq!(at.moves(), moves, "the moves of {at}");
        assert_eq!(table[&at], result, "the result of {at}");
    }
}

#[test]
fn solve_prints_the_python_report() {
    let report = run("solve");
    let lines: Vec<&str> = report
        .lines()
        .filter(|line| !line.starts_with("wall time"))
        .collect();
    assert_eq!(
        lines,
        include_str!("data/solve.txt").lines().collect::<Vec<_>>()
    );
}

#[test]
fn check_certifies_the_start_position() {
    assert_eq!(
        run("check"),
        "certified: 4064 positions, no errors\n\
         start position: WIN for the first player, depth 24\n"
    );
}

#[test]
fn best_play_ends_in_exactly_depth_moves_with_the_labelled_loser() {
    let table = solve(Position::START);
    for (&start, &result) in &table {
        let (Outcome::Win { depth } | Outcome::Loss { depth }) = result else {
            let (_, after) = best_move(&table, start).expect("a draw has a drawing move");
            assert_eq!(table[&after], Outcome::Draw, "the drawing move of {start}");
            continue;
        };
        let (mut at, mut start_mover_to_move) = (start, true);
        for _ in 0..depth {
            let (step, after) = best_move(&table, at).expect("the game has not ended");
            start_mover_to_move ^= matches!(step, Move::Touch { .. });
            at = after;
        }
        assert!(at.lost(), "{start} ends after {depth} moves");
        assert_eq!(best_move(&table, at), None);
        assert_eq!(
            start_mover_to_move,
            matches!(result, Outcome::Loss { .. }),
            "loser of {start}"
        );
    }
}

#[test]
fn a_solve_from_another_start_equals_the_python_subgame() {
    let reference: BTreeMap<Position, Line> = reference()
        .into_iter()
        .map(|line| (line.at, line))
        .collect();
    for &start in reference.keys().step_by(97) {
        let mut subgame = BTreeMap::from([(start, reference[&start].result)]);
        let mut open = vec![start];
        while let Some(at) = open.pop() {
            for (_, after) in &reference[&at].moves {
                if subgame.insert(*after, reference[after].result).is_none() {
                    open.push(*after);
                }
            }
        }
        assert_eq!(solve(start), subgame, "the subgame of {start}");
    }
}

#[test]
fn the_checker_names_each_corrupted_label() {
    let table = solve(Position::START);
    assert_eq!(check(&table, Position::START), Vec::<String>::new());
    for (&at, &truth) in table.iter().step_by(31) {
        let depth = match truth {
            Outcome::Win { depth } | Outcome::Loss { depth } => depth,
            Outcome::Draw => 1,
        };
        let labels = [depth.saturating_sub(1), depth, depth + 1, u32::MAX]
            .into_iter()
            .flat_map(|depth| [Outcome::Win { depth }, Outcome::Loss { depth }])
            .chain([Outcome::Draw]);
        for wrong in labels.filter(|&wrong| wrong != truth) {
            let mut corrupt = table.clone();
            corrupt.insert(at, wrong);
            let errors = check(&corrupt, Position::START);
            let fault = format!("{at}: labelled {wrong}, the moves give {truth}");
            assert!(
                errors.contains(&fault),
                "{fault} is missing from {errors:?}"
            );
        }
    }
}

#[test]
fn the_checker_rejects_a_table_that_misses_a_position() {
    let table = solve(Position::START);
    let mut headless = table.clone();
    headless.remove(&Position::START);
    let errors = check(&headless, Position::START);
    assert!(
        errors.contains(&"the start position is missing".to_string()),
        "{errors:?}"
    );

    let (_, after) = Position::START.moves()[0];
    let mut open = table;
    open.remove(&after);
    let fault = format!("{}: a move leads outside the table", Position::START);
    assert!(check(&open, Position::START).contains(&fault));
}

#[test]
fn only_the_hands_and_positions_of_the_rules_exist() {
    let mut legal = Vec::new();
    for count in 0..=6 {
        for total in 0..=6 {
            let shown = match (count, total) {
                (0, 0) => Ok("dead".to_string()),
                _ if 1 <= count && count < total && total <= 5 => Ok(format!("{count}/{total}")),
                _ => Err(Error::Hand { count, total }),
            };
            let hand = Hand::new(count, total);
            legal.extend(hand.iter().map(|&hand| (hand, (count, total))));
            assert_eq!(
                hand.as_ref().is_ok_and(|hand| hand.live()),
                shown.is_ok() && total > 0
            );
            assert_eq!(hand.map(|hand| hand.to_string()), shown);
        }
    }
    let pairs: Vec<[(Hand, (u8, u8)); 2]> = legal
        .iter()
        .flat_map(|&first| legal.iter().map(move |&second| [first, second]))
        .collect();
    let shown = |pair: [(Hand, (u8, u8)); 2]| {
        let mut counts = pair.map(|(_, counts)| counts);
        counts.sort();
        let hand = |(count, total)| match total {
            0 => "dead".to_string(),
            _ => format!("{count}/{total}"),
        };
        format!("[{} {}]", hand(counts[0]), hand(counts[1]))
    };
    for &mover in &pairs {
        for &opponent in &pairs {
            let expected = match opponent.iter().any(|(_, (_, total))| *total > 0) {
                true => Ok(format!("{} vs {}", shown(mover), shown(opponent))),
                false => Err(Error::DeadOpponent),
            };
            let position =
                Position::new(mover.map(|(hand, _)| hand), opponent.map(|(hand, _)| hand));
            assert_eq!(position.map(|position| position.to_string()), expected);
        }
    }
    assert_eq!(Position::START.to_string(), "[1/5 1/5] vs [1/5 1/5]");
}

#[test]
fn a_command_line_outside_the_usage_exits_with_status_2() {
    let words = ["solve", "check", "play", "--start", ""];
    let singles = words.iter().skip(2).map(|&word| vec![word]);
    let pairs = words
        .iter()
        .flat_map(|&first| words.iter().map(move |&second| vec![first, second]));
    for arguments in [vec![]].into_iter().chain(singles).chain(pairs) {
        let output = Command::new(env!("CARGO_BIN_EXE_hand-chopper"))
            .args(&arguments)
            .output()
            .expect("the binary runs");
        assert_eq!(output.status.code(), Some(2), "{arguments:?}");
        assert!(output.stdout.is_empty(), "{arguments:?}");
    }
}

#[test]
fn baku_wins_in_six_moves_only_through_the_cut() {
    let table = solve(Position::START);
    let [one, two] = [1, 2].map(|count| Hand::new(count, 5).expect("a live hand"));
    let baku = Position::new([Hand::DEAD, two], [Hand::DEAD, one]).expect("Nerone has a live hand");
    assert_eq!(table[&baku], Outcome::Win { depth: 6 });
    let winning: Vec<Move> = baku
        .moves()
        .into_iter()
        .filter(|(step, after)| matches!(table[after].before(*step), Some(Outcome::Win { .. })))
        .map(|(step, _)| step)
        .collect();
    assert_eq!(winning, [Move::Cut { hand: two }]);
}

#[test]
fn the_checker_rejects_a_cycle_of_labels_at_the_largest_depth() {
    let start = position("00342345");
    let mut table = solve(start);
    table.insert(start, Outcome::Win { depth: u32::MAX });
    for cycle in ["23450034", "23450014"] {
        let label = table
            .get_mut(&position(cycle))
            .expect("the subgame holds the cycle");
        *label = Outcome::Loss { depth: u32::MAX };
    }
    let fault = format!("{start}: a move leads to a label at the largest depth");
    assert!(check(&table, start).contains(&fault));
}

#[test]
fn an_outcome_shows_its_name_and_depth() {
    assert_eq!(
        (Outcome::Draw.name(), Outcome::Draw.depth()),
        ("DRAW", None)
    );
    assert_eq!(Outcome::Draw.to_string(), "DRAW");
    for depth in (0..=40).chain([u32::MAX]) {
        let (win, loss) = (Outcome::Win { depth }, Outcome::Loss { depth });
        assert_eq!((win.name(), win.depth()), ("WIN", Some(depth)));
        assert_eq!((loss.name(), loss.depth()), ("LOSS", Some(depth)));
        assert_eq!(win.to_string(), format!("WIN at depth {depth}"));
        assert_eq!(loss.to_string(), format!("LOSS at depth {depth}"));
    }
}
