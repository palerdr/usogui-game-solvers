//! Certify a solved Hand Chopper table against the rules.
//!
//! The moves of a position and the labels one move later imply its label: the best result a
//! move gives, where a win beats a draw, a draw beats a loss, a shorter win beats a longer one
//! and a longer loss beats a shorter one. A lost position has no moves and is a loss at depth 0.
//! Depth falls by one along the move that justifies a win or a loss, so no accepted win or loss
//! rests on a cycle. A label at depth `u32::MAX` leaves no room for the label one move earlier,
//! so the checker reports every position with a move into one.

use crate::game::Position;
use crate::solve::{Outcome, Table};

/// Every way `table` fails to solve the game from `start`, one line per fault that names the
/// position. Empty when `table` holds `start`, every move stays inside it and every label is
/// the one its moves imply.
pub fn check(table: &Table, start: Position) -> Vec<String> {
    let mut errors = Vec::new();
    if !table.contains_key(&start) {
        errors.push("the start position is missing".to_string());
    }
    for position in table.keys() {
        if position
            .moves()
            .iter()
            .any(|(_, after)| !table.contains_key(after))
        {
            errors.push(format!("{position}: a move leads outside the table"));
        }
    }
    if !errors.is_empty() {
        return errors;
    }
    for (position, label) in table {
        let moves = position.moves().into_iter();
        let results: Option<Vec<Outcome>> = moves
            .map(|(played, after)| table[&after].before(played))
            .collect();
        let Some(results) = results else {
            errors.push(format!(
                "{position}: a move leads to a label at the largest depth"
            ));
            continue;
        };
        let implied = results
            .into_iter()
            .max_by_key(rank)
            .unwrap_or(Outcome::Loss { depth: 0 });
        if *label != implied {
            errors.push(format!(
                "{position}: labelled {label}, the moves give {implied}"
            ));
        }
    }
    errors
}

fn rank(outcome: &Outcome) -> (i8, i64) {
    match *outcome {
        Outcome::Win { depth } => (1, -i64::from(depth)),
        Outcome::Draw => (0, 0),
        Outcome::Loss { depth } => (-1, i64::from(depth)),
    }
}
