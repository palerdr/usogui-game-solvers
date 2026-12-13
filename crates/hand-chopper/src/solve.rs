//! The result of every Hand Chopper position, by retrograde analysis.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::{Display, Formatter};

use crate::game::{Move, Position};

/// The result for the player to move, with best play by both players. `depth` counts the cuts
/// and touches until the game ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The mover wins, and `depth` is the fewest moves the mover can force the end in.
    Win { depth: u32 },
    /// Neither player can force the end.
    Draw,
    /// The mover loses, and `depth` is the most moves the mover can delay the end by.
    Loss { depth: u32 },
}

impl Outcome {
    /// `WIN`, `DRAW` or `LOSS`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Win { .. } => "WIN",
            Self::Draw => "DRAW",
            Self::Loss { .. } => "LOSS",
        }
    }

    /// The moves until the game ends. A draw has none.
    pub fn depth(self) -> Option<u32> {
        match self {
            Self::Win { depth } | Self::Loss { depth } => Some(depth),
            Self::Draw => None,
        }
    }

    /// The result for the mover one move earlier, when that mover plays `played` into a position
    /// with this result: a cut keeps the mover and a touch passes the move. `None` when the
    /// depth is `u32::MAX` and cannot grow.
    pub fn before(self, played: Move) -> Option<Self> {
        Some(match (self, played) {
            (Self::Draw, _) => Self::Draw,
            (Self::Win { depth }, Move::Cut { .. })
            | (Self::Loss { depth }, Move::Touch { .. }) => Self::Win {
                depth: depth.checked_add(1)?,
            },
            (Self::Win { depth } | Self::Loss { depth }, _) => Self::Loss {
                depth: depth.checked_add(1)?,
            },
        })
    }
}

/// `WIN at depth <depth>`, `DRAW` or `LOSS at depth <depth>`.
impl Display for Outcome {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.depth() {
            Some(depth) => write!(f, "{} at depth {depth}", self.name()),
            None => write!(f, "{}", self.name()),
        }
    }
}

/// The result of each position of a game.
pub type Table = BTreeMap<Position, Outcome>;

/// Every position that play from `start` can reach, `start` included.
pub fn reachable(start: Position) -> Vec<Position> {
    let mut seen = HashSet::from([start]);
    let mut order = vec![start];
    let mut next = 0;
    while next < order.len() {
        for (_, after) in order[next].moves() {
            if seen.insert(after) {
                order.push(after);
            }
        }
        next += 1;
    }
    order
}

/// The result of every position reachable from `start`, with best play.
pub fn solve(start: Position) -> Table {
    let positions = reachable(start);
    let index: HashMap<Position, usize> = positions.iter().copied().zip(0..).collect();
    let mut before = vec![Vec::new(); positions.len()];
    let mut undecided_moves = vec![0; positions.len()];
    for (at, position) in positions.iter().enumerate() {
        let moves = position.moves();
        undecided_moves[at] = moves.len();
        for (played, after) in moves {
            before[index[&after]].push((at, matches!(played, Move::Cut { .. })));
        }
    }

    let lost = |position: &Position| position.lost().then_some(Outcome::Loss { depth: 0 });
    let mut labels: Vec<Option<Outcome>> = positions.iter().map(lost).collect();
    let mut queue: VecDeque<usize> = (0..labels.len())
        .filter(|&at| labels[at].is_some())
        .collect();
    while let Some(after) = queue.pop_front() {
        let (won, depth) = match labels[after] {
            Some(Outcome::Win { depth }) => (true, depth + 1),
            Some(Outcome::Loss { depth }) => (false, depth + 1),
            _ => unreachable!("only wins and losses enter the queue"),
        };
        for &(at, same_mover) in &before[after] {
            if labels[at].is_some() {
                continue;
            }
            if won == same_mover {
                labels[at] = Some(Outcome::Win { depth });
            } else {
                undecided_moves[at] -= 1;
                if undecided_moves[at] > 0 {
                    continue;
                }
                labels[at] = Some(Outcome::Loss { depth });
            }
            queue.push_back(at);
        }
    }

    let results = labels
        .into_iter()
        .map(|label| label.unwrap_or(Outcome::Draw));
    positions.into_iter().zip(results).collect()
}

/// A move that keeps the position's result and brings the end one move closer, with the position
/// it leads to. `None` for a lost position, and for a position or a move outside `table`.
pub fn best_move(table: &Table, position: Position) -> Option<(Move, Position)> {
    let wanted = table.get(&position)?;
    position.moves().into_iter().find(|(played, after)| {
        table
            .get(after)
            .is_some_and(|result| result.before(*played) == Some(*wanted))
    })
}
