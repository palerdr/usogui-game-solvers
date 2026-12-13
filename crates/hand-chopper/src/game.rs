//! Hand Chopper positions and legal moves, as `games/hand-chopper/RULES.md` states them.

use std::fmt::{Display, Formatter};

use crate::Error;

/// One hand: `count` fingers point out of the `total` fingers it has. Hands order by `count`,
/// then `total`, so the dead hand comes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Hand {
    count: u8,
    total: u8,
}

impl Hand {
    /// The one dead hand. A dead hand's finger total has no effect on play.
    pub const DEAD: Self = Self { count: 0, total: 0 };

    /// The hand that points `count` of its `total` fingers out: a live hand with
    /// 1 <= count < total <= 5, or [`Hand::DEAD`] for (0, 0). Any other pair is an error.
    pub fn new(count: u8, total: u8) -> Result<Self, Error> {
        if (count, total) == (0, 0) || (1 <= count && count < total && total <= 5) {
            Ok(Self { count, total })
        } else {
            Err(Error::Hand { count, total })
        }
    }

    /// True when fewer than all fingers point out.
    pub fn live(self) -> bool {
        self.count < self.total
    }

    fn cut(self) -> Self {
        if self.count < self.total - 1 {
            Self {
                count: self.count,
                total: self.total - 1,
            }
        } else {
            Self::DEAD
        }
    }

    fn touched_by(self, other: Self) -> Self {
        match (self.count + other.count) % self.total {
            0 => Self::DEAD,
            count => Self {
                count,
                total: self.total,
            },
        }
    }
}

/// `dead`, or `count/total` for a live hand.
impl Display for Hand {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if self.live() {
            write!(f, "{}/{}", self.count, self.total)
        } else {
            write!(f, "dead")
        }
    }
}

/// One step of a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// The mover cuts one finger off their own `hand`: its total drops by one, its count stays,
    /// and the mover moves again.
    Cut { hand: Hand },
    /// The mover touches the opponent's `target` with their own `hand`: the target's count
    /// becomes the sum of the two counts mod its total, 0 kills it, and the opponent moves next.
    Touch { hand: Hand, target: Hand },
}

/// `cuts <hand>`, or `touches <target> with <hand>`.
impl Display for Move {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cut { hand } => write!(f, "cuts {hand}"),
            Self::Touch { hand, target } => write!(f, "touches {target} with {hand}"),
        }
    }
}

/// The hands of the player to move and the hands of the opponent. Each pair is stored sorted,
/// so two positions that differ only in the order of a pair are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Position {
    mover: [Hand; 2],
    opponent: [Hand; 2],
}

impl Position {
    /// The start of the game: four live hands, each with 1 of 5 fingers out.
    pub const START: Self = {
        let one = Hand { count: 1, total: 5 };
        Self {
            mover: [one; 2],
            opponent: [one; 2],
        }
    };

    /// The position where the player with the hands `mover` moves against `opponent`. An
    /// opponent with no live hand is an error.
    pub fn new(mover: [Hand; 2], opponent: [Hand; 2]) -> Result<Self, Error> {
        if opponent.iter().any(|hand| hand.live()) {
            Ok(Self::sorted(mover, opponent))
        } else {
            Err(Error::DeadOpponent)
        }
    }

    fn sorted(mut mover: [Hand; 2], mut opponent: [Hand; 2]) -> Self {
        mover.sort();
        opponent.sort();
        Self { mover, opponent }
    }

    /// True when the mover has no live hand. The game is over, and the mover lost.
    pub fn lost(self) -> bool {
        !self.mover.iter().any(|hand| hand.live())
    }

    /// Each legal move with the position it leads to: the cuts, then the touches. A cut keeps
    /// the mover. A touch hands the move to the opponent. A lost position has no moves.
    pub fn moves(self) -> Vec<(Move, Self)> {
        let cuts = live(self.mover).map(|hand| {
            (
                Move::Cut { hand },
                Self::sorted(replace(self.mover, hand, hand.cut()), self.opponent),
            )
        });
        let touches = live(self.mover).flat_map(|hand| {
            live(self.opponent).map(move |target| {
                let touched = replace(self.opponent, target, target.touched_by(hand));
                (
                    Move::Touch { hand, target },
                    Self::sorted(touched, self.mover),
                )
            })
        });
        cuts.chain(touches).collect()
    }
}

/// `[<mover's hands>] vs [<opponent's hands>]`.
impl Display for Position {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let [a, b] = self.mover;
        let [c, d] = self.opponent;
        write!(f, "[{a} {b}] vs [{c} {d}]")
    }
}

fn live(hands: [Hand; 2]) -> impl Iterator<Item = Hand> {
    let distinct = if hands[0] == hands[1] { 1 } else { 2 };
    hands.into_iter().take(distinct).filter(|hand| hand.live())
}

fn replace(hands: [Hand; 2], old: Hand, new: Hand) -> [Hand; 2] {
    [new, if hands[0] == old { hands[1] } else { hands[0] }]
}
