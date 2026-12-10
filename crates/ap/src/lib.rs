//! Air Poker from Toshio Sako's *Usogui*, solved as a public-information robust game.
//!
//! The upper players are fixed chance, so once both numbers are revealed the two lower players
//! share one public state. [`engine`] holds the rules and [`cards`] the card arithmetic and the
//! exact poker evaluator. The result kernel is exact in round 1 ([`exact`]) and sampled later
//! ([`sampler`], [`dp`], [`table`]), with time-uniform confidence boxes from [`confidence`].
//! [`robust`] brackets the root value for Team 0 by backward induction with nature inside the
//! boxes; [`matrix`] and [`betting`] solve the number choice and the betting street, [`selfplay`]
//! plays the strategies through the engine, and [`allocate`] spends the next sampling budget.
//! See `games/air-poker/docs/` for the rules, the public-state reformulation and the kernel.

pub mod allocate;
pub mod betting;
pub mod cards;
pub mod confidence;
pub mod dp;
pub mod engine;
pub mod exact;
pub mod matrix;
pub mod robust;
pub mod sampler;
pub mod selfplay;
pub mod table;

use std::fmt;

/// Baku's metal cards (Team 0).
pub const TEAM_0_METAL_CARDS: [u8; 5] = [25, 26, 36, 39, 45];
/// Lalo's metal cards (Team 1).
pub const TEAM_1_METAL_CARDS: [u8; 5] = [8, 15, 44, 47, 63];
/// The ante of each round.
pub const ANTES: [u32; ROUNDS] = [1, 2, 3, 4, 5];
/// Rounds in a game.
pub const ROUNDS: usize = 5;

/// Result class: Team 0 wins the judgement.
pub const W0: usize = 0;
/// Result class: Team 0 wins with calamity.
pub const W0C: usize = 1;
/// Result class: Team 1 wins the judgement.
pub const W1: usize = 2;
/// Result class: Team 1 wins with calamity.
pub const W1C: usize = 3;
/// Result class: equal poker strength, unreachable with distinct metal cards.
pub const TIE: usize = 4;
/// Result class: both targets impossible, the round ends with no judgement.
pub const NOJ: usize = 5;
/// The six class names in index order.
pub const CLASS_NAMES: [&str; 6] = ["W0", "W0c", "W1", "W1c", "T", "N"];

/// Base-5 digit of a revealed class in a prefix code; the tie has none.
#[must_use]
pub const fn digit(class: usize) -> Option<usize> {
    match class {
        W0..=W1C => Some(class),
        NOJ => Some(4),
        _ => None,
    }
}

/// Bad input to the engine or the card parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Card text that is not one rank character and one suit character.
    Card(String),
    /// A starting configuration outside the rules.
    Setup(&'static str),
    /// A move or query that the current state does not allow.
    Illegal(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Card(text) => write!(f, "invalid card {text:?}"),
            Self::Setup(why) => write!(f, "invalid setup: {why}"),
            Self::Illegal(why) => write!(f, "illegal: {why}"),
        }
    }
}

impl std::error::Error for Error {}
