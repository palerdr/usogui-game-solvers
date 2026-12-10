//! Tower of Karma, the game `D_K` from *Usogui*: rules, solvers, certificate and an abstraction
//! study.
//!
//! [`rules`] holds the game of `games/tower-of-karma/src/docs/RULES.md`, and [`tree`] stores it
//! as public-tree arrays. [`lp`] solves the sequence-form LP with `HiGHS`; [`cfr`] runs CFR+ by
//! [`traversal`] of the arrays, and [`traversal::saddle_gap`] bounds the value between the two
//! best-response values of the average strategy. [`certificate`] proves those bounds again through
//! [`rules`] alone, reading each strategy from a [`table::StrategyTable`], so a bug in [`tree`]
//! cannot certify itself. [`abstraction`] measures what a player loses when its last decisions
//! are keyed by coarser state than the full information set.

pub mod abstraction;
pub mod certificate;
pub mod cfr;
pub mod lp;
pub mod rules;
pub mod table;
pub mod traversal;
pub mod tree;

/// Bead counts run 1..=10, and every decision has 10 actions.
pub const HANDS: usize = 10;
/// Announced totals run 2..=20.
pub const TOTALS: usize = 19;

/// Bad input or a bad artifact.
#[derive(Debug)]
pub enum Error {
    /// The horizon K must be positive.
    Horizon,
    /// The action is not legal in the state.
    IllegalAction(rules::Action),
    /// A file could not be read or written.
    Io(std::io::Error),
    /// An artifact file is malformed or does not fit the game.
    Artifact(String),
    /// `HiGHS` did not reach an optimum.
    Lp(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Horizon => write!(f, "the horizon must be a positive integer"),
            Self::IllegalAction(action) => write!(f, "illegal action {action:?}"),
            Self::Io(error) => write!(f, "{error}"),
            Self::Artifact(message) => write!(f, "bad artifact: {message}"),
            Self::Lp(status) => write!(f, "LP not solved: {status}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
