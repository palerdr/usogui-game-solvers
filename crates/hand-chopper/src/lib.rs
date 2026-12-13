//! Hand Chopper, the hand game of *Usogui* chapter 391: positions, legal moves, the solver and
//! its checker.
//!
//! [`game`] holds the game of `games/hand-chopper/RULES.md`. [`solve`] labels every reachable
//! position by retrograde analysis: a win, a loss or a draw for the player to move, with the
//! moves until the game ends. [`check`] certifies a table of labels through [`game`] alone, one
//! position at a time, so a bug in the retrograde pass cannot certify itself.

pub mod check;
pub mod game;
pub mod solve;

/// Bad input.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// No hand points `count` of `total` fingers out. A live hand has
    /// 1 <= count < total <= 5, and the dead hand is (0, 0).
    Hand { count: u8, total: u8 },
    /// The opponent of the player to move has no live hand. The player who loses their last
    /// hand moves next, so the rules never produce this state.
    DeadOpponent,
}
