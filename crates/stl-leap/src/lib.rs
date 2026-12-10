//! The certified leap table of Surpassing the Leader, the clock game of *Usogui*.
//!
//! A public state is the pair of player profiles `(checker, dropper)` at a table key: half `H1`
//! or `H2` of a round that starts at a whole minute, or `REV` after a revival. Each state is a
//! 60-by-60 matrix game (61 rows in a leap window) over negated child values, from the Dropper's
//! side: +1 for a Dropper win. Children past clock 3600 read the leap-free DTH table through
//! [`stl_dth`]. [`reach`] marks the reachable states, [`build`] solves the keys in decreasing
//! clock order with the stage [`kernel`], [`packing`] and [`lp`], and [`store`] packs each key.
//! [`open_leap`] opens a finished artifact and [`LeapTable::stage`] re-certifies single stages.
//! The rules and the method are in `games/surpassing-the-leader/docs/RULES.md` and `LEAP.md`.

// constraint: the kernel's certificates assume round-to-nearest binary64 arithmetic with gradual
// underflow. Rust code runs in that default floating-point environment (changing it is undefined
// behavior), and aarch64 keeps flush-to-zero off by default, so the reference's runtime probes of
// the environment have no counterpart here. Rust never contracts `a * b + c` into a fused
// multiply-add on its own, so the kernel writes each fused operation as `mul_add`, and `min` and
// `max` are IEEE `minNum` and `maxNum`, as in the reference.
pub mod build;
pub mod kernel;
pub mod lp;
mod npy;
pub mod packing;
pub mod reach;
pub mod rules;
pub mod store;
mod support;
mod table;

use std::path::{Path, PathBuf};

pub use table::{LeapTable, Stage, open_leap};

/// A failure to build, audit or read the leap table.
#[derive(Debug)]
pub enum Error {
    /// A file could not be read or written.
    Io {
        /// The file.
        path: PathBuf,
        /// The operating-system error.
        source: std::io::Error,
    },
    /// A file does not have the layout or contents this crate requires.
    Format {
        /// The file.
        path: PathBuf,
        /// What is wrong with it.
        reason: String,
    },
    /// A caller passed an argument outside the game.
    Invalid(String),
    /// A stage has no certificate within the saddle gate.
    Uncertified(String),
    /// The DTH table failed to open or certify.
    Dth(stl_dth::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Format { path, reason } => write!(f, "{}: {reason}", path.display()),
            Self::Invalid(reason) | Self::Uncertified(reason) => f.write_str(reason),
            Self::Dth(error) => write!(f, "DTH table: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Dth(error) => Some(error),
            _ => None,
        }
    }
}

/// Wrap an operating-system error on `path`.
fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Error {
    let path = path.to_path_buf();
    move |source| Error::Io { path, source }
}

impl From<stl_dth::Error> for Error {
    fn from(error: stl_dth::Error) -> Self {
        Self::Dth(error)
    }
}
