//! Solve and certify Hand Chopper from the command line.
//!
//! `solve` prints the start position's result, the outcome counts, the wall time and one best
//! line of play. `check` solves the game, then certifies every label against the rules. On a
//! failure it prints up to 20 faults and exits with status 1.

use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use hand_chopper::check::check;
use hand_chopper::game::{Move, Position};
use hand_chopper::solve::{Table, best_move, solve};

#[derive(Parser)]
#[command(about = "Solve and certify Hand Chopper")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Solve the game and print the result, the counts, the wall time and one best line.
    Solve,
    /// Solve the game, then certify every label against the rules.
    Check,
}

fn start_line(table: &Table) -> String {
    let root = table[&Position::START];
    let depth = root
        .depth()
        .map_or("None".to_string(), |depth| depth.to_string());
    format!(
        "start position: {} for the first player, depth {depth}",
        root.name()
    )
}

fn print_solution() {
    let began = Instant::now();
    let table = solve(Position::START);
    let seconds = began.elapsed().as_secs_f64();

    println!("{}", start_line(&table));
    for name in ["WIN", "DRAW", "LOSS"] {
        let count = table
            .values()
            .filter(|result| result.name() == name)
            .count();
        println!("  {name:4} {count:5} positions");
    }
    let raw = 2 * 11_usize.pow(4);
    let reduction = raw as f64 / table.len() as f64;
    println!(
        "positions: {raw} raw, {} reachable ({reduction:.1}x)",
        table.len()
    );
    println!("wall time: {:.2} ms", seconds * 1000.0);

    let decided = table[&Position::START].depth().is_some();
    let (mut player, mut position) = (0, Position::START);
    while let Some((played, after)) = best_move(&table, position).filter(|_| decided) {
        println!("  P{player} {position}: {played}");
        if matches!(played, Move::Touch { .. }) {
            player = 1 - player;
        }
        position = after;
    }
}

fn certify() -> ExitCode {
    let table = solve(Position::START);
    let errors = check(&table, Position::START);
    for error in errors.iter().take(20) {
        println!("{error}");
    }
    if !errors.is_empty() {
        eprintln!("{} errors in {} positions", errors.len(), table.len());
        return ExitCode::FAILURE;
    }
    println!("certified: {} positions, no errors", table.len());
    println!("{}", start_line(&table));
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Solve => {
            print_solution();
            ExitCode::SUCCESS
        }
        Command::Check => certify(),
    }
}
