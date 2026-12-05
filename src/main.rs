use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

/// Native tastorio: plan validation, export, headless runs, and Steel Axe% search.
#[derive(Parser)]
#[command(name = "tastorio", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check a plan offline against prototypes and (optionally) its seed map.
    Validate {
        plan: PathBuf,
        #[arg(long)]
        seed_map: Option<PathBuf>,
    },
    /// Benchmark the Steel Axe% solver on the seed corpus.
    Bench {
        #[arg(long, default_value = "default")]
        seeds: String,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 20)]
        beam_width: usize,
        #[arg(long)]
        skip_headless: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Validate { .. } => anyhow::bail!("validate: not implemented yet"),
        Command::Bench { .. } => anyhow::bail!("bench: not implemented yet"),
    }
}
