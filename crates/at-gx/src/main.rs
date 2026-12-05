//! `atx-gx record | snapshot`: see the library docs (crates/at-gx/src/lib.rs). Public endpoints only.

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(name = "atx-gx", version, about = "Public Bybit XAUT option chain recorder (GX stage 1; no keys, no orders)")]
struct Cli {
    /// Repository root; relative --out / --log paths resolve against it.
    #[arg(long, default_value = ".")]
    root: PathBuf,
    #[command(subcommand)]
    cmd: at_gx::GxCmd,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    at_gx::run(&cli.root, cli.cmd).await
}
