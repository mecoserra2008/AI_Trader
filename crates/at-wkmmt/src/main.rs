//! `atx-wkmmt --spec spec.json --out DIR`: tick / queue replay of WKMMR rule R* (research only: no network, no orders).

use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;

#[derive(Parser)]
#[command(about = "WKMMT tick-by-tick and queue-aware replay of the close-anchored weekend ladder R* (research only)")]
struct Args {
    /// Spec JSON (see the at_wkmmt crate doc).
    #[arg(long)]
    spec: PathBuf,
    #[arg(long)]
    out: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    let spec: at_wkmmt::Spec = serde_json::from_slice(&std::fs::read(&a.spec).with_context(|| a.spec.display().to_string())?)?;
    let s = at_wkmmt::run_spec(&spec, &a.out)?;
    println!("{} variants={} secs={:.1} book_msgs={} trades={}", spec.symbol, s["variants"].as_array().map_or(0, |v| v.len()), s["secs"], s["market"]["book_msgs"], s["market"]["trades"]);
    Ok(())
}
