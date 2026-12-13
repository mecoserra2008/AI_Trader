//! `atx-wkmmr --spec spec.json --out DIR`: queue-aware replay of WKMMR rule R (research only: no network, no orders).

use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;

#[derive(Parser)]
#[command(about = "WKMMR queue-aware replay of the close-anchored side-restricted weekend ladder (research only)")]
struct Args {
    /// Spec JSON (see the at_wkmmr crate doc).
    #[arg(long)]
    spec: PathBuf,
    #[arg(long)]
    out: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    let spec: at_wkmmr::Spec = serde_json::from_slice(&std::fs::read(&a.spec).with_context(|| a.spec.display().to_string())?)?;
    let s = at_wkmmr::run_spec(&spec, &a.out)?;
    println!("{} quoters={} secs={:.1} book_msgs={}", spec.symbol, s["quoters"].as_array().map_or(0, |v| v.len()), s["secs"], s["market"]["book_msgs"]);
    Ok(())
}
