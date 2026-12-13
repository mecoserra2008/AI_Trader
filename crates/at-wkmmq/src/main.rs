//! `atx-wkmmq --spec spec.json --out DIR`: queue-aware replay of the WKMM weekend quoting rules (research only).

use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;

#[derive(Parser)]
#[command(about = "WKMMQ queue-aware weekend quoting replay on a real Bybit book (research only: no network, no orders)")]
struct Args {
    /// Spec JSON (see the at_wkmmq crate doc).
    #[arg(long)]
    spec: PathBuf,
    #[arg(long)]
    out: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    let spec: at_wkmmq::Spec = serde_json::from_slice(&std::fs::read(&a.spec).with_context(|| a.spec.display().to_string())?)?;
    let s = at_wkmmq::run_spec(&spec, &a.out)?;
    println!("{} quoters={} secs={:.1} book_msgs={}", spec.symbol, s["quoters"].as_array().map_or(0, |v| v.len()), s["secs"], s["market"]["book_msgs"]);
    Ok(())
}
