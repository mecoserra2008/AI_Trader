//! `atx-xsew replay --manifest M.json`: replay every XSEW book configuration of one grid (research only). See the crate doc.
//!
//! Manifest: {"arrays": stem, "out": stem, "day0": i64, "n_days": n, "min_names": m, "threads": t,
//!            "configs": [{"univ", "ranker", "mode": "S"|"X"|"EW", "brk": null|name, "nondir": bool, "q", "iv", "bn", "maker"}]}
//! Output: `<out>.bin` = f32 little endian (n_cfg x n_days x at_xsew::NCOL), `<out>.json` = columns, summaries and timing.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use at_xsew::{COLS, Cfg, Grid, Mode, SUMS, read_grid, run};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(about = "XSEW cross-sectional book replay (research only)")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// replay the configurations of one grid
    Replay { #[arg(long)] manifest: PathBuf },
}

fn parse_cfg(v: &Value) -> Result<Cfg> {
    let mode = match v["mode"].as_str().context("mode")? {
        "S" => Mode::S,
        "X" => Mode::X,
        "EW" => Mode::Ew,
        m => bail!("unknown mode {m}"),
    };
    Ok(Cfg {
        univ: v["univ"].as_str().context("univ")?.to_string(),
        ranker: v["ranker"].as_str().context("ranker")?.to_string(),
        mode,
        brk: v["brk"].as_str().map(|s| s.to_string()),
        nondir: v["nondir"].as_bool().unwrap_or(false),
        q: v["q"].as_u64().context("q")? as usize,
        iv: v["iv"].as_bool().unwrap_or(false),
        bn: v["bn"].as_bool().unwrap_or(false),
        maker: v["maker"].as_bool().unwrap_or(false),
    })
}

fn replay(m: &Value) -> Result<()> {
    let t0 = std::time::Instant::now();
    let a = read_grid(&PathBuf::from(m["arrays"].as_str().context("arrays")?))?;
    let g = Grid::new(&a)?;
    let cfgs: Vec<Cfg> = m["configs"].as_array().context("configs")?.iter().map(parse_cfg).collect::<Result<_>>()?;
    let day0 = m["day0"].as_i64().context("day0")?;
    let n_days = m["n_days"].as_u64().context("n_days")? as usize;
    let min_names = m["min_names"].as_u64().context("min_names")? as usize;
    let threads = m["threads"].as_u64().unwrap_or(2).max(1) as usize;
    let n = cfgs.len();
    let out = PathBuf::from(m["out"].as_str().context("out")?);
    let mut fh = std::io::BufWriter::new(std::fs::File::create(out.with_extension("bin"))?);
    let mut sums: Vec<Vec<f64>> = Vec::with_capacity(n);
    // batches keep memory bounded: only `batch` configs' daily rows are alive at once, written as f32 in config order
    let batch = (threads * 64).max(1);
    let mut b0 = 0;
    while b0 < n {
        let b1 = (b0 + batch).min(n);
        let mut results: Vec<Option<at_xsew::Out>> = (b0..b1).map(|_| None).collect();
        let chunk = (b1 - b0).div_ceil(threads).max(1);
        std::thread::scope(|s| -> Result<()> {
            let mut hs = Vec::new();
            for (ci, part) in results.chunks_mut(chunk).enumerate() {
                let (g, cfgs) = (&g, &cfgs);
                hs.push(s.spawn(move || -> Result<()> {
                    for (i, slot) in part.iter_mut().enumerate() {
                        *slot = Some(run(g, &cfgs[b0 + ci * chunk + i], day0, n_days, min_names)?);
                    }
                    Ok(())
                }));
            }
            for h in hs {
                h.join().map_err(|_| anyhow::anyhow!("thread panicked"))??;
            }
            Ok(())
        })?;
        for r in results.into_iter() {
            let r = r.context("missing result")?;
            for x in &r.daily {
                fh.write_all(&(*x as f32).to_le_bytes())?;
            }
            sums.push(r.sums.to_vec());
        }
        b0 = b1;
    }
    fh.flush()?;
    let hdr = json!({"cols": COLS, "sum_cols": SUMS, "n_cfg": n, "n_days": n_days, "day0": day0, "sums": sums,
                     "secs": t0.elapsed().as_secs_f64(), "R": g.r, "K": g.k});
    std::fs::write(out.with_extension("json"), serde_json::to_vec(&hdr)?)?;
    eprintln!("replayed {n} configs x {} rows in {:.1}s", g.r, t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.cmd {
        Cmd::Replay { manifest } => replay(&serde_json::from_slice(&std::fs::read(&manifest).with_context(|| manifest.display().to_string())?)?),
    }
}
