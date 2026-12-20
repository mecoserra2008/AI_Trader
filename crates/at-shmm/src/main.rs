//! `atx-shmm run --manifest M.json`: replay SHMM grid configs over every symbol (research only).
//!
//! Manifest: {"global": {maker, taker, slip, c_rt, lot_usd, min_turn_mult, hs_a, hs_b, x_min, hc_h, sigma_floor, day0_ms,
//! start_day, end_day}, "n_days", "threads", "tiers": path (u8, n_sym x n_days, DCX codes), "symbols": [{"sym", "k5",
//! "funding", "tier_row", "tick", "mu": [[ms, mu30, qn]], "vr": [[ms, vr]], "gate": path | null (u8 per 15 min), "gate_t0",
//! "windows": [[start, end, id]]}], "n_events", "configs": [{"id", "mode": "grid"|"peg", "k", "g", "J", "w_mu", "q_long",
//! "q_short", "omega", "k_stop", "drift_centre", "gate_bits", "lots", "cost_mult", "emit", tier B: "rc": "daily"|"4h"|"1h"|"band",
//! "hc_h", "tau_h", "stop": "kstop"|"sigma1d"|"capexit", "m_stop"}], "out": stem}
//! Outputs: stem.daily.bin f64 [n_cfg, n_days, NC] (sums over symbols; min_net is a min), stem.events.bin f64 [n_cfg,
//! n_events] (net inside each event window), stem.symday.bin f64 rows (emit configs; columns SD_COLS), stem.json.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use at_shmm::*;
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(about = "SHMM grid replay (research only)")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Run { #[arg(long)] manifest: PathBuf },
}

fn f(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn parse_cfg(v: &Value) -> Result<Cfg> {
    let mode = match v["mode"].as_str().unwrap_or("grid") {
        "grid" => Mode::Grid,
        "peg" => Mode::Peg,
        m => bail!("mode {m}"),
    };
    let rc = match v["rc"].as_str().unwrap_or("daily") {
        "daily" => Recentre::Daily,
        "4h" => Recentre::H4,
        "1h" => Recentre::H1,
        "band" => Recentre::Band,
        m => bail!("rc {m}"),
    };
    let stop = match v["stop"].as_str().unwrap_or("kstop") {
        "kstop" => StopMode::KStop,
        "sigma1d" => StopMode::Sigma1d,
        "capexit" => StopMode::CapExit,
        m => bail!("stop {m}"),
    };
    Ok(Cfg { id: v["id"].as_u64().context("id")? as usize, mode, k: f(v, "k", 1.0), g: f(v, "g", 1.0), j: v["J"].as_u64().unwrap_or(1) as usize,
             w_mu: f(v, "w_mu", 0.0), q_long: f(v, "q_long", 1.0), q_short: f(v, "q_short", 3.0), omega: f(v, "omega", 0.25),
             k_stop: f(v, "k_stop", 2.0), drift_centre: v["drift_centre"].as_bool().unwrap_or(true),
             gate_bits: v["gate_bits"].as_u64().unwrap_or(0) as u8, lots: f(v, "lots", 1.0), cost_mult: f(v, "cost_mult", 1.0),
             emit: v["emit"].as_bool().unwrap_or(false), rc, hc_h: f(v, "hc_h", 4.0), tau_h: f(v, "tau_h", 1.0), stop,
             m_stop: f(v, "m_stop", 0.0) })
}

fn pairs3(v: &Value) -> Vec<(i64, f64, f64)> {
    v.as_array()
        .map(|a| a.iter().map(|r| (r[0].as_i64().unwrap_or(0), r[1].as_f64().unwrap_or(f64::NAN), r[2].as_f64().unwrap_or(f64::NAN))).collect())
        .unwrap_or_default()
}

fn pairs2(v: &Value) -> Vec<(i64, f64)> {
    v.as_array().map(|a| a.iter().map(|r| (r[0].as_i64().unwrap_or(0), r[1].as_f64().unwrap_or(f64::NAN))).collect()).unwrap_or_default()
}

fn write_f64(path: &Path, v: &[f64]) -> Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    for x in v {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn run(m: &Value) -> Result<()> {
    let gv = &m["global"];
    let d = Global::default();
    let g = Global { maker: f(gv, "maker", d.maker), taker: f(gv, "taker", d.taker), slip: f(gv, "slip", d.slip), c_rt: f(gv, "c_rt", d.c_rt),
                     lot_usd: f(gv, "lot_usd", d.lot_usd), min_turn_mult: f(gv, "min_turn_mult", d.min_turn_mult), hs_a: f(gv, "hs_a", d.hs_a),
                     hs_b: f(gv, "hs_b", d.hs_b), x_min: f(gv, "x_min", d.x_min), hc_h: f(gv, "hc_h", d.hc_h),
                     sigma_floor: f(gv, "sigma_floor", d.sigma_floor), day0_ms: gv["day0_ms"].as_i64().context("day0_ms")?,
                     start_day: gv["start_day"].as_i64().context("start_day")?, end_day: gv["end_day"].as_i64().context("end_day")? };
    let n_days = m["n_days"].as_u64().context("n_days")? as usize;
    let threads = m["threads"].as_u64().unwrap_or(2).max(1) as usize;
    let tiers = std::fs::read(m["tiers"].as_str().context("tiers")?)?;
    let syms = m["symbols"].as_array().context("symbols")?;
    let cfgs: Vec<Cfg> = m["configs"].as_array().context("configs")?.iter().map(parse_cfg).collect::<Result<_>>()?;
    let n_cfg = cfgs.len();
    let hcs: Vec<f64> = cfgs.iter().map(|c| c.hc_h).collect();
    let chunk = m["chunk"].as_u64().unwrap_or(256).max(1) as usize;
    let n_events = m["n_events"].as_u64().unwrap_or(0) as usize;
    let stem = PathBuf::from(m["out"].as_str().context("out")?);
    let daily = Mutex::new(vec![0.0f64; n_cfg * n_days * NC]);
    {
        let mut dd = daily.lock().unwrap();
        for c in 0..n_cfg {
            for di in 0..n_days {
                dd[(c * n_days + di) * NC + 11] = f64::INFINITY;
            }
        }
    }
    let events = Mutex::new(vec![0.0f64; n_cfg * n_events.max(1)]);
    let symday = Mutex::new(Vec::<[f64; NSD]>::new());
    let errors = Mutex::new(Vec::<String>::new());
    let nbars = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Ordering::SeqCst);
                    if k >= syms.len() {
                        break;
                    }
                    let s = &syms[k];
                    let res = (|| -> Result<()> {
                        let b = at_dcx::read_bars(Path::new(s["k5"].as_str().context("k5")?), 300_000, 1)?;
                        if b.len() < 600 {
                            return Ok(());
                        }
                        let ti = s["tier_row"].as_u64().context("tier_row")? as usize;
                        let mut x = SymExtra { tick: s["tick"].as_f64().unwrap_or(0.0), tier_row: tiers[ti * n_days..(ti + 1) * n_days].to_vec(),
                                               funding: at_dcx::read_funding(Path::new(s["funding"].as_str().unwrap_or("")))?, mu: pairs3(&s["mu"]),
                                               vr: pairs2(&s["vr"]), gate_t0: s["gate_t0"].as_i64().unwrap_or(0), ..Default::default() };
                        if let Some(gp) = s["gate"].as_str() {
                            x.gate = std::fs::read(gp)?;
                        }
                        if let Some(w) = s["windows"].as_array() {
                            x.windows = w.iter().map(|r| (r[0].as_i64().unwrap_or(0), r[1].as_i64().unwrap_or(0), r[2].as_u64().unwrap_or(0) as usize)).collect();
                        }
                        let pre = precompute(&b, &x, &g, &hcs);
                        if !pre.active.iter().any(|a| *a) {
                            return Ok(());
                        }
                        nbars.fetch_add(pre.active.iter().filter(|a| **a).count(), Ordering::Relaxed);
                        // configs in chunks so a symbol's per-config day rows stay small
                        for c0 in (0..n_cfg).step_by(chunk) {
                            let c1 = (c0 + chunk).min(n_cfg);
                            let mut o = run_symbol(&b, &x, &pre, &cfgs[c0..c1], &g, k);
                            for e in o.events.iter_mut() {
                                e.0 += c0;
                            }
                            {
                                let mut dd = daily.lock().unwrap();
                                for (cj, rows) in o.days.iter().enumerate() {
                                    let ci = cj + c0;
                                    for (day, a) in rows {
                                        if *day < 0 || *day as usize >= n_days {
                                            continue;
                                        }
                                        let base = (ci * n_days + *day as usize) * NC;
                                        for c in 0..NC {
                                            if c == 11 {
                                                dd[base + c] = dd[base + c].min(a[c]);
                                            } else {
                                                dd[base + c] += a[c];
                                            }
                                        }
                                    }
                                }
                            }
                            if n_events > 0 {
                                let mut ev = events.lock().unwrap();
                                for (ci, id, v) in &o.events {
                                    if *id < n_events {
                                        ev[ci * n_events + id] += v;
                                    }
                                }
                            }
                            if !o.symday.is_empty() {
                                symday.lock().unwrap().extend(o.symday);
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = res {
                        errors.lock().unwrap().push(format!("{}: {e:#}", s["sym"]));
                    }
                    if k % 50 == 0 {
                        eprintln!("[{:.0}s] {k}/{} {}", t0.elapsed().as_secs_f64(), syms.len(), s["sym"]);
                    }
                }
            });
        }
    });
    let dd = daily.into_inner().unwrap();
    write_f64(&stem.with_extension("daily.bin"), &dd)?;
    if n_events > 0 {
        write_f64(&stem.with_extension("events.bin"), &events.into_inner().unwrap())?;
    }
    let sd = symday.into_inner().unwrap();
    let flat: Vec<f64> = sd.iter().flat_map(|r| r.iter().copied()).collect();
    write_f64(&stem.with_extension("symday.bin"), &flat)?;
    let errs = errors.into_inner().unwrap();
    let hdr = json!({"n_cfg": n_cfg, "n_days": n_days, "nc": NC, "cols": COLS, "sd_cols": SD_COLS, "n_symday": sd.len(), "n_events": n_events,
                     "active_bars": nbars.load(Ordering::Relaxed), "secs": t0.elapsed().as_secs_f64(), "errors": errs});
    std::fs::write(stem.with_extension("json"), serde_json::to_string_pretty(&hdr)?)?;
    eprintln!("done in {:.0}s, {} errors", t0.elapsed().as_secs_f64(), errs.len());
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse();
    match a.cmd {
        Cmd::Run { manifest } => {
            let m: Value = serde_json::from_str(&std::fs::read_to_string(&manifest)?)?;
            run(&m)
        }
    }
}
