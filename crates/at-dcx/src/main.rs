//! `atx-dcx run --manifest M.json`: replay the DCX engine grid over every symbol of one timeframe (research only).
//!
//! Manifest: {"tf", "src", ["cost": {taker, maker, slip, hs_a, hs_b, q_usd, min_turn, swap_abs}],"start_ms", "cutoff_ms", "day0_ms", "n_days", "n_weeks", "threads", "tiers": path (u8, n_sym x n_days),
//!            "symbols": [{"sym", "path", "funding", "tick"}], "engines": [{"kl", "hmult", "cusum_h", "legs", "detect", "null",
//!            "books": [{"id", "kind": "I"|"II"|"GPS", "agree", "half", "tp_q", "lim_q", "stop_mult", "emit"}]}], "out": stem}
//! Outputs (stem.*): daily.bin f64 [n_books, 6 tiers, 2 segments, n_days, NS] (trades booked on the exit day, segment by
//! entry), trades.bin f64 rows (emit books; columns in json), legs.bin f64 [n_leg_engines, 6, 3 buckets, 2, n_weeks, NL],
//! hist.bin f64 [n_leg_engines, 6, 3, 2, 60] (omega/delta_eff in 0.1 bins), hlegs.bin i64 rows, json summary.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use at_dcx::*;
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(about = "DCX engine replay (research only)")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Run { #[arg(long)] manifest: PathBuf },
}

const NS: usize = 18;
const DAILY_COLS: [&str; NS] = ["n", "sR", "sR2", "sR3", "sR4", "nwin", "sRwin", "sRloss", "sgrossR", "scostR", "sfundR", "sR2x", "shold",
                                "snet", "sgross", "smaeR", "smfeR", "nstop"];
const NL: usize = 16;
const LEG_COLS: [&str; NL] = ["n", "srho", "srho2", "npb", "sd", "sd2", "sdc", "sdc2", "spbm", "spbn", "spbcf", "sk", "samp", "sdur", "sdn", "sdn2"];
const HCOLS: [&str; 13] = ["engine", "sym", "tier", "seg", "theta", "rho", "dir", "lag_dc", "lag_cu", "wrong_dc", "wrong_cu", "leg_bars", "cu_before_dc"];

struct EngSpec {
    cfg: EngineCfg,
    legs: Option<usize>,
    detect: bool,
    null: bool,
    books: Vec<BookSpec>,
}

struct Acc {
    daily: Vec<f64>,
    legs: Vec<f64>,
    hist: Vec<f64>,
    cooc: Vec<[usize; 3]>,
    trades: std::io::BufWriter<std::fs::File>,
    hlegs: std::io::BufWriter<std::fs::File>,
    n_trades: Vec<usize>,
    bars: Vec<(String, usize)>,
    errors: Vec<String>,
}

fn parse_book(v: &Value) -> Result<BookSpec> {
    let kind = match v["kind"].as_str().context("kind")? {
        "I" => Kind::TypeI,
        "II" => Kind::TypeII,
        "GPS" => Kind::Gps,
        k => bail!("unknown kind {k}"),
    };
    Ok(BookSpec {
        id: v["id"].as_u64().context("id")? as usize, kind, agree: v["agree"].as_bool().unwrap_or(false), half: v["half"].as_bool().unwrap_or(false),
        tp_q: v["tp_q"].as_f64().unwrap_or(0.0), lim_q: v["lim_q"].as_f64().unwrap_or(0.5), stop_mult: v["stop_mult"].as_f64().unwrap_or(1.0),
        emit: v["emit"].as_bool().unwrap_or(false),
    })
}

fn run(m: &Value) -> Result<()> {
    let t0 = std::time::Instant::now();
    let (src_ms, factor) = check_manifest_tf(m["src"].as_str().context("src")?, m["tf"].as_str().context("tf")?)?;
    let bar_ms = src_ms * factor as i64;
    let start_ms = m["start_ms"].as_i64().context("start_ms")?;
    let cutoff_ms = m["cutoff_ms"].as_i64().context("cutoff_ms")?;
    let day0 = m["day0_ms"].as_i64().context("day0_ms")?;
    let n_days = m["n_days"].as_u64().context("n_days")? as usize;
    let n_weeks = m["n_weeks"].as_u64().context("n_weeks")? as usize;
    let threads = m["threads"].as_u64().unwrap_or(2).max(1) as usize;
    // optional "cost": {taker, maker, slip, hs_a, hs_b, q_usd, min_turn, swap_abs}; missing keys keep the DCX defaults
    let mut cost_cfg = CostCfg::default();
    if let Some(c) = m.get("cost").filter(|c| c.is_object()) {
        let f = |k: &str, d: f64| c[k].as_f64().unwrap_or(d);
        cost_cfg = CostCfg { taker: f("taker", cost_cfg.taker), maker: f("maker", cost_cfg.maker), slip: f("slip", cost_cfg.slip),
                             hs_a: f("hs_a", cost_cfg.hs_a), hs_b: f("hs_b", cost_cfg.hs_b), q_usd: f("q_usd", cost_cfg.q_usd),
                             min_turn: f("min_turn", cost_cfg.min_turn), swap_abs: c["swap_abs"].as_bool().unwrap_or(false) };
    }
    let tiers = std::fs::read(m["tiers"].as_str().context("tiers")?)?;
    let syms = m["symbols"].as_array().context("symbols")?;
    if tiers.len() != syms.len() * n_days {
        bail!("tier matrix {} != {} x {}", tiers.len(), syms.len(), n_days);
    }
    let mut engines = Vec::new();
    let mut n_leg = 0;
    let mut n_books = 0;
    for e in m["engines"].as_array().context("engines")? {
        let books: Vec<BookSpec> = e["books"].as_array().map(|b| b.iter().map(parse_book).collect::<Result<Vec<_>>>()).transpose()?.unwrap_or_default();
        for b in &books {
            n_books = n_books.max(b.id + 1);
        }
        let legs = if e["legs"].as_bool().unwrap_or(false) {
            n_leg += 1;
            Some(n_leg - 1)
        } else {
            None
        };
        engines.push(EngSpec {
            cfg: EngineCfg::page(e["kl"].as_f64().context("kl")?, e["hmult"].as_f64().context("hmult")?, e["cusum_h"].as_f64().context("cusum_h")?),
            legs, detect: e["detect"].as_bool().unwrap_or(false), null: e["null"].as_bool().unwrap_or(false), books,
        });
    }
    let out = PathBuf::from(m["out"].as_str().context("out")?);
    let ext = |e: &str| PathBuf::from(format!("{}.{e}", out.display()));
    let acc = Mutex::new(Acc {
        daily: vec![0.0; n_books * N_TIERS * 2 * n_days * NS],
        legs: vec![0.0; n_leg * N_TIERS * 3 * 2 * n_weeks * NL],
        hist: vec![0.0; n_leg * N_TIERS * 3 * 2 * HIST_BINS],
        cooc: vec![[0; 3]; engines.len() * N_TIERS],
        trades: std::io::BufWriter::new(std::fs::File::create(ext("trades.bin"))?),
        hlegs: std::io::BufWriter::new(std::fs::File::create(ext("hlegs.bin"))?),
        n_trades: vec![0; n_books],
        bars: Vec::new(),
        errors: Vec::new(),
    });
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let si = next.fetch_add(1, Ordering::SeqCst);
                if si >= syms.len() {
                    break;
                }
                let r = (|| -> Result<()> {
                    let sv = &syms[si];
                    let name = sv["sym"].as_str().context("sym")?.to_string();
                    let bars = read_bars(&PathBuf::from(sv["path"].as_str().context("path")?), src_ms, factor)?;
                    let fund = read_funding(&PathBuf::from(sv["funding"].as_str().unwrap_or("")))?;
                    let n = bars.len();
                    if n < 200 {
                        acc.lock().unwrap().bars.push((name, n));
                        return Ok(());
                    }
                    let row = &tiers[si * n_days..(si + 1) * n_days];
                    let s = Series::with_costs(bars, fund, sv["tick"].as_f64().unwrap_or(1e-8), bar_ms, start_ms, |dms| {
                        let d = (dms - day0).div_euclid(DAY_MS);
                        if d < 0 || d as usize >= n_days { 0 } else { row[d as usize] }
                    }, &cost_cfg);
                    for (ei, e) in engines.iter().enumerate() {
                        let seed = if e.null { Some((si as u64 + 1) * 1_000_003 + ei as u64) } else { None };
                        let p = run_pass(&s, &e.cfg, &e.books, e.legs.is_some() && !e.null, e.detect && !e.null, seed);
                        let hrows = if e.detect && !e.null { detection_rows(&p) } else { Vec::new() };
                        let co = e.detect && !e.null;
                        let mut a = acc.lock().unwrap();
                        for t in &p.trades {
                            if t.tier == 0 {
                                continue;
                            }
                            let ti = (t.tier - 1) as usize;
                            let seg = (t.entry_ts >= cutoff_ms) as usize;
                            let day = ((t.exit_ts - day0).div_euclid(DAY_MS)).clamp(0, n_days as i64 - 1) as usize;
                            let base = ((((t.book * N_TIERS) + ti) * 2 + seg) * n_days + day) * NS;
                            let r = t.net / t.dl;
                            let r2x = (t.gross - 2.0 * (t.cost_e + t.cost_x) - t.funding) / t.dl;
                            let v = [1.0, r, r * r, r * r * r, r * r * r * r, (r > 0.0) as u8 as f64, if r > 0.0 { r } else { 0.0 },
                                     if r <= 0.0 { r } else { 0.0 }, t.gross / t.dl, (t.cost_e + t.cost_x) / t.dl, t.funding / t.dl, r2x,
                                     t.hold as f64, t.net, t.gross, t.mae / t.dl, t.mfe / t.dl, (t.reason == reason::STOP) as u8 as f64];
                            for (k, x) in v.iter().enumerate() {
                                a.daily[base + k] += x;
                            }
                            a.n_trades[t.book] += 1;
                            if t.emit {
                                for x in t.row(si, ei) {
                                    a.trades.write_all(&x.to_le_bytes()).ok();
                                }
                            }
                        }
                        if let Some(li) = e.legs {
                            for (tier, ts, sc) in &p.legs {
                                let ti = (*tier - 1) as usize;
                                let seg = (*ts >= cutoff_ms) as usize;
                                let wk = ((ts - day0).div_euclid(7 * DAY_MS)).clamp(0, n_weeks as i64 - 1) as usize;
                                let base = (((((li * N_TIERS) + ti) * 3 + sc.bucket) * 2 + seg) * n_weeks + wk) * NL;
                                let mut v = [0.0; NL];
                                v[0] = 1.0;
                                v[1] = sc.rho;
                                v[2] = sc.rho * sc.rho;
                                if sc.k > 0 {
                                    let k = sc.k as f64;
                                    let d = (sc.pb_null - sc.pb_model) / k;
                                    let dc = (sc.pb_cf - sc.pb_model) / k;
                                    let dn = (sc.pb_null - sc.pb_cf) / k;
                                    v[3] = 1.0;
                                    v[4] = d;
                                    v[5] = d * d;
                                    v[6] = dc;
                                    v[7] = dc * dc;
                                    v[8] = sc.pb_model;
                                    v[9] = sc.pb_null;
                                    v[10] = sc.pb_cf;
                                    v[11] = k;
                                    v[14] = dn;
                                    v[15] = dn * dn;
                                }
                                v[12] = sc.amp_ratio;
                                v[13] = sc.dur as f64;
                                for (k, x) in v.iter().enumerate() {
                                    a.legs[base + k] += x;
                                }
                                let hb = ((sc.rho / 0.1).floor().max(0.0) as usize).min(HIST_BINS - 1);
                                let hbase = ((((li * N_TIERS) + ti) * 3 + sc.bucket) * 2 + seg) * HIST_BINS;
                                a.hist[hbase + hb] += 1.0;
                            }
                        }
                        for r in &hrows {
                            let (th, rho) = (r[0] as usize, r[1] as usize);
                            let tier = s.tier[rho.min(n - 1)];
                            if tier == 0 || s.bars.ts[th] < start_ms {
                                continue;
                            }
                            let seg = (s.bars.ts[th] >= cutoff_ms) as i64;
                            let mut row = vec![ei as i64, si as i64, tier as i64, seg];
                            row.extend_from_slice(r);
                            for x in row {
                                a.hlegs.write_all(&x.to_le_bytes()).ok();
                            }
                        }
                        if co {
                            let mut per = [[0usize; 3]; N_TIERS];
                            let single = PassOut { lconf: Vec::new(), ..Default::default() };
                            let _ = single;
                            for tier in 1..=N_TIERS as u8 {
                                let sub = PassOut { lconf: p.lconf.iter().filter(|(t, _)| s.tier[*t] == tier).cloned().collect(),
                                                    alarms: p.alarms.clone(), ..Default::default() };
                                if sub.lconf.is_empty() {
                                    continue;
                                }
                                let (a1, b1, c1) = cooccurrence(&sub, n, 25, n / 3 + 17);
                                per[(tier - 1) as usize] = [a1, b1, c1];
                            }
                            for (ti, v) in per.iter().enumerate() {
                                for (k, x) in v.iter().enumerate() {
                                    a.cooc[ei * N_TIERS + ti][k] += x;
                                }
                            }
                        }
                    }
                    acc.lock().unwrap().bars.push((name, n));
                    Ok(())
                })();
                if let Err(e) = r {
                    acc.lock().unwrap().errors.push(format!("{}: {e:#}", syms[si]["sym"].as_str().unwrap_or("?")));
                }
            });
        }
    });
    let mut a = acc.into_inner().unwrap();
    a.trades.flush()?;
    a.hlegs.flush()?;
    let dump = |v: &Vec<f64>, e: &str| -> Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(ext(e))?);
        for x in v {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()?;
        Ok(())
    };
    dump(&a.daily, "daily.bin")?;
    dump(&a.legs, "legs.bin")?;
    dump(&a.hist, "hist.bin")?;
    let hdr = json!({"tf": m["tf"], "n_books": n_books, "n_leg_engines": n_leg, "n_days": n_days, "n_weeks": n_weeks, "n_tiers": N_TIERS,
                     "daily_cols": DAILY_COLS, "leg_cols": LEG_COLS, "trade_cols": TRADE_COLS, "hleg_cols": HCOLS, "hist_bins": HIST_BINS,
                     "cooc": a.cooc, "n_trades": a.n_trades, "bars": a.bars, "errors": a.errors, "secs": t0.elapsed().as_secs_f64()});
    std::fs::write(ext("json"), serde_json::to_vec(&hdr)?)?;
    eprintln!("dcx {}: {} symbols, {} engines, {} books in {:.1}s ({} errors)", m["tf"], syms.len(), engines.len(), n_books,
              t0.elapsed().as_secs_f64(), a.errors.len());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.cmd {
        Cmd::Run { manifest } => run(&serde_json::from_slice(&std::fs::read(&manifest).with_context(|| manifest.display().to_string())?)?),
    }
}
