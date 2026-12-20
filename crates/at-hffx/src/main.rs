//! `atx-hffx run --manifest M.json` (research only: no network, no orders).
//!
//! Manifest: {"out": stem, "threads": k, "items": [{"id", "name", "tf", "bar_ms", "start_ms", "thr_hc",
//!   "legs": [{"path", "funding" | null, "tick", "cost": {taker, maker, slip, hs_a, hs_b, q_usd, min_turn, swap_abs}}] (2 legs =
//!   log-ratio pair A / B), "dump": bool, "f1p1": [w...], "fade": [m...], "f1": {"bands": [[w, lo, hi]...], "k": [..]},
//!   "sgrid": {"n", "c", "win"}, "sess": [{"code", "tz", "minute", "wd", "L": [..], "n": [..], "c": [..], "placebo"}],
//!   "gfix": {"alpha", "n", "L", "t0", "t1"}}]}
//! Outputs: stem.trades.bin (f64 rows, columns in stem.json), stem.f1p1.bin (f64 rows: item, w, ts, H, rho_trailing,
//! rho_fwd, vr4_fwd, tier), stem_<id>.dump.bin (f64 rows: ts, o, h, l, c, fill, cost, maker, thr, tier), stem.json.
//! Clock check: `atx-hffx clock --tz NY --minute 570 --wd 31 --t0 MS --t1 MS` prints the session starts (JSON).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use at_dcx::CostCfg;
use at_hffx::clock::{Tz, session_starts};
use at_hffx::eng::{self, Ind, SessSpec, Trade, TRADE_COLS};
use at_hffx::ind::rolling_dfa;
use at_hffx::ser::{LegSpec, Ser, load_leg, pair};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(about = "HFFX kernels (research only)")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Run {
        #[arg(long)]
        manifest: PathBuf,
    },
    Clock {
        #[arg(long)]
        tz: String,
        #[arg(long)]
        minute: i64,
        #[arg(long, default_value_t = 127)]
        wd: u8,
        #[arg(long)]
        t0: i64,
        #[arg(long)]
        t1: i64,
    },
}

fn cost_cfg(c: &Value) -> CostCfg {
    let d = CostCfg::default();
    let f = |k: &str, v: f64| c.get(k).and_then(|x| x.as_f64()).unwrap_or(v);
    CostCfg { taker: f("taker", d.taker), maker: f("maker", d.maker), slip: f("slip", d.slip), hs_a: f("hs_a", d.hs_a), hs_b: f("hs_b", d.hs_b),
              q_usd: f("q_usd", d.q_usd), min_turn: f("min_turn", d.min_turn), swap_abs: c.get("swap_abs").and_then(|x| x.as_bool()).unwrap_or(false) }
}

fn load_item(it: &Value) -> Result<Ser> {
    let bar_ms = it["bar_ms"].as_i64().context("bar_ms")?;
    let thr_hc = it["thr_hc"].as_bool().unwrap_or(false);
    let legs = it["legs"].as_array().context("legs")?;
    let mut ss = Vec::new();
    for lg in legs {
        let p = PathBuf::from(lg["path"].as_str().context("path")?);
        let fp = lg["funding"].as_str().map(PathBuf::from).filter(|p| p.exists());
        let sp = LegSpec { path: &p, funding: fp.as_deref(), tick: lg["tick"].as_f64().unwrap_or(1e-8), cc: cost_cfg(&lg["cost"]),
                           thr_hc: lg["thr_hc"].as_bool().unwrap_or(thr_hc), bar_ms };
        let mut s = load_leg(&sp)?;
        // tier codes above the class's max (e.g. a T4 day of a T2/T3 alt) are ineligible for entries
        let mx = lg["max_tier"].as_u64().unwrap_or(255) as u8;
        for t in s.tier.iter_mut() {
            if *t > mx {
                *t = 0;
            }
        }
        ss.push(s);
    }
    match ss.len() {
        1 => Ok(ss.pop().unwrap()),
        2 => Ok(pair(&ss[0], &ss[1])),
        k => bail!("{k} legs"),
    }
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect()).unwrap_or_default()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default()
}

fn write_rows(path: &Path, rows: &[f64]) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    for x in rows {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

struct Acc {
    trades: Vec<f64>,
    f1p1: Vec<f64>,
    errors: Vec<String>,
    bars: Vec<Value>,
}

fn run_item(it: &Value, stem: &str, acc: &Mutex<Acc>) -> Result<()> {
    let id = it["id"].as_u64().context("id")? as u32;
    let s = load_item(it)?;
    let start_ms = it["start_ms"].as_i64().unwrap_or(0);
    let n = s.len();
    acc.lock().unwrap().bars.push(json!({"id": id, "n": n, "first": s.ts.first(), "last": s.ts.last()}));
    if n < 50 {
        return Ok(());
    }
    if it["dump"].as_bool().unwrap_or(false) {
        let mut rows = Vec::with_capacity(n * 10);
        for i in 0..n {
            rows.extend_from_slice(&[s.ts[i] as f64, s.o[i], s.h[i], s.l[i], s.c[i], s.fill[i], s.cost[i], s.maker[i], s.thr[i], s.tier[i] as f64]);
        }
        write_rows(Path::new(&format!("{stem}_{id}.dump.bin")), &rows)?;
    }
    let ind = Ind::new(&s);
    let x = s.x();
    let mut trades: Vec<Trade> = Vec::new();
    let mut f1p1 = Vec::new();
    let mut hcache: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut hurst = |w: usize| -> Vec<f64> {
        if let Some((_, h)) = hcache.iter().find(|(k, _)| *k == w) {
            return h.clone();
        }
        let h = rolling_dfa(&x, w);
        hcache.push((w, h.clone()));
        h
    };
    for w in usizes(&it["f1p1"]) {
        let h = hurst(w);
        for r in eng::f1_origins(&s, &h, w, start_ms) {
            f1p1.extend_from_slice(&[id as f64, w as f64, r[0], r[1], r[2], r[3], r[4], r[5]]);
        }
    }
    for (mi, m) in f64s(&it["fade"]).into_iter().enumerate() {
        for g in eng::GATES {
            for mut t in eng::fade(&s, m, g, &ind, start_ms) {
                t.job = eng::job::FADE;
                t.var = mi as u32 * 10 + g;
                trades.push(t);
            }
        }
    }
    if let Some(f1) = it.get("f1").filter(|v| v.is_object()) {
        let ks = f64s(&f1["k"]);
        for (wi, b) in f1["bands"].as_array().cloned().unwrap_or_default().iter().enumerate() {
            let bb = f64s(b);
            if bb.len() != 3 {
                continue;
            }
            let w = bb[0] as usize;
            let h = hurst(w);
            for (ki, &k) in ks.iter().enumerate() {
                for g in eng::GATES {
                    for mut t in eng::f1_rules(&s, &h, bb[1], bb[2], w, k, g, &ind, start_ms) {
                        t.job = eng::job::F1;
                        t.var = wi as u32 * 100 + ki as u32 * 10 + g;
                        trades.push(t);
                    }
                }
            }
        }
    }
    if let Some(sg) = it.get("sgrid").filter(|v| v.is_object()) {
        trades.extend(eng::smart_grid(&s, sg["n"].as_u64().unwrap_or(2) as usize, sg["c"].as_f64().unwrap_or(1.0),
                                      sg["win"].as_u64().unwrap_or(60) as usize, &ind, start_ms));
    }
    for sp in it["sess"].as_array().cloned().unwrap_or_default() {
        let spec = SessSpec { code: sp["code"].as_u64().unwrap_or(0) as u32, tz: Tz::parse(sp["tz"].as_str().unwrap_or("UTC")).context("tz")?,
                              minute: sp["minute"].as_i64().unwrap_or(0), wd: sp["wd"].as_u64().unwrap_or(127) as u8,
                              l_min: f64s(&sp["L"]).iter().map(|v| *v as i64).collect(), n: usizes(&sp["n"]), c: f64s(&sp["c"]),
                              placebo: sp["placebo"].as_bool().unwrap_or(true) };
        trades.extend(eng::session_grid(&s, &ind, &spec, start_ms, 0x4846_4658 ^ id as u64));
    }
    if let Some(g) = it.get("gfix").filter(|v| v.is_object()) {
        trades.extend(eng::grid_fixed(&s, g["alpha"].as_f64().unwrap_or(0.007), g["n"].as_u64().unwrap_or(2) as usize,
                                      g["L"].as_i64().unwrap_or(55), g["t0"].as_i64().unwrap_or(0), g["t1"].as_i64().unwrap_or(i64::MAX)));
    }
    let mut a = acc.lock().unwrap();
    for mut t in trades {
        t.item = id;
        a.trades.extend_from_slice(&t.row());
    }
    a.f1p1.extend(f1p1);
    Ok(())
}

fn run(m: &Value) -> Result<()> {
    let stem = m["out"].as_str().context("out")?.to_string();
    let items = m["items"].as_array().context("items")?.clone();
    let threads = m["threads"].as_u64().unwrap_or(1).clamp(1, 2) as usize;
    let acc = Mutex::new(Acc { trades: Vec::new(), f1p1: Vec::new(), errors: Vec::new(), bars: Vec::new() });
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= items.len() {
                    break;
                }
                if let Err(e) = run_item(&items[k], &stem, &acc) {
                    acc.lock().unwrap().errors.push(format!("{}: {e:#}", items[k]["name"]));
                }
            });
        }
    });
    let a = acc.into_inner().unwrap();
    write_rows(Path::new(&format!("{stem}.trades.bin")), &a.trades)?;
    write_rows(Path::new(&format!("{stem}.f1p1.bin")), &a.f1p1)?;
    let hdr = json!({"trade_cols": TRADE_COLS, "n_trades": a.trades.len() / TRADE_COLS.len(),
                     "f1p1_cols": ["item", "w", "ts", "H", "rho_tr", "rho_f", "vr_f", "tier"], "n_f1p1": a.f1p1.len() / 8,
                     "errors": a.errors, "bars": a.bars, "dump_cols": ["ts", "o", "h", "l", "c", "fill", "cost", "maker", "thr", "tier"]});
    std::fs::write(format!("{stem}.json"), serde_json::to_string(&hdr)?)?;
    println!("{stem}: {} trades, {} f1p1 rows, {} errors", a.trades.len() / TRADE_COLS.len(), a.f1p1.len() / 8, a.errors.len());
    Ok(())
}

fn main() -> Result<()> {
    match Args::parse().cmd {
        Cmd::Run { manifest } => {
            let m: Value = serde_json::from_str(&std::fs::read_to_string(&manifest).with_context(|| manifest.display().to_string())?)?;
            run(&m)
        }
        Cmd::Clock { tz, minute, wd, t0, t1 } => {
            let z = Tz::parse(&tz).context("tz")?;
            println!("{}", serde_json::to_string(&session_starts(z, minute, wd, t0, t1))?);
            Ok(())
        }
    }
}
