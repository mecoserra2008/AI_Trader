//! `atx-voltf grid|brk|spec --manifest M.json`: VOLTF replays (research only: no network, no orders). See the crate doc.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use at_voltf::{Acc, Arrays, Bars, Costs, Fund, MODES, PathBars, STATS, Trade, WalkCfg, all_signals, brk_trade, path_index, rule_defs, walk, write_f64};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(about = "VOLTF rule-zoo / breakout / spec replays with vol-forecast gates (research only)")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 105-rule grid x gate modes, aggregated by (group, rule, mode, entry day)
    Grid { #[arg(long)] manifest: PathBuf },
    /// long-gamma breakout bracket BRK(k, h) x gate modes
    Brk { #[arg(long)] manifest: PathBuf },
    /// spec A / spec B sleeves x gate modes: trade lists (CSV)
    Spec { #[arg(long)] manifest: PathBuf },
}

fn read_manifest(p: &PathBuf) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(p).with_context(|| p.display().to_string())?)?)
}

fn num(m: &Value, k: &str) -> Result<f64> {
    m[k].as_f64().with_context(|| format!("manifest.{k}"))
}

fn path_of<'a>(a: &'a Arrays) -> Result<PathBars<'a>> {
    Ok(PathBars { ts: a.iv("path_ts")?, o: a.fv("path_o")?, h: a.fv("path_h")?, l: a.fv("path_l")?, c: a.fv("path_c")?, bar_ms: a.meta["path_bar_ms"].as_i64().context("path_bar_ms")? })
}

fn fund_of(a: &Arrays) -> Result<Fund<'_>> {
    Ok(Fund { ts: a.iv("fund_ts")?, cum: a.fv("fund_cum")? })
}

fn write_out(stem: &str, acc: &Acc, hdr: Value) -> Result<()> {
    let stem = PathBuf::from(stem);
    write_f64(&stem.with_extension("bin"), &acc.stats)?;
    write_f64(&PathBuf::from(format!("{}_hold.bin", stem.display())), &acc.hold)?;
    std::fs::write(stem.with_extension("json"), serde_json::to_vec_pretty(&hdr)?)?;
    Ok(())
}

fn grid(m: &Value) -> Result<()> {
    let t0 = std::time::Instant::now();
    let defs = rule_defs();
    let modes: Vec<usize> = m["modes"].as_array().context("modes")?.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
    let n_groups = m["n_groups"].as_u64().context("n_groups")? as usize;
    let mut acc = Acc::new(n_groups, defs.len(), modes.len(), m["n_days"].as_u64().context("n_days")? as usize, num(m, "day0_ms")? as i64, num(m, "cut_ms")? as i64);
    acc.by_exit = m["attr"].as_str() == Some("exit");
    let th_med = num(m, "theta_med")?;
    let stop_k = num(m, "stop_k")?;
    let gap_aware = m["gap_aware"].as_bool().unwrap_or(true);
    let costs = Costs::peg();
    let mut per_sym = Vec::new();
    for s in m["symbols"].as_array().context("symbols")? {
        let stem = PathBuf::from(s["stem"].as_str().context("stem")?);
        let g = s["group"].as_u64().context("group")? as usize;
        let a = Arrays::read(&stem)?;
        let (cms, cl, hi, lo, sg, p) = (a.iv("close_ms")?, a.fv("close")?, a.fv("high")?, a.fv("low")?, a.fv("sigma")?, a.fv("p")?);
        let x: Vec<f64> = cl.iter().map(|v| v.ln()).collect();
        let lh: Vec<f64> = hi.iter().map(|v| v.ln()).collect();
        let ll: Vec<f64> = lo.iter().map(|v| v.ln()).collect();
        let sigs = all_signals(&x, &lh, &ll, sg);
        let path = path_of(&a)?;
        let fund = fund_of(&a)?;
        let idx = path_index(cms, path.ts);
        let b = Bars { close_ms: cms, close: cl, sigma: sg, p };
        let mut n_tr = 0usize;
        let mut buf: Vec<Trade> = Vec::new();
        for (r, d) in defs.iter().enumerate() {
            for (mi, &mode) in modes.iter().enumerate() {
                buf.clear();
                let cfg = WalkCfg { theta: d.theta, exit_thr: 0.0, stop_k, gap_aware, mode, theta_med: th_med };
                walk(&sigs[r], &b, &path, &idx, &fund, &costs, &cfg, &mut buf);
                for tr in &buf {
                    acc.add(g, r, mi, tr, th_med);
                }
                n_tr += buf.len();
            }
        }
        per_sym.push(json!({"symbol": s["symbol"], "group": g, "bars": cms.len(), "path": path.ts.len(), "trades": n_tr}));
        eprintln!("{} bars={} trades={} t={:.1}s", s["symbol"], cms.len(), n_tr, t0.elapsed().as_secs_f64());
    }
    let hdr = json!({"kind": "grid", "n_groups": n_groups, "n_cfg": defs.len(), "n_modes": modes.len(), "n_days": acc.n_days,
        "n_stats": STATS.len(), "stats": STATS, "modes": modes.iter().map(|&i| MODES[i]).collect::<Vec<_>>(), "day0_ms": acc.day0_ms,
        "cut_ms": acc.cut_ms, "rules": defs.iter().map(|d| json!({"name": d.name, "family": d.family, "form": d.form, "n1": d.n1, "n2": d.n2, "theta": d.theta})).collect::<Vec<_>>(),
        "hold_bins": at_voltf::HOLD_BINS, "symbols": per_sym, "theta_med": th_med, "stop_k": stop_k, "gap_aware": gap_aware, "attr": if acc.by_exit { "exit" } else { "entry" }, "secs": t0.elapsed().as_secs_f64()});
    write_out(m["out"].as_str().context("out")?, &acc, hdr)
}

fn brk(m: &Value) -> Result<()> {
    let t0 = std::time::Instant::now();
    let hs: Vec<String> = m["horizons"].as_array().context("horizons")?.iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let h_ms: Vec<i64> = m["h_ms"].as_array().context("h_ms")?.iter().filter_map(|v| v.as_i64()).collect();
    let th_med: Vec<f64> = m["theta_med"].as_array().context("theta_med")?.iter().filter_map(|v| v.as_f64()).collect();
    let ks: Vec<f64> = m["k"].as_array().context("k")?.iter().filter_map(|v| v.as_f64()).collect();
    let modes: Vec<usize> = m["modes"].as_array().context("modes")?.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
    let n_groups = m["n_groups"].as_u64().context("n_groups")? as usize;
    let n_cfg = hs.len() * ks.len();
    let mut acc = Acc::new(n_groups, n_cfg, modes.len(), m["n_days"].as_u64().context("n_days")? as usize, num(m, "day0_ms")? as i64, num(m, "cut_ms")? as i64);
    let costs = Costs::taker();
    let mut per_sym = Vec::new();
    for s in m["symbols"].as_array().context("symbols")? {
        let a = Arrays::read(&PathBuf::from(s["stem"].as_str().context("stem")?))?;
        let g = s["group"].as_u64().context("group")? as usize;
        let path = path_of(&a)?;
        let fund = fund_of(&a)?;
        let mut n_tr = 0usize;
        for (hi, h) in hs.iter().enumerate() {
            let (oms, oc, osg, op) = (a.iv(&format!("o{h}_ms"))?, a.fv(&format!("o{h}_c"))?, a.fv(&format!("o{h}_sig"))?, a.fv(&format!("o{h}_p"))?);
            for (ki, &kk) in ks.iter().enumerate() {
                let cfg = hi * ks.len() + ki;
                for t in 0..oms.len() {
                    let Some(mut tr) = brk_trade(oms[t], h_ms[hi], oc[t], osg[t], kk, &path, &fund, &costs) else { continue };
                    tr.p_entry = op[t];
                    for (mi, &mode) in modes.iter().enumerate() {
                        if at_voltf::gate_ok(mode, op[t], th_med[hi]) {
                            acc.add(g, cfg, mi, &tr, th_med[hi]);
                            n_tr += 1;
                        }
                    }
                }
            }
        }
        per_sym.push(json!({"symbol": s["symbol"], "group": g, "trades": n_tr}));
        eprintln!("{} brk trades={} t={:.1}s", s["symbol"], n_tr, t0.elapsed().as_secs_f64());
    }
    let cfgs: Vec<Value> = hs.iter().flat_map(|h| ks.iter().map(move |k| json!({"name": format!("BRK_k{k}_{h}"), "h": h, "k": k}))).collect();
    let hdr = json!({"kind": "brk", "n_groups": n_groups, "n_cfg": n_cfg, "n_modes": modes.len(), "n_days": acc.n_days, "n_stats": STATS.len(),
        "stats": STATS, "modes": modes.iter().map(|&i| MODES[i]).collect::<Vec<_>>(), "day0_ms": acc.day0_ms, "cut_ms": acc.cut_ms, "cfgs": cfgs,
        "hold_bins": at_voltf::HOLD_BINS, "symbols": per_sym, "theta_med": th_med, "secs": t0.elapsed().as_secs_f64()});
    write_out(m["out"].as_str().context("out")?, &acc, hdr)
}

fn spec(m: &Value) -> Result<()> {
    let modes: Vec<usize> = m["modes"].as_array().context("modes")?.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
    let signals: Vec<String> = m["signals"].as_array().context("signals")?.iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let (theta, stop_k, th_med) = (num(m, "theta")?, num(m, "stop_k")?, num(m, "theta_med")?);
    let gap_aware = m["gap_aware"].as_bool().unwrap_or(false);
    let costs = Costs::peg();
    let out_path = PathBuf::from(m["out"].as_str().context("out")?);
    let mut w = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
    writeln!(w, "symbol,signal,mode,side,entry_ms,exit_ms,entry,stop,exit,why,p_entry,sigma_e,r,vsr")?;
    for s in m["symbols"].as_array().context("symbols")? {
        let a = Arrays::read(&PathBuf::from(s["stem"].as_str().context("stem")?))?;
        let sym = s["symbol"].as_str().unwrap_or("?");
        let (cms, cl, sg, p) = (a.iv("close_ms")?, a.fv("close")?, a.fv("sigma")?, a.fv("p")?);
        let path = path_of(&a)?;
        let fund = fund_of(&a)?;
        let idx = path_index(cms, path.ts);
        let b = Bars { close_ms: cms, close: cl, sigma: sg, p };
        for sig in &signals {
            let z = a.fv(&format!("z_{sig}"))?;
            for &mode in &modes {
                let mut buf = Vec::new();
                walk(z, &b, &path, &idx, &fund, &costs, &WalkCfg { theta, exit_thr: 0.0, stop_k, gap_aware, mode, theta_med: th_med }, &mut buf);
                for t in &buf {
                    writeln!(w, "{sym},{sig},{},{},{},{},{},{},{},{},{},{},{},{}", MODES[mode], t.side, t.entry_ms, t.exit_ms, t.entry, t.stop, t.exit, t.why, t.p_entry, t.sigma_e, t.r, t.vsr)?;
                }
            }
        }
        eprintln!("{sym} spec done");
    }
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse();
    match &a.cmd {
        Cmd::Grid { manifest } => grid(&read_manifest(manifest)?),
        Cmd::Brk { manifest } => brk(&read_manifest(manifest)?),
        Cmd::Spec { manifest } => spec(&read_manifest(manifest)?),
    }
}
