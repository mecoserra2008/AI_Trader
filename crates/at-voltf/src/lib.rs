//! VOLTF replay kernel (research only: no network, no orders).
//!
//! "Fit in Python, filter in Rust": Python fits the stage-1 volatility models and writes, per symbol, the rule-bar
//! arrays (close time, log-price inputs, per-bar risk sigma, the calibrated P(vol up) gate), the stop path (5 m or
//! 1 h OHLC) and the funding settlement index as raw little-endian arrays with a JSON header. This crate computes the
//! registered moving-average rule zoo (9 MA families x {PMA, SLP, BND} x {10, 30, 100} + 2 crossovers per family +
//! Donchian + TSMOM = 105 rules), walks every rule through the stop-aware trade layer under every gate mode, and
//! accumulates closed-trade statistics by (group, rule, mode, entry day). It also replays the long-gamma breakout
//! bracket (BRK) and the spec A/B sleeves (trade lists, for the parity test against `trend_spec.walk`).
//!
//! Conventions (block VOLTF, research/hypotheses_pending/VOLTF.yaml): entry = pegged limit at the decision close
//! (maker 2.0 bp + 1.3 bp), exits taker 5.5 bp + 2.0 bp, stop `stop_k` x sigma_bar from the entry on the path bars,
//! gap-aware unless `gap_aware = false` (WS16 parity), no re-entry after a stop until the signal is flat or flips.
//! R = (side (x - e) - c_in e - c_out x - funding e) / (|e - stop| + e budget), as `stress.r_net`.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path as FsPath;

use anyhow::{Context, Result, bail};

pub const FAMILIES: [&str; 9] = ["SMA", "EMA", "WMA", "HMA", "DEMA", "TEMA", "KAMA", "ZLEMA", "ALMA"];
pub const LOOKBACKS: [usize; 3] = [10, 30, 100];
pub const CROSSES: [(usize, usize); 2] = [(10, 30), (30, 100)];
pub const N_RULES: usize = FAMILIES.len() * 11 + 6;
pub const MODES: [&str; 6] = ["U", "G50", "A50", "Gmed", "Amed", "H50"];
pub const STATS: [&str; 10] = ["n", "sum_r", "sum_r2", "sum_vsr", "n_on50", "sum_r_on50", "n_onmed", "sum_r_onmed", "n_stop", "sum_hold_h"];
pub const HOLD_BINS: usize = 14;
const DAY_MS: i64 = 86_400_000;

// ====================================================================== moving averages (on log prices)
pub fn sma(x: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut s = 0.0;
    for i in 0..x.len() {
        s += x[i];
        if i >= n {
            s -= x[i - n];
        }
        if i + 1 >= n {
            out[i] = s / n as f64;
        }
    }
    out
}

fn ema_raw(x: &[f64], alpha: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut e = f64::NAN;
    for i in 0..x.len() {
        if !x[i].is_finite() {
            out[i] = e;
            continue;
        }
        e = if e.is_finite() { e + alpha * (x[i] - e) } else { x[i] };
        out[i] = e;
    }
    out
}

fn mask(mut v: Vec<f64>, warm: usize) -> Vec<f64> {
    let w = warm.min(v.len());
    for x in v.iter_mut().take(w) {
        *x = f64::NAN;
    }
    v
}

pub fn ema(x: &[f64], n: usize) -> Vec<f64> {
    mask(ema_raw(x, 2.0 / (n as f64 + 1.0)), 3 * n)
}

/// Weighted window MA with weights w (w[last] applies to the most recent value); NaN if any input in the window is NaN.
fn window_ma(x: &[f64], w: &[f64]) -> Vec<f64> {
    let n = w.len();
    let ws: f64 = w.iter().sum();
    let mut out = vec![f64::NAN; x.len()];
    if n == 0 || x.len() < n {
        return out;
    }
    for i in (n - 1)..x.len() {
        let mut s = 0.0;
        let mut ok = true;
        for (j, wj) in w.iter().enumerate() {
            let v = x[i + 1 - n + j];
            if !v.is_finite() {
                ok = false;
                break;
            }
            s += wj * v;
        }
        if ok {
            out[i] = s / ws;
        }
    }
    out
}

pub fn wma(x: &[f64], n: usize) -> Vec<f64> {
    let w: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    window_ma(x, &w)
}

pub fn hma(x: &[f64], n: usize) -> Vec<f64> {
    let half = (n / 2).max(1);
    let sq = ((n as f64).sqrt().round() as usize).max(1);
    let a = wma(x, half);
    let b = wma(x, n);
    let d: Vec<f64> = a.iter().zip(&b).map(|(p, q)| 2.0 * p - q).collect();
    wma(&d, sq)
}

pub fn dema(x: &[f64], n: usize) -> Vec<f64> {
    let al = 2.0 / (n as f64 + 1.0);
    let e1 = ema_raw(x, al);
    let e2 = ema_raw(&e1, al);
    mask(e1.iter().zip(&e2).map(|(a, b)| 2.0 * a - b).collect(), 3 * n)
}

pub fn tema(x: &[f64], n: usize) -> Vec<f64> {
    let al = 2.0 / (n as f64 + 1.0);
    let e1 = ema_raw(x, al);
    let e2 = ema_raw(&e1, al);
    let e3 = ema_raw(&e2, al);
    mask((0..x.len()).map(|i| 3.0 * e1[i] - 3.0 * e2[i] + e3[i]).collect(), 3 * n)
}

/// Kaufman adaptive MA: efficiency ratio over n, fast 2, slow 30.
pub fn kama(x: &[f64], n: usize) -> Vec<f64> {
    let (f, s) = (2.0 / 3.0, 2.0 / 31.0);
    let mut out = vec![f64::NAN; x.len()];
    if x.len() <= n {
        return out;
    }
    let mut k = x[n];
    for i in n..x.len() {
        let change = (x[i] - x[i - n]).abs();
        let vol: f64 = (i + 1 - n..=i).map(|j| (x[j] - x[j - 1]).abs()).sum();
        let er = if vol > 0.0 { change / vol } else { 0.0 };
        let sc = (er * (f - s) + s).powi(2);
        if i > n {
            k += sc * (x[i] - k);
        }
        out[i] = k;
    }
    mask(out, 2 * n)
}

pub fn zlema(x: &[f64], n: usize) -> Vec<f64> {
    let lag = (n - 1) / 2;
    let y: Vec<f64> = (0..x.len()).map(|i| if i >= lag { 2.0 * x[i] - x[i - lag] } else { f64::NAN }).collect();
    mask(ema_raw(&y, 2.0 / (n as f64 + 1.0)), 3 * n)
}

/// Arnaud Legoux MA: offset 0.85, sigma 6.
pub fn alma(x: &[f64], n: usize) -> Vec<f64> {
    let m = 0.85 * (n as f64 - 1.0);
    let s = n as f64 / 6.0;
    let w: Vec<f64> = (0..n).map(|i| (-((i as f64 - m).powi(2)) / (2.0 * s * s)).exp()).collect();
    window_ma(x, &w)
}

pub fn ma(family: usize, x: &[f64], n: usize) -> Vec<f64> {
    match family {
        0 => sma(x, n),
        1 => ema(x, n),
        2 => wma(x, n),
        3 => hma(x, n),
        4 => dema(x, n),
        5 => tema(x, n),
        6 => kama(x, n),
        7 => zlema(x, n),
        _ => alma(x, n),
    }
}

// ====================================================================== rules
#[derive(Debug, Clone)]
pub struct RuleDef {
    pub name: String,
    pub family: String,
    pub form: String,
    pub n1: usize,
    pub n2: usize,
    pub theta: f64,
}

pub fn rule_defs() -> Vec<RuleDef> {
    let mut v = Vec::with_capacity(N_RULES);
    for f in FAMILIES {
        for (form, th) in [("PMA", 0.5), ("SLP", 0.5), ("BND", 1.0)] {
            for n in LOOKBACKS {
                v.push(RuleDef { name: format!("{f}_{form}_{n}"), family: f.into(), form: form.into(), n1: n, n2: 0, theta: th });
            }
        }
        for (a, b) in CROSSES {
            v.push(RuleDef { name: format!("{f}_XO_{a}_{b}"), family: f.into(), form: "XO".into(), n1: a, n2: b, theta: 0.5 });
        }
    }
    for n in LOOKBACKS {
        v.push(RuleDef { name: format!("DONCH_{n}"), family: "DONCH".into(), form: "BRK".into(), n1: n, n2: 0, theta: 0.5 });
    }
    for n in LOOKBACKS {
        v.push(RuleDef { name: format!("TSMOM_{n}"), family: "TSMOM".into(), form: "MOM".into(), n1: n, n2: 0, theta: 0.5 });
    }
    v
}

fn sgn(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Signals of all rules on one bar series (log close x, log high hi, log low lo, per-bar sigma). Cached MAs.
pub fn all_signals(x: &[f64], hi: &[f64], lo: &[f64], sigma: &[f64]) -> Vec<Vec<f64>> {
    let defs = rule_defs();
    let n = x.len();
    let mut cache: HashMap<(usize, usize), Vec<f64>> = HashMap::new();
    let mut out = Vec::with_capacity(defs.len());
    for d in &defs {
        let z = match d.form.as_str() {
            "PMA" | "SLP" | "BND" | "XO" => {
                let fi = FAMILIES.iter().position(|f| *f == d.family).unwrap_or(0);
                for k in [d.n1, d.n2] {
                    if k > 0 && !cache.contains_key(&(fi, k)) {
                        cache.insert((fi, k), ma(fi, x, k));
                    }
                }
                let m = &cache[&(fi, d.n1)];
                match d.form.as_str() {
                    "PMA" => (0..n).map(|i| if m[i].is_finite() { sgn(x[i] - m[i]) } else { 0.0 }).collect(),
                    "SLP" => (0..n).map(|i| if i > 0 && m[i].is_finite() && m[i - 1].is_finite() { sgn(m[i] - m[i - 1]) } else { 0.0 }).collect(),
                    "BND" => (0..n)
                        .map(|i| {
                            let s = sigma[i] * (d.n1 as f64 / 3.0).sqrt();
                            if m[i].is_finite() && s.is_finite() && s > 0.0 { (x[i] - m[i]) / s } else { 0.0 }
                        })
                        .collect(),
                    _ => {
                        let m2 = &cache[&(fi, d.n2)];
                        (0..n).map(|i| if m[i].is_finite() && m2[i].is_finite() { sgn(m[i] - m2[i]) } else { 0.0 }).collect()
                    }
                }
            }
            "BRK" => donchian(hi, lo, x, d.n1),
            _ => (0..n).map(|i| if i >= d.n1 { sgn(x[i] - x[i - d.n1]) } else { 0.0 }).collect(),
        };
        out.push(z);
    }
    out
}

/// Donchian state: +1 after a close above the prior n-bar high, -1 below the prior n-bar low; a long goes flat on a close
/// below the prior n/2-bar low (short: above the n/2-bar high).
pub fn donchian(hi: &[f64], lo: &[f64], c: &[f64], n: usize) -> Vec<f64> {
    let m = (n / 2).max(1);
    let len = c.len();
    let mut out = vec![0.0; len];
    let mut st = 0.0;
    for i in n..len {
        let hn = hi[i - n..i].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ln = lo[i - n..i].iter().cloned().fold(f64::INFINITY, f64::min);
        let hm = hi[i - m..i].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lm = lo[i - m..i].iter().cloned().fold(f64::INFINITY, f64::min);
        if c[i] > hn {
            st = 1.0;
        } else if c[i] < ln {
            st = -1.0;
        } else if (st > 0.0 && c[i] < lm) || (st < 0.0 && c[i] > hm) {
            st = 0.0;
        }
        out[i] = st;
    }
    out
}

// ====================================================================== trade walker
pub struct Bars<'a> {
    pub close_ms: &'a [i64],
    pub close: &'a [f64],
    pub sigma: &'a [f64],
    pub p: &'a [f64],
}

pub struct PathBars<'a> {
    pub ts: &'a [i64],
    pub o: &'a [f64],
    pub h: &'a [f64],
    pub l: &'a [f64],
    pub c: &'a [f64],
    pub bar_ms: i64,
}

pub struct Fund<'a> {
    pub ts: &'a [i64],
    pub cum: &'a [f64],
}

impl Fund<'_> {
    /// side-signed funding paid as a share of entry notional over settlements in (entry, exit]
    pub fn paid(&self, side: f64, e_ms: i64, x_ms: i64) -> f64 {
        if self.ts.is_empty() {
            return 0.0;
        }
        let a = self.ts.partition_point(|&t| t <= e_ms);
        let b = self.ts.partition_point(|&t| t <= x_ms);
        side * (self.cum[b] - self.cum[a])
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Costs {
    pub c_in: f64,
    pub c_out: f64,
    pub budget: f64,
}

impl Costs {
    pub fn peg() -> Self {
        Costs { c_in: 3.3e-4, c_out: 7.5e-4, budget: 10.8e-4 }
    }
    pub fn taker() -> Self {
        Costs { c_in: 7.5e-4, c_out: 7.5e-4, budget: 15.0e-4 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WalkCfg {
    pub theta: f64,
    pub exit_thr: f64,
    pub stop_k: f64,
    pub gap_aware: bool,
    pub mode: usize,
    pub theta_med: f64,
}

#[derive(Debug, Clone)]
pub struct Trade {
    pub side: i8,
    pub entry_ms: i64,
    pub exit_ms: i64,
    pub entry: f64,
    pub stop: f64,
    pub exit: f64,
    pub why: u8, // 0 signal, 1 stop, 2 gate, 3 end (open at the end of data)
    pub p_entry: f64,
    pub sigma_e: f64,
    pub r: f64,
    pub vsr: f64,
}

pub fn gate_ok(mode: usize, p: f64, th_med: f64) -> bool {
    if !p.is_finite() {
        return false;
    }
    match mode {
        0 => true,
        1 | 5 => p > 0.5,
        2 => p <= 0.5,
        3 => p > th_med,
        _ => p <= th_med,
    }
}

pub fn path_index(close_ms: &[i64], path_ts: &[i64]) -> Vec<usize> {
    let mut a: Vec<usize> = close_ms.iter().map(|&t| path_ts.partition_point(|&x| x < t)).collect();
    a.push(path_ts.len());
    a
}

pub fn trade_r(side: f64, e: f64, s: f64, x: f64, f: f64, k: &Costs) -> f64 {
    (side * (x - e) - k.c_in * e - k.c_out * x - f * e) / ((e - s).abs() + e * k.budget)
}

/// Walk one signal through the trade layer (generalised `trend_spec.walk` base spec; identical for mode U,
/// gap_aware = false, costs = peg). `a` = path_index(close_ms, path.ts).
#[allow(clippy::too_many_arguments)]
pub fn walk(z: &[f64], b: &Bars, path: &PathBars, a: &[usize], fund: &Fund, k: &Costs, cfg: &WalkCfg, out: &mut Vec<Trade>) {
    let n = z.len();
    let mut pos = 0.0f64;
    let (mut entry, mut stop, mut ets, mut sg_e, mut p_e) = (0.0, 0.0, 0i64, 0.0, f64::NAN);
    let (mut armed, mut stopped_side) = (true, 0.0f64);
    let close = |pos: f64, entry: f64, stop: f64, ets: i64, x: f64, xms: i64, why: u8, sg: f64, pe: f64, out: &mut Vec<Trade>| {
        let f = fund.paid(pos, ets, xms);
        let r = trade_r(pos, entry, stop, x, f, k);
        let vsr = (pos * (x / entry).ln() - k.c_in - k.c_out - f) / sg;
        out.push(Trade { side: pos as i8, entry_ms: ets, exit_ms: xms, entry, stop, exit: x, why, p_entry: pe, sigma_e: sg, r, vsr });
    };
    if n < 2 {
        return;
    }
    for t in 0..n - 1 {
        let st = if z[t].is_finite() { z[t] } else { 0.0 };
        if pos != 0.0 {
            let gate_exit = cfg.mode == 5 && !gate_ok(1, b.p[t], cfg.theta_med);
            if st * pos <= cfg.exit_thr || gate_exit {
                let why = if st * pos <= cfg.exit_thr { 0 } else { 2 };
                close(pos, entry, stop, ets, b.close[t], b.close_ms[t], why, sg_e, p_e, out);
                pos = 0.0;
            }
        }
        if !armed && st * stopped_side <= 0.0 {
            armed = true;
        }
        if pos == 0.0 && armed && st.abs() >= cfg.theta && b.sigma[t].is_finite() && b.sigma[t] > 0.0 && gate_ok(cfg.mode, b.p[t], cfg.theta_med) {
            pos = if st > 0.0 { 1.0 } else { -1.0 };
            entry = b.close[t];
            ets = b.close_ms[t];
            sg_e = b.sigma[t];
            p_e = b.p[t];
            stop = entry * (-pos * cfg.stop_k * sg_e).exp();
        }
        if pos != 0.0 {
            for i in a[t]..a[t + 1] {
                let hit = (pos > 0.0 && path.l[i] <= stop) || (pos < 0.0 && path.h[i] >= stop);
                if hit {
                    let gap = (pos > 0.0 && path.o[i] < stop) || (pos < 0.0 && path.o[i] > stop);
                    let x = if cfg.gap_aware && gap { path.o[i] } else { stop };
                    close(pos, entry, stop, ets, x, path.ts[i] + path.bar_ms, 1, sg_e, p_e, out);
                    armed = false;
                    stopped_side = pos;
                    pos = 0.0;
                    break;
                }
            }
        }
    }
    if pos != 0.0 && !path.c.is_empty() {
        let last = path.c.len() - 1;
        close(pos, entry, stop, ets, path.c[last], path.ts[last] + path.bar_ms, 3, sg_e, p_e, out);
    }
}

// ====================================================================== long-gamma breakout bracket
/// One BRK origin: OCO stop entries at c exp(+-k sig) valid for (t, t + h]; first touch enters (gap-aware, both sides in
/// one path bar = entered and stopped, worst case); stop at the decision close c; exit at the window's last close.
#[allow(clippy::too_many_arguments)]
pub fn brk_trade(t_ms: i64, h_ms: i64, c: f64, sig: f64, kk: f64, path: &PathBars, fund: &Fund, k: &Costs) -> Option<Trade> {
    if !(sig.is_finite() && sig > 0.0 && c > 0.0) {
        return None;
    }
    let up = c * (kk * sig).exp();
    let dn = c * (-kk * sig).exp();
    let i0 = path.ts.partition_point(|&x| x < t_ms);
    let i1 = path.ts.partition_point(|&x| x < t_ms + h_ms);
    if i1 <= i0 {
        return None;
    }
    let mut pos = 0.0;
    let mut e = 0.0;
    let mut e_ms = 0;
    for i in i0..i1 {
        if pos == 0.0 {
            let (hu, hd) = (path.h[i] >= up, path.l[i] <= dn);
            if hu && hd {
                // worst case: enter on the first side and get stopped at c inside the same bar
                let e1 = path.o[i].max(up);
                let f = fund.paid(1.0, path.ts[i], path.ts[i] + path.bar_ms);
                let r = trade_r(1.0, e1, c, c, f, k);
                let vsr = ((c / e1).ln() - k.c_in - k.c_out - f) / sig;
                return Some(Trade { side: 1, entry_ms: t_ms, exit_ms: path.ts[i] + path.bar_ms, entry: e1, stop: c, exit: c, why: 1, p_entry: f64::NAN, sigma_e: sig, r, vsr });
            }
            if hu {
                pos = 1.0;
                e = path.o[i].max(up);
            } else if hd {
                pos = -1.0;
                e = path.o[i].min(dn);
            } else {
                continue;
            }
            e_ms = path.ts[i];
        }
        // stop check (also inside the entry bar: worst case)
        let hit = (pos > 0.0 && path.l[i] <= c) || (pos < 0.0 && path.h[i] >= c);
        if hit {
            let gap = (pos > 0.0 && path.o[i] < c) || (pos < 0.0 && path.o[i] > c);
            let x = if gap && e_ms != path.ts[i] { path.o[i] } else { c };
            let xms = path.ts[i] + path.bar_ms;
            let f = fund.paid(pos, e_ms, xms);
            let r = trade_r(pos, e, c, x, f, k);
            let vsr = (pos * (x / e).ln() - k.c_in - k.c_out - f) / sig;
            return Some(Trade { side: pos as i8, entry_ms: t_ms, exit_ms: xms, entry: e, stop: c, exit: x, why: 1, p_entry: f64::NAN, sigma_e: sig, r, vsr });
        }
    }
    if pos == 0.0 {
        return None;
    }
    let x = path.c[i1 - 1];
    let xms = path.ts[i1 - 1] + path.bar_ms;
    let f = fund.paid(pos, e_ms, xms);
    let r = trade_r(pos, e, c, x, f, k);
    let vsr = (pos * (x / e).ln() - k.c_in - k.c_out - f) / sig;
    Some(Trade { side: pos as i8, entry_ms: t_ms, exit_ms: xms, entry: e, stop: c, exit: x, why: 0, p_entry: f64::NAN, sigma_e: sig, r, vsr })
}

// ====================================================================== accumulation
pub struct Acc {
    pub n_groups: usize,
    pub n_cfg: usize,
    pub n_modes: usize,
    pub n_days: usize,
    pub day0_ms: i64,
    pub cut_ms: i64,
    pub stats: Vec<f64>,
    pub hold: Vec<f64>, // (cfg, mode, seg, bin)
    /// Book each closed trade on its exit day (the UTC day of `exit_ms - 1`) instead of its entry day. Off by default
    /// (the registered VOLTF statistics are by entry day); on for causal daily P&L streams (agent CMP).
    pub by_exit: bool,
}

impl Acc {
    pub fn new(n_groups: usize, n_cfg: usize, n_modes: usize, n_days: usize, day0_ms: i64, cut_ms: i64) -> Self {
        Acc { n_groups, n_cfg, n_modes, n_days, day0_ms, cut_ms, stats: vec![0.0; n_groups * n_cfg * n_modes * n_days * STATS.len()], hold: vec![0.0; n_cfg * n_modes * 2 * HOLD_BINS], by_exit: false }
    }
    pub fn add(&mut self, g: usize, cfg: usize, mode: usize, tr: &Trade, th_med: f64) {
        if tr.why == 3 || !tr.r.is_finite() {
            return;
        }
        let t_book = if self.by_exit { tr.exit_ms - 1 } else { tr.entry_ms };
        let d = (t_book - self.day0_ms).div_euclid(DAY_MS);
        if d < 0 || d as usize >= self.n_days {
            return;
        }
        let idx = (((g * self.n_cfg + cfg) * self.n_modes + mode) * self.n_days + d as usize) * STATS.len();
        let s = &mut self.stats[idx..idx + STATS.len()];
        let hold_h = (tr.exit_ms - tr.entry_ms) as f64 / 3.6e6;
        s[0] += 1.0;
        s[1] += tr.r;
        s[2] += tr.r * tr.r;
        s[3] += if tr.vsr.is_finite() { tr.vsr } else { 0.0 };
        if tr.p_entry > 0.5 {
            s[4] += 1.0;
            s[5] += tr.r;
        }
        if tr.p_entry > th_med {
            s[6] += 1.0;
            s[7] += tr.r;
        }
        if tr.why == 1 {
            s[8] += 1.0;
        }
        s[9] += hold_h;
        let seg = usize::from(tr.entry_ms >= self.cut_ms);
        let bin = ((hold_h.max(0.5)).log2().floor() as i64 + 1).clamp(0, HOLD_BINS as i64 - 1) as usize;
        self.hold[((cfg * self.n_modes + mode) * 2 + seg) * HOLD_BINS + bin] += 1.0;
    }
}

// ====================================================================== raw array IO
pub struct Arrays {
    pub f: HashMap<String, Vec<f64>>,
    pub i: HashMap<String, Vec<i64>>,
    pub meta: serde_json::Value,
}

impl Arrays {
    /// `<stem>.json` = {"arrays": [{"name", "len", "dtype": "f64" | "i64"}], "meta": {...}}; `<stem>.bin` = the arrays
    /// concatenated, little endian.
    pub fn read(stem: &FsPath) -> Result<Arrays> {
        let hdr: serde_json::Value = serde_json::from_slice(&std::fs::read(stem.with_extension("json")).with_context(|| format!("{}.json", stem.display()))?)?;
        let mut raw = Vec::new();
        std::fs::File::open(stem.with_extension("bin")).with_context(|| format!("{}.bin", stem.display()))?.read_to_end(&mut raw)?;
        let mut off = 0usize;
        let (mut f, mut i) = (HashMap::new(), HashMap::new());
        for a in hdr["arrays"].as_array().context("arrays")? {
            let name = a["name"].as_str().context("name")?.to_string();
            let len = a["len"].as_u64().context("len")? as usize;
            let end = off + 8 * len;
            if end > raw.len() {
                bail!("{}: array {name} overruns the file", stem.display());
            }
            let chunk = &raw[off..end];
            match a["dtype"].as_str().unwrap_or("f64") {
                "i64" => {
                    i.insert(name, chunk.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8]))).collect());
                }
                _ => {
                    f.insert(name, chunk.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8]))).collect());
                }
            }
            off = end;
        }
        Ok(Arrays { f, i, meta: hdr["meta"].clone() })
    }
    pub fn fv(&self, k: &str) -> Result<&[f64]> {
        self.f.get(k).map(|v| v.as_slice()).with_context(|| format!("missing f64 array {k}"))
    }
    pub fn iv(&self, k: &str) -> Result<&[i64]> {
        self.i.get(k).map(|v| v.as_slice()).with_context(|| format!("missing i64 array {k}"))
    }
}

pub fn write_f64(path: &FsPath, v: &[f64]) -> Result<()> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(path, b)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mas_on_constant_and_ramp() {
        let c = vec![2.0; 400];
        for fam in 0..9 {
            let m = ma(fam, &c, 10);
            let last = m[399];
            assert!((last - 2.0).abs() < 1e-9, "family {fam} on a constant: {last}");
        }
        let ramp: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let s = sma(&ramp, 10);
        assert!((s[49] - 44.5).abs() < 1e-12);
        let w = wma(&ramp, 3);
        assert!((w[10] - (8.0 + 2.0 * 9.0 + 3.0 * 10.0) / 6.0).abs() < 1e-12);
        // DEMA / TEMA / ZLEMA / HMA remove the lag of a linear trend (exact for a ramp after warm-up)
        let r2: Vec<f64> = (0..2000).map(|i| i as f64 * 0.01).collect();
        // SMA(10) lags 4.5 steps (0.045); the lag-reduced families must lag at most 0.5 step
        for fam in [3usize, 4, 5, 7] {
            let m = ma(fam, &r2, 10);
            assert!((m[1999] - r2[1999]).abs() <= 0.0051, "family {fam} lag {}", r2[1999] - m[1999]);
        }
    }

    #[test]
    fn rule_count_and_names() {
        let d = rule_defs();
        assert_eq!(d.len(), N_RULES);
        assert_eq!(N_RULES, 105);
        assert_eq!(d[0].name, "SMA_PMA_10");
        assert_eq!(d[10].name, "SMA_XO_30_100");
        assert_eq!(d[104].name, "TSMOM_100");
    }

    #[test]
    fn donchian_breaks() {
        let mut c = vec![0.0; 30];
        c[25] = 1.0;
        let z = donchian(&c, &c, &c, 10);
        assert_eq!(z[24], 0.0);
        assert_eq!(z[25], 1.0);
        // falls back below the 5-bar low (0) -> flat only on a close below 0
        assert_eq!(z[26], 1.0);
    }

    fn path_from(px: &[f64], t0: i64, dt: i64) -> (Vec<i64>, Vec<f64>) {
        ((0..px.len() as i64).map(|i| t0 + i * dt).collect(), px.to_vec())
    }

    #[test]
    fn walker_stop_and_signal_exit() {
        // 4 rule bars of 1 h, path = 1 h bars; long signal, price falls through a 1-sigma stop
        let close_ms = vec![3_600_000, 7_200_000, 10_800_000, 14_400_000];
        let close = vec![100.0, 100.0, 100.0, 100.0];
        let sigma = vec![0.01; 4];
        let p = vec![0.6; 4];
        let (ts, c) = path_from(&[100.0, 98.0, 100.0, 100.0, 100.0], 3_600_000, 3_600_000);
        let o = c.clone();
        let h: Vec<f64> = c.iter().map(|x| x + 0.1).collect();
        let l: Vec<f64> = c.iter().map(|x| x - 0.1).collect();
        let path = PathBars { ts: &ts, o: &o, h: &h, l: &l, c: &c, bar_ms: 3_600_000 };
        let b = Bars { close_ms: &close_ms, close: &close, sigma: &sigma, p: &p };
        let a = path_index(&close_ms, &ts);
        let fund = Fund { ts: &[], cum: &[0.0] };
        let z = vec![1.0, 1.0, 1.0, 1.0];
        let mut out = Vec::new();
        let cfg = WalkCfg { theta: 0.5, exit_thr: 0.0, stop_k: 1.0, gap_aware: true, mode: 0, theta_med: 0.5 };
        walk(&z, &b, &path, &a, &fund, &Costs::peg(), &cfg, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].why, 1);
        // gap-aware: the 98 bar opens below the 99.005 stop -> filled at the open
        assert!((out[0].exit - 98.0).abs() < 1e-12);
        assert!(out[0].r < -1.0);
        // anti gate blocks every entry at p = 0.6
        let mut out2 = Vec::new();
        walk(&z, &b, &path, &a, &fund, &Costs::peg(), &WalkCfg { mode: 2, ..cfg }, &mut out2);
        assert!(out2.is_empty());
    }

    #[test]
    fn brk_long_then_time_exit() {
        let (ts, c) = path_from(&[100.0, 101.5, 102.0, 103.0], 0, 300_000);
        let o = vec![100.0, 100.0, 101.5, 102.0];
        let h = vec![100.2, 101.6, 102.1, 103.1];
        let l = vec![99.9, 100.5, 101.4, 101.9];
        let path = PathBars { ts: &ts, o: &o, h: &h, l: &l, c: &c, bar_ms: 300_000 };
        let fund = Fund { ts: &[], cum: &[0.0] };
        let tr = brk_trade(0, 1_200_000, 100.0, 0.01, 1.0, &path, &fund, &Costs::taker()).expect("trade");
        assert_eq!(tr.side, 1);
        assert!((tr.exit - 103.0).abs() < 1e-12);
        assert!(tr.r > 0.0);
    }
}
