//! XSEW replay kernel (research only: no network, no orders).
//!
//! "Fit in Python, filter in Rust": Python (`ai_trader.research.xsew_features`) computes, at every rebalance signal time,
//! the hierarchical-EWMA scores, the breakout states, the benchmark scores, the point-in-time eligibility, and the holding
//! interval's simple return, funding sum, risk sigma, BTC beta and cost per unit of traded notional, and writes them with the
//! `at_voltf::Arrays` layout. This crate replays every registered book configuration over those arrays and writes daily P&L
//! components (block XSEW, research/hypotheses_pending/XSEW.yaml).
//!
//! Per rebalance r and configuration:
//! * eligible names E = elig_u[r, j] > 0.5 with a finite score; |E| < min_names -> every book is flat;
//! * S-mode: long candidates s > 0 (and breakout state +1, or 1 for a non-directional breakout), short candidates s < 0
//!   (state -1, or 1 non-directional); X-mode: all of E; EW-mode: the equal-weight long-only universe book;
//! * legs = the top / bottom q by (score, tie) lexicographically; n_L, n_S <= q;
//! * within-leg weights EW or proportional to 1 / sigma; LS dollar-neutral: both legs at gross 0.5 min(n_L, n_S) / q;
//!   LS beta-neutral: total gross min(n_L, n_S) / q split c_L beta_L = c_S beta_S; LO = the long leg at n_L / q;
//!   SO = the short leg at n_S / q;
//! * costs |w_new - w_old (1 + r_old)| x c_j; P&L w x r; funding -w x f; all attributed to day[r].

use std::path::Path as FsPath;

use anyhow::{Context, Result};
use at_voltf::Arrays;

pub const NCOL: usize = 12;
pub const COLS: [&str; NCOL] = ["ls_g", "ls_fee", "ls_fund", "ls_gl", "ls_gs", "ls_expo", "lo_g", "lo_fee", "lo_fund", "so_g", "so_fee", "so_fund"];
pub const NSUM: usize = 6;
pub const SUMS: [&str; NSUM] = ["intervals", "ls_active", "n_long", "n_short", "ls_turnover", "lo_turnover"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    S,
    X,
    Ew,
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub univ: String,
    pub ranker: String,
    pub mode: Mode,
    pub brk: Option<String>,
    pub nondir: bool,
    pub q: usize,
    pub iv: bool,
    pub bn: bool,
    pub maker: bool,
}

/// Read-only views of one grid's arrays (row-major R x K).
pub struct Grid<'a> {
    pub r: usize,
    pub k: usize,
    pub day: &'a [i64],
    pub ret: &'a [f64],
    pub fund: &'a [f64],
    pub sig: &'a [f64],
    pub beta: &'a [f64],
    pub ctk: &'a [f64],
    pub cmk: &'a [f64],
    pub tie: &'a [f64],
    pub a: &'a Arrays,
}

impl<'a> Grid<'a> {
    pub fn new(a: &'a Arrays) -> Result<Grid<'a>> {
        let r = a.meta["R"].as_u64().context("R")? as usize;
        let k = a.meta["K"].as_u64().context("K")? as usize;
        Ok(Grid { r, k, day: a.iv("day")?, ret: a.fv("ret")?, fund: a.fv("fund")?, sig: a.fv("sig")?, beta: a.fv("beta")?, ctk: a.fv("ctk")?, cmk: a.fv("cmk")?, tie: a.fv("tie")?, a })
    }
}

pub struct Out {
    pub daily: Vec<f64>, // n_days x NCOL
    pub sums: [f64; NSUM],
}

fn leg_weights(idx: &[usize], sig: &[f64], row: usize, k: usize, iv: bool) -> Vec<f64> {
    let u: Vec<f64> = idx.iter().map(|&j| if iv { let s = sig[row * k + j]; if s.is_finite() && s > 0.0 { 1.0 / s } else { 0.0 } } else { 1.0 }).collect();
    let t: f64 = u.iter().sum();
    if t > 0.0 { u.iter().map(|x| x / t).collect() } else { vec![1.0 / idx.len() as f64; idx.len()] }
}

/// Sort indices by (score, tie) descending; ties in both keep the index order (stable).
fn sort_desc(idx: &mut [usize], score: &[f64], tie: &[f64], row: usize, k: usize) {
    idx.sort_by(|&a, &b| {
        let (sa, sb) = (score[row * k + a], score[row * k + b]);
        let (ta, tb) = (tie[row * k + a], tie[row * k + b]);
        let ta = if ta.is_finite() { ta } else { 0.0 };
        let tb = if tb.is_finite() { tb } else { 0.0 };
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal).then(tb.partial_cmp(&ta).unwrap_or(std::cmp::Ordering::Equal))
    });
}

/// Target weights (ls, lo, so) for one rebalance row and the counts (n_L, n_S).
pub fn targets(g: &Grid, cfg: &Cfg, elig: &[f64], score: &[f64], brk: Option<&[f64]>, row: usize, min_names: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize, usize) {
    let k = g.k;
    let mut ls = vec![0.0; k];
    let mut lo = vec![0.0; k];
    let mut so = vec![0.0; k];
    let e: Vec<usize> = (0..k).filter(|&j| elig[row * k + j] > 0.5 && score[row * k + j].is_finite()).collect();
    if e.len() < min_names {
        return (ls, lo, so, 0, 0);
    }
    if cfg.mode == Mode::Ew {
        for &j in &e {
            lo[j] = 1.0 / e.len() as f64;
        }
        return (ls, lo, so, e.len(), 0);
    }
    let (mut long, mut short): (Vec<usize>, Vec<usize>) = match cfg.mode {
        Mode::X => (e.clone(), e.clone()),
        _ => {
            let ok = |j: usize, side: f64| -> bool {
                match brk {
                    None => true,
                    Some(b) => {
                        let v = b[row * k + j];
                        if cfg.nondir { v > 0.5 } else { v * side > 0.5 }
                    }
                }
            };
            (
                e.iter().copied().filter(|&j| score[row * k + j] > 0.0 && ok(j, 1.0)).collect(),
                e.iter().copied().filter(|&j| score[row * k + j] < 0.0 && ok(j, -1.0)).collect(),
            )
        }
    };
    sort_desc(&mut long, score, g.tie, row, k);
    long.truncate(cfg.q);
    sort_desc(&mut short, score, g.tie, row, k);
    short.reverse();
    short.truncate(cfg.q);
    let (nl, ns) = (long.len(), short.len());
    let q = cfg.q as f64;
    if nl > 0 {
        let v = leg_weights(&long, g.sig, row, k, cfg.iv);
        for (i, &j) in long.iter().enumerate() {
            lo[j] = v[i] * nl as f64 / q;
        }
    }
    if ns > 0 {
        let v = leg_weights(&short, g.sig, row, k, cfg.iv);
        for (i, &j) in short.iter().enumerate() {
            so[j] = -v[i] * ns as f64 / q;
        }
    }
    let m = nl.min(ns);
    if m > 0 {
        let vl = leg_weights(&long, g.sig, row, k, cfg.iv);
        let vs = leg_weights(&short, g.sig, row, k, cfg.iv);
        let gross = m as f64 / q; // total LS gross
        let (mut cl, mut cs) = (0.5 * gross, 0.5 * gross);
        if cfg.bn {
            let bl: f64 = long.iter().zip(&vl).map(|(&j, w)| w * g.beta[row * k + j]).sum();
            let bs: f64 = short.iter().zip(&vs).map(|(&j, w)| w * g.beta[row * k + j]).sum();
            if bl.is_finite() && bs.is_finite() && bl + bs > 0.0 && bl > 0.0 && bs > 0.0 {
                cl = gross * bs / (bl + bs);
                cs = gross * bl / (bl + bs);
            }
        }
        for (i, &j) in long.iter().enumerate() {
            ls[j] += cl * vl[i];
        }
        for (i, &j) in short.iter().enumerate() {
            ls[j] -= cs * vs[i];
        }
    }
    (ls, lo, so, nl, ns)
}

struct Book {
    w: Vec<f64>,
}

impl Book {
    /// Rebalance to `t` and hold over row `row`: returns (gross, gross long part, gross short part, fee, funding, turnover).
    fn step(&mut self, t: &[f64], g: &Grid, row: usize, maker: bool) -> (f64, f64, f64, f64, f64, f64) {
        let k = g.k;
        let c = if maker { g.cmk } else { g.ctk };
        let (mut fee, mut to, mut gr, mut gl, mut gs, mut fu) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for j in 0..k {
            let d = (t[j] - self.w[j]).abs();
            if d > 0.0 {
                let cj = c[row * k + j];
                fee += d * if cj.is_finite() { cj } else { 0.0 };
                to += d;
            }
            if t[j] != 0.0 {
                let r = g.ret[row * k + j];
                let p = t[j] * r;
                gr += p;
                if t[j] > 0.0 { gl += p } else { gs += p }
                let f = g.fund[row * k + j];
                if f.is_finite() {
                    fu -= t[j] * f;
                }
                self.w[j] = t[j] * (1.0 + r);
            } else {
                self.w[j] = 0.0;
            }
        }
        (gr, gl, gs, fee, fu, to)
    }
}

pub fn run(g: &Grid, cfg: &Cfg, day0: i64, n_days: usize, min_names: usize) -> Result<Out> {
    let elig = g.a.fv(&format!("elig_{}", cfg.univ))?;
    let score = g.a.fv(&format!("score_{}", cfg.ranker))?;
    let brk = match &cfg.brk {
        Some(b) => Some(g.a.fv(&format!("brk_{b}"))?),
        None => None,
    };
    let mut daily = vec![0.0; n_days * NCOL];
    let mut sums = [0.0; NSUM];
    let (mut ls, mut lo, mut so) = (Book { w: vec![0.0; g.k] }, Book { w: vec![0.0; g.k] }, Book { w: vec![0.0; g.k] });
    for row in 0..g.r {
        let (tl, tlo, tso, nl, ns) = targets(g, cfg, elig, score, brk, row, min_names);
        let d = g.day[row] - day0;
        if d < 0 || d as usize >= n_days {
            continue;
        }
        let o = d as usize * NCOL;
        let a = ls.step(&tl, g, row, cfg.maker);
        let b = lo.step(&tlo, g, row, cfg.maker);
        let c = so.step(&tso, g, row, cfg.maker);
        let expo: f64 = tl.iter().map(|x| x.abs()).sum();
        daily[o] += a.0;
        daily[o + 1] -= a.3;
        daily[o + 2] += a.4;
        daily[o + 3] += a.1;
        daily[o + 4] += a.2;
        daily[o + 5] += expo;
        daily[o + 6] += b.0;
        daily[o + 7] -= b.3;
        daily[o + 8] += b.4;
        daily[o + 9] += c.0;
        daily[o + 10] -= c.3;
        daily[o + 11] += c.4;
        sums[0] += 1.0;
        if expo > 0.0 {
            sums[1] += 1.0;
        }
        sums[2] += nl as f64;
        sums[3] += ns as f64;
        sums[4] += a.5;
        sums[5] += b.5;
    }
    Ok(Out { daily, sums })
}

pub fn read_grid(stem: &FsPath) -> Result<Arrays> {
    Arrays::read(stem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn arrays(r: usize, k: usize, score: Vec<f64>, ret: Vec<f64>) -> Arrays {
        let mut f = HashMap::new();
        f.insert("elig_u".to_string(), vec![1.0; r * k]);
        f.insert("score_s".to_string(), score);
        f.insert("tie".to_string(), vec![0.0; r * k]);
        f.insert("ret".to_string(), ret);
        f.insert("fund".to_string(), vec![0.0001; r * k]);
        f.insert("sig".to_string(), vec![0.01; r * k]);
        f.insert("beta".to_string(), vec![1.0; r * k]);
        f.insert("ctk".to_string(), vec![0.001; r * k]);
        f.insert("cmk".to_string(), vec![0.0; r * k]);
        let mut i = HashMap::new();
        i.insert("day".to_string(), (0..r as i64).collect());
        Arrays { f, i, meta: json!({"R": r, "K": k}) }
    }

    fn cfg(mode: Mode) -> Cfg {
        Cfg { univ: "u".into(), ranker: "s".into(), mode, brk: None, nondir: false, q: 1, iv: false, bn: false, maker: false }
    }

    #[test]
    fn long_short_pnl_costs_funding() {
        // 3 names, 2 rows: scores rank name 0 top and name 2 bottom
        let score = vec![1.0, 0.0, -1.0, 1.0, 0.0, -1.0];
        let ret = vec![0.02, 0.0, -0.01, 0.0, 0.0, 0.0];
        let a = arrays(2, 3, score, ret);
        let g = Grid::new(&a).unwrap();
        let o = run(&g, &cfg(Mode::S), 0, 2, 3).unwrap();
        // row 0: LS +0.5 name0, -0.5 name2: gross 0.5*0.02 + 0.5*0.01 = 0.015; fee 1.0 * 0.001; funding -(0.5-0.5)*1e-4 = 0
        assert!((o.daily[0] - 0.015).abs() < 1e-12);
        assert!((o.daily[1] + 0.001).abs() < 1e-12);
        assert!(o.daily[2].abs() < 1e-15);
        // row 1: drifted weights 0.51 / -0.495 -> back to 0.5 / -0.5: turnover 0.01 + 0.005
        assert!((o.daily[NCOL + 1] + 0.015 * 0.001).abs() < 1e-12);
        // LO: long-only name0 at gross 1: funding -1e-4
        assert!((o.daily[8] + 0.0001).abs() < 1e-12);
        // SO: short name2 at gross 1: +0.01 gross, funding +1e-4
        assert!((o.daily[9] - 0.01).abs() < 1e-12);
        assert!((o.daily[11] - 0.0001).abs() < 1e-12);
    }

    #[test]
    fn s_mode_needs_sign_and_min_names() {
        let score = vec![-1.0, -0.5, -2.0];
        let a = arrays(1, 3, score, vec![0.0; 3]);
        let g = Grid::new(&a).unwrap();
        let e = g.a.fv("elig_u").unwrap();
        let s = g.a.fv("score_s").unwrap();
        let (ls, lo, so, nl, ns) = targets(&g, &cfg(Mode::S), e, s, None, 0, 3);
        assert_eq!((nl, ns), (0, 1));
        assert!(ls.iter().all(|x| *x == 0.0) && lo.iter().all(|x| *x == 0.0));
        assert!((so[2] + 1.0).abs() < 1e-12);
        let (_, _, _, nl, ns) = targets(&g, &cfg(Mode::S), e, s, None, 0, 4);
        assert_eq!((nl, ns), (0, 0));
        let (ls, _, _, nl, ns) = targets(&g, &cfg(Mode::X), e, s, None, 0, 3);
        assert_eq!((nl, ns), (1, 1));
        assert!((ls[1] - 0.5).abs() < 1e-12 && (ls[2] + 0.5).abs() < 1e-12);
    }
}
