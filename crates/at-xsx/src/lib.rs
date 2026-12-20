//! XSX multiverse replay kernel (research only: no network, no orders).
//!
//! "Fit in Python, filter in Rust": Python (`ai_trader.research.xsx_features`) computes, at every 4h decision time, the 72
//! ranking signals of the tier 1-3 slots, sigma / beta, sector and cluster labels, and per 4h bar the simple return,
//! funding and cost per unit traded of every perp. This crate replays the 5,184 registered specs (block XSX,
//! research/hypotheses.yaml) for the actual signals (perm 0) and for date-wise permutations of the signal (perm >= 1).
//!
//! Per decision bar b and (signal def, neutrality) group:
//! * eligible names E = slots with a finite signal;
//! * perm p >= 1: one uniform key per (p, b, perp); the eligible names' signals in slot (symbol) order are assigned to
//!   the eligible names sorted by key (a uniform within-date permutation; the same keys for every spec);
//! * u = percentile rank in E (ties by slot); none: score = u - 0.5; sector / cluster: score = u - mean u of the group,
//!   only for groups with >= 2 eligible members (others are not traded);
//! * reversal: score -> -score; traded set T = finite scores; |T| < min_names -> flat.
//!
//! Books (legs at gross 1): LSQ = top / bottom floor(|T| / 5), EW or 1 / sigma, plus a BTC hedge -sum(w beta); LO = top
//! quintile minus the EW basket of E; RW = weights prop. to score (or score / sigma), sides scaled to +1 / -1.
//! Weights are constant between rebalances; cost = sum |w_new - w_old| x cost[b, perp]; P&L per bar = sum w x ret;
//! funding = -sum w x fund; everything is attributed to the UTC day of the bar's start.

use anyhow::{Context, Result, bail};

pub const N_VAR: usize = 4;
pub const VARS: [&str; N_VAR] = ["net_matched", "net_matched_x1_5", "net_literal", "gross"];
pub const LSQ: u8 = 0;
pub const LO: u8 = 1;
pub const RW: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub sigdef: usize,
    pub book: u8,
    pub iv: bool,
    pub reb: u8,
    pub neut: u8,
    pub rev: bool,
}

pub struct Data {
    pub b: usize,
    pub k: usize,
    pub s: usize,
    pub n: usize,
    pub d: usize,
    pub btc: usize,
    pub min_names: usize,
    pub sig: Vec<f64>,
    pub sigma: Vec<f64>,
    pub beta: Vec<f64>,
    pub sector: Vec<i32>,
    pub cluster: Vec<i32>,
    pub slots: Vec<i32>,
    pub ret: Vec<f64>,
    pub fund: Vec<f64>,
    pub cost: Vec<f64>,
    pub day: Vec<i32>,
    pub is1d: Vec<u8>,
    pub is7d: Vec<u8>,
    pub seg: Vec<u8>,
    pub specs: Vec<Spec>,
}

impl Data {
    pub fn check(&self) -> Result<()> {
        let (b, k, n) = (self.b, self.k, self.n);
        if self.sig.len() != self.s * b * k || self.sigma.len() != b * k || self.beta.len() != b * k || self.sector.len() != b * k
            || self.cluster.len() != b * k || self.slots.len() != b * k
        {
            bail!("slot array sizes do not match B x K");
        }
        if self.ret.len() != b * n || self.fund.len() != b * n || self.cost.len() != b * n {
            bail!("bar array sizes do not match B x N");
        }
        if self.day.len() != b || self.is1d.len() != b || self.is7d.len() != b {
            bail!("per-bar arrays do not match B");
        }
        if self.day.iter().any(|&x| x < 0 || x as usize >= self.d) || self.seg.len() != self.d {
            bail!("day index out of range");
        }
        if self.btc >= n || self.specs.iter().any(|s| s.sigdef >= self.s) {
            bail!("btc / sigdef index out of range");
        }
        Ok(())
    }
}

pub fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Stateless key of perp `tok` at bar `b` in permutation `p` (identical for every spec).
pub fn perm_key(seed: u64, p: u64, b: u64, tok: u64) -> u64 {
    splitmix(splitmix(splitmix(seed ^ p.wrapping_mul(0x0000_0100_0000_01B3)) ^ b) ^ tok)
}

/// Assign `vals` (aligned with `elig`, slot order) to the eligible slots sorted by key. Returns the permuted values aligned
/// with `elig`: out[j] = value received by elig[j].
pub fn permute_within(elig: &[usize], vals: &[f64], keys: &[u64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..elig.len()).collect();
    order.sort_by_key(|&j| (keys[j], j));
    let mut out = vec![0.0; elig.len()];
    for (j, &dst) in order.iter().enumerate() {
        out[dst] = vals[j];
    }
    out
}

/// Scores of one (signal def, neutrality) group for every bar: `sc` (B x K, NaN = not traded) and `el` (B x K eligible).
pub fn scores(dt: &Data, sigdef: usize, neut: u8, perm: u64, seed: u64, sc: &mut [f64], el: &mut [bool]) {
    let k = dt.k;
    let mut elig: Vec<usize> = Vec::with_capacity(k);
    let mut vals: Vec<f64> = Vec::with_capacity(k);
    let mut keys: Vec<u64> = Vec::with_capacity(k);
    let mut u = vec![f64::NAN; k];
    for b in 0..dt.b {
        let row = &dt.sig[(sigdef * dt.b + b) * k..(sigdef * dt.b + b + 1) * k];
        let srow = &dt.slots[b * k..(b + 1) * k];
        elig.clear();
        vals.clear();
        for j in 0..k {
            el[b * k + j] = false;
            sc[b * k + j] = f64::NAN;
            u[j] = f64::NAN;
            if srow[j] >= 0 && row[j].is_finite() {
                elig.push(j);
                vals.push(row[j]);
            }
        }
        let n = elig.len();
        if n < 2 {
            continue;
        }
        if perm > 0 {
            keys.clear();
            keys.extend(elig.iter().map(|&j| perm_key(seed, perm, b as u64, srow[j] as u64)));
            let pv = permute_within(&elig, &vals, &keys);
            vals.copy_from_slice(&pv);
        }
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &c| vals[a].partial_cmp(&vals[c]).unwrap().then(a.cmp(&c)));
        for (r, &i) in ord.iter().enumerate() {
            u[elig[i]] = r as f64 / (n - 1) as f64;
        }
        for &j in &elig {
            el[b * k + j] = true;
        }
        match neut {
            0 => {
                for &j in &elig {
                    sc[b * k + j] = u[j] - 0.5;
                }
            }
            _ => {
                let lab = if neut == 1 { &dt.sector[b * k..(b + 1) * k] } else { &dt.cluster[b * k..(b + 1) * k] };
                for &j in &elig {
                    let (mut c, mut s) = (0usize, 0.0);
                    for &i in &elig {
                        if lab[i] == lab[j] {
                            c += 1;
                            s += u[i];
                        }
                    }
                    if c >= 2 {
                        sc[b * k + j] = u[j] - s / c as f64;
                    }
                }
            }
        }
    }
}

/// Target weights at bar b (sparse (perp, w) list; a perp can appear twice, e.g. BTC in a leg and as the hedge).
pub fn weights(dt: &Data, sp: &Spec, b: usize, sc: &[f64], el: &[bool], out: &mut Vec<(usize, f64)>) {
    out.clear();
    let k = dt.k;
    let srow = &dt.slots[b * k..(b + 1) * k];
    let sg = if sp.rev { -1.0 } else { 1.0 };
    let mut t = [(0usize, 0.0f64); 64];
    let mut n_t = 0;
    for j in 0..k {
        let x = sc[b * k + j];
        if x.is_finite() {
            t[n_t] = (j, sg * x);
            n_t += 1;
        }
    }
    if n_t < dt.min_names {
        return;
    }
    let t = &mut t[..n_t];
    let sigma = &dt.sigma[b * k..(b + 1) * k];
    let beta = &dt.beta[b * k..(b + 1) * k];
    match sp.book {
        LSQ | LO => {
            let q = n_t / 5;
            if q == 0 {
                return;
            }
            t.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&c.0)));
            let leg = |js: &[(usize, f64)], sgn: f64, out: &mut Vec<(usize, f64)>| -> f64 {
                // pushes the leg and returns its beta exposure
                let norm: f64 = if sp.iv { js.iter().map(|x| 1.0 / sigma[x.0]).sum() } else { js.len() as f64 };
                let mut ex = 0.0;
                for x in js {
                    let w = if sp.iv { 1.0 / sigma[x.0] / norm } else { 1.0 / norm };
                    out.push((srow[x.0] as usize, sgn * w));
                    ex += sgn * w * beta[x.0];
                }
                ex
            };
            let ex_top = leg(&t[..q], 1.0, out);
            if sp.book == LSQ {
                let ex_bot = leg(&t[n_t - q..], -1.0, out);
                out.push((dt.btc, -(ex_top + ex_bot)));
            } else {
                let n_e = (0..k).filter(|&j| el[b * k + j]).count();
                let w = 1.0 / n_e as f64;
                for j in 0..k {
                    if el[b * k + j] {
                        out.push((srow[j] as usize, -w));
                    }
                }
            }
        }
        _ => {
            let (mut p, mut m) = (0.0, 0.0);
            for x in t.iter_mut() {
                if sp.iv {
                    x.1 /= sigma[x.0];
                }
                if x.1 > 0.0 {
                    p += x.1;
                } else {
                    m += x.1;
                }
            }
            if p <= 0.0 || m >= 0.0 {
                return;
            }
            for &(j, r) in t.iter() {
                if r > 0.0 {
                    out.push((srow[j] as usize, r / p));
                } else if r < 0.0 {
                    out.push((srow[j] as usize, r / -m));
                }
            }
        }
    }
}

/// Daily (gross, funding, cost) of one spec given its group's scores. Also returns (mean traded names, mean turnover per
/// rebalance, flat-rebalance share).
pub struct Sim {
    wcur: Vec<f64>,
    wnew: Vec<f64>,
    cur: Vec<usize>,
    nxt: Vec<usize>,
    tmp: Vec<(usize, f64)>,
    in_nxt: Vec<bool>,
}

impl Sim {
    pub fn new(n: usize) -> Self {
        Sim { wcur: vec![0.0; n], wnew: vec![0.0; n], cur: Vec::new(), nxt: Vec::new(), tmp: Vec::new(), in_nxt: vec![false; n] }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, dt: &Data, sp: &Spec, sc: &[f64], el: &[bool], g: &mut [f64], f: &mut [f64], c: &mut [f64]) -> [f64; 3] {
        g.fill(0.0);
        f.fill(0.0);
        c.fill(0.0);
        for &t in &self.cur {
            self.wcur[t] = 0.0;
        }
        self.cur.clear();
        let (mut n_reb, mut n_flat, mut names, mut turn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for b in 0..dt.b {
            let reb = match sp.reb {
                0 => true,
                1 => dt.is1d[b] != 0,
                _ => dt.is7d[b] != 0,
            };
            let d = dt.day[b] as usize;
            if reb {
                weights(dt, sp, b, sc, el, &mut self.tmp);
                self.nxt.clear();
                for &(t, w) in &self.tmp {
                    if !self.in_nxt[t] {
                        self.in_nxt[t] = true;
                        self.nxt.push(t);
                    }
                    self.wnew[t] += w;
                }
                let mut tc = 0.0;
                let mut to = 0.0;
                for &t in &self.nxt {
                    let x = (self.wnew[t] - self.wcur[t]).abs();
                    to += x;
                    tc += x * dt.cost[b * dt.n + t];
                }
                for &t in &self.cur {
                    if !self.in_nxt[t] {
                        let x = self.wcur[t].abs();
                        to += x;
                        tc += x * dt.cost[b * dt.n + t];
                    }
                }
                c[d] += tc;
                for &t in &self.cur {
                    self.wcur[t] = 0.0;
                }
                self.cur.clear();
                for &t in &self.nxt {
                    self.in_nxt[t] = false;
                    self.wcur[t] = self.wnew[t];
                    self.wnew[t] = 0.0;
                    if self.wcur[t] != 0.0 {
                        self.cur.push(t);
                    }
                }
                n_reb += 1.0;
                if self.cur.is_empty() {
                    n_flat += 1.0;
                }
                names += self.cur.len() as f64;
                turn += to;
            }
            let (mut gg, mut ff) = (0.0, 0.0);
            for &t in &self.cur {
                let w = self.wcur[t];
                gg += w * dt.ret[b * dt.n + t];
                ff -= w * dt.fund[b * dt.n + t];
            }
            g[d] += gg;
            f[d] += ff;
        }
        [names / n_reb.max(1.0), turn / n_reb.max(1.0), n_flat / n_reb.max(1.0)]
    }
}

/// Annualised Sharpe (daily, x sqrt(365), sd with ddof 1) of x over the days with seg == s; 0 for a flat series.
pub fn sharpe(x: &[f64], seg: &[u8], s: u8) -> f64 {
    let (mut n, mut m) = (0.0, 0.0);
    for (v, &g) in x.iter().zip(seg) {
        if g == s {
            n += 1.0;
            m += v;
        }
    }
    if n < 2.0 {
        return 0.0;
    }
    m /= n;
    let mut v2 = 0.0;
    for (v, &g) in x.iter().zip(seg) {
        if g == s {
            v2 += (v - m) * (v - m);
        }
    }
    let sd = (v2 / (n - 1.0)).sqrt();
    if sd < 1e-15 { 0.0 } else { m / sd * 365f64.sqrt() }
}

/// The 4 variants x 2 segments of one spec: [seg][var].
pub fn spec_stats(g: &[f64], f: &[f64], c: &[f64], c0: &[f64], seg: &[u8], buf: &mut Vec<f64>) -> [[f32; N_VAR]; 2] {
    let mut out = [[0f32; N_VAR]; 2];
    buf.resize(g.len(), 0.0);
    for v in 0..N_VAR {
        for i in 0..g.len() {
            buf[i] = match v {
                0 => g[i] + f[i] - c0[i],
                1 => g[i] + f[i] - 1.5 * c0[i],
                2 => g[i] + f[i] - c[i],
                _ => g[i],
            };
        }
        for s in 0..2u8 {
            out[s as usize][v] = sharpe(buf, seg, s) as f32;
        }
    }
    out
}

/// Groups of spec indices sharing (sigdef, neutrality), in first-appearance order.
pub fn groups(specs: &[Spec]) -> Vec<(usize, u8, Vec<usize>)> {
    let mut out: Vec<(usize, u8, Vec<usize>)> = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        match out.iter_mut().find(|x| x.0 == s.sigdef && x.1 == s.neut) {
            Some(x) => x.2.push(i),
            None => out.push((s.sigdef, s.neut, vec![i])),
        }
    }
    out
}

pub fn read_f64(p: &str) -> Result<Vec<f64>> {
    let b = std::fs::read(p).with_context(|| format!("read {p}"))?;
    Ok(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
}

pub fn read_i32(p: &str) -> Result<Vec<i32>> {
    let b = std::fs::read(p).with_context(|| format!("read {p}"))?;
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub fn read_u8(p: &str) -> Result<Vec<u8>> {
    std::fs::read(p).with_context(|| format!("read {p}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy(b: usize, k: usize, n: usize) -> Data {
        let mut sig = vec![f64::NAN; b * k];
        let mut slots = vec![-1; b * k];
        for bb in 0..b {
            for j in 0..n.min(k) {
                slots[bb * k + j] = j as i32;
                sig[bb * k + j] = (j as f64) + 0.1 * bb as f64;
            }
        }
        Data {
            b,
            k,
            s: 1,
            n,
            d: b,
            btc: 0,
            min_names: 10,
            sig,
            sigma: vec![0.01; b * k],
            beta: vec![1.0; b * k],
            sector: (0..b * k).map(|i| (i % k % 3) as i32).collect(),
            cluster: (0..b * k).map(|i| (i % k) as i32).collect(),
            slots,
            ret: vec![0.0; b * n],
            fund: vec![0.0; b * n],
            cost: vec![0.001; b * n],
            day: (0..b as i32).collect(),
            is1d: vec![1; b],
            is7d: vec![0; b],
            seg: vec![0; b],
            specs: vec![],
        }
    }

    #[test]
    fn permutation_is_a_bijection_of_the_cross_section() {
        let elig: Vec<usize> = (0..20).collect();
        let vals: Vec<f64> = (0..20).map(|x| x as f64 * 1.5).collect();
        let keys: Vec<u64> = (0..20).map(|t| perm_key(7, 3, 11, t)).collect();
        let pv = permute_within(&elig, &vals, &keys);
        let mut a = pv.clone();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_eq!(a, vals);
        assert_ne!(pv, vals);
    }

    #[test]
    fn lsq_is_dollar_and_beta_neutral_and_reversal_mirrors() {
        let mut dt = toy(3, 32, 30);
        for (i, b) in dt.beta.iter_mut().enumerate() {
            *b = 0.5 + (i % 7) as f64 * 0.2;
        }
        let mut sc = vec![f64::NAN; dt.b * dt.k];
        let mut el = vec![false; dt.b * dt.k];
        scores(&dt, 0, 0, 0, 1, &mut sc, &mut el);
        let sp = Spec { sigdef: 0, book: LSQ, iv: false, reb: 1, neut: 0, rev: false };
        let mut w = Vec::new();
        weights(&dt, &sp, 1, &sc, &el, &mut w);
        let mut dense = vec![0.0; dt.n];
        for (t, x) in &w {
            dense[*t] += x;
        }
        let legs: f64 = w[..w.len() - 1].iter().map(|x| x.1).sum();
        assert!(legs.abs() < 1e-12);
        let expo: f64 = w[..w.len() - 1].iter().map(|(t, x)| x * dt.beta[dt.k + *t]).sum::<f64>() + w.last().unwrap().1;
        assert!(expo.abs() < 1e-12);
        let mut wr = Vec::new();
        weights(&dt, &Spec { rev: true, ..sp }, 1, &sc, &el, &mut wr);
        let mut dr = vec![0.0; dt.n];
        for (t, x) in &wr {
            dr[*t] += x;
        }
        for i in 0..dt.n {
            assert!((dense[i] + dr[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn singleton_groups_are_not_traded_and_flat_below_min_names() {
        let dt = toy(2, 32, 30);
        let mut sc = vec![f64::NAN; dt.b * dt.k];
        let mut el = vec![false; dt.b * dt.k];
        scores(&dt, 0, 2, 0, 1, &mut sc, &mut el);
        assert!(sc.iter().all(|x| x.is_nan()));
        let sp = Spec { sigdef: 0, book: RW, iv: true, reb: 0, neut: 2, rev: false };
        let mut w = Vec::new();
        weights(&dt, &sp, 0, &sc, &el, &mut w);
        assert!(w.is_empty());
        scores(&dt, 0, 1, 5, 1, &mut sc, &mut el);
        let s: f64 = (0..dt.k).filter(|&j| sc[j].is_finite()).map(|j| sc[j]).sum();
        assert!(s.abs() < 1e-12);
    }

    #[test]
    fn sim_charges_costs_and_funding() {
        let mut dt = toy(4, 32, 30);
        for b in 0..4 {
            for t in 0..30 {
                dt.ret[b * 30 + t] = 0.001 * t as f64;
                dt.fund[b * 30 + t] = 0.0001;
            }
        }
        let mut sc = vec![f64::NAN; dt.b * dt.k];
        let mut el = vec![false; dt.b * dt.k];
        scores(&dt, 0, 0, 0, 1, &mut sc, &mut el);
        let sp = Spec { sigdef: 0, book: LO, iv: false, reb: 2, neut: 0, rev: false };
        let mut sim = Sim::new(dt.n);
        let (mut g, mut f, mut c) = (vec![0.0; 4], vec![0.0; 4], vec![0.0; 4]);
        sim.run(&dt, &Spec { reb: 1, ..sp }, &sc, &el, &mut g, &mut f, &mut c);
        // top quintile (6 highest t) minus EW basket: gross = 0.001 (mean(24..29) - mean(0..29)) per bar
        let want = 0.001 * (26.5 - 14.5);
        assert!((g[0] - want).abs() < 1e-12 && (g[3] - want).abs() < 1e-12);
        assert!(f[0].abs() < 1e-12);
        // |1/6 - 1/30| x 6 + 1/30 x 24 = 1.6 traded at 10 bp; nothing changes afterwards
        assert!((c[0] - 1.6 * 0.001).abs() < 1e-12 && c[1].abs() < 1e-12);
    }
}
