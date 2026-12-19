//! DCX: a faithful port of the user's Market Precision Engine (the page's `core.js`: `createDC`, `createOvershootModel`,
//! `createEngine`) replayed on real Bybit perp bars with realistic execution. Research only: no network, no orders.
//!
//! Engine (per symbol x timeframe, on log closes): EWMA(0.97) per-bar vol, vol-scaled directional change at two scales
//! (delta_L = kL sigma sqrt(25), delta_H = hMult delta_L, frozen per leg), a two-sided CUSUM on r / sigma_prev, an online
//! overshoot law in three buckets (a2 aligned + CUSUM agrees, a1 aligned, c counter) with an Exp(1) pseudo-sample prior,
//! the pi(D) atom + excess-law forecast of the current leg's extreme, and three entry styles: Type II (confirmed turn in
//! the DC_H direction when the learned edge beats costs), Type I (resting limit at a forecast quantile of a counter-trend
//! pullback's extreme) and GPS (Graversen-Peskir-Shiryaev drawup boundary z* sigma sqrt(T - t)).
//!
//! Deviations from the page (all for realism; listed in the DCX registration and report):
//! * signals at a bar close fill at the NEXT bar's open (the page fills at the signal close);
//! * the entry hurdle is the trade's predicted round-trip cost, not a fixed bp number;
//! * limit orders (Type I entries, TP exits) fill only if a later bar trades THROUGH the level by a haircut;
//! * delta_L is floored at 3 ticks (tick-quantised flat prices would otherwise create zero-width legs);
//! * MAE / MFE use bar highs / lows (the page uses closes); funding is charged at each settlement crossed.
//!
//! DCXT (2026-12-19): fees, the spread model and the eligibility turnover come from a [`CostCfg`] (defaults = DCX, unchanged);
//! bars may carry per-bar quoted half-spreads (`hs_fill`, `hs_med`, `hs_p90`) and a commission column (`comm`), in which case
//! market fills pay the REAL spread of the first quote after the signal bar (CFD ticks); `swap_abs` charges the funding file
//! as a cost on longs and shorts alike (CFD overnight swap).

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use arrow::array::{Array, Float64Array, Int64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

pub const SIEGMUND: f64 = 0.5826;
pub const QS: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 0.9];
pub const DAY_MS: i64 = 86_400_000;
pub const TAKER: f64 = 5.5e-4;
pub const MAKER: f64 = 2.0e-4;
pub const SLIP: f64 = 2.0e-4;
pub const Q_USD: f64 = 300.0;
pub const MIN_TURN: f64 = 300_000.0;
pub const GPS_Z: f64 = 1.12;
pub const GPS_T: f64 = 25.0;
pub const TB_BARS: usize = 100;
pub const N_TIERS: usize = 6; // 1..5 = T1..T5 main, 6 = T5 Innovation Zone (stored at index tier-1)
pub const HIST_BINS: usize = 60;

// ------------------------------------------------------------------ closed forms (page: solveG, piRetr, quantDist)

/// x = g*delta solving (e^x - 1)/x = ratio (ratio = nu/delta); bisection on [-60, 60], 80 steps (page `solveG`).
pub fn solve_g(ratio: f64) -> f64 {
    if !ratio.is_finite() || ratio <= 0.0 || (ratio - 1.0).abs() < 1e-6 {
        return 0.0;
    }
    let f = |x: f64| if x.abs() < 1e-8 { 1.0 } else { x.exp_m1() / x };
    let (mut lo, mut hi) = (-60.0f64, 60.0f64);
    for _ in 0..80 {
        let m = 0.5 * (lo + hi);
        if f(m) < ratio { lo = m } else { hi = m }
    }
    0.5 * (lo + hi)
}

/// P(reversal confirms before a new extreme | retracement Dn = D / delta), xg = g*delta (page `piRetr`).
pub fn pi_retr(xg: f64, dn: f64) -> f64 {
    let dn = dn.clamp(0.0, 1.0);
    if xg.abs() < 1e-6 {
        return dn;
    }
    (xg * dn).exp_m1() / xg.exp_m1()
}

fn interp_q(s: &[f64], start: usize, q: f64) -> f64 {
    let n = s.len().saturating_sub(start);
    if n == 0 {
        return 0.0;
    }
    let pos = q * (n as f64 - 1.0) + start as f64;
    let i = pos.floor() as usize;
    let f = pos - i as f64;
    if i + 1 < s.len() { s[i] * (1.0 - f) + s[i + 1] * f } else { s[i] }
}

/// q-quantile of the remaining distance beyond the running extreme: atom `pi` at 0, else the excess law (page `remainingQ`).
pub fn remaining_q(pi: f64, q: f64, excess: impl Fn(f64) -> f64) -> f64 {
    if q <= pi { 0.0 } else { excess((q - pi) / (1.0 - pi)) }
}

pub fn pinball(preds: &[f64; 5], y: f64) -> f64 {
    let mut s = 0.0;
    for (i, q) in QS.iter().enumerate() {
        let e = y - preds[i];
        s += (q * e).max((q - 1.0) * e);
    }
    s / 5.0
}

// ------------------------------------------------------------------ overshoot model (page createOvershootModel)

/// Empirical overshoot law in delta_eff units with an Exp(1) pseudo-sample prior (mean exactly 1) that washes out.
#[derive(Clone)]
pub struct Overshoot {
    buf: VecDeque<f64>,
    sorted: Vec<f64>,
    cap: usize,
    sum: f64,
}

impl Overshoot {
    pub fn new(cap: usize, prior_n: usize) -> Self {
        let mut prior: Vec<f64> = (0..prior_n).map(|i| -(1.0 - (i as f64 + 0.5) / prior_n as f64).ln()).collect();
        let pm = prior.iter().sum::<f64>() / prior_n as f64;
        for v in prior.iter_mut() {
            *v /= pm;
        }
        let mut sorted = prior.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let sum = prior.iter().sum();
        Overshoot { buf: prior.into_iter().collect(), sorted, cap, sum }
    }
    pub fn add(&mut self, r: f64) {
        self.buf.push_back(r);
        self.sum += r;
        let pos = self.sorted.partition_point(|v| *v < r);
        self.sorted.insert(pos, r);
        if self.buf.len() > self.cap {
            let old = self.buf.pop_front().unwrap();
            self.sum -= old;
            let p = self.sorted.partition_point(|v| *v < old);
            // remove one copy of `old` (exact float that was inserted)
            let mut k = p;
            while k < self.sorted.len() && self.sorted[k] != old {
                k += 1;
            }
            if k < self.sorted.len() {
                self.sorted.remove(k);
            }
        }
    }
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    pub fn mean(&self) -> f64 {
        self.sum / self.buf.len() as f64
    }
    pub fn q(&self, q: f64) -> f64 {
        interp_q(&self.sorted, 0, q)
    }
    /// q-quantile of the excess beyond an overshoot `o` already reached.
    pub fn excess_q(&self, o: f64, q: f64) -> f64 {
        let s = &self.sorted;
        let lo = s.partition_point(|v| *v < o);
        let nt = s.len() - lo;
        if nt >= 10 {
            return (interp_q(s, lo, q) - o).max(0.0);
        }
        let se: f64 = s[lo..].iter().map(|v| v - o).sum();
        let mean_e = (5.0 + se) / (5.0 + nt as f64);
        -mean_e * (1.0 - q).ln()
    }
    /// E[R] / delta_eff of a trend entry at confirmation with TP at P (delta_eff units), trailing exit otherwise.
    pub fn edge(&self, p: f64) -> f64 {
        if !p.is_finite() {
            return self.mean() - 1.0;
        }
        self.buf.iter().map(|&r| if r >= p { p } else { r - 1.0 }).sum::<f64>() / self.buf.len() as f64
    }
}

// ------------------------------------------------------------------ directional-change machine (page createDC)

#[derive(Clone, Debug)]
pub struct DcEvent {
    pub t: usize,
    pub x: f64,
    pub leg_dir: i8,
    pub new_dir: i8,
    pub extreme: f64,
    pub ext_t: usize,
    pub start_extreme: f64,
    pub start_t: usize,
    pub conf_price: f64,
    pub conf_t: usize,
    pub delta: f64,
    pub overshoot: f64,
    pub amplitude: f64,
    pub init: bool,
}

#[derive(Clone)]
pub struct Dc {
    pub mode: i8,
    pub ext: f64,
    pub ext_t: usize,
    pub delta: f64,
    pub conf_price: f64,
    pub conf_t: usize,
    lo: f64,
    lo_t: usize,
    hi: f64,
    hi_t: usize,
    prev_ext: f64,
    prev_ext_t: usize,
}

impl Default for Dc {
    fn default() -> Self {
        Dc { mode: 0, ext: f64::NAN, ext_t: 0, delta: f64::NAN, conf_price: f64::NAN, conf_t: 0, lo: f64::INFINITY, lo_t: 0,
             hi: f64::NEG_INFINITY, hi_t: 0, prev_ext: f64::NAN, prev_ext_t: 0 }
    }
}

impl Dc {
    pub fn update(&mut self, t: usize, x: f64, delta_now: f64) -> Option<DcEvent> {
        if self.mode == 0 {
            if x < self.lo {
                self.lo = x;
                self.lo_t = t;
            }
            if x > self.hi {
                self.hi = x;
                self.hi_t = t;
            }
            if x - self.lo >= delta_now {
                let (e, et) = (self.lo, self.lo_t);
                return Some(self.start(1, t, x, delta_now, e, et));
            }
            if self.hi - x >= delta_now {
                let (e, et) = (self.hi, self.hi_t);
                return Some(self.start(-1, t, x, delta_now, e, et));
            }
            return None;
        }
        let d = self.mode as f64;
        if d * (x - self.ext) > 0.0 {
            self.ext = x;
            self.ext_t = t;
            return None;
        }
        if d * (self.ext - x) >= self.delta {
            let ev = DcEvent {
                t, x, leg_dir: self.mode, new_dir: -self.mode, extreme: self.ext, ext_t: self.ext_t, start_extreme: self.prev_ext,
                start_t: self.prev_ext_t, conf_price: self.conf_price, conf_t: self.conf_t, delta: self.delta,
                overshoot: d * (self.ext - self.conf_price), amplitude: d * (self.ext - self.prev_ext), init: false,
            };
            self.prev_ext = self.ext;
            self.prev_ext_t = self.ext_t;
            self.mode = -self.mode;
            self.ext = x;
            self.ext_t = t;
            self.conf_price = x;
            self.conf_t = t;
            self.delta = delta_now;
            return Some(ev);
        }
        None
    }
    fn start(&mut self, d: i8, t: usize, x: f64, delta_now: f64, e0: f64, e0t: usize) -> DcEvent {
        self.mode = d;
        self.prev_ext = e0;
        self.prev_ext_t = e0t;
        self.ext = x;
        self.ext_t = t;
        self.conf_price = x;
        self.conf_t = t;
        self.delta = delta_now;
        DcEvent { t, x, leg_dir: -d, new_dir: d, extreme: e0, ext_t: e0t, start_extreme: f64::NAN, start_t: 0, conf_price: f64::NAN,
                  conf_t: 0, delta: delta_now, overshoot: f64::NAN, amplitude: f64::NAN, init: true }
    }
}

// ------------------------------------------------------------------ engine (page createEngine, detection + forecast part)

#[derive(Clone, Debug)]
pub struct EngineCfg {
    pub kl: f64,
    pub hmult: f64,
    pub cusum_h: f64,
    pub cusum_k: f64,
    pub lambda: f64,
    pub horizon: f64,
    pub warmup: usize,
    pub leg_cap: usize,
    pub prior_n: usize,
}

impl EngineCfg {
    pub fn page(kl: f64, hmult: f64, cusum_h: f64) -> Self {
        EngineCfg { kl, hmult, cusum_h, cusum_k: 0.04, lambda: 0.97, horizon: 25.0, warmup: 150, leg_cap: 300, prior_n: 20 }
    }
}

/// Per-leg forecast scoring of a completed DC_L leg (Type I precision): sums over the leg's bars.
#[derive(Clone, Debug, Default)]
pub struct LegScore {
    pub rho: f64,
    pub amp_ratio: f64,
    pub bucket: usize,
    pub k: usize,
    pub pb_model: f64,
    pub pb_null: f64,
    pub pb_cf: f64,
    pub dur: usize,
}

#[derive(Clone, Debug)]
pub struct Forecast {
    pub d: i8,
    pub ext: f64,
    pub dl: f64,
    pub de: f64,
    pub dn: f64,
    pub o: f64,
    pub pi: f64,
}

struct LegRec {
    ext: f64,
    m: [f64; 5],
    n: [f64; 5],
    cf: [f64; 5],
}

pub struct Engine {
    pub cfg: EngineCfg,
    pub t: i64,
    x: f64,
    var: f64,
    pub sig: f64,
    sig_prev: f64,
    pub dcl: Dc,
    pub dch: Dc,
    pub est: [Overshoot; 3],
    pub leg_bucket: usize,
    pub leg_align: bool,
    pub leg_nu: f64,
    pub leg_xg: f64,
    pub leg_deff: f64,
    pub cu_sp: f64,
    pub cu_sm: f64,
    pub cu_state: i8,
    pub alarm: i8,
    leg_rec: Vec<LegRec>,
    pub track_pinball: bool,
}

pub struct DcOut {
    pub h: Option<DcEvent>,
    pub l: Option<DcEvent>,
    pub leg: Option<LegScore>,
}

impl Engine {
    pub fn new(cfg: EngineCfg, track_pinball: bool) -> Self {
        let est = [Overshoot::new(cfg.leg_cap, cfg.prior_n), Overshoot::new(cfg.leg_cap, cfg.prior_n), Overshoot::new(cfg.leg_cap, cfg.prior_n)];
        Engine { cfg, t: -1, x: f64::NAN, var: f64::NAN, sig: f64::NAN, sig_prev: f64::NAN, dcl: Dc::default(), dch: Dc::default(), est,
                 leg_bucket: 0, leg_align: false, leg_nu: 1.0, leg_xg: 0.0, leg_deff: f64::NAN, cu_sp: 0.0, cu_sm: 0.0, cu_state: 0, alarm: 0,
                 leg_rec: Vec::new(), track_pinball }
    }

    /// Volatility + CUSUM at the close of a bar. Returns false during the first 30 bars (page: no detection yet).
    pub fn pre(&mut self, x: f64) -> bool {
        self.t += 1;
        let r = if self.x.is_nan() { 0.0 } else { x - self.x };
        self.x = x;
        self.sig_prev = self.sig;
        if self.var.is_nan() {
            self.var = if r * r > 0.0 { r * r } else { 1e-6 };
        } else {
            self.var = self.cfg.lambda * self.var + (1.0 - self.cfg.lambda) * r * r;
        }
        self.sig = self.var.sqrt();
        self.alarm = 0;
        if self.t < 30 {
            return false;
        }
        if self.sig_prev > 0.0 {
            let z = r / self.sig_prev;
            self.cu_sp = (self.cu_sp + z - self.cfg.cusum_k).max(0.0);
            self.cu_sm = (self.cu_sm - z - self.cfg.cusum_k).max(0.0);
            if self.cu_sp > self.cfg.cusum_h {
                self.cu_state = 1;
                self.alarm = 1;
                self.cu_sp = 0.0;
                self.cu_sm = 0.0;
            } else if self.cu_sm > self.cfg.cusum_h {
                self.cu_state = -1;
                self.alarm = -1;
                self.cu_sp = 0.0;
                self.cu_sm = 0.0;
            }
        }
        true
    }

    pub fn bucket_for(&self, dir: i8) -> usize {
        let al = self.dch.mode != 0 && dir == self.dch.mode;
        if !al {
            0
        } else if self.cu_state == dir {
            2
        } else {
            1
        }
    }

    fn set_leg(&mut self, new_dir: i8) {
        self.leg_align = self.dch.mode != 0 && new_dir == self.dch.mode;
        self.leg_bucket = self.bucket_for(new_dir);
        self.leg_nu = self.est[self.leg_bucket].mean();
        self.leg_xg = solve_g(self.leg_nu);
        self.leg_deff = self.dcl.delta + SIEGMUND * self.sig;
        self.leg_rec.clear();
    }

    pub fn warm(&self) -> bool {
        self.t > self.cfg.warmup as i64
    }

    /// Directional change at both scales (high first). `floor_l` = minimum delta_L (log units).
    pub fn dc(&mut self, x: f64, floor_l: f64) -> DcOut {
        let t = self.t as usize;
        let dl = (self.cfg.kl * self.sig * self.cfg.horizon.sqrt()).max(floor_l);
        let dh = self.cfg.hmult * dl;
        let h = self.dch.update(t, x, dh);
        let l = self.dcl.update(t, x, dl);
        let mut leg = None;
        if let Some(ev) = &l {
            if ev.init {
                self.set_leg(ev.new_dir);
            } else {
                let de = self.leg_deff;
                let mut sc = LegScore { rho: ev.overshoot / de, amp_ratio: ev.amplitude / de, bucket: self.leg_bucket,
                                        dur: ev.ext_t.saturating_sub(ev.start_t), ..Default::default() };
                if self.track_pinball && !self.leg_rec.is_empty() {
                    let d = ev.leg_dir as f64;
                    for r in &self.leg_rec {
                        let y = d * (ev.extreme - r.ext) / de;
                        sc.pb_model += pinball(&r.m, y);
                        sc.pb_null += pinball(&r.n, y);
                        sc.pb_cf += pinball(&r.cf, y);
                    }
                    sc.k = self.leg_rec.len();
                }
                if self.warm() {
                    self.est[self.leg_bucket].add(ev.overshoot / de);
                }
                leg = Some(sc);
                self.set_leg(ev.new_dir);
            }
        }
        DcOut { h, l, leg }
    }

    /// Real-time forecast state of the current DC_L leg (Type I). Records the per-bar quantiles for scoring when tracked.
    pub fn forecast(&mut self, x: f64) -> Option<Forecast> {
        if self.dcl.mode == 0 {
            return None;
        }
        let d = self.dcl.mode;
        let (dl, de, ext) = (self.dcl.delta, self.leg_deff, self.dcl.ext);
        let dn = d as f64 * (ext - x) / dl;
        let o = d as f64 * (ext - self.dcl.conf_price) / de;
        let pi = pi_retr(self.leg_xg, dn);
        if self.track_pinball && self.warm() {
            let pin = dn.clamp(0.0, 1.0);
            let mdl = &self.est[self.leg_bucket];
            let nu = self.leg_nu;
            let mut m = [0.0; 5];
            let mut n = [0.0; 5];
            let mut cf = [0.0; 5];
            for (i, q) in QS.iter().enumerate() {
                m[i] = remaining_q(pi, *q, |qq| mdl.excess_q(o, qq));
                n[i] = remaining_q(pin, *q, |qq| -(1.0 - qq).ln());
                cf[i] = remaining_q(pi, *q, |qq| -nu * (1.0 - qq).ln());
            }
            self.leg_rec.push(LegRec { ext, m, n, cf });
        }
        Some(Forecast { d, ext, dl, de, dn, o, pi })
    }
}

// ------------------------------------------------------------------ bars and funding

#[derive(Default, Clone)]
pub struct Bars {
    pub ts: Vec<i64>,
    pub o: Vec<f64>,
    pub h: Vec<f64>,
    pub l: Vec<f64>,
    pub c: Vec<f64>,
    pub turn: Vec<f64>,
    pub vol: Vec<f64>,
    /// optional per-bar quoted half-spreads (fractions of price): at the bar's first quote, median, p90; commission per side
    pub hs_fill: Option<Vec<f64>>,
    pub hs_med: Option<Vec<f64>>,
    pub hs_p90: Option<Vec<f64>>,
    pub comm: Option<Vec<f64>>,
}

impl Bars {
    pub fn len(&self) -> usize {
        self.ts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }
}

fn col_f64(b: &arrow::record_batch::RecordBatch, n: &str) -> Result<Vec<f64>> {
    let c = b.column_by_name(n).with_context(|| format!("column {n}"))?;
    let a = c.as_any().downcast_ref::<Float64Array>().with_context(|| format!("{n} not f64"))?;
    Ok((0..a.len()).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) }).collect())
}

fn col_opt(b: &arrow::record_batch::RecordBatch, n: &str) -> Result<Option<Vec<f64>>> {
    if b.column_by_name(n).is_none() {
        return Ok(None);
    }
    col_f64(b, n).map(Some)
}

fn col_i64(b: &arrow::record_batch::RecordBatch, n: &str) -> Result<Vec<i64>> {
    let c = b.column_by_name(n).with_context(|| format!("column {n}"))?;
    let a = c.as_any().downcast_ref::<Int64Array>().with_context(|| format!("{n} not i64"))?;
    Ok((0..a.len()).map(|i| a.value(i)).collect())
}

/// Read a kline parquet (ts, open, high, low, close, volume, turnover; ts = bar open ms) and aggregate `factor` source
/// bars of `src_ms` into complete bars of factor*src_ms (UTC-aligned; incomplete buckets dropped).
pub fn read_bars(path: &Path, src_ms: i64, factor: usize) -> Result<Bars> {
    let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(path).with_context(|| path.display().to_string())?)?.build()?;
    let mut s = Bars::default();
    let mut ext: [Option<Vec<f64>>; 4] = [None, None, None, None];
    for b in rd {
        let b = b?;
        s.ts.extend(col_i64(&b, "ts")?);
        s.o.extend(col_f64(&b, "open")?);
        s.h.extend(col_f64(&b, "high")?);
        s.l.extend(col_f64(&b, "low")?);
        s.c.extend(col_f64(&b, "close")?);
        s.turn.extend(col_f64(&b, "turnover")?);
        s.vol.extend(col_f64(&b, "volume")?);
        for (k, name) in ["hs_fill", "hs_med", "hs_p90", "comm"].iter().enumerate() {
            if let Some(v) = col_opt(&b, name)? {
                ext[k].get_or_insert_with(Vec::new).extend(v);
            }
        }
    }
    // sort by ts (files are sorted; be safe)
    let mut idx: Vec<usize> = (0..s.ts.len()).collect();
    idx.sort_by_key(|&i| s.ts[i]);
    let pick = |v: &Vec<f64>| idx.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let pick_o = |v: &Option<Vec<f64>>| v.as_ref().map(pick);
    let has_ext = ext.iter().any(|e| e.is_some());
    let s = Bars { ts: idx.iter().map(|&i| s.ts[i]).collect(), o: pick(&s.o), h: pick(&s.h), l: pick(&s.l), c: pick(&s.c),
                   turn: pick(&s.turn), vol: pick(&s.vol), hs_fill: pick_o(&ext[0]), hs_med: pick_o(&ext[1]), hs_p90: pick_o(&ext[2]),
                   comm: pick_o(&ext[3]) };
    if factor <= 1 {
        return Ok(clean(s));
    }
    if has_ext {
        bail!("per-bar spread columns need src == tf (build each timeframe's bars upstream)");
    }
    let bar = src_ms * factor as i64;
    let mut out = Bars::default();
    let mut i = 0;
    while i < s.len() {
        let b0 = s.ts[i].div_euclid(bar) * bar;
        let mut j = i;
        while j < s.len() && s.ts[j] < b0 + bar {
            j += 1;
        }
        if j - i == factor {
            out.ts.push(b0);
            out.o.push(s.o[i]);
            out.h.push(s.h[i..j].iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            out.l.push(s.l[i..j].iter().cloned().fold(f64::INFINITY, f64::min));
            out.c.push(s.c[j - 1]);
            out.turn.push(s.turn[i..j].iter().sum());
            out.vol.push(s.vol[i..j].iter().sum());
        }
        i = j;
    }
    Ok(clean(out))
}

fn clean(b: Bars) -> Bars {
    // drop non-positive / non-finite prices (never seen in Bybit klines, but a log of 0 would poison the engine)
    let keep: Vec<usize> = (0..b.len()).filter(|&i| [b.o[i], b.h[i], b.l[i], b.c[i]].iter().all(|v| v.is_finite() && *v > 0.0)).collect();
    if keep.len() == b.len() {
        return b;
    }
    let p = |v: &Vec<f64>| keep.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let po = |v: &Option<Vec<f64>>| v.as_ref().map(p);
    Bars { ts: keep.iter().map(|&i| b.ts[i]).collect(), o: p(&b.o), h: p(&b.h), l: p(&b.l), c: p(&b.c), turn: p(&b.turn), vol: p(&b.vol),
           hs_fill: po(&b.hs_fill), hs_med: po(&b.hs_med), hs_p90: po(&b.hs_p90), comm: po(&b.comm) }
}

pub fn read_funding(path: &Path) -> Result<Vec<(i64, f64)>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
    let mut v = Vec::new();
    for b in rd {
        let b = b?;
        let ts = col_i64(&b, "ts")?;
        let r = col_f64(&b, "rate")?;
        v.extend(ts.into_iter().zip(r));
    }
    v.sort_by_key(|x| x.0);
    Ok(v)
}

/// Sum of funding rates settled in (lo, hi].
pub fn funding_sum(f: &[(i64, f64)], lo: i64, hi: i64) -> f64 {
    let a = f.partition_point(|x| x.0 <= lo);
    let b = f.partition_point(|x| x.0 <= hi);
    f[a..b].iter().map(|x| x.1).sum()
}

pub fn half_spread(turn24: f64) -> f64 {
    0.5 * (6.21 - 0.309 * turn24.max(1.0).ln()).exp() * 1e-4
}

/// Execution-cost configuration (fractions of notional per side). `Default` = the DCX crypto schedule.
#[derive(Clone, Debug)]
pub struct CostCfg {
    pub taker: f64,
    pub maker: f64,
    pub slip: f64,
    /// half-spread model: 0.5 * exp(hs_a + hs_b ln turnover24h) bp
    pub hs_a: f64,
    pub hs_b: f64,
    pub q_usd: f64,
    pub min_turn: f64,
    /// funding file charged as a cost regardless of direction (CFD swap)
    pub swap_abs: bool,
}

impl Default for CostCfg {
    fn default() -> Self {
        CostCfg { taker: TAKER, maker: MAKER, slip: SLIP, hs_a: 6.21, hs_b: -0.309, q_usd: Q_USD, min_turn: MIN_TURN, swap_abs: false }
    }
}

impl CostCfg {
    pub fn half_spread(&self, turn24: f64) -> f64 {
        0.5 * (self.hs_a + self.hs_b * turn24.max(1.0).ln()).exp() * 1e-4
    }
}

// ------------------------------------------------------------------ books (execution layer)

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    TypeI = 1,
    TypeII = 2,
    Gps = 3,
}

#[derive(Clone, Debug)]
pub struct BookSpec {
    pub id: usize,
    pub kind: Kind,
    pub agree: bool,
    pub half: bool,
    pub tp_q: f64,
    pub lim_q: f64,
    pub stop_mult: f64,
    pub emit: bool,
}

pub mod reason {
    pub const TRAIL: u8 = 1;
    pub const HTF: u8 = 2;
    pub const TP: u8 = 3;
    pub const STOP: u8 = 4;
    pub const HALF: u8 = 5;
    pub const END: u8 = 6;
}

#[derive(Clone, Debug)]
struct Pos {
    dir: i8,
    entry: f64,
    entry_i: usize,
    entry_ts: i64,
    sig_ts: i64,
    cost_e: f64,
    dl: f64,
    deff: f64,
    leg_low: Option<f64>,
    tp: Option<f64>,
    stop: Option<f64>,
    pb_done: bool,
    best: f64,
    mae: f64,
    mfe: f64,
    edge: f64,
    bucket: u8,
    agree: bool,
    tier: u8,
    turn24: f64,
    sig: f64,
    intrabar: bool,
    slot: Option<usize>,
}

#[derive(Clone, Debug)]
struct PendEnter {
    dir: i8,
    leg_low: Option<f64>,
    tp: Option<f64>,
    sig_i: usize,
    edge: f64,
    bucket: u8,
    agree: bool,
    dl: f64,
    deff: f64,
}

#[derive(Clone, Debug)]
struct Order {
    level: f64,
    dir: i8,
    leg_t: usize,
    dl: f64,
    deff: f64,
    edge: f64,
    bucket: u8,
    hc: f64,
    sig_i: usize,
}

struct Tb {
    slot: usize,
    entry: f64,
    dir: i8,
    dl: f64,
    start: usize,
}

pub struct Book {
    pub spec: BookSpec,
    pos: Option<Pos>,
    p_exit: Option<u8>,
    p_enter: Option<PendEnter>,
    order: Option<Order>,
    gps_t0: Option<usize>,
    tb: Vec<Tb>,
}

impl Book {
    pub fn new(spec: BookSpec) -> Self {
        Book { spec, pos: None, p_exit: None, p_enter: None, order: None, gps_t0: None, tb: Vec::new() }
    }
}

/// One closed trade. Units: log returns; R-units = net / delta_L at entry.
#[derive(Clone, Debug, Default)]
pub struct Trade {
    pub book: usize,
    pub kind: u8,
    pub dir: i8,
    pub sig_ts: i64,
    pub entry_ts: i64,
    pub exit_ts: i64,
    pub gross: f64,
    pub cost_e: f64,
    pub cost_x: f64,
    pub funding: f64,
    pub net: f64,
    pub dl: f64,
    pub deff: f64,
    pub edge: f64,
    pub a: f64,
    pub eps_e: f64,
    pub eps_x: f64,
    pub mae: f64,
    pub mfe: f64,
    pub hold: usize,
    pub reason: u8,
    pub tier: u8,
    pub bucket: u8,
    pub agree: bool,
    pub tb: i8,
    pub tb_bars: usize,
    pub turn24: f64,
    pub sig: f64,
    pub emit: bool,
}

pub const TRADE_COLS: [&str; 30] = ["book", "sym", "kind", "dir", "sig_ts", "entry_ts", "exit_ts", "gross", "cost_e", "cost_x", "funding",
    "net", "dl", "deff", "edge", "A", "eps_e", "eps_x", "mae", "mfe", "hold", "reason", "tier", "bucket", "agree", "tb", "tb_bars",
    "turn24", "sig", "engine"];

impl Trade {
    pub fn row(&self, sym: usize, engine: usize) -> [f64; 30] {
        [self.book as f64, sym as f64, self.kind as f64, self.dir as f64, self.sig_ts as f64, self.entry_ts as f64, self.exit_ts as f64,
         self.gross, self.cost_e, self.cost_x, self.funding, self.net, self.dl, self.deff, self.edge, self.a, self.eps_e, self.eps_x,
         self.mae, self.mfe, self.hold as f64, self.reason as f64, self.tier as f64, self.bucket as f64, self.agree as u8 as f64,
         self.tb as f64, self.tb_bars as f64, self.turn24, self.sig, engine as f64]
    }
}

/// Per-symbol inputs shared by every engine pass.
pub struct Series {
    pub bars: Bars,
    pub x: Vec<f64>,
    /// predicted per-side market cost at bar i's close (entry hurdle; DCX: also the fill cost at bar i+1's open)
    pub cost: Vec<f64>,
    /// realised per-side cost of a market fill at bar i's open
    pub fill: Vec<f64>,
    /// per-side cost of a limit fill during bar i
    pub maker: Vec<f64>,
    pub min_turn: f64,
    pub swap_abs: bool,
    pub hc: Vec<f64>,
    pub turn24: Vec<f64>,
    pub tier: Vec<u8>,
    pub floor_l: Vec<f64>,
    pub funding: Vec<(i64, f64)>,
    pub bar_ms: i64,
    pub start_ms: i64,
}

impl Series {
    /// `tier_of_day(day_ms)` -> tier code 0..6 for the UTC day starting at day_ms.
    pub fn new(bars: Bars, funding: Vec<(i64, f64)>, tick: f64, bar_ms: i64, start_ms: i64, tier_of_day: impl Fn(i64) -> u8) -> Self {
        Self::with_costs(bars, funding, tick, bar_ms, start_ms, tier_of_day, &CostCfg::default())
    }

    /// As `new` with an explicit cost configuration. With per-bar spread columns (CFD ticks): predicted cost = comm + median
    /// half-spread of the signal bar + slip; fill at bar i's open = comm + half-spread of bar i's first quote + slip; limit
    /// fill = comm; the limit / TP through-haircut = the bar's p90 half-spread (at least one tick).
    pub fn with_costs(bars: Bars, funding: Vec<(i64, f64)>, tick: f64, bar_ms: i64, start_ms: i64, tier_of_day: impl Fn(i64) -> u8,
                      cc: &CostCfg) -> Self {
        let n = bars.len();
        let x: Vec<f64> = bars.c.iter().map(|v| v.ln()).collect();
        let bpd = (DAY_MS as f64 / bar_ms as f64).max(1.0);
        // trailing 24h turnover (time window, bars with open > close_t - 24h), per-bar EWMA(0.97) vol (same as the engine)
        let mut turn24 = vec![0.0; n];
        let mut acc = 0.0;
        let mut j = 0;
        for i in 0..n {
            acc += bars.turn[i];
            while bars.ts[j] + bar_ms <= bars.ts[i] + bar_ms - DAY_MS {
                acc -= bars.turn[j];
                j += 1;
            }
            turn24[i] = acc.max(0.0);
        }
        let mut cost = vec![0.0; n];
        let mut hc = vec![0.0; n];
        let mut floor_l = vec![0.0; n];
        let mut tier = vec![0u8; n];
        let mut var = f64::NAN;
        for i in 0..n {
            let r = if i == 0 { 0.0 } else { x[i] - x[i - 1] };
            var = if var.is_nan() { if r * r > 0.0 { r * r } else { 1e-6 } } else { 0.97 * var + 0.03 * r * r };
            let sig_d = var.sqrt() * bpd.sqrt();
            let t24 = turn24[i].max(1.0);
            let hs = cc.half_spread(t24);
            cost[i] = cc.taker + hs + sig_d * (cc.q_usd / t24).sqrt() + cc.slip;
            hc[i] = hs.max(tick / bars.c[i]);
            if let (Some(hm), Some(hp)) = (&bars.hs_med, &bars.hs_p90) {
                let cm = bars.comm.as_ref().map(|v| v[i]).unwrap_or(0.0);
                cost[i] = cc.taker + cm + hm[i] + cc.slip;
                hc[i] = hp[i].max(tick / bars.c[i]);
            }
            floor_l[i] = 3.0 * tick / bars.c[i];
            let close = bars.ts[i] + bar_ms - 1;
            tier[i] = tier_of_day(close.div_euclid(DAY_MS) * DAY_MS);
        }
        let mut fill: Vec<f64> = (0..n).map(|i| cost[i.saturating_sub(1)]).collect();
        let mut maker = vec![cc.maker; n];
        if let Some(hf) = &bars.hs_fill {
            for i in 0..n {
                let cm = bars.comm.as_ref().map(|v| v[i]).unwrap_or(0.0);
                fill[i] = cc.taker + cm + hf[i] + cc.slip;
                maker[i] = cc.maker + cm;
            }
        }
        Series { bars, x, cost, fill, maker, min_turn: cc.min_turn, swap_abs: cc.swap_abs, hc, turn24, tier, floor_l, funding, bar_ms, start_ms }
    }

    pub fn eligible(&self, i: usize) -> bool {
        self.tier[i] > 0 && self.turn24[i] >= self.min_turn && self.bars.vol[i] > 0.0 && self.bars.ts[i] >= self.start_ms
    }
}

/// Outputs of one engine pass over one symbol.
#[derive(Default)]
pub struct PassOut {
    pub trades: Vec<Trade>,
    /// (tier, bucket, leg start ts, score) for completed legs after warm-up and study start
    pub legs: Vec<(u8, i64, LegScore)>,
    /// DC_H events: (theta index, rho index, new dir)
    pub hev: Vec<(usize, usize, i8)>,
    pub alarms: Vec<(usize, i8)>,
    pub lconf: Vec<(usize, i8)>,
    pub hmode: Vec<i8>,
    pub cstate: Vec<i8>,
}

fn open_pos(b: &mut Book, s: &Series, i: usize, dir: i8, entry: f64, cost_e: f64, pe: &PendEnter, intrabar: bool, out: &mut PassOut) {
    let stop = if b.spec.kind == Kind::TypeII { None } else { Some(entry - dir as f64 * b.spec.stop_mult * pe.dl) };
    let slot = if b.spec.emit {
        out.trades.push(Trade { emit: true, ..Default::default() });
        Some(out.trades.len() - 1)
    } else {
        None
    };
    if let Some(sl) = slot {
        b.tb.push(Tb { slot: sl, entry, dir, dl: pe.dl, start: i });
    }
    b.pos = Some(Pos {
        dir, entry, entry_i: i, entry_ts: s.bars.ts[i], sig_ts: s.bars.ts[pe.sig_i], cost_e, dl: pe.dl, deff: pe.deff, leg_low: pe.leg_low,
        tp: pe.tp, stop, pb_done: b.spec.kind == Kind::TypeII, best: dir as f64 * entry, mae: 0.0, mfe: 0.0, edge: pe.edge, bucket: pe.bucket,
        agree: pe.agree, tier: s.tier[pe.sig_i], turn24: s.turn24[pe.sig_i], sig: 0.0, intrabar, slot,
    });
}

fn close_pos(b: &mut Book, s: &Series, exit_px: f64, exit_i: usize, exit_ts: i64, cost_x: f64, why: u8, out: &mut PassOut) {
    let Some(p) = b.pos.take() else { return };
    let d = p.dir as f64;
    let gross = d * (exit_px - p.entry);
    let fs = funding_sum(&s.funding, p.entry_ts, exit_ts);
    let funding = if s.swap_abs { fs } else { d * fs };
    let net = gross - p.cost_e - cost_x - funding;
    let leg_low = p.leg_low.unwrap_or(p.entry);
    let a = p.best - d * leg_low;
    let eps_e = d * (p.entry - leg_low);
    let eps_x = p.best - d * exit_px;
    let t = Trade {
        book: b.spec.id, kind: b.spec.kind as u8, dir: p.dir, sig_ts: p.sig_ts, entry_ts: p.entry_ts, exit_ts, gross, cost_e: p.cost_e, cost_x,
        funding, net, dl: p.dl, deff: p.deff, edge: p.edge, a, eps_e, eps_x, mae: p.mae, mfe: p.mfe, hold: exit_i.saturating_sub(p.entry_i),
        reason: why, tier: p.tier, bucket: p.bucket, agree: p.agree, tb: 0, tb_bars: 0, turn24: p.turn24, sig: p.sig, emit: b.spec.emit,
    };
    match p.slot {
        Some(sl) => {
            let (tb, tbb) = (out.trades[sl].tb, out.trades[sl].tb_bars);
            out.trades[sl] = Trade { tb, tb_bars: tbb, ..t };
        }
        None => out.trades.push(t),
    }
}

/// Run one engine (and its books) over one series. `null_flip` replaces the closes by a sign-randomised path (legs only).
pub fn run_pass(s: &Series, cfg: &EngineCfg, specs: &[BookSpec], track_pinball: bool, detect: bool, null_seed: Option<u64>) -> PassOut {
    let n = s.bars.len();
    let mut out = PassOut::default();
    let mut eng = Engine::new(cfg.clone(), track_pinball);
    let mut books: Vec<Book> = if null_seed.is_some() { Vec::new() } else { specs.iter().cloned().map(Book::new).collect() };
    let need_fc = track_pinball || books.iter().any(|b| b.spec.kind == Kind::TypeI);
    let xs: Vec<f64> = match null_seed {
        None => s.x.clone(),
        Some(seed) => {
            let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
            let mut v = Vec::with_capacity(n);
            let mut acc = s.x[0];
            v.push(acc);
            for i in 1..n {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let sgn = if st & 1 == 1 { 1.0 } else { -1.0 };
                acc += sgn * (s.x[i] - s.x[i - 1]).abs();
                v.push(acc);
            }
            v
        }
    };
    if detect {
        out.hmode = vec![0; n];
        out.cstate = vec![0; n];
    }
    let (o, h, l) = (&s.bars.o, &s.bars.h, &s.bars.l);
    for i in 0..n {
        // ---------------- A. open of bar i: pending market orders, resting limits, TP
        if i > 0 {
            let (oi, hi, li) = (o[i].ln(), h[i].ln(), l[i].ln());
            for b in books.iter_mut() {
                if let Some(why) = b.p_exit.take() {
                    close_pos(b, s, oi, i, s.bars.ts[i], s.fill[i], why, &mut out);
                }
                if let Some(pe) = b.p_enter.take()
                    && b.pos.is_none() {
                        open_pos(b, s, i, pe.dir, oi, s.fill[i], &pe, false, &mut out);
                    }
                if b.pos.is_none()
                    && let Some(od) = b.order.clone() {
                        // a buy limit fills only if the low trades THROUGH level - haircut (sell: high through level + haircut)
                        let through = if od.dir > 0 { li < od.level - od.hc } else { hi > od.level + od.hc };
                        if through {
                            let fill = if od.dir > 0 { oi.min(od.level) } else { oi.max(od.level) };
                            let pe = PendEnter { dir: od.dir, leg_low: None, tp: None, sig_i: od.sig_i, edge: od.edge, bucket: od.bucket,
                                                 agree: false, dl: od.dl, deff: od.deff };
                            open_pos(b, s, i, od.dir, fill, s.maker[i], &pe, true, &mut out);
                            b.order = None;
                        }
                    }
                let mut tp_exit: Option<f64> = None;
                if let Some(p) = b.pos.as_mut() {
                    let d = p.dir as f64;
                    if p.intrabar && p.entry_i == i {
                        let xc = s.x[i];
                        p.mfe = p.mfe.max(d * (xc - p.entry));
                        p.mae = p.mae.max(-d * (xc - p.entry));
                    } else {
                        let (fav, adv) = if p.dir > 0 { (hi, li) } else { (li, hi) };
                        p.mfe = p.mfe.max(d * (fav - p.entry));
                        p.mae = p.mae.max(-d * (adv - p.entry));
                        if let Some(tp) = p.tp {
                            let hit = if p.dir > 0 { hi > tp + s.hc[i - 1] } else { li < tp - s.hc[i - 1] };
                            if hit && b.p_exit.is_none() {
                                tp_exit = Some(if p.dir > 0 { oi.max(tp) } else { oi.min(tp) });
                            }
                        }
                    }
                }
                if let Some(px) = tp_exit {
                    close_pos(b, s, px, i, s.bars.ts[i], s.maker[i], reason::TP, &mut out);
                }
            }
        }
        // ---------------- B. close of bar i
        let x = xs[i];
        let active = eng.pre(x);
        if detect {
            out.hmode[i] = eng.dch.mode;
            out.cstate[i] = eng.cu_state;
        }
        if !active {
            continue;
        }
        if detect && eng.alarm != 0 {
            out.alarms.push((i, eng.alarm));
        }
        // position checks on the close (Type I / GPS hard stop, half trail, best close)
        for b in books.iter_mut() {
            if let Some(p) = b.pos.as_mut() {
                let d = p.dir as f64;
                p.best = p.best.max(d * x);
                if b.p_exit.is_none() {
                    if let Some(st) = p.stop
                        && d * (x - st) <= 0.0 {
                            b.p_exit = Some(reason::STOP);
                        }
                    if b.spec.half && b.p_exit.is_none() && p.best - d * x >= 0.5 * p.dl {
                        b.p_exit = Some(reason::HALF);
                    }
                }
            }
        }
        let dco = eng.dc(x, s.floor_l[i]);
        if detect {
            out.hmode[i] = eng.dch.mode;
        }
        if let Some(ev) = &dco.h {
            if !ev.init && detect && eng.warm() {
                out.hev.push((ev.ext_t, i, ev.new_dir));
            }
            for b in books.iter_mut() {
                if let Some(p) = &b.pos
                    && p.dir != ev.new_dir && b.p_exit.is_none() {
                        b.p_exit = Some(reason::HTF);
                    }
                b.order = None;
            }
        }
        if let (Some(ev), Some(sc)) = (&dco.l, dco.leg) {
            // leg statistics (overshoot law, Type I skill): leg start = its confirmation bar
            if eng.warm() {
                let ci = ev.conf_t.min(n - 1);
                if s.bars.ts[ci] >= s.start_ms && s.tier[ci] > 0 && s.turn24[ci] >= s.min_turn {
                    out.legs.push((s.tier[ci], s.bars.ts[ci], sc));
                }
                if detect && s.bars.ts[i] >= s.start_ms && s.tier[i] > 0 {
                    out.lconf.push((i, ev.new_dir));
                }
            }
            let warm = eng.warm() && eng.dch.mode != 0;
            for b in books.iter_mut() {
                if let Some(p) = b.pos.as_mut()
                    && b.p_exit.is_none() {
                        if ev.leg_dir == p.dir {
                            b.p_exit = Some(reason::TRAIL);
                        } else if b.spec.kind != Kind::TypeII && !p.pb_done {
                            p.leg_low = Some(ev.extreme);
                            p.pb_done = true;
                            p.stop = None;
                        }
                    }
                b.order = None;
                if b.spec.kind == Kind::Gps {
                    b.gps_t0 = if eng.dch.mode != 0 && ev.new_dir == -eng.dch.mode { Some(i) } else { None };
                }
                let flat = b.pos.is_none() || b.p_exit.is_some();
                if b.spec.kind == Kind::TypeII && flat && warm && eng.leg_align && (!b.spec.agree || eng.cu_state == ev.new_dir) && s.eligible(i) {
                    let mdl = &eng.est[eng.leg_bucket];
                    let pp = if b.spec.tp_q > 0.0 { mdl.q(b.spec.tp_q) } else { f64::INFINITY };
                    let edge = mdl.edge(pp) * eng.leg_deff;
                    if edge > 2.0 * s.cost[i] {
                        let tp = if pp.is_finite() { Some(x + ev.new_dir as f64 * pp * eng.leg_deff) } else { None };
                        b.p_enter = Some(PendEnter { dir: ev.new_dir, leg_low: Some(ev.extreme), tp, sig_i: i, edge, bucket: eng.leg_bucket as u8,
                                                     agree: eng.cu_state == ev.new_dir, dl: eng.dcl.delta, deff: eng.leg_deff });
                    }
                }
            }
        }
        // forecast + Type I resting orders + GPS boundary
        let fc = if need_fc { eng.forecast(x) } else { None };
        let trend = eng.dch.mode;
        for b in books.iter_mut() {
            match b.spec.kind {
                Kind::TypeI => {
                    let mut keep = false;
                    if let Some(f) = &fc
                        && eng.warm() && trend != 0 && f.d == -trend && b.pos.is_none() && b.p_enter.is_none() && s.eligible(i) {
                            let bk = eng.bucket_for(-f.d);
                            let anti = eng.est[bk].edge(f64::INFINITY) * f.de;
                            if anti > s.maker[i] + s.cost[i] {
                                let mdl = &eng.est[eng.leg_bucket];
                                let qlev = f.ext + f.d as f64 * remaining_q(f.pi, b.spec.lim_q, |qq| mdl.excess_q(f.o, qq)) * f.de;
                                let same = b.order.as_ref().map(|od| od.leg_t == eng.dcl.conf_t).unwrap_or(false);
                                if same {
                                    let od = b.order.as_mut().unwrap();
                                    if (f.d as f64) * qlev < (f.d as f64) * od.level {
                                        od.level = qlev;
                                    }
                                    od.hc = s.hc[i];
                                } else {
                                    b.order = Some(Order { level: qlev, dir: -f.d, leg_t: eng.dcl.conf_t, dl: f.dl, deff: f.de, edge: anti,
                                                           bucket: bk as u8, hc: s.hc[i], sig_i: i });
                                }
                                keep = true;
                            }
                        }
                    if !keep {
                        b.order = None;
                    }
                }
                Kind::Gps => {
                    if let Some(t0) = b.gps_t0 {
                        let el = (i - t0) as f64;
                        if el > GPS_T || trend == 0 || eng.dcl.mode != -trend {
                            b.gps_t0 = None;
                        } else if b.pos.is_none() && b.p_enter.is_none() && eng.warm() && s.eligible(i) && el >= 1.0 {
                            let d = eng.dcl.mode as f64;
                            let drawup = -d * (x - eng.dcl.ext);
                            let bound = GPS_Z * eng.sig * (GPS_T - el).max(0.0).sqrt();
                            let bk = eng.bucket_for(-eng.dcl.mode);
                            let anti = eng.est[bk].edge(f64::INFINITY) * eng.leg_deff;
                            if drawup >= bound && anti > 2.0 * s.cost[i] {
                                b.p_enter = Some(PendEnter { dir: -eng.dcl.mode, leg_low: None, tp: None, sig_i: i, edge: anti, bucket: bk as u8,
                                                             agree: eng.cu_state == -eng.dcl.mode, dl: eng.dcl.delta, deff: eng.leg_deff });
                                b.gps_t0 = None;
                            }
                        }
                    }
                }
                Kind::TypeII => {}
            }
            // record sigma at entry for the record and update triple-barrier trackers
            if let Some(p) = b.pos.as_mut()
                && p.sig == 0.0 {
                    p.sig = eng.sig;
                }
            b.tb.retain(|t| {
                if i <= t.start {
                    return true;
                }
                let mv = t.dir as f64 * (x - t.entry);
                let el = i - t.start;
                let lab = if mv >= t.dl { Some(1i8) } else if mv <= -t.dl { Some(-1) } else if el >= TB_BARS { Some(0) } else { None };
                match lab {
                    Some(v) => {
                        out.trades[t.slot].tb = v;
                        out.trades[t.slot].tb_bars = el;
                        false
                    }
                    None => true,
                }
            });
        }
    }
    // end of data (delisting or study end): close at the last close
    if n > 0 {
        let last = n - 1;
        for b in books.iter_mut() {
            if b.pos.is_some() {
                close_pos(b, s, s.x[last], last, s.bars.ts[last] + s.bar_ms, s.cost[last], reason::END, &mut out);
            }
        }
    }
    // drop emitted placeholders that never got filled with a trade (cannot happen: every open is closed above)
    out.trades.retain(|t| t.entry_ts != 0);
    out
}

/// Detection statistics of DC_H legs from one pass (H-DCX-8): rows (theta, rho, dir, lag_dc, lag_cu (-1 = miss),
/// wrong_dc, wrong_cu, leg_bars, cu_before_dc).
pub fn detection_rows(p: &PassOut) -> Vec<[i64; 9]> {
    let mut rows = Vec::new();
    for k in 0..p.hev.len().saturating_sub(1) {
        let (th, rho, d) = p.hev[k];
        let th_next = p.hev[k + 1].0;
        if th_next <= th || rho < th {
            continue;
        }
        let lag_dc = (rho - th) as i64;
        let lag_cu = p.alarms.iter().find(|(t, a)| *t >= th && *t < th_next && *a == d).map(|(t, _)| (*t - th) as i64).unwrap_or(-1);
        let mut wdc = 0i64;
        let mut wcu = 0i64;
        for t in th..th_next.min(p.hmode.len()) {
            if p.hmode[t] == -d {
                wdc += 1;
            }
            if p.cstate[t] == -d {
                wcu += 1;
            }
        }
        let before = (lag_cu >= 0 && lag_cu < lag_dc) as i64;
        rows.push([th as i64, rho as i64, d as i64, lag_dc, lag_cu, wdc, wcu, (th_next - th) as i64, before]);
    }
    rows
}

/// H-DCX-10: share of DC_L confirmations with a same-sign CUSUM alarm within +-w bars, real vs circularly shifted alarms.
pub fn cooccurrence(p: &PassOut, n: usize, w: usize, shift: usize) -> (usize, usize, usize) {
    let mut up: Vec<usize> = p.alarms.iter().filter(|a| a.1 > 0).map(|a| a.0).collect();
    let mut dn: Vec<usize> = p.alarms.iter().filter(|a| a.1 < 0).map(|a| a.0).collect();
    let near = |v: &Vec<usize>, t: usize| {
        let lo = t.saturating_sub(w);
        let k = v.partition_point(|x| *x < lo);
        k < v.len() && v[k] <= t + w
    };
    let (mut nr, mut ns) = (0, 0);
    let mut up_s: Vec<usize> = up.iter().map(|t| (t + shift) % n.max(1)).collect();
    let mut dn_s: Vec<usize> = dn.iter().map(|t| (t + shift) % n.max(1)).collect();
    up.sort_unstable();
    dn.sort_unstable();
    up_s.sort_unstable();
    dn_s.sort_unstable();
    for &(t, d) in &p.lconf {
        if near(if d > 0 { &up } else { &dn }, t) {
            nr += 1;
        }
        if near(if d > 0 { &up_s } else { &dn_s }, t) {
            ns += 1;
        }
    }
    (p.lconf.len(), nr, ns)
}

pub fn check_manifest_tf(src: &str, tf: &str) -> Result<(i64, usize)> {
    let ms = |s: &str| -> Result<i64> {
        Ok(match s {
            "1m" => 60_000,
            "5m" => 300_000,
            "15m" => 900_000,
            "1h" => 3_600_000,
            "4h" => 14_400_000,
            _ => bail!("unknown timeframe {s}"),
        })
    };
    let (a, b) = (ms(src)?, ms(tf)?);
    if b % a != 0 {
        bail!("{tf} is not a multiple of {src}");
    }
    Ok((a, (b / a) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_forms() {
        assert_eq!(solve_g(1.0), 0.0);
        let x = solve_g(1.28);
        assert!(((x.exp_m1() / x) - 1.28).abs() < 1e-9);
        assert!((pi_retr(0.0, 0.3) - 0.3).abs() < 1e-12);
        assert!(pi_retr(x, 0.3) < 0.3); // with-trend drift: a given retracement is less likely to complete
        assert_eq!(remaining_q(0.6, 0.5, |_| 9.0), 0.0);
    }

    #[test]
    fn overshoot_prior_mean_one_and_rolling() {
        let mut m = Overshoot::new(30, 20);
        assert!((m.mean() - 1.0).abs() < 1e-12);
        assert!((m.edge(f64::INFINITY)).abs() < 1e-12);
        for _ in 0..30 {
            m.add(2.0);
        }
        assert_eq!(m.len(), 30);
        assert!((m.mean() - 2.0).abs() < 1e-12);
        assert!((m.q(0.5) - 2.0).abs() < 1e-12);
        assert!((m.excess_q(1.0, 0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dc_machine_zigzag() {
        let mut dc = Dc::default();
        let path = [0.0, 0.5, 1.2, 1.0, 0.1, -0.3, 0.8];
        let mut evs = Vec::new();
        for (t, x) in path.iter().enumerate() {
            if let Some(e) = dc.update(t, *x, 1.0) {
                evs.push(e);
            }
        }
        assert!(evs[0].init && evs[0].new_dir == 1 && evs[0].t == 2);
        assert_eq!(evs[1].leg_dir, 1);
        assert_eq!(evs[1].extreme, 1.2);
        assert!((evs[1].overshoot - 0.0).abs() < 1e-12); // extreme reached at the confirmation bar
        assert_eq!(evs[1].t, 4);
        assert_eq!(evs[2].new_dir, 1);
        assert!((evs[2].overshoot - 0.4).abs() < 1e-12); // conf 0.1 -> low -0.3
    }

    fn rw_series(n: usize, seed: u64, drift: f64) -> Series {
        let mut st = seed | 1;
        let mut norm = || {
            // Box-Muller from xorshift uniforms
            let mut u = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                ((st >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        };
        let mut b = Bars::default();
        let mut x = 100f64.ln();
        for i in 0..n {
            let o = x;
            x += drift + 0.002 * norm();
            b.ts.push(1_735_689_600_000 + i as i64 * 300_000);
            b.o.push(o.exp());
            b.h.push(o.max(x).exp() * 1.0005);
            b.l.push(o.min(x).exp() * 0.9995);
            b.c.push(x.exp());
            b.turn.push(1e9);
            b.vol.push(1.0);
        }
        Series::new(b, Vec::new(), 1e-8, 300_000, 0, |_| 1)
    }

    #[test]
    fn random_walk_overshoot_near_one_and_trades_close() {
        let s = rw_series(200_000, 7, 0.0);
        let specs = vec![BookSpec { id: 0, kind: Kind::TypeII, agree: false, half: false, tp_q: 0.0, lim_q: 0.5, stop_mult: 1.0, emit: true },
                         BookSpec { id: 1, kind: Kind::TypeI, agree: false, half: false, tp_q: 0.0, lim_q: 0.5, stop_mult: 1.0, emit: false }];
        let p = run_pass(&s, &EngineCfg::page(1.5, 3.0, 14.0), &specs, true, true, None);
        let rho: Vec<f64> = p.legs.iter().map(|l| l.2.rho).collect();
        let m = rho.iter().sum::<f64>() / rho.len() as f64;
        assert!(rho.len() > 1000, "legs {}", rho.len());
        assert!((m - 1.0).abs() < 0.12, "RW nu/delta_eff {m}");
        for t in &p.trades {
            assert!(t.exit_ts >= t.entry_ts && t.entry_ts > t.sig_ts);
            assert!((t.a - t.eps_e - t.eps_x - t.gross).abs() < 1e-9);
        }
        // the null path keeps |r| and drops the sign
        let q = run_pass(&s, &EngineCfg::page(1.5, 3.0, 14.0), &[], false, false, Some(3));
        assert!(q.trades.is_empty() && !q.legs.is_empty());
    }

    #[test]
    fn cost_cfg_default_is_dcx_and_cfd_spread_fills() {
        // default config: fill at bar i's open costs the predicted cost of the signal bar (DCX behaviour)
        let s = rw_series(3_000, 5, 0.0);
        for i in 1..s.bars.len() {
            assert_eq!(s.fill[i], s.cost[i - 1]);
            assert_eq!(s.maker[i], MAKER);
        }
        // per-bar spread columns (CFD ticks): fills pay comm + the bar's first-quote half-spread + slip; limits pay comm
        let mut b = s.bars.clone();
        let n = b.len();
        b.hs_fill = Some((0..n).map(|i| 1e-4 + 1e-6 * (i % 7) as f64).collect());
        b.hs_med = Some(vec![0.8e-4; n]);
        b.hs_p90 = Some(vec![1.5e-4; n]);
        b.comm = Some(vec![0.2e-4; n]);
        let cc = CostCfg { taker: 0.0, maker: 0.0, slip: 0.5e-4, min_turn: 0.0, swap_abs: true, ..CostCfg::default() };
        let c = Series::with_costs(b, vec![(1_735_689_600_000 + 1_000 * 300_000, 2e-4)], 1e-8, 300_000, 0, |_| 1, &cc);
        let hf = c.bars.hs_fill.as_ref().unwrap();
        for i in 0..n {
            assert!((c.fill[i] - (0.2e-4 + hf[i] + 0.5e-4)).abs() < 1e-15);
            assert!((c.cost[i] - (0.2e-4 + 0.8e-4 + 0.5e-4)).abs() < 1e-15);
            assert!((c.maker[i] - 0.2e-4).abs() < 1e-15);
            assert!((c.hc[i] - 1.5e-4).abs() < 1e-15);
        }
        let specs = vec![BookSpec { id: 0, kind: Kind::TypeII, agree: false, half: false, tp_q: 0.0, lim_q: 0.5, stop_mult: 1.0, emit: true }];
        let p = run_pass(&c, &EngineCfg::page(1.5, 3.0, 14.0), &specs, false, false, None);
        let sw = 1_735_689_600_000 + 1_000 * 300_000;
        for t in &p.trades {
            let i = c.bars.ts.iter().position(|v| *v == t.entry_ts).unwrap();
            assert!((t.cost_e - c.fill[i]).abs() < 1e-15);
            // swap is a cost for longs and shorts alike
            let crossed = t.entry_ts < sw && t.exit_ts >= sw;
            assert!((t.funding - if crossed { 2e-4 } else { 0.0 }).abs() < 1e-15);
        }
    }

    #[test]
    fn next_open_fill() {
        let s = rw_series(5_000, 11, 0.0005);
        let specs = vec![BookSpec { id: 0, kind: Kind::TypeII, agree: false, half: false, tp_q: 0.0, lim_q: 0.5, stop_mult: 1.0, emit: true }];
        let p = run_pass(&s, &EngineCfg::page(1.5, 3.0, 14.0), &specs, false, false, None);
        for t in &p.trades {
            let i = s.bars.ts.iter().position(|v| *v == t.entry_ts).unwrap();
            assert_eq!(s.bars.ts[i - 1], t.sig_ts);
        }
    }
}
