//! SHMM bar engine: the drift-skewed, Bollinger-informed grid of block SHMM (research/hypotheses.yaml, operational
//! clarification of 2026-12-20) replayed on Bybit 5m klines. Research only: no network, no orders, no keys.
//!
//! Per symbol, every config runs on the same precomputed series:
//! * decisions at each 5m close; the orders are live for the next bar only (one-bar latency);
//! * **fills (pessimistic, trade-through)**: an ask at `a` fills iff the bar's high >= a + 1 tick and the bar's turnover is
//!   at least `min_turn_mult` x the order notional; bids symmetric; fill at the level, maker fee; several levels and both sides
//!   may fill in one bar; asks / bids are clamped post-only to at least prev close + 1 tick / at most prev close - 1 tick;
//! * **grid** (mode `Grid`): re-centred on the first bar of each active UTC day: c = EMA(ln close, half-life hc) +
//!   m_hat x hc (m_hat = mu_hat_30d / 30 d), sigma_1h = sqrt(12) x max(robust sd of 5m log returns over 24 h, over 4 h),
//!   floor 20 bp, lot = lot_usd x lots / prev close; between re-centres c(t) = c + m_hat (t - t_rc);
//!   r = c - omega (q - q*) sigma; ask j = r + (max(x_min, k) + (j - 1) g_eff) sigma for j <= min(J, Q_short + q), bid j
//!   symmetric for j <= min(J, Q_long - q); g_eff = max(g, 2 c_rt / max(1 - VR_hat, 0.05) / sigma);
//!   q* = clip(w_mu x 3 x qn, -Q_short, Q_long), qn = (mu_hat / sigma_30d^2) / M (computed upstream);
//! * mode `Peg` (WMQ D baselines): symmetric quotes at k sigma around the previous close, omega 0, no drift;
//! * **stop**: after the bar's fills, a short is bought back if the high reaches r + (max(x_min, k) + (J - 1) g_eff +
//!   k_stop) sigma (a long sold symmetrically) at max(stop, open) (min for longs) + taker + slippage; no quotes until the
//!   next re-centre;
//! * **gate** (H-SHMM-4 / tier C): while the config's gate bit is on (known at the decision time from the 15m gate
//!   series), asks are cancelled and q* = 0;
//! * funding -inventory x close x rate at each settlement inside the bar; a symbol leaving the active set (DCX tier 4-6
//!   and the evaluation window) or ending is flattened at its last close (taker + slippage);
//! * symbol-day P&L = marked equity change over the UTC day; markout = sum over fills of the 1 h (12-bar) post-fill move,
//!   inventory = trading P&L - markout.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use at_dcx::Bars;

pub const DAY_MS: i64 = 86_400_000;
pub const BAR_MS: i64 = 300_000;
pub const GATE_MS: i64 = 900_000;
pub const MARK_BARS: usize = 12;
pub const NC: usize = 14;
pub const COLS: [&str; NC] = ["n", "net", "net2", "markout", "inventory", "fees", "funding", "exitcost", "invpen", "fills", "stops",
                              "min_net", "net_out", "inv_usd_end"];
pub const SD_COLS: [&str; 13] = ["cfg", "sym", "day", "net", "markout", "inventory", "fees", "funding", "exitcost", "fills", "stops",
                                 "q_end", "inv_usd_end"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Grid,
    Peg,
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub id: usize,
    pub mode: Mode,
    pub k: f64,
    pub g: f64,
    pub j: usize,
    pub w_mu: f64,
    pub q_long: f64,
    pub q_short: f64,
    pub omega: f64,
    pub k_stop: f64,
    pub drift_centre: bool,
    pub gate_bits: u8,
    pub lots: f64,
    pub cost_mult: f64,
    pub emit: bool,
}

#[derive(Clone, Debug)]
pub struct Global {
    pub maker: f64,
    pub taker: f64,
    pub slip: f64,
    pub c_rt: f64,
    pub lot_usd: f64,
    pub min_turn_mult: f64,
    pub hs_a: f64,
    pub hs_b: f64,
    pub x_min: f64,
    pub hc_h: f64,
    pub sigma_floor: f64,
    pub day0_ms: i64,
    pub start_day: i64,
    pub end_day: i64,
}

impl Default for Global {
    fn default() -> Self {
        Global { maker: 2.0e-4, taker: 5.5e-4, slip: 2.0e-4, c_rt: 4.0e-4, lot_usd: 5.0, min_turn_mult: 5.0, hs_a: 6.21, hs_b: -0.309,
                 x_min: 0.75, hc_h: 4.0, sigma_floor: 0.002, day0_ms: 0, start_day: 0, end_day: i64::MAX }
    }
}

/// Inputs of one symbol beyond its bars.
#[derive(Clone, Debug, Default)]
pub struct SymExtra {
    pub tick: f64,
    pub tier_row: Vec<u8>,
    pub funding: Vec<(i64, f64)>,
    /// (known-from ms, mu_hat over 30 d (log), qn)
    pub mu: Vec<(i64, f64, f64)>,
    /// (known-from ms, VR_hat)
    pub vr: Vec<(i64, f64)>,
    /// 15m gate bits from gate_t0 (bit 0 = CUSUM, bit 1 = MS), value j known at gate_t0 + (j + 1) x 15 min
    pub gate_t0: i64,
    pub gate: Vec<u8>,
    /// event windows (start ms, end ms, global event id) on bar close times
    pub windows: Vec<(i64, i64, usize)>,
}

/// Config-independent per-bar series.
pub struct Pre {
    pub n: usize,
    pub day: Vec<i64>,
    pub active: Vec<bool>,
    pub lc: Vec<f64>,
    pub lh_t: Vec<f64>,
    pub ll_t: Vec<f64>,
    pub lh: Vec<f64>,
    pub ll: Vec<f64>,
    pub ema: Vec<f64>,
    pub sig_rc: Vec<f64>,
    pub turn24: Vec<f64>,
    pub fund: Vec<f64>,
    pub gate: Vec<u8>,
    pub win: Vec<usize>,
    /// at re-centre bars: mu_hat_30d, qn, VR_hat (NaN elsewhere / unknown)
    pub mu_rc: Vec<f64>,
    pub qn_rc: Vec<f64>,
    pub vr_rc: Vec<f64>,
}

fn robust_sd(x: &mut [f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        return f64::NAN;
    }
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if n % 2 == 1 { x[n / 2] } else { 0.5 * (x[n / 2 - 1] + x[n / 2]) };
    let mut d: Vec<f64> = x.iter().map(|v| (v - med).abs()).collect();
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = if n % 2 == 1 { d[n / 2] } else { 0.5 * (d[n / 2 - 1] + d[n / 2]) };
    1.4826 * mad
}

pub fn lookup<T: Copy>(v: &[(i64, T)], t: i64) -> Option<T> {
    let k = v.partition_point(|x| x.0 <= t);
    if k == 0 { None } else { Some(v[k - 1].1) }
}

pub fn precompute(b: &Bars, x: &SymExtra, g: &Global) -> Pre {
    let n = b.len();
    let day: Vec<i64> = b.ts.iter().map(|t| (t - g.day0_ms).div_euclid(DAY_MS)).collect();
    let active: Vec<bool> = day
        .iter()
        .map(|&d| d >= g.start_day && d <= g.end_day && d >= 0 && (d as usize) < x.tier_row.len() && matches!(x.tier_row[d as usize], 4..=6))
        .collect();
    let lc: Vec<f64> = b.c.iter().map(|v| v.ln()).collect();
    let lh: Vec<f64> = b.h.iter().map(|v| v.ln()).collect();
    let ll: Vec<f64> = b.l.iter().map(|v| v.ln()).collect();
    let lh_t: Vec<f64> = b.h.iter().map(|v| if v - x.tick > 0.0 { (v - x.tick).ln() } else { f64::NEG_INFINITY }).collect();
    let ll_t: Vec<f64> = b.l.iter().map(|v| (v + x.tick).ln()).collect();
    let alpha = 1.0 - 0.5f64.powf(1.0 / (g.hc_h * 12.0));
    let mut ema = vec![0.0; n];
    for i in 0..n {
        ema[i] = if i == 0 { lc[0] } else { ema[i - 1] + alpha * (lc[i] - ema[i - 1]) };
    }
    let mut sig_rc = vec![f64::NAN; n];
    for i in 1..n {
        if day[i] != day[i - 1] && active[i] {
            let lo24 = i.saturating_sub(288).max(1);
            let lo4 = i.saturating_sub(48).max(1);
            let mut r24: Vec<f64> = (lo24..i).map(|k| lc[k] - lc[k - 1]).collect();
            let mut r4: Vec<f64> = (lo4..i).map(|k| lc[k] - lc[k - 1]).collect();
            let s = robust_sd(&mut r24).max(robust_sd(&mut r4));
            let s1h = if s.is_finite() { s * 12f64.sqrt() } else { f64::NAN };
            sig_rc[i] = if s1h.is_finite() { s1h.max(g.sigma_floor) } else { f64::NAN };
        }
    }
    let mut cum = vec![0.0; n + 1];
    for i in 0..n {
        cum[i + 1] = cum[i] + b.turn[i];
    }
    let turn24: Vec<f64> = (0..n).map(|i| cum[i] - cum[i.saturating_sub(288)]).collect();
    let mut fund = vec![0.0; n];
    for &(tf, r) in &x.funding {
        // bar whose interval (ts, ts + 5 min] contains the settlement
        let k = b.ts.partition_point(|&t| t < tf);
        if k > 0 {
            let i = k - 1;
            if tf <= b.ts[i] + BAR_MS {
                fund[i] += r;
            }
        }
    }
    let gate: Vec<u8> = b
        .ts
        .iter()
        .map(|&t| {
            if x.gate.is_empty() {
                return 0;
            }
            let j = (t - x.gate_t0).div_euclid(GATE_MS) - 1;
            if j >= 0 && (j as usize) < x.gate.len() { x.gate[j as usize] } else { 0 }
        })
        .collect();
    let mut win = vec![usize::MAX; n];
    for &(s, e, id) in &x.windows {
        let a = b.ts.partition_point(|&t| t + BAR_MS < s);
        let z = b.ts.partition_point(|&t| t + BAR_MS < e);
        for w in win.iter_mut().take(z).skip(a) {
            *w = id;
        }
    }
    let mut mu_rc = vec![f64::NAN; n];
    let mut qn_rc = vec![f64::NAN; n];
    let mut vr_rc = vec![f64::NAN; n];
    let mu2: Vec<(i64, (f64, f64))> = x.mu.iter().map(|v| (v.0, (v.1, v.2))).collect();
    for i in 0..n {
        if sig_rc[i].is_finite() {
            if let Some((m, q)) = lookup(&mu2, b.ts[i]) {
                mu_rc[i] = m;
                qn_rc[i] = q;
            }
            if let Some(v) = lookup(&x.vr, b.ts[i]) {
                vr_rc[i] = v;
            }
        }
    }
    Pre { n, day, active, lc, lh_t, ll_t, lh, ll, ema, sig_rc, turn24, fund, gate, win, mu_rc, qn_rc, vr_rc }
}

#[derive(Default, Clone, Copy)]
struct DayAcc {
    markout: f64,
    fees: f64,
    funding: f64,
    exitcost: f64,
    invpen: f64,
    fills: f64,
    stops: f64,
    net_out: f64,
}

pub struct SymOut {
    /// rows of (day, [NC]) per config index
    pub days: Vec<Vec<(i64, [f64; NC])>>,
    /// (cfg index, event id, net)
    pub events: Vec<(usize, usize, f64)>,
    pub symday: Vec<[f64; 13]>,
}

pub fn half_spread(g: &Global, turn24: f64) -> f64 {
    0.5 * (g.hs_a + g.hs_b * turn24.max(1.0).ln()).exp() * 1e-4
}

/// Run every config on one symbol.
pub fn run_symbol(b: &Bars, x: &SymExtra, p: &Pre, cfgs: &[Cfg], g: &Global, sym_idx: usize) -> SymOut {
    let mut out = SymOut { days: vec![Vec::new(); cfgs.len()], events: Vec::new(), symday: Vec::new() };
    for (ci, cf) in cfgs.iter().enumerate() {
        let mut ev: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
        sim(b, x, p, cf, g, sym_idx, ci, &mut out, &mut ev);
        for (id, v) in ev {
            out.events.push((ci, id, v));
        }
    }
    out
}

fn sim(b: &Bars, x: &SymExtra, p: &Pre, cf: &Cfg, g: &Global, sym_idx: usize, ci: usize, out: &mut SymOut,
       ev: &mut std::collections::BTreeMap<usize, f64>) {
    let n = p.n;
    let cm = cf.cost_mult;
    let (maker, taker, slip) = (g.maker * cm, g.taker * cm, g.slip * cm);
    let base = g.x_min.max(cf.k);
    let mut inv = 0.0f64;
    let mut cash = 0.0f64;
    let mut lot_qty = 0.0f64;
    let mut c_rc = 0.0f64;
    let mut t_rc = 0i64;
    let mut sig = f64::NAN;
    let mut mhat = 0.0f64;
    let mut qstar = 0.0f64;
    let mut geff = cf.g;
    let mut stopped = true;
    let mut day_on = false;
    let mut eq_start = 0.0f64;
    let mut eq_prev = 0.0f64;
    let mut acc = DayAcc::default();
    let hc_ms = (g.hc_h * 3_600_000.0) as i64;
    for i in 1..n {
        let new_day = p.day[i] != p.day[i - 1];
        if new_day && day_on {
            finalize(&mut out.days[ci], p.day[i - 1], cash + inv * b.c[i - 1], eq_start, &acc, inv, lot_qty, b.c[i - 1], cf, sym_idx,
                     &mut out.symday);
            day_on = false;
        }
        if !p.active[i] {
            continue;
        }
        let pprev = b.c[i - 1];
        if new_day || !day_on {
            // a day becomes active only on its first bar (re-centre needs sigma)
            if !new_day || !p.sig_rc[i].is_finite() {
                continue;
            }
            day_on = true;
            acc = DayAcc::default();
            eq_start = cash + inv * pprev;
            eq_prev = eq_start;
            sig = p.sig_rc[i];
            let t = b.ts[i];
            let (mu30, qn) = if p.mu_rc[i].is_finite() && p.qn_rc[i].is_finite() { (p.mu_rc[i], p.qn_rc[i]) } else { (0.0, 0.0) };
            mhat = if cf.drift_centre { mu30 / (30.0 * DAY_MS as f64) } else { 0.0 };
            c_rc = p.ema[i - 1] + mhat * hc_ms as f64;
            t_rc = t;
            lot_qty = g.lot_usd * cf.lots / pprev;
            qstar = (cf.w_mu * 3.0 * qn).clamp(-cf.q_short, cf.q_long);
            let vr = if p.vr_rc[i].is_finite() { p.vr_rc[i] } else { 1.0 };
            geff = if cf.mode == Mode::Grid { cf.g.max(2.0 * g.c_rt * cm / (1.0 - vr).max(0.05) / sig) } else { cf.g };
            stopped = false;
        }
        let t = b.ts[i];
        let gate_on = cf.gate_bits != 0 && (p.gate[i] & cf.gate_bits) != 0;
        let qs = if gate_on { 0.0 } else { qstar };
        let q = if lot_qty > 0.0 { inv / lot_qty } else { 0.0 };
        let centre = match cf.mode {
            Mode::Grid => c_rc + mhat * (t - t_rc) as f64,
            Mode::Peg => p.lc[i - 1],
        };
        let r = centre - cf.omega * (q - qs) * sig;
        let na = if stopped || gate_on { 0 } else { ((cf.q_short + q + 1e-9).floor().max(0.0) as usize).min(cf.j) };
        let nb = if stopped { 0 } else { ((cf.q_long - q + 1e-9).floor().max(0.0) as usize).min(cf.j) };
        let la_min = (pprev + x.tick).ln();
        let lb_max = if pprev - x.tick > 0.0 { (pprev - x.tick).ln() } else { f64::NEG_INFINITY };
        let notional = lot_qty * pprev;
        let vol_ok = b.turn[i] >= g.min_turn_mult * notional;
        let mk = (i + MARK_BARS).min(n - 1);
        if vol_ok {
            for jj in 0..na {
                let la = (r + (base + jj as f64 * geff) * sig).max(la_min);
                if p.lh_t[i] >= la {
                    let px = la.exp();
                    cash += px * lot_qty;
                    inv -= lot_qty;
                    let fee = maker * px * lot_qty;
                    cash -= fee;
                    acc.fees += fee;
                    acc.markout += lot_qty * (px - b.c[mk]);
                    acc.fills += 1.0;
                } else {
                    break;
                }
            }
            for jj in 0..nb {
                let lb = (r - (base + jj as f64 * geff) * sig).min(lb_max);
                if p.ll_t[i] <= lb {
                    let px = lb.exp();
                    cash -= px * lot_qty;
                    inv += lot_qty;
                    let fee = maker * px * lot_qty;
                    cash -= fee;
                    acc.fees += fee;
                    acc.markout += lot_qty * (b.c[mk] - px);
                    acc.fills += 1.0;
                } else {
                    break;
                }
            }
        }
        // exchange-side stop (checked after the bar's fills: worst case)
        if !stopped && inv.abs() > 1e-12 {
            let span = (base + (cf.j.max(1) - 1) as f64 * geff + cf.k_stop) * sig;
            let slip_eff = slip + if cf.lots > 1.0 { half_spread(g, p.turn24[i]) * cf.lots.sqrt() * cm } else { 0.0 };
            if inv < 0.0 && p.lh[i] >= r + span {
                let px = (r + span).exp().max(b.o[i]);
                let qty = -inv;
                cash -= px * qty;
                let cost = (taker + slip_eff) * px * qty;
                cash -= cost;
                acc.exitcost += cost;
                inv = 0.0;
                stopped = true;
                acc.stops += 1.0;
            } else if inv > 0.0 && p.ll[i] <= r - span {
                let px = (r - span).exp().min(b.o[i]);
                let qty = inv;
                cash += px * qty;
                let cost = (taker + slip_eff) * px * qty;
                cash -= cost;
                acc.exitcost += cost;
                inv = 0.0;
                stopped = true;
                acc.stops += 1.0;
            }
        }
        if p.fund[i] != 0.0 && inv != 0.0 {
            let f = -inv * b.c[i] * p.fund[i];
            cash += f;
            acc.funding += f;
        }
        acc.invpen += sig * sig / 12.0 * (inv * b.c[i]).powi(2);
        // flatten when the active stretch ends (next bar inactive / another day not active / data end)
        let last = i + 1 == n || (p.day[i + 1] != p.day[i] && !p.active[i + 1]);
        if last && inv != 0.0 {
            let px = b.c[i];
            let slip_eff = slip + if cf.lots > 1.0 { half_spread(g, p.turn24[i]) * cf.lots.sqrt() * cm } else { 0.0 };
            cash += inv * px;
            let cost = (taker + slip_eff) * px * inv.abs();
            cash -= cost;
            acc.exitcost += cost;
            inv = 0.0;
        }
        let eq = cash + inv * b.c[i];
        let de = eq - eq_prev;
        eq_prev = eq;
        if p.win[i] != usize::MAX {
            *ev.entry(p.win[i]).or_insert(0.0) += de;
        } else {
            acc.net_out += de;
        }
        if i + 1 == n && day_on {
            finalize(&mut out.days[ci], p.day[i], eq, eq_start, &acc, inv, lot_qty, b.c[i], cf, sym_idx, &mut out.symday);
            day_on = false;
        }
    }
}

fn finalize(days: &mut Vec<(i64, [f64; NC])>, day: i64, eq: f64, eq_start: f64, a: &DayAcc, inv: f64, lot_qty: f64, px: f64, cf: &Cfg,
            sym_idx: usize, symday: &mut Vec<[f64; 13]>) {
    let net = eq - eq_start;
    let trading = net - a.funding + a.fees + a.exitcost;
    let inventory = trading - a.markout;
    let inv_usd = (inv * px).abs();
    days.push((day, [1.0, net, net * net, a.markout, inventory, a.fees, a.funding, a.exitcost, a.invpen, a.fills, a.stops, net, a.net_out,
                     inv_usd]));
    if cf.emit {
        let q = if lot_qty > 0.0 { inv / lot_qty } else { 0.0 };
        symday.push([cf.id as f64, sym_idx as f64, day as f64, net, a.markout, inventory, a.fees, a.funding, a.exitcost, a.fills, a.stops, q,
                     inv_usd]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bars(c: &[f64], h: &[f64], l: &[f64], t0: i64) -> Bars {
        let n = c.len();
        Bars { ts: (0..n as i64).map(|i| t0 + i * BAR_MS).collect(), o: c.to_vec(), h: h.to_vec(), l: l.to_vec(), c: c.to_vec(),
               turn: vec![1e6; n], vol: vec![1.0; n], ..Default::default() }
    }

    #[test]
    fn flat_market_no_fills_and_zero_pnl() {
        let n = 288 * 3;
        let c: Vec<f64> = (0..n).map(|i| 1.0 + 0.001 * ((i as f64) * 0.7).sin()).collect();
        let b = bars(&c, &c, &c, 0);
        let x = SymExtra { tick: 0.0001, tier_row: vec![5; 3], ..Default::default() };
        let g = Global { start_day: 0, end_day: 10, ..Default::default() };
        let p = precompute(&b, &x, &g);
        let cf = Cfg { id: 0, mode: Mode::Grid, k: 2.5, g: 1.5, j: 2, w_mu: 0.0, q_long: 1.0, q_short: 3.0, omega: 0.25, k_stop: 2.0,
                       drift_centre: true, gate_bits: 0, lots: 1.0, cost_mult: 1.0, emit: true };
        let o = run_symbol(&b, &x, &p, &[cf], &g, 0);
        let tot: f64 = o.days[0].iter().map(|d| d.1[1]).sum();
        let fills: f64 = o.days[0].iter().map(|d| d.1[9]).sum();
        assert_eq!(fills, 0.0);
        assert!(tot.abs() < 1e-12);
        // day 0 cannot be active (re-centre needs a previous bar at the day's first bar), days 1 and 2 are
        assert_eq!(o.days[0].len(), 2);
    }

    fn warm(n: usize) -> Vec<f64> {
        (0..n).map(|i| if i < 288 { 1.0 + if i % 2 == 0 { 0.001 } else { -0.001 } } else { 1.0 }).collect()
    }

    #[test]
    fn round_trip_books_spread_minus_fees() {
        // day 0 warm-up (alternating +-0.1 %), day 1 flat at 1.0 with one spike up and one dip
        let n = 288 * 2 + 10;
        let c = warm(n);
        let mut h = c.clone();
        let mut l = c.clone();
        let i0 = 288 + 5;
        h[i0] = 1.2;
        l[i0 + 2] = 0.8;
        let b = bars(&c, &h, &l, 0);
        let x = SymExtra { tick: 0.0001, tier_row: vec![5; 3], ..Default::default() };
        let g = Global { start_day: 0, end_day: 10, ..Default::default() };
        let p = precompute(&b, &x, &g);
        let cf = Cfg { id: 0, mode: Mode::Peg, k: 1.0, g: 1.0, j: 1, w_mu: 0.0, q_long: 1.0, q_short: 1.0, omega: 0.0, k_stop: 50.0,
                       drift_centre: false, gate_bits: 0, lots: 1.0, cost_mult: 1.0, emit: true };
        let o = run_symbol(&b, &x, &p, std::slice::from_ref(&cf), &g, 0);
        let d = &o.days[0];
        let fills: f64 = d.iter().map(|r| r.1[9]).sum();
        assert_eq!(fills, 2.0);
        let net: f64 = d.iter().map(|r| r.1[1]).sum();
        let sig = p.sig_rc[288];
        let (ask, bid) = (sig.exp(), (-sig).exp());
        let qty = 5.0 / c[287];
        let expect = qty * (ask - bid) - 2.0e-4 * qty * (ask + bid);
        assert!((net - expect).abs() < 1e-9, "net {net} expect {expect}");
        for r in d {
            let a = r.1;
            assert!((a[1] - (a[3] + a[4] - a[5] + a[6] - a[7])).abs() < 1e-9);
        }
    }

    #[test]
    fn short_stop_fills_at_open_on_a_gap() {
        let n = 288 * 2 + 20;
        let mut c = warm(n);
        let i0 = 288 + 3;
        let mut h = c.clone();
        h[i0] = 1.015; // the first ask (about 1.0103) fills, the stop (about 1.034) does not
        for k in i0 + 1..n {
            c[k] = if k < i0 + 5 { 1.012 } else { 2.0 };
        }
        h[(i0 + 1)..n].copy_from_slice(&c[(i0 + 1)..n]);
        let l = c.clone();
        let mut b = bars(&c, &h, &l, 0);
        b.o = c.clone();
        b.o[i0] = 1.0;
        let x = SymExtra { tick: 0.0001, tier_row: vec![5; 3], ..Default::default() };
        let g = Global { start_day: 0, end_day: 10, ..Default::default() };
        let p = precompute(&b, &x, &g);
        let cf = Cfg { id: 0, mode: Mode::Grid, k: 1.0, g: 1.0, j: 1, w_mu: 0.0, q_long: 0.0, q_short: 1.0, omega: 0.25, k_stop: 2.0,
                       drift_centre: false, gate_bits: 0, lots: 1.0, cost_mult: 1.0, emit: false };
        let out = run_symbol(&b, &x, &p, &[cf], &g, 0);
        let stops: f64 = out.days[0].iter().map(|r| r.1[10]).sum();
        assert_eq!(stops, 1.0);
        let net: f64 = out.days[0].iter().map(|r| r.1[1]).sum();
        // sold one lot (5 USD) near 1.01 and bought back at the 2.0 gap open: about -4.95 USD - costs
        assert!(net < -4.8 && net > -5.2, "net {net}");
    }

    #[test]
    fn gate_cancels_asks() {
        let n = 288 * 2 + 10;
        let c = warm(n);
        let mut h = c.clone();
        h[288 + 5] = 1.2;
        let b = bars(&c, &h, &c, 0);
        let mut x = SymExtra { tick: 0.0001, tier_row: vec![5; 3], ..Default::default() };
        x.gate_t0 = 0;
        x.gate = vec![1; n / 3 + 2];
        let g = Global { start_day: 0, end_day: 10, ..Default::default() };
        let p = precompute(&b, &x, &g);
        let mk = |bits| Cfg { id: 0, mode: Mode::Grid, k: 1.0, g: 1.0, j: 1, w_mu: 0.0, q_long: 0.0, q_short: 1.0, omega: 0.25,
                              k_stop: 2.0, drift_centre: false, gate_bits: bits, lots: 1.0, cost_mult: 1.0, emit: false };
        let out = run_symbol(&b, &x, &p, &[mk(0), mk(1)], &g, 0);
        let f0: f64 = out.days[0].iter().map(|r| r.1[9]).sum();
        let f1: f64 = out.days[1].iter().map(|r| r.1[9]).sum();
        assert_eq!(f0, 1.0);
        assert_eq!(f1, 0.0);
    }
}
