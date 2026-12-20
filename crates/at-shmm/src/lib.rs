//! SHMM bar engine: the drift-skewed, Bollinger-informed grid of block SHMM (research/hypotheses.yaml, operational
//! clarification of 2026-12-20) replayed on Bybit 5m klines, extended with the tier-B options of block SHMM-B. Research
//! only: no network, no orders, no keys.
//!
//! Per symbol, every config runs on the same precomputed series:
//! * decisions at each 5m close; the orders are live for the next bar only (one-bar latency);
//! * **fills (pessimistic, trade-through)**: an ask at `a` fills iff the bar's high >= a + 1 tick and the bar's turnover is
//!   at least `min_turn_mult` x the order notional; bids symmetric; fill at the level, maker fee; several levels and both sides
//!   may fill in one bar; asks / bids are clamped post-only to at least prev close + 1 tick / at most prev close - 1 tick;
//! * **grid** (mode `Grid`): re-centred on the first bar of each active UTC day: c = EMA(ln close, half-life hc) +
//!   m_hat x hc (m_hat = mu_hat_30d / 30 d), sigma_1h = sqrt(12) x max(robust sd of 5m log returns over 24 h, over 4 h),
//!   floor 20 bp, lot = lot_usd x lots / prev close; between re-centres c(t) = c + m_hat (t - t_rc);
//!   sigma_hat = sigma_1h sqrt(tau / 1 h) (tier B; tau 1 h in tier A);
//!   r = c - omega (q - q*) sigma_hat; ask j = r + (max(x_min, k) + (j - 1) g_eff) sigma_hat for j <= min(J, Q_short + q),
//!   bid j symmetric for j <= min(J, Q_long - q); g_eff = max(g, 2 c_rt / max(1 - VR_hat, 0.05) / sigma_hat);
//!   q* = clip(w_mu x 3 x qn, -Q_short, Q_long), qn = (mu_hat / sigma_30d^2) / M (computed upstream);
//! * **re-centre modes** (tier B): `Daily` (tier A) only at the day's first bar; `H4` / `H1` also at the first bar of each
//!   UTC 4-hour / hour bucket; `Band` also at a decision time whose previous close is beyond the outermost possible level
//!   (r +/- (max(x_min, k) + (J - 1) g_eff) sigma_hat). An intraday re-centre recomputes c, sigma_1h (at the latest hour
//!   start), m_hat, q*, VR_hat / g_eff, keeps the day's lot and the inventory and re-arms a stopped grid;
//! * mode `Peg` (WMQ D baselines): symmetric quotes at k sigma around the previous close, omega 0, no drift;
//! * **stop** (`KStop`, tier A): after the bar's fills, a short is bought back if the high reaches r + (max(x_min, k) +
//!   (J - 1) g_eff + k_stop) sigma_hat (a long sold symmetrically) at max(stop, open) (min for longs) + taker + slippage; no
//!   quotes until the next re-centre. `Sigma1d`: the same with m_stop x sigma_1d (sqrt(24) sigma_1h) instead of
//!   k_stop sigma_hat. `CapExit`: no exchange-side stop; at a decision time, if the inventory is at its cap (q <= -Q_short
//!   or q >= Q_long) and the previous close is beyond that side's outermost possible level, the inventory is closed at the
//!   bar's open (taker + slippage) and quoting continues. Stops counts hard stops and cap exits;
//! * **gate** (H-SHMM-4 / tier C): while the config's gate bit is on (known at the decision time from the 15m gate
//!   series), asks are cancelled and q* = 0;
//! * funding -inventory x close x rate at each settlement inside the bar; a symbol leaving the active set (DCX tier 4-6
//!   and the evaluation window) or ending is flattened at its last close (taker + slippage);
//! * symbol-day P&L = marked equity change over the UTC day; spread = sum over fills of the fill price vs the fill bar's
//!   close; markout = fill bar's close -> close 12 bars (1 h) later (spread + markout = the tier-A 1 h markout);
//!   inventory = trading P&L - spread - markout.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use at_dcx::Bars;

pub const DAY_MS: i64 = 86_400_000;
pub const BAR_MS: i64 = 300_000;
pub const HOUR_MS: i64 = 3_600_000;
pub const GATE_MS: i64 = 900_000;
pub const MARK_BARS: usize = 12;
pub const NC: usize = 16;
pub const COLS: [&str; NC] = ["n", "net", "net2", "markout", "inventory", "fees", "funding", "exitcost", "invpen", "fills", "stops",
                              "min_net", "net_out", "inv_usd_end", "spread", "inv2"];
pub const NSD: usize = 14;
pub const SD_COLS: [&str; NSD] = ["cfg", "sym", "day", "net", "markout", "inventory", "fees", "funding", "exitcost", "fills", "stops",
                                  "q_end", "inv_usd_end", "spread"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Grid,
    Peg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recentre {
    Daily,
    H4,
    H1,
    Band,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopMode {
    KStop,
    Sigma1d,
    CapExit,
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
    pub rc: Recentre,
    pub hc_h: f64,
    pub tau_h: f64,
    pub stop: StopMode,
    pub m_stop: f64,
}

impl Cfg {
    /// Tier-A defaults (daily re-centre, hc 4 h, tau 1 h, k_stop 2 sigma).
    pub fn tier_a(id: usize, mode: Mode, k: f64, g: f64, j: usize, w_mu: f64) -> Cfg {
        Cfg { id, mode, k, g, j, w_mu, q_long: 1.0, q_short: 3.0, omega: 0.25, k_stop: 2.0, drift_centre: true, gate_bits: 0, lots: 1.0,
              cost_mult: 1.0, emit: false, rc: Recentre::Daily, hc_h: 4.0, tau_h: 1.0, stop: StopMode::KStop, m_stop: 0.0 }
    }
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
    /// post-only clamps: ln(prev close + tick), ln(prev close - tick) at bar i (prev close = close[i - 1])
    pub la_min: Vec<f64>,
    pub lb_max: Vec<f64>,
    /// EMA(ln close) per half-life (hours)
    pub emas: Vec<(f64, Vec<f64>)>,
    /// sigma_1h at day-start bars (tier A; NaN elsewhere)
    pub sig_rc: Vec<f64>,
    /// sigma_1h computed at the latest hour-start bar <= i (forward filled over the series; NaN before the first)
    pub sig_hr: Vec<f64>,
    /// first bar of a UTC hour / 4-hour bucket
    pub h1_start: Vec<bool>,
    pub h4_start: Vec<bool>,
    pub turn24: Vec<f64>,
    pub fund: Vec<f64>,
    pub gate: Vec<u8>,
    pub win: Vec<usize>,
    /// at day-start bars: mu_hat_30d, qn, VR_hat (NaN elsewhere / unknown) (tier A)
    pub mu_rc: Vec<f64>,
    pub qn_rc: Vec<f64>,
    pub vr_rc: Vec<f64>,
    /// forward-filled mu_hat_30d, qn, VR_hat known at each bar's open (NaN when unknown)
    pub mu_ff: Vec<f64>,
    pub qn_ff: Vec<f64>,
    pub vr_ff: Vec<f64>,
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

/// sigma_1h known at bar i's open: sqrt(12) x max(robust sd of the 5m log returns over the previous 24 h, over 4 h).
fn sigma_at(lc: &[f64], i: usize, floor: f64) -> f64 {
    let lo24 = i.saturating_sub(288).max(1);
    let lo4 = i.saturating_sub(48).max(1);
    let mut r24: Vec<f64> = (lo24..i).map(|k| lc[k] - lc[k - 1]).collect();
    let mut r4: Vec<f64> = (lo4..i).map(|k| lc[k] - lc[k - 1]).collect();
    let s = robust_sd(&mut r24).max(robust_sd(&mut r4));
    let s1h = if s.is_finite() { s * 12f64.sqrt() } else { f64::NAN };
    if s1h.is_finite() { s1h.max(floor) } else { f64::NAN }
}

pub fn precompute(b: &Bars, x: &SymExtra, g: &Global, hcs: &[f64]) -> Pre {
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
    let mut la_min = vec![f64::NAN; n];
    let mut lb_max = vec![f64::NAN; n];
    for i in 1..n {
        let pp = b.c[i - 1];
        la_min[i] = (pp + x.tick).ln();
        lb_max[i] = if pp - x.tick > 0.0 { (pp - x.tick).ln() } else { f64::NEG_INFINITY };
    }
    let mut hcs_u: Vec<f64> = hcs.to_vec();
    if hcs_u.is_empty() {
        hcs_u.push(g.hc_h);
    }
    hcs_u.sort_by(|a, b| a.partial_cmp(b).unwrap());
    hcs_u.dedup();
    let emas: Vec<(f64, Vec<f64>)> = hcs_u
        .iter()
        .map(|&hc| {
            let alpha = 1.0 - 0.5f64.powf(1.0 / (hc * 12.0));
            let mut ema = vec![0.0; n];
            for i in 0..n {
                ema[i] = if i == 0 { lc[0] } else { ema[i - 1] + alpha * (lc[i] - ema[i - 1]) };
            }
            (hc, ema)
        })
        .collect();
    let mut sig_rc = vec![f64::NAN; n];
    let mut sig_hr = vec![f64::NAN; n];
    let mut h1_start = vec![false; n];
    let mut h4_start = vec![false; n];
    let mut last_hr = f64::NAN;
    for i in 1..n {
        let hb = b.ts[i].div_euclid(HOUR_MS);
        let hb0 = b.ts[i - 1].div_euclid(HOUR_MS);
        h1_start[i] = hb != hb0;
        h4_start[i] = hb.div_euclid(4) != hb0.div_euclid(4);
        if day[i] != day[i - 1] && active[i] {
            sig_rc[i] = sigma_at(&lc, i, g.sigma_floor);
        }
        if h1_start[i] && active[i] {
            last_hr = if sig_rc[i].is_finite() { sig_rc[i] } else { sigma_at(&lc, i, g.sigma_floor) };
        }
        sig_hr[i] = last_hr;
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
    let mut mu_ff = vec![f64::NAN; n];
    let mut qn_ff = vec![f64::NAN; n];
    let mut vr_ff = vec![f64::NAN; n];
    let mu2: Vec<(i64, (f64, f64))> = x.mu.iter().map(|v| (v.0, (v.1, v.2))).collect();
    for i in 0..n {
        if let Some((m, q)) = lookup(&mu2, b.ts[i]) {
            mu_ff[i] = m;
            qn_ff[i] = q;
        }
        if let Some(v) = lookup(&x.vr, b.ts[i]) {
            vr_ff[i] = v;
        }
    }
    let mut mu_rc = vec![f64::NAN; n];
    let mut qn_rc = vec![f64::NAN; n];
    let mut vr_rc = vec![f64::NAN; n];
    for i in 0..n {
        if sig_rc[i].is_finite() {
            mu_rc[i] = mu_ff[i];
            qn_rc[i] = qn_ff[i];
            vr_rc[i] = vr_ff[i];
        }
    }
    Pre { n, day, active, lc, lh_t, ll_t, lh, ll, la_min, lb_max, emas, sig_rc, sig_hr, h1_start, h4_start, turn24, fund, gate, win, mu_rc,
          qn_rc, vr_rc, mu_ff, qn_ff, vr_ff }
}

#[derive(Default, Clone, Copy)]
struct DayAcc {
    spread: f64,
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
    pub symday: Vec<[f64; NSD]>,
}

pub fn half_spread(g: &Global, turn24: f64) -> f64 {
    0.5 * (g.hs_a + g.hs_b * turn24.max(1.0).ln()).exp() * 1e-4
}

/// Run every config on one symbol (`_x` kept for API stability: its per-bar inputs are in `p`).
pub fn run_symbol(b: &Bars, _x: &SymExtra, p: &Pre, cfgs: &[Cfg], g: &Global, sym_idx: usize) -> SymOut {
    let mut out = SymOut { days: vec![Vec::new(); cfgs.len()], events: Vec::new(), symday: Vec::new() };
    for (ci, cf) in cfgs.iter().enumerate() {
        let mut ev: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
        sim(b, p, cf, g, sym_idx, ci, &mut out, &mut ev);
        for (id, v) in ev {
            out.events.push((ci, id, v));
        }
    }
    out
}

/// Grid state set at a re-centre.
struct Grid {
    c_rc: f64,
    t_rc: i64,
    sig1h: f64,
    sh: f64,
    mhat: f64,
    qstar: f64,
    geff: f64,
}

fn recentre(p: &Pre, b: &Bars, cf: &Cfg, g: &Global, ema: &[f64], i: usize, sig1h: f64, from_rc: bool) -> Grid {
    let (mu, qn, vr) = if from_rc { (p.mu_rc[i], p.qn_rc[i], p.vr_rc[i]) } else { (p.mu_ff[i], p.qn_ff[i], p.vr_ff[i]) };
    let (mu30, qn) = if mu.is_finite() && qn.is_finite() { (mu, qn) } else { (0.0, 0.0) };
    let mhat = if cf.drift_centre { mu30 / (30.0 * DAY_MS as f64) } else { 0.0 };
    let hc_ms = (cf.hc_h * 3_600_000.0) as i64;
    let sh = sig1h * (cf.tau_h).sqrt();
    let vr = if vr.is_finite() { vr } else { 1.0 };
    let geff = if cf.mode == Mode::Grid { cf.g.max(2.0 * g.c_rt * cf.cost_mult / (1.0 - vr).max(0.05) / sh) } else { cf.g };
    Grid { c_rc: ema[i - 1] + mhat * hc_ms as f64, t_rc: b.ts[i], sig1h, sh, mhat, qstar: (cf.w_mu * 3.0 * qn).clamp(-cf.q_short, cf.q_long), geff }
}

fn sim(b: &Bars, p: &Pre, cf: &Cfg, g: &Global, sym_idx: usize, ci: usize, out: &mut SymOut,
       ev: &mut std::collections::BTreeMap<usize, f64>) {
    let n = p.n;
    let cm = cf.cost_mult;
    let (maker, taker, slip) = (g.maker * cm, g.taker * cm, g.slip * cm);
    let base = g.x_min.max(cf.k);
    let ema: &[f64] = {
        let k = p.emas.iter().position(|e| (e.0 - cf.hc_h).abs() < 1e-9).unwrap_or(0);
        &p.emas[k].1
    };
    let sqrt24 = 24f64.sqrt();
    let mut inv = 0.0f64;
    let mut cash = 0.0f64;
    let mut lot_qty = 0.0f64;
    let mut gr = Grid { c_rc: 0.0, t_rc: 0, sig1h: f64::NAN, sh: f64::NAN, mhat: 0.0, qstar: 0.0, geff: cf.g };
    let mut stopped = true;
    let mut day_on = false;
    let mut eq_start = 0.0f64;
    let mut eq_prev = 0.0f64;
    let mut acc = DayAcc::default();
    let jm1 = (cf.j.max(1) - 1) as f64;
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
        let t = b.ts[i];
        if new_day || !day_on {
            // a day becomes active only on its first bar (re-centre needs sigma)
            if !new_day || !p.sig_rc[i].is_finite() {
                continue;
            }
            day_on = true;
            acc = DayAcc::default();
            eq_start = cash + inv * pprev;
            eq_prev = eq_start;
            gr = recentre(p, b, cf, g, ema, i, p.sig_rc[i], true);
            lot_qty = g.lot_usd * cf.lots / pprev;
            stopped = false;
        } else if cf.mode == Mode::Grid {
            // tier-B decisions at this bar's open (previous close known): cap exit, then intraday re-centre
            let q0 = if lot_qty > 0.0 { inv / lot_qty } else { 0.0 };
            let gate0 = cf.gate_bits != 0 && (p.gate[i] & cf.gate_bits) != 0;
            let r0 = gr.c_rc + gr.mhat * (t - gr.t_rc) as f64 - cf.omega * (q0 - if gate0 { 0.0 } else { gr.qstar }) * gr.sh;
            let edge = (base + jm1 * gr.geff) * gr.sh;
            let above = p.lc[i - 1] > r0 + edge;
            let below = p.lc[i - 1] < r0 - edge;
            if cf.stop == StopMode::CapExit && inv != 0.0 {
                let at_cap_s = inv < 0.0 && q0 <= -cf.q_short + 1e-6;
                let at_cap_l = inv > 0.0 && q0 >= cf.q_long - 1e-6;
                if (at_cap_s && above) || (at_cap_l && below) {
                    let px = b.o[i];
                    let slip_eff = slip + if cf.lots > 1.0 { half_spread(g, p.turn24[i]) * cf.lots.sqrt() * cm } else { 0.0 };
                    cash += inv * px;
                    let cost = (taker + slip_eff) * px * inv.abs();
                    cash -= cost;
                    acc.exitcost += cost;
                    inv = 0.0;
                    acc.stops += 1.0;
                }
            }
            let do_rc = match cf.rc {
                Recentre::Daily => false,
                Recentre::H4 => p.h4_start[i],
                Recentre::H1 => p.h1_start[i],
                Recentre::Band => above || below,
            };
            if do_rc && p.sig_hr[i].is_finite() {
                gr = recentre(p, b, cf, g, ema, i, p.sig_hr[i], false);
                stopped = false;
            }
        }
        let sh = gr.sh;
        let gate_on = cf.gate_bits != 0 && (p.gate[i] & cf.gate_bits) != 0;
        let qs = if gate_on { 0.0 } else { gr.qstar };
        let q = if lot_qty > 0.0 { inv / lot_qty } else { 0.0 };
        let centre = match cf.mode {
            Mode::Grid => gr.c_rc + gr.mhat * (t - gr.t_rc) as f64,
            Mode::Peg => p.lc[i - 1],
        };
        let r = centre - cf.omega * (q - qs) * sh;
        let na = if stopped || gate_on { 0 } else { ((cf.q_short + q + 1e-9).floor().max(0.0) as usize).min(cf.j) };
        let nb = if stopped { 0 } else { ((cf.q_long - q + 1e-9).floor().max(0.0) as usize).min(cf.j) };
        let la_min = p.la_min[i];
        let lb_max = p.lb_max[i];
        let notional = lot_qty * pprev;
        let vol_ok = b.turn[i] >= g.min_turn_mult * notional;
        let mk = (i + MARK_BARS).min(n - 1);
        if vol_ok {
            for jj in 0..na {
                let la = (r + (base + jj as f64 * gr.geff) * sh).max(la_min);
                if p.lh_t[i] >= la {
                    let px = la.exp();
                    cash += px * lot_qty;
                    inv -= lot_qty;
                    let fee = maker * px * lot_qty;
                    cash -= fee;
                    acc.fees += fee;
                    acc.spread += lot_qty * (px - b.c[i]);
                    acc.markout += lot_qty * (b.c[i] - b.c[mk]);
                    acc.fills += 1.0;
                } else {
                    break;
                }
            }
            for jj in 0..nb {
                let lb = (r - (base + jj as f64 * gr.geff) * sh).min(lb_max);
                if p.ll_t[i] <= lb {
                    let px = lb.exp();
                    cash -= px * lot_qty;
                    inv += lot_qty;
                    let fee = maker * px * lot_qty;
                    cash -= fee;
                    acc.fees += fee;
                    acc.spread += lot_qty * (b.c[i] - px);
                    acc.markout += lot_qty * (b.c[mk] - b.c[i]);
                    acc.fills += 1.0;
                } else {
                    break;
                }
            }
        }
        // exchange-side stop (checked after the bar's fills: worst case)
        if !stopped && inv.abs() > 1e-12 && cf.stop != StopMode::CapExit {
            let extra = match cf.stop {
                StopMode::KStop => cf.k_stop * sh,
                StopMode::Sigma1d => cf.m_stop * gr.sig1h * sqrt24,
                StopMode::CapExit => f64::INFINITY,
            };
            let span = (base + jm1 * gr.geff) * sh + extra;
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
        acc.invpen += gr.sig1h * gr.sig1h / 12.0 * (inv * b.c[i]).powi(2);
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
            sym_idx: usize, symday: &mut Vec<[f64; NSD]>) {
    let net = eq - eq_start;
    let trading = net - a.funding + a.fees + a.exitcost;
    let inventory = trading - a.markout - a.spread;
    let inv_usd = (inv * px).abs();
    days.push((day, [1.0, net, net * net, a.markout, inventory, a.fees, a.funding, a.exitcost, a.invpen, a.fills, a.stops, net, a.net_out,
                     inv_usd, a.spread, inventory * inventory]));
    if cf.emit {
        let q = if lot_qty > 0.0 { inv / lot_qty } else { 0.0 };
        symday.push([cf.id as f64, sym_idx as f64, day as f64, net, a.markout, inventory, a.fees, a.funding, a.exitcost, a.fills, a.stops, q,
                     inv_usd, a.spread]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tb() -> Cfg {
        Cfg::tier_a(0, Mode::Grid, 1.0, 1.0, 1, 0.0)
    }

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
        let p = precompute(&b, &x, &g, &[4.0]);
        let cf = Cfg { id: 0, mode: Mode::Grid, k: 2.5, g: 1.5, j: 2, w_mu: 0.0, q_long: 1.0, q_short: 3.0, omega: 0.25, k_stop: 2.0,
                       drift_centre: true, gate_bits: 0, lots: 1.0, cost_mult: 1.0, emit: true, ..tb() };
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
        let p = precompute(&b, &x, &g, &[4.0]);
        let cf = Cfg { id: 0, mode: Mode::Peg, k: 1.0, g: 1.0, j: 1, w_mu: 0.0, q_long: 1.0, q_short: 1.0, omega: 0.0, k_stop: 50.0,
                       drift_centre: false, gate_bits: 0, lots: 1.0, cost_mult: 1.0, emit: true, ..tb() };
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
            assert!((a[1] - (a[14] + a[3] + a[4] - a[5] + a[6] - a[7])).abs() < 1e-9);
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
        let p = precompute(&b, &x, &g, &[4.0]);
        let cf = Cfg { id: 0, mode: Mode::Grid, k: 1.0, g: 1.0, j: 1, w_mu: 0.0, q_long: 0.0, q_short: 1.0, omega: 0.25, k_stop: 2.0,
                       drift_centre: false, gate_bits: 0, lots: 1.0, cost_mult: 1.0, emit: false, ..tb() };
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
        let p = precompute(&b, &x, &g, &[4.0]);
        let mk = |bits| Cfg { id: 0, mode: Mode::Grid, k: 1.0, g: 1.0, j: 1, w_mu: 0.0, q_long: 0.0, q_short: 1.0, omega: 0.25,
                              k_stop: 2.0, drift_centre: false, gate_bits: bits, lots: 1.0, cost_mult: 1.0, emit: false, ..tb() };
        let out = run_symbol(&b, &x, &p, &[mk(0), mk(1)], &g, 0);
        let f0: f64 = out.days[0].iter().map(|r| r.1[9]).sum();
        let f1: f64 = out.days[1].iter().map(|r| r.1[9]).sum();
        assert_eq!(f0, 1.0);
        assert_eq!(f1, 0.0);
    }

    fn base_cfg() -> Cfg {
        Cfg { q_long: 1.0, q_short: 1.0, k_stop: 50.0, drift_centre: false, emit: false, ..Cfg::tier_a(0, Mode::Grid, 1.0, 1.0, 1, 0.0) }
    }

    fn run1(b: &Bars, cfgs: &[Cfg]) -> (Pre, SymOut) {
        let x = SymExtra { tick: 0.0001, tier_row: vec![5; 4], ..Default::default() };
        let g = Global { start_day: 0, end_day: 10, ..Default::default() };
        let p = precompute(b, &x, &g, &[1.0, 4.0, 12.0]);
        let o = run_symbol(b, &x, &p, cfgs, &g, 0);
        (p, o)
    }

    fn tot(o: &SymOut, ci: usize, col: usize) -> f64 {
        o.days[ci].iter().map(|r| r.1[col]).sum()
    }

    #[test]
    fn band_exit_and_hourly_recentre_follow_a_level_shift() {
        // day 0 warm-up; day 1: step from 1.0 to 1.10 at bar i0, then +-3 % wicks around 1.10 every bar
        let n = 288 * 2;
        let mut c = warm(n);
        let i0 = 288 + 10;
        for k in i0..n {
            c[k] = 1.10;
        }
        let mut h = c.clone();
        let mut l = c.clone();
        for k in i0 + 1..n {
            h[k] = 1.10 * 1.03;
            l[k] = 1.10 * 0.97;
        }
        let mut b = bars(&c, &h, &l, 0);
        b.o = c.clone();
        let daily = base_cfg();
        let band = Cfg { rc: Recentre::Band, ..base_cfg() };
        let hourly = Cfg { rc: Recentre::H1, ..base_cfg() };
        let (_, o) = run1(&b, &[daily, band, hourly]);
        let (f_d, f_b, f_h) = (tot(&o, 0, 9), tot(&o, 1, 9), tot(&o, 2, 9));
        // the day-fixed grid sells once at the step and is then stuck at its short cap with its bid far below
        assert_eq!(f_d, 1.0);
        assert!(f_b > 20.0, "band fills {f_b}");
        assert!(f_h > 5.0 && f_h < f_b, "hourly fills {f_h} band {f_b}");
    }

    #[test]
    fn sigma_1d_stop_is_wider_than_the_tier_a_stop() {
        // a short fills at the spike, then the price settles about 4 sigma_1h above the centre:
        // beyond the tier-A stop (k 1 + k_stop 2 = 3 sigma) but inside m 1 x sigma_1d (1 + 4.9 sigma)
        let n = 288 * 2 + 40;
        let mut c = warm(n);
        let i0 = 288 + 3;
        let mut h = c.clone();
        h[i0] = 1.015;
        let (_, sig) = {
            let x = SymExtra { tick: 0.0001, tier_row: vec![5; 4], ..Default::default() };
            let g = Global { start_day: 0, end_day: 10, ..Default::default() };
            let p = precompute(&bars(&c, &c, &c, 0), &x, &g, &[4.0]);
            (0, p.sig_rc[288])
        };
        let lvl = (4.0 * sig).exp();
        for k in i0 + 1..n {
            c[k] = lvl;
            h[k] = lvl;
        }
        let mut b = bars(&c, &h, &c, 0);
        b.o = c.clone();
        b.o[i0] = 1.0;
        let ks = Cfg { k_stop: 2.0, q_long: 0.0, ..base_cfg() };
        let s1d = Cfg { stop: StopMode::Sigma1d, m_stop: 1.0, q_long: 0.0, ..base_cfg() };
        let (_, o) = run1(&b, &[ks, s1d]);
        assert_eq!(tot(&o, 0, 9), 1.0);
        assert_eq!(tot(&o, 0, 10), 1.0);
        assert_eq!(tot(&o, 1, 9), 1.0);
        assert_eq!(tot(&o, 1, 10), 0.0);
        // the tier-A stop's exit cost is booked in exitcost; the wider stop carries the inventory to the flatten at the end
        assert!(tot(&o, 0, 7) > 0.0);
    }

    #[test]
    fn cap_exit_closes_at_the_next_open_and_keeps_quoting() {
        let n = 288 * 2 + 40;
        let mut c = warm(n);
        let i0 = 288 + 3;
        let mut h = c.clone();
        h[i0] = 1.015; // first ask (about 1.0103) fills: q = -1 = -Q_short
        for k in i0..n {
            c[k] = 1.03; // closes beyond the band edge (r + 1 sigma, r = c + omega sigma)
            h[k] = if k > i0 + 3 { 1.035 } else { 1.03 };
        }
        h[i0] = 1.015;
        c[i0] = 1.0;
        let mut b = bars(&c, &h, &c, 0);
        b.o = c.clone();
        b.o[i0 + 1] = 1.02;
        let cap = Cfg { stop: StopMode::CapExit, q_long: 0.0, ..base_cfg() };
        let hold = Cfg { q_long: 0.0, ..base_cfg() };
        let (_, o) = run1(&b, &[cap, hold]);
        assert!(tot(&o, 0, 10) >= 1.0, "cap exits {}", tot(&o, 0, 10));
        assert!(tot(&o, 0, 9) >= 2.0, "quoting continues after the exit: fills {}", tot(&o, 0, 9));
        assert_eq!(tot(&o, 1, 10), 0.0);
        assert_eq!(tot(&o, 1, 9), 1.0);
        // the first cap exit is at bar i0 + 1's open (1.02): sold 5 USD at ~1.0103, bought back at 1.02
        let qty = 5.0 / c[287];
        let d0 = &o.days[0][1].1;
        assert!(d0[7] >= (5.5e-4 + 2.0e-4) * 1.02 * qty - 1e-12);
        for r in &o.days[0] {
            let a = r.1;
            assert!((a[1] - (a[14] + a[3] + a[4] - a[5] + a[6] - a[7])).abs() < 1e-9);
        }
    }

    #[test]
    fn inventory_slope_raises_the_bid_when_short() {
        // short one lot at the spike, then a dip to c - 0.7 sigma: only omega 0.5 (bid at c - 0.5 sigma) covers
        let n = 288 * 2 + 20;
        let c = warm(n);
        let i0 = 288 + 3;
        let mut h = c.clone();
        let mut l = c.clone();
        h[i0] = 1.015;
        let sig = {
            let x = SymExtra { tick: 0.0001, tier_row: vec![5; 4], ..Default::default() };
            let g = Global { start_day: 0, end_day: 10, ..Default::default() };
            precompute(&bars(&c, &c, &c, 0), &x, &g, &[4.0]).sig_rc[288]
        };
        l[i0 + 3] = (-0.7 * sig).exp();
        let b = bars(&c, &h, &l, 0);
        let w0 = Cfg { omega: 0.0, ..base_cfg() };
        let w5 = Cfg { omega: 0.5, ..base_cfg() };
        let (_, o) = run1(&b, &[w0, w5]);
        assert_eq!(tot(&o, 0, 9), 1.0);
        assert_eq!(tot(&o, 1, 9), 2.0);
    }

    #[test]
    fn band_horizon_scales_the_level_depth() {
        // a 1.5 sigma_1h wick fills the first ask at tau 1 h (1 sigma) but not at tau 4 h (2 sigma)
        let n = 288 * 2 + 10;
        let c = warm(n);
        let sig = {
            let x = SymExtra { tick: 0.0001, tier_row: vec![5; 4], ..Default::default() };
            let g = Global { start_day: 0, end_day: 10, ..Default::default() };
            precompute(&bars(&c, &c, &c, 0), &x, &g, &[4.0]).sig_rc[288]
        };
        let mut h = c.clone();
        h[288 + 5] = (1.5 * sig).exp();
        let b = bars(&c, &h, &c, 0);
        let t1 = base_cfg();
        let t4 = Cfg { tau_h: 4.0, ..base_cfg() };
        let (_, o) = run1(&b, &[t1, t4]);
        assert_eq!(tot(&o, 0, 9), 1.0);
        assert_eq!(tot(&o, 1, 9), 0.0);
    }
}
