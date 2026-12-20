//! HFFX kernels (research only: no network, no orders). Tests the ideas of the user's 2025 coursework "High Frequency
//! Finance and Algorithmic Trading" as registered in research/hypotheses.yaml (block HFFX, H-HFFX-0..12):
//!
//! * [`clock`]: DST-aware session clock (America/New_York, Europe/London, Asia/Tokyo, UTC) from the statutory rules
//!   (US: 2nd Sunday of March .. 1st Sunday of November at 02:00 local, since 2007; EU/UK: last Sunday of March .. last
//!   Sunday of October at 01:00 UTC). The workspace has no tz database crate cached; the Python side cross-checks this
//!   clock against `zoneinfo` (tests/test_hffx.py).
//! * [`ind`]: Wilder ATR / ADX, rolling DFA-1 Hurst (O(sum of box sizes) per bar, window sums from per-residue
//!   cumulative box SSEs), EWMA sigma, z-scores, the VOLTF persistence proxy.
//! * [`ser`]: instrument series = at-dcx bars + the at-dcx cost model (`Series::with_costs`), or a log-ratio pair
//!   s = ln(P_A / P_B) built from two such legs (costs and funding on both legs).
//! * [`eng`]: the F1 Hurst-gated trend / MR rules, the F3 extension fade, the sigma-scaled geometric grid (trade-through
//!   limit fills, take-profit one level back toward P0, flat at the window end) used by the F2 session grid and the F3
//!   SmartGrid, and the F1 forecast-test origins.
//!
//! Execution conventions: signals at a bar close fill at the next bar's open (taker, at-dcx `fill`); limits fill only if
//! a later bar trades THROUGH the level by `thr` (one tick on last-price bars, the p90 half-spread on CFD mid bars, the sum
//! of both legs' for pairs; pairs pay taker on both legs for every fill); a stop and a take-profit inside the same bar =
//! the stop; time stops and window-end exits are taker at the close (at-dcx `cost`).

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

pub const DAY_MS: i64 = 86_400_000;
pub const HOLE_MS: i64 = 5 * DAY_MS;

// ====================================================================== clock

pub mod clock {
    use super::DAY_MS;

    const H: i64 = 3_600_000;

    /// Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's algorithm).
    pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
        let y = if m <= 2 { y - 1 } else { y };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let mp = (m as i64 + 9) % 12;
        let doy = (153 * mp + 2) / 5 + d as i64 - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
        let z = z + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        (if m <= 2 { y + 1 } else { y }, m, d)
    }

    /// Monday = 0 .. Sunday = 6.
    pub fn weekday(days: i64) -> u32 {
        (days + 3).rem_euclid(7) as u32
    }

    fn nth_sunday(y: i64, m: u32, n: i64) -> i64 {
        let d1 = days_from_civil(y, m, 1);
        d1 + (6 - weekday(d1) as i64) + 7 * (n - 1)
    }

    fn last_sunday(y: i64, m: u32) -> i64 {
        let next = if m == 12 { days_from_civil(y + 1, 1, 1) } else { days_from_civil(y, m + 1, 1) };
        let last = next - 1;
        last - ((weekday(last) as i64 + 1) % 7)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Tz {
        Utc,
        NewYork,
        London,
        Tokyo,
    }

    impl Tz {
        pub fn parse(s: &str) -> Option<Tz> {
            match s {
                "UTC" => Some(Tz::Utc),
                "NY" | "America/New_York" => Some(Tz::NewYork),
                "LON" | "Europe/London" => Some(Tz::London),
                "TYO" | "Asia/Tokyo" => Some(Tz::Tokyo),
                _ => None,
            }
        }

        /// Standard (winter) offset in ms (local = utc + offset).
        pub fn std_offset(self) -> i64 {
            match self {
                Tz::Utc | Tz::London => 0,
                Tz::NewYork => -5 * H,
                Tz::Tokyo => 9 * H,
            }
        }
    }

    /// local = utc + offset_ms(tz, utc).
    pub fn offset_ms(tz: Tz, utc_ms: i64) -> i64 {
        let (y, _, _) = civil_from_days(utc_ms.div_euclid(DAY_MS));
        match tz {
            Tz::Utc => 0,
            Tz::Tokyo => 9 * H,
            Tz::NewYork => {
                let start = nth_sunday(y, 3, 2) * DAY_MS + 7 * H; // 02:00 EST
                let end = nth_sunday(y, 11, 1) * DAY_MS + 6 * H; // 02:00 EDT
                if utc_ms >= start && utc_ms < end { -4 * H } else { -5 * H }
            }
            Tz::London => {
                let start = last_sunday(y, 3) * DAY_MS + H;
                let end = last_sunday(y, 10) * DAY_MS + H;
                if utc_ms >= start && utc_ms < end { H } else { 0 }
            }
        }
    }

    /// UTC ms of a local wall-clock time (`day` = local civil day number, `minute` of the local day). Not meant for the
    /// skipped / repeated hour of a transition night (sessions never start there).
    pub fn local_to_utc(tz: Tz, day: i64, minute: i64) -> i64 {
        let local = day * DAY_MS + minute * 60_000;
        let off = offset_ms(tz, local - tz.std_offset());
        let utc = local - off;
        let off2 = offset_ms(tz, utc);
        if off2 == off { utc } else { local - off2 }
    }

    /// Session starts in [t0, t1] (UTC ms) at local `minute` of each local day whose weekday bit is set in `wd_mask`
    /// (bit 0 = Monday .. bit 6 = Sunday).
    pub fn session_starts(tz: Tz, minute: i64, wd_mask: u8, t0: i64, t1: i64) -> Vec<i64> {
        let mut out = Vec::new();
        let mut d = t0.div_euclid(DAY_MS) - 1;
        let d1 = t1.div_euclid(DAY_MS) + 1;
        while d <= d1 {
            if wd_mask & (1 << weekday(d)) != 0 {
                let u = local_to_utc(tz, d, minute);
                if u >= t0 && u <= t1 {
                    out.push(u);
                }
            }
            d += 1;
        }
        out
    }

    /// The DST-naive clock: the same local minute converted with the standard (winter) offset all year.
    pub fn fixed_clock_starts(tz: Tz, minute: i64, wd_mask: u8, t0: i64, t1: i64) -> Vec<i64> {
        let mut out = Vec::new();
        let mut d = t0.div_euclid(DAY_MS) - 1;
        let d1 = t1.div_euclid(DAY_MS) + 1;
        while d <= d1 {
            if wd_mask & (1 << weekday(d)) != 0 {
                let u = d * DAY_MS + minute * 60_000 - tz.std_offset();
                if u >= t0 && u <= t1 {
                    out.push(u);
                }
            }
            d += 1;
        }
        out
    }
}

// ====================================================================== indicators

pub mod ind {
    /// Wilder ATR(n): first value at index n = mean(TR_1..TR_n), then ATR = (ATR (n - 1) + TR) / n. NaN before.
    pub fn atr_wilder(h: &[f64], l: &[f64], c: &[f64], n: usize) -> Vec<f64> {
        let len = c.len();
        let mut out = vec![f64::NAN; len];
        if len <= n {
            return out;
        }
        let tr = |i: usize| (h[i] - l[i]).max((h[i] - c[i - 1]).abs()).max((l[i] - c[i - 1]).abs());
        let mut a = (1..=n).map(tr).sum::<f64>() / n as f64;
        out[n] = a;
        for i in n + 1..len {
            a = (a * (n as f64 - 1.0) + tr(i)) / n as f64;
            out[i] = a;
        }
        out
    }

    /// Wilder ADX(n). DI from Wilder-smoothed TR / +DM / -DM (first value = sum of the first n), DX = 100 |DI+ - DI-| /
    /// (DI+ + DI-), ADX = mean of the first n DX, then Wilder-smoothed. First value at index 2n - 1. NaN before.
    pub fn adx_wilder(h: &[f64], l: &[f64], c: &[f64], n: usize) -> Vec<f64> {
        let len = c.len();
        let mut out = vec![f64::NAN; len];
        if len < 2 * n + 1 {
            return out;
        }
        let (mut str_, mut sp, mut sm) = (0.0, 0.0, 0.0);
        let mut dxs = Vec::new();
        let mut adx = f64::NAN;
        let nf = n as f64;
        for i in 1..len {
            let tr = (h[i] - l[i]).max((h[i] - c[i - 1]).abs()).max((l[i] - c[i - 1]).abs());
            let up = h[i] - h[i - 1];
            let dn = l[i - 1] - l[i];
            let pdm = if up > dn && up > 0.0 { up } else { 0.0 };
            let mdm = if dn > up && dn > 0.0 { dn } else { 0.0 };
            if i <= n {
                str_ += tr;
                sp += pdm;
                sm += mdm;
                if i < n {
                    continue;
                }
            } else {
                str_ = str_ - str_ / nf + tr;
                sp = sp - sp / nf + pdm;
                sm = sm - sm / nf + mdm;
            }
            let (dip, dim) = if str_ > 0.0 { (100.0 * sp / str_, 100.0 * sm / str_) } else { (0.0, 0.0) };
            let dx = if dip + dim > 0.0 { 100.0 * (dip - dim).abs() / (dip + dim) } else { 0.0 };
            if dxs.len() < n {
                dxs.push(dx);
                if dxs.len() == n {
                    adx = dxs.iter().sum::<f64>() / nf;
                    out[i] = adx;
                }
            } else {
                adx = (adx * (nf - 1.0) + dx) / nf;
                out[i] = adx;
            }
        }
        out
    }

    /// DFA box sizes for a window of w returns: 8 geometric sizes from 4 to w/4, rounded, de-duplicated.
    pub fn dfa_scales(w: usize) -> Vec<usize> {
        let lo = 4.0f64;
        let hi = (w / 4).max(5) as f64;
        let mut v: Vec<usize> = (0..8).map(|k| (lo * (hi / lo).powf(k as f64 / 7.0)).round() as usize).collect();
        v.dedup();
        v
    }

    /// Residual sum of squares of the OLS line through (0, y0), (1, y1), ...
    pub fn box_sse(y: &[f64]) -> f64 {
        let n = y.len() as f64;
        let xm = (n - 1.0) / 2.0;
        let ym = y.iter().sum::<f64>() / n;
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for (i, v) in y.iter().enumerate() {
            let dx = i as f64 - xm;
            let dy = v - ym;
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        if sxx > 0.0 { (syy - sxy * sxy / sxx).max(0.0) } else { 0.0 }
    }

    fn slope(xs: &[f64], ys: &[f64]) -> f64 {
        let k = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / k;
        let my = ys.iter().sum::<f64>() / k;
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for (x, y) in xs.iter().zip(ys) {
            sxy += (x - mx) * (y - my);
            sxx += (x - mx) * (x - mx);
        }
        sxy / sxx
    }

    /// DFA-1 Hurst exponent of a return window (direct): profile = cumulative sum, non-overlapping boxes aligned to the
    /// END of the window, F(n)^2 = mean residual variance of the per-box linear fits, H = slope of ln F on ln n.
    pub fn dfa_h(r: &[f64]) -> f64 {
        let w = r.len();
        let mut y = Vec::with_capacity(w);
        let mut acc = 0.0;
        for v in r {
            acc += v;
            y.push(acc);
        }
        let sc = dfa_scales(w);
        let (mut lx, mut ly) = (Vec::new(), Vec::new());
        for &n in &sc {
            let m = w / n;
            if m == 0 {
                continue;
            }
            let mut s = 0.0;
            for b in 0..m {
                let end = w - b * n;
                s += box_sse(&y[end - n..end]);
            }
            let f2 = s / (m * n) as f64;
            if f2 <= 0.0 {
                return f64::NAN;
            }
            lx.push((n as f64).ln());
            ly.push(0.5 * f2.ln());
        }
        if lx.len() < 3 { f64::NAN } else { slope(&lx, &ly) }
    }

    /// Rolling DFA-1 H on a log-price path x: out[t] = H of the w returns x[t-w+1..=t] - x[t-w..=t-1] (profile = x itself:
    /// box SSEs are invariant to the profile's offset and, being linear detrends, to the window-mean removal). NaN for
    /// t < w or where a box has zero variance at every scale.
    pub fn rolling_dfa(x: &[f64], w: usize) -> Vec<f64> {
        let len = x.len();
        let mut out = vec![f64::NAN; len];
        if len <= w {
            return out;
        }
        let sc = dfa_scales(w);
        let lx: Vec<f64> = sc.iter().map(|&n| (n as f64).ln()).collect();
        let k = sc.len() as f64;
        let mx = lx.iter().sum::<f64>() / k;
        let sxx: f64 = lx.iter().map(|v| (v - mx) * (v - mx)).sum();
        let mut sy = vec![0.0; len];
        let mut sxy = vec![0.0; len];
        let mut bad = vec![false; len];
        let mut b = vec![0.0; len];
        for (si, &n) in sc.iter().enumerate() {
            let m = w / n;
            for j in 0..len {
                if j + 1 < n {
                    b[j] = 0.0;
                    continue;
                }
                let s = box_sse(&x[j + 1 - n..=j]);
                b[j] = if j >= 2 * n - 1 { s + b[j - n] } else { s };
            }
            for t in w..len {
                let lo = t as isize - (m * n) as isize;
                let tot = if lo >= n as isize - 1 { b[t] - b[lo as usize] } else { b[t] };
                let f2 = tot / (m * n) as f64;
                if f2 <= 1e-300 {
                    bad[t] = true;
                    continue;
                }
                let ly = 0.5 * f2.ln();
                sy[t] += ly;
                sxy[t] += (lx[si] - mx) * ly;
            }
        }
        for t in w..len {
            if !bad[t] {
                out[t] = sxy[t] / sxx;
            }
        }
        out
    }

    /// Per-bar EWMA(lambda) sigma of log returns of x (value at t uses returns up to t).
    pub fn ewma_sigma(x: &[f64], lambda: f64) -> Vec<f64> {
        let mut out = vec![f64::NAN; x.len()];
        let mut v = f64::NAN;
        for t in 1..x.len() {
            let r = x[t] - x[t - 1];
            v = if v.is_nan() { if r * r > 0.0 { r * r } else { 1e-8 } } else { lambda * v + (1.0 - lambda) * r * r };
            out[t] = v.sqrt();
        }
        out
    }

    /// z_k = (P_t - SMA_k(P)) / SD_k(P) on prices (population SD over the last k closes). NaN for t < k - 1 or SD = 0.
    pub fn zscore(p: &[f64], k: usize) -> Vec<f64> {
        let n = p.len();
        let mut out = vec![f64::NAN; n];
        for t in k.saturating_sub(1)..n {
            let w = &p[t + 1 - k..=t];
            let m = w.iter().sum::<f64>() / k as f64;
            let v = w.iter().map(|q| (q - m) * (q - m)).sum::<f64>() / k as f64;
            if v > 0.0 {
                out[t] = (p[t] - m) / v.sqrt();
            }
        }
        out
    }

    /// VOLTF persistence proxy: mean squared log return of the last 20 bars > that of the last 100 bars.
    pub fn voltf_proxy(x: &[f64]) -> Vec<bool> {
        let n = x.len();
        let mut out = vec![false; n];
        let mut cs = vec![0.0; n];
        for t in 1..n {
            let r = x[t] - x[t - 1];
            cs[t] = cs[t - 1] + r * r;
        }
        for t in 100..n {
            out[t] = (cs[t] - cs[t - 20]) / 20.0 > (cs[t] - cs[t - 100]) / 100.0;
        }
        out
    }

    /// Lag-1 autocorrelation (demeaned).
    pub fn rho1(r: &[f64]) -> f64 {
        let n = r.len();
        if n < 3 {
            return f64::NAN;
        }
        let m = r.iter().sum::<f64>() / n as f64;
        let den: f64 = r.iter().map(|v| (v - m) * (v - m)).sum();
        if den <= 0.0 {
            return f64::NAN;
        }
        let num: f64 = (1..n).map(|i| (r[i] - m) * (r[i - 1] - m)).sum();
        num / den
    }

    /// Variance ratio VR(q) from overlapping q-sums: mean((sum_q (r - m))^2) / (q mean((r - m)^2)).
    pub fn vr(r: &[f64], q: usize) -> f64 {
        let n = r.len();
        if n < q + 2 {
            return f64::NAN;
        }
        let m = r.iter().sum::<f64>() / n as f64;
        let v1 = r.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n as f64;
        if v1 <= 0.0 {
            return f64::NAN;
        }
        let mut s = 0.0;
        let mut cnt = 0.0;
        for i in q - 1..n {
            let a: f64 = r[i + 1 - q..=i].iter().map(|v| v - m).sum();
            s += a * a;
            cnt += 1.0;
        }
        s / cnt / (q as f64 * v1)
    }
}

// ====================================================================== series

pub mod ser {
    use std::fs::File;
    use std::path::Path;

    use anyhow::{Context, Result};
    use arrow::array::{Array, Int64Array};
    use at_dcx::{Bars, CostCfg, Series, read_bars, read_funding};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    /// One leg's funding (or CFD swap) settlements and how they are charged.
    #[derive(Clone, Default)]
    pub struct Fund {
        pub f: Vec<(i64, f64)>,
        pub abs: bool,
        /// +1 for the long leg of a pair (or a single instrument), -1 for the short leg
        pub sign: f64,
    }

    /// Bars + per-bar costs (fractions of notional per side) + tier codes.
    #[derive(Clone, Default)]
    pub struct Ser {
        pub ts: Vec<i64>,
        pub o: Vec<f64>,
        pub h: Vec<f64>,
        pub l: Vec<f64>,
        pub c: Vec<f64>,
        /// market fill at bar i's open
        pub fill: Vec<f64>,
        /// market exit at bar i's close
        pub cost: Vec<f64>,
        /// limit fill during bar i
        pub maker: Vec<f64>,
        /// trade-through haircut for limits (fraction)
        pub thr: Vec<f64>,
        pub tier: Vec<u8>,
        pub funds: Vec<Fund>,
        pub bar_ms: i64,
    }

    impl Ser {
        pub fn len(&self) -> usize {
            self.ts.len()
        }
        pub fn is_empty(&self) -> bool {
            self.ts.is_empty()
        }
        pub fn x(&self) -> Vec<f64> {
            self.c.iter().map(|v| v.ln()).collect()
        }
        /// Funding / swap cost (fraction of notional) of a position of `side` held over (t0, t1].
        pub fn funding(&self, side: f64, t0: i64, t1: i64) -> f64 {
            let mut s = 0.0;
            for f in &self.funds {
                let a = f.f.partition_point(|x| x.0 <= t0);
                let b = f.f.partition_point(|x| x.0 <= t1);
                let sum: f64 = if f.abs { f.f[a..b].iter().map(|x| x.1.abs()).sum() } else { f.f[a..b].iter().map(|x| x.1).sum() };
                s += if f.abs { sum } else { side * f.sign * sum };
            }
            s
        }
    }

    fn read_tier(path: &Path) -> Result<Vec<(i64, u8)>> {
        let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
        let mut v = Vec::new();
        for b in rd {
            let b = b?;
            let ts = b.column_by_name("ts").context("ts")?.as_any().downcast_ref::<Int64Array>().context("ts i64")?.clone();
            let t = b.column_by_name("tier").context("tier column")?;
            let t = t.as_any().downcast_ref::<Int64Array>().context("tier i64")?;
            for i in 0..ts.len() {
                v.push((ts.value(i), if t.is_null(i) { 0 } else { t.value(i).clamp(0, 255) as u8 }));
            }
        }
        v.sort_by_key(|x| x.0);
        Ok(v)
    }

    pub struct LegSpec<'a> {
        pub path: &'a Path,
        pub funding: Option<&'a Path>,
        pub tick: f64,
        pub cc: CostCfg,
        pub thr_hc: bool,
        pub bar_ms: i64,
    }

    /// Load one leg: at-dcx bars and costs (`Series::with_costs`), tier column aligned by ts.
    pub fn load_leg(sp: &LegSpec) -> Result<Ser> {
        let bars: Bars = read_bars(sp.path, sp.bar_ms, 1).with_context(|| sp.path.display().to_string())?;
        let tiers = read_tier(sp.path)?;
        let funding = match sp.funding {
            Some(p) => read_funding(p)?,
            None => Vec::new(),
        };
        let start = bars.ts.first().copied().unwrap_or(0);
        let s = Series::with_costs(bars, funding.clone(), sp.tick, sp.bar_ms, start, |_| 1, &sp.cc);
        let n = s.bars.len();
        let mut tier = vec![0u8; n];
        for i in 0..n {
            if let Ok(k) = tiers.binary_search_by_key(&s.bars.ts[i], |x| x.0) {
                tier[i] = tiers[k].1;
            }
        }
        let thr: Vec<f64> = (0..n).map(|i| if sp.thr_hc { s.hc[i] } else { sp.tick / s.bars.c[i] }).collect();
        Ok(Ser {
            ts: s.bars.ts.clone(),
            o: s.bars.o.clone(),
            h: s.bars.h.clone(),
            l: s.bars.l.clone(),
            c: s.bars.c.clone(),
            fill: s.fill.clone(),
            cost: s.cost.clone(),
            maker: s.maker.clone(),
            thr,
            tier,
            funds: vec![Fund { f: funding, abs: sp.cc.swap_abs, sign: 1.0 }],
            bar_ms: sp.bar_ms,
        })
    }

    /// Log-ratio pair s = ln(P_A / P_B) on the common bar timestamps: price = P_A / P_B (so ln price = s), open = O_A / O_B,
    /// high / low = max / min of open and close (close-synchronous bars); every fill pays taker on both legs.
    pub fn pair(a: &Ser, b: &Ser) -> Ser {
        let mut s = Ser { bar_ms: a.bar_ms, ..Default::default() };
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a.ts[i] < b.ts[j] {
                i += 1;
            } else if a.ts[i] > b.ts[j] {
                j += 1;
            } else {
                let o = a.o[i] / b.o[j];
                let c = a.c[i] / b.c[j];
                s.ts.push(a.ts[i]);
                s.o.push(o);
                s.c.push(c);
                s.h.push(o.max(c));
                s.l.push(o.min(c));
                s.fill.push(a.fill[i] + b.fill[j]);
                s.cost.push(a.cost[i] + b.cost[j]);
                s.maker.push(a.fill[i] + b.fill[j]);
                s.thr.push(a.thr[i] + b.thr[j]);
                s.tier.push(a.tier[i].min(b.tier[j]));
                i += 1;
                j += 1;
            }
        }
        let mut fa = a.funds.clone();
        let mut fb = b.funds.clone();
        for f in fb.iter_mut() {
            f.sign = -f.sign;
        }
        fa.append(&mut fb);
        s.funds = fa;
        s
    }
}

// ====================================================================== engines

pub mod eng {
    use super::HOLE_MS;
    use super::ser::Ser;

    pub const TRADE_COLS: [&str; 18] = ["item", "job", "var", "side", "sig_ts", "entry_ts", "exit_ts", "gross", "cost", "fund", "risk", "sig",
                                        "hold", "reason", "flags", "extra", "win", "tier"];
    pub mod job {
        pub const F1: u32 = 1;
        pub const FADE: u32 = 2;
        pub const SGRID: u32 = 3;
        pub const SESS: u32 = 4;
        pub const GFIX: u32 = 5;
    }
    pub mod reason {
        pub const TP: u8 = 1;
        pub const SL: u8 = 2;
        pub const TIME: u8 = 3;
        pub const END: u8 = 4;
        pub const HOLE: u8 = 5;
        pub const MARKER: u8 = 9;
    }

    #[derive(Clone, Debug, Default)]
    pub struct Trade {
        pub item: u32,
        pub job: u32,
        pub var: u32,
        pub side: i8,
        pub sig_ts: i64,
        pub entry_ts: i64,
        pub exit_ts: i64,
        /// side * ln(exit / entry)
        pub gross: f64,
        /// entry + exit cost (fractions of notional)
        pub cost: f64,
        pub fund: f64,
        /// risk per unit notional at entry (stop distance as a fraction; grid: alpha)
        pub risk: f64,
        /// per-bar EWMA sigma at the signal
        pub sig: f64,
        pub hold: u32,
        pub reason: u8,
        pub flags: u32,
        pub extra: f64,
        pub win: i64,
        pub tier: u8,
    }

    impl Trade {
        pub fn row(&self) -> [f64; 18] {
            [self.item as f64, self.job as f64, self.var as f64, self.side as f64, self.sig_ts as f64, self.entry_ts as f64, self.exit_ts as f64,
             self.gross, self.cost, self.fund, self.risk, self.sig, self.hold as f64, self.reason as f64, self.flags as f64, self.extra,
             self.win as f64, self.tier as f64]
        }
        pub fn net(&self) -> f64 {
            self.gross - self.cost - self.fund
        }
    }

    pub struct Exit {
        pub i: usize,
        pub px: f64,
        pub cost: f64,
        pub reason: u8,
    }

    /// Walk a position entered at the open of bar `e` at `px` with a take-profit (limit, trade-through) and a stop
    /// (taker; gap-aware from the bar after entry); time stop at the close of bar e + max_hold; forced exit at the last close
    /// before a data hole (> 5 days) or at the end of the data. Stop before take-profit inside a bar.
    pub fn walk(s: &Ser, side: i8, e: usize, tp: f64, sl: f64, max_hold: usize) -> Exit {
        let n = s.len();
        let last = (e + max_hold).min(n - 1);
        for j in e..=last {
            if j > e && s.ts[j] - s.ts[j - 1] > HOLE_MS {
                return Exit { i: j - 1, px: s.c[j - 1], cost: s.cost[j - 1], reason: super::eng::reason::HOLE };
            }
            let long = side > 0;
            let sl_hit = if long { s.l[j] <= sl } else { s.h[j] >= sl };
            if sl_hit {
                let gap = j > e && (if long { s.o[j] < sl } else { s.o[j] > sl });
                return Exit { i: j, px: if gap { s.o[j] } else { sl }, cost: s.fill[j], reason: reason::SL };
            }
            let tp_hit = if long { s.h[j] > tp * (1.0 + s.thr[j]) } else { s.l[j] < tp * (1.0 - s.thr[j]) };
            if tp_hit {
                return Exit { i: j, px: tp, cost: s.maker[j], reason: reason::TP };
            }
        }
        Exit { i: last, px: s.c[last], cost: s.cost[last], reason: if last == e + max_hold { reason::TIME } else { reason::END } }
    }

    fn book(s: &Ser, t: &mut Trade, e: usize, entry_px: f64, ex: &Exit) {
        t.entry_ts = s.ts[e];
        t.exit_ts = s.ts[ex.i] + s.bar_ms;
        t.gross = t.side as f64 * (ex.px / entry_px).ln();
        t.cost = s.fill[e] + ex.cost;
        t.fund = s.funding(t.side as f64, t.entry_ts, t.exit_ts);
        t.hold = (ex.i - e + 1) as u32;
        t.reason = ex.reason;
    }

    /// Gate modes shared by F1 and the fade: 0 = the paper's gate, 1 = ungated, 2 = VOLTF proxy in place of it.
    pub const GATES: [u32; 3] = [0, 1, 2];

    /// F1 rules. regime(t) under gate 0: trend if H > hi, MR if H < lo; gate 2: trend if vol rising (VOLTF proxy), else MR;
    /// gate 1: both rule sets (a conflict = no trade). Trend: long iff r_t > 0 and z20 > 1.5 (short mirrored); MR: long iff
    /// z10 < -2, short iff z10 > 2. TP k ATR14, SL 1.5 ATR14, time stop w/2 bars. One position at a time.
    pub fn f1_rules(s: &Ser, hurst: &[f64], lo: f64, hi: f64, w: usize, k_tp: f64, gate: u32, ind: &Ind, start_ms: i64) -> Vec<Trade> {
        let n = s.len();
        let mut out = Vec::new();
        let mut t = 1;
        while t + 1 < n {
            if s.ts[t] < start_ms || s.tier[t] == 0 || !ind.atr[t].is_finite() || ind.atr[t] <= 0.0 || s.ts[t + 1] - s.ts[t] > HOLE_MS {
                t += 1;
                continue;
            }
            let r = s.c[t] / s.c[t - 1] - 1.0;
            let z20 = ind.z20[t];
            let z10 = ind.z10[t];
            let tr = if r > 0.0 && z20 > 1.5 { 1 } else if r < 0.0 && z20 < -1.5 { -1 } else { 0 };
            let mr = if z10 < -2.0 { 1 } else if z10 > 2.0 { -1 } else { 0 };
            let (side, flag) = match gate {
                0 => {
                    let h = hurst[t];
                    if !h.is_finite() { (0, 0) } else if h > hi { (tr, 1) } else if h < lo { (mr, 2) } else { (0, 0) }
                }
                2 => {
                    if ind.vt[t] { (tr, 1) } else { (mr, 2) }
                }
                _ => {
                    if tr != 0 && mr != 0 && tr != mr { (0, 0) } else if tr != 0 { (tr, 1) } else { (mr, 2) }
                }
            };
            if side == 0 {
                t += 1;
                continue;
            }
            let e = t + 1;
            let px = s.o[e];
            let a = ind.atr[t];
            let sd = side as f64;
            let tp = px + sd * k_tp * a;
            let sl = px - sd * 1.5 * a;
            let ex = walk(s, side as i8, e, tp, sl, (w / 2).max(1));
            let mut tr_ = Trade { side: side as i8, sig_ts: s.ts[t], risk: 1.5 * a / px, sig: ind.sig[t], flags: flag, extra: hurst[t], tier: s.tier[t],
                                  ..Default::default() };
            book(s, &mut tr_, e, px, &ex);
            out.push(tr_);
            t = ex.i + 1;
        }
        out
    }

    /// Indicator bundle per series.
    pub struct Ind {
        pub atr: Vec<f64>,
        pub adx: Vec<f64>,
        pub sig: Vec<f64>,
        pub z10: Vec<f64>,
        pub z20: Vec<f64>,
        pub vt: Vec<bool>,
    }

    impl Ind {
        pub fn new(s: &Ser) -> Ind {
            let x = s.x();
            Ind { atr: super::ind::atr_wilder(&s.h, &s.l, &s.c, 14), adx: super::ind::adx_wilder(&s.h, &s.l, &s.c, 14),
                  sig: super::ind::ewma_sigma(&x, 0.97), z10: super::ind::zscore(&s.c, 10), z20: super::ind::zscore(&s.c, 20),
                  vt: super::ind::voltf_proxy(&x) }
        }
    }

    pub fn adx_bucket(a: f64) -> u32 {
        if a <= 25.0 { 0 } else if a <= 45.0 { 1 } else { 2 }
    }

    /// F3 extension fade: short iff C_t > max(C_{t-1..t-5}) + m ATR14_t, long iff C_t < min(...) - m ATR14_t. Gate 0:
    /// ADX14 > 45; 1: every bucket; 2: VOLTF proxy on. TP 1.0 ATR, SL 1.5 ATR, time stop 20 bars. extra = cost-adjusted
    /// break-even hit rate (SL + c) / (TP + SL), c = 2 x predicted per-side cost at the signal in ATR units.
    pub fn fade(s: &Ser, m: f64, gate: u32, ind: &Ind, start_ms: i64) -> Vec<Trade> {
        let n = s.len();
        let mut out = Vec::new();
        let mut t = 6;
        while t + 1 < n {
            let a = ind.atr[t];
            if s.ts[t] < start_ms || s.tier[t] == 0 || !a.is_finite() || a <= 0.0 || s.ts[t + 1] - s.ts[t] > HOLE_MS {
                t += 1;
                continue;
            }
            let mx = s.c[t - 5..t].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mn = s.c[t - 5..t].iter().cloned().fold(f64::INFINITY, f64::min);
            let side: i8 = if s.c[t] > mx + m * a { -1 } else if s.c[t] < mn - m * a { 1 } else { 0 };
            let ok = match gate {
                0 => ind.adx[t].is_finite() && ind.adx[t] > 45.0,
                2 => ind.vt[t],
                _ => true,
            };
            if side == 0 || !ok {
                t += 1;
                continue;
            }
            let e = t + 1;
            let px = s.o[e];
            let sd = side as f64;
            let ex = walk(s, side, e, px + sd * a, px - sd * 1.5 * a, 20);
            let c_atr = 2.0 * s.cost[t] * px / a;
            let bucket = if ind.adx[t].is_finite() { adx_bucket(ind.adx[t]) } else { 3 };
            let mut tr = Trade { side, sig_ts: s.ts[t], risk: 1.5 * a / px, sig: ind.sig[t], flags: bucket | if ind.vt[t] { 4 } else { 0 },
                                 extra: (1.5 + c_atr) / 2.5, tier: s.tier[t], ..Default::default() };
            book(s, &mut tr, e, px, &ex);
            out.push(tr);
            t = ex.i + 1;
        }
        out
    }

    /// Geometric grid over bars [i0, i1): buy limits at P0 (1 + a)^-i and sell limits at P0 (1 + a)^i, i = 1..n; a filled
    /// level gets a take-profit one level back toward P0 (level 1's is P0) from the next bar on; a level re-arms after its
    /// take-profit (from the next bar); everything still open is closed at the close of bar i1 - 1 (taker). One unit of
    /// notional per level; trades carry risk = a. Returns the level trades.
    pub fn grid_window(s: &Ser, i0: usize, i1: usize, p0: f64, a: f64, n: usize, tmpl: &Trade) -> Vec<Trade> {
        let mut out = Vec::new();
        let lvl = |i: i32| p0 * (1.0 + a).powi(i);
        // state per level k (0..n buys, n..2n sells): (entry bar, entry px, entry cost)
        let mut hold: Vec<Option<(usize, f64, f64)>> = vec![None; 2 * n];
        let mut armed_from = vec![i0; 2 * n];
        for j in i0..i1 {
            for k in 0..2 * n {
                let (side, i) = if k < n { (1i8, k as i32 + 1) } else { (-1i8, (k - n) as i32 + 1) };
                let px = if side > 0 { lvl(-i) } else { lvl(i) };
                let tp = if side > 0 { lvl(-(i - 1)) } else { lvl(i - 1) };
                if let Some((e, epx, ec)) = hold[k] {
                    if j > e {
                        let hit = if side > 0 { s.h[j] > tp * (1.0 + s.thr[j]) } else { s.l[j] < tp * (1.0 - s.thr[j]) };
                        if hit {
                            let mut t = tmpl.clone();
                            t.side = side;
                            t.entry_ts = s.ts[e];
                            t.exit_ts = s.ts[j] + s.bar_ms;
                            t.gross = side as f64 * (tp / epx).ln();
                            t.cost = ec + s.maker[j];
                            t.fund = s.funding(side as f64, t.entry_ts, t.exit_ts);
                            t.hold = (j - e + 1) as u32;
                            t.reason = reason::TP;
                            t.risk = a;
                            t.extra = a;
                            out.push(t);
                            hold[k] = None;
                            armed_from[k] = j + 1;
                        }
                    }
                    continue;
                }
                if j < armed_from[k] {
                    continue;
                }
                let fill = if side > 0 { s.l[j] < px * (1.0 - s.thr[j]) } else { s.h[j] > px * (1.0 + s.thr[j]) };
                if fill {
                    hold[k] = Some((j, px, s.maker[j]));
                }
            }
        }
        let last = i1 - 1;
        for k in 0..2 * n {
            if let Some((e, epx, ec)) = hold[k] {
                let side = if k < n { 1i8 } else { -1i8 };
                let mut t = tmpl.clone();
                t.side = side;
                t.entry_ts = s.ts[e];
                t.exit_ts = s.ts[last] + s.bar_ms;
                t.gross = side as f64 * (s.c[last] / epx).ln();
                t.cost = ec + s.cost[last];
                t.fund = s.funding(side as f64, t.entry_ts, t.exit_ts);
                t.hold = (last - e + 1) as u32;
                t.reason = reason::END;
                t.risk = a;
                t.extra = a;
                out.push(t);
            }
        }
        out
    }

    /// Realised sigma of a window: sqrt of the sum of squared log returns of bars [i0, i1) (first return from bar i0's open).
    pub fn window_sigma(s: &Ser, i0: usize, i1: usize) -> f64 {
        let mut v = (s.c[i0] / s.o[i0]).ln().powi(2);
        for j in i0 + 1..i1 {
            v += (s.c[j] / s.c[j - 1]).ln().powi(2);
        }
        v.sqrt()
    }

    /// Bars [i, i + k) exist contiguously (timestamps exactly bar_ms apart).
    pub fn contiguous(s: &Ser, i: usize, k: usize) -> bool {
        i + k <= s.len() && s.ts[i + k - 1] - s.ts[i] == (k as i64 - 1) * s.bar_ms
    }

    pub fn median(v: &[f64]) -> f64 {
        let mut w: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
        if w.is_empty() {
            return f64::NAN;
        }
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = w.len() / 2;
        if w.len() % 2 == 1 { w[m] } else { 0.5 * (w[m - 1] + w[m]) }
    }

    fn splitmix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// F2 session spec: window starts at local `minute` (tz rules) on weekdays in `wd`, lengths `l_min` minutes, grid
    /// levels `n`, spacing multipliers `c` (a = c x sigma_L-hat).
    pub struct SessSpec {
        pub code: u32,
        pub tz: super::clock::Tz,
        pub minute: i64,
        pub wd: u8,
        pub l_min: Vec<i64>,
        pub n: Vec<usize>,
        pub c: Vec<f64>,
        pub placebo: bool,
    }

    fn find(s: &Ser, t: i64) -> Option<usize> {
        s.ts.binary_search(&t).ok()
    }

    fn emit_window(s: &Ser, i0: usize, k: usize, a: f64, n: usize, tmpl: &Trade, out: &mut Vec<Trade>) {
        let mut mk = tmpl.clone();
        mk.entry_ts = s.ts[i0];
        mk.reason = reason::MARKER;
        mk.risk = a;
        mk.extra = a;
        out.push(mk);
        let mut t = tmpl.clone();
        t.entry_ts = s.ts[i0];
        out.extend(grid_window(s, i0, i0 + k, s.o[i0], a, n, &t));
    }

    /// F2: the sigma-scaled grid at session opens. sigma_L-hat = median realised sigma of the previous 20 valid real windows of
    /// the same length (>= 10 needed). Placebos (same a): win 1 = a random contiguous L-minute window of the same UTC day not
    /// overlapping the real one (deterministic seed); win 2 = the DST-naive fixed clock window (n/a when it equals the real
    /// open). Every run window emits a marker row (reason 9) so zero-fill sessions count. var = code*1000 + L*100 + n*10 + c.
    pub fn session_grid(s: &Ser, ind: &Ind, sp: &SessSpec, start_ms: i64, seed: u64) -> Vec<Trade> {
        use super::DAY_MS;
        use super::clock::{fixed_clock_starts, offset_ms, session_starts};
        let mut out = Vec::new();
        if s.len() < 2 {
            return out;
        }
        let (t0, t1) = (s.ts[0], s.ts[s.len() - 1]);
        let starts = session_starts(sp.tz, sp.minute, sp.wd, t0, t1);
        for (li, &lm) in sp.l_min.iter().enumerate() {
            if (lm * 60_000) % s.bar_ms != 0 {
                continue;
            }
            let k = (lm * 60_000 / s.bar_ms) as usize;
            if k < 2 {
                continue;
            }
            let mut hist: Vec<f64> = Vec::new();
            for &st in &starts {
                let Some(i0) = find(s, st) else { continue };
                if !contiguous(s, i0, k) {
                    continue;
                }
                let sg = window_sigma(s, i0, i0 + k);
                if hist.len() >= 10 && st >= start_ms && s.tier[i0] > 0 {
                    let sh = median(&hist[hist.len().saturating_sub(20)..]);
                    // placebo windows
                    let mut pa: Option<usize> = None;
                    let mut pb: Option<usize> = None;
                    if sp.placebo {
                        let d0 = st.div_euclid(DAY_MS) * DAY_MS;
                        let lo = s.ts.partition_point(|&x| x < d0);
                        let hi = s.ts.partition_point(|&x| x < d0 + DAY_MS);
                        if hi > lo + k {
                            let mut z = seed ^ (st as u64);
                            for _ in 0..40 {
                                z = splitmix(z);
                                let j = lo + (z % ((hi - k - lo + 1) as u64)) as usize;
                                if (j + k <= i0 || j >= i0 + k) && contiguous(s, j, k) && s.ts[j + k - 1] < d0 + DAY_MS {
                                    pa = Some(j);
                                    break;
                                }
                            }
                        }
                        let lday = (st + offset_ms(sp.tz, st)).div_euclid(DAY_MS);
                        let fx = fixed_clock_starts(sp.tz, sp.minute, 0x7f, lday * DAY_MS - 2 * DAY_MS, lday * DAY_MS + 2 * DAY_MS);
                        let cand = fx.into_iter().find(|&u| (u + sp.tz.std_offset()).div_euclid(DAY_MS) == lday);
                        if let Some(u) = cand
                            && u != st
                            && let Some(j) = find(s, u)
                            && contiguous(s, j, k)
                        {
                            pb = Some(j);
                        }
                    }
                    for (ni, &n) in sp.n.iter().enumerate() {
                        for (ci, &c) in sp.c.iter().enumerate() {
                            let a = c * sh;
                            if !(a.is_finite() && a > 0.0) {
                                continue;
                            }
                            let var = sp.code * 1000 + li as u32 * 100 + ni as u32 * 10 + ci as u32;
                            let tmpl = Trade { job: job::SESS, var, sig_ts: st, sig: sh, tier: s.tier[i0], win: 0, ..Default::default() };
                            emit_window(s, i0, k, a, n, &tmpl, &mut out);
                            if let Some(j) = pa {
                                emit_window(s, j, k, a, n, &Trade { win: 1, ..tmpl.clone() }, &mut out);
                            }
                            if let Some(j) = pb {
                                emit_window(s, j, k, a, n, &Trade { win: 2, ..tmpl.clone() }, &mut out);
                            }
                        }
                    }
                }
                hist.push(sg);
            }
        }
        let _ = ind;
        out
    }

    /// H-HFFX-5 reproduction: fixed a, n, L on (var 0) the fixed 14:30 UTC clock (09:30 NY at the winter offset all year,
    /// the paper's) and (var 1) the DST-correct 09:30 NY open, weekdays, starts in [t0, t1].
    pub fn grid_fixed(s: &Ser, a: f64, n: usize, l_min: i64, t0: i64, t1: i64) -> Vec<Trade> {
        use super::clock::{Tz, fixed_clock_starts, session_starts};
        let mut out = Vec::new();
        let k = (l_min * 60_000 / s.bar_ms) as usize;
        for (var, starts) in [(0u32, fixed_clock_starts(Tz::NewYork, 570, 0b0011111, t0, t1)), (1u32, session_starts(Tz::NewYork, 570, 0b0011111, t0, t1))] {
            for st in starts {
                let Some(i0) = find(s, st) else { continue };
                if !contiguous(s, i0, k) {
                    continue;
                }
                let tmpl = Trade { job: job::GFIX, var, sig_ts: st, tier: s.tier[i0], ..Default::default() };
                emit_window(s, i0, k, a, n, &tmpl, &mut out);
            }
        }
        out
    }

    /// F1 forecast-test origins every w/4 bars: (ts, H_t, trailing rho1 over the last w returns, rho1 and VR(4) of the next
    /// w/4 returns, tier). Origins whose span crosses a data hole are skipped.
    pub fn f1_origins(s: &Ser, hurst: &[f64], w: usize, start_ms: i64) -> Vec<[f64; 6]> {
        use super::ind::{rho1, vr};
        let x = s.x();
        let st = (w / 4).max(2);
        let mut out = Vec::new();
        let mut t = w;
        while t + st < s.len() {
            let span_ok = s.ts[t + st] - s.ts[t - w] <= ((w + st) as i64) * s.bar_ms + super::HOLE_MS
                && (t - w + 1..=t + st).all(|j| s.ts[j] - s.ts[j - 1] <= super::HOLE_MS);
            if span_ok && s.ts[t] >= start_ms && hurst[t].is_finite() && s.tier[t] > 0 {
                let rb: Vec<f64> = (t + 1 - w..=t).map(|j| x[j] - x[j - 1]).collect();
                let rf: Vec<f64> = (t + 1..=t + st).map(|j| x[j] - x[j - 1]).collect();
                out.push([s.ts[t] as f64, hurst[t], rho1(&rb), rho1(&rf), vr(&rf, 4), s.tier[t] as f64]);
            }
            t += st;
        }
        out
    }

    /// F3 SmartGrid: the grid run continuously on consecutive `win`-bar windows; a = c x median realised sigma of the last
    /// 20 complete windows (>= 10 needed); P0 = the window's first open. flags = ADX14 bucket at the bar before the window
    /// (the hybrid's deterministic size 1.0 / 0.5 / 0.2 is applied downstream). Windows with a hole or tier 0 are skipped.
    pub fn smart_grid(s: &Ser, n_lvl: usize, c: f64, win: usize, ind: &Ind, start_ms: i64) -> Vec<Trade> {
        let mut out = Vec::new();
        let mut hist: Vec<f64> = Vec::new();
        let mut i0 = 1;
        let mut w = 0i64;
        while i0 + win <= s.len() {
            let i1 = i0 + win;
            let has_hole = (i0 + 1..i1).any(|j| s.ts[j] - s.ts[j - 1] > HOLE_MS);
            if has_hole {
                i0 = i1;
                hist.clear();
                continue;
            }
            let sg = window_sigma(s, i0, i1);
            if hist.len() >= 10 && s.ts[i0] >= start_ms && s.tier[i0] > 0 {
                let a = c * median(&hist[hist.len().saturating_sub(20)..]);
                if a.is_finite() && a > 0.0 {
                    let adx = ind.adx[i0 - 1];
                    let tmpl = Trade { job: job::SGRID, sig_ts: s.ts[i0], sig: ind.sig[i0 - 1], win: w,
                                       flags: if adx.is_finite() { adx_bucket(adx) } else { 3 }, tier: s.tier[i0], ..Default::default() };
                    let mut mk = tmpl.clone();
                    mk.reason = reason::MARKER;
                    mk.risk = a;
                    mk.extra = a;
                    out.push(mk);
                    out.extend(grid_window(s, i0, i1, s.o[i0], a, n_lvl, &tmpl));
                }
            }
            hist.push(sg);
            i0 = i1;
            w += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::clock::*;
    use super::eng::*;
    use super::ind::*;
    use super::ser::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn gauss(seed: &mut u64) -> f64 {
        let u1 = lcg(seed).max(1e-12);
        let u2 = lcg(seed);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn civil_roundtrip_and_weekday() {
        for z in [-1000i64, 0, 19_000, 20_500, 21_000] {
            let (y, m, d) = civil_from_days(z);
            assert_eq!(days_from_civil(y, m, d), z);
        }
        assert_eq!(weekday(0), 3); // 1970-01-01 Thursday
        assert_eq!(weekday(days_from_civil(2026, 12, 20)), 6); // Sunday
    }

    #[test]
    fn dst_transitions() {
        // US 2025: 9 March -> 2 November; 09:30 NY = 14:30 UTC on 7 March, 13:30 UTC on 10 March and 31 October, 14:30 on 3 November
        let h = 3_600_000i64;
        let utc = |y, m, d| days_from_civil(y, m, d) * super::DAY_MS;
        assert_eq!(local_to_utc(Tz::NewYork, days_from_civil(2025, 3, 7), 570), utc(2025, 3, 7) + 14 * h + h / 2);
        assert_eq!(local_to_utc(Tz::NewYork, days_from_civil(2025, 3, 10), 570), utc(2025, 3, 10) + 13 * h + h / 2);
        assert_eq!(local_to_utc(Tz::NewYork, days_from_civil(2025, 10, 31), 570), utc(2025, 10, 31) + 13 * h + h / 2);
        assert_eq!(local_to_utc(Tz::NewYork, days_from_civil(2025, 11, 3), 570), utc(2025, 11, 3) + 14 * h + h / 2);
        // UK 2025: 30 March -> 26 October; 08:00 London = 07:00 UTC in summer
        assert_eq!(local_to_utc(Tz::London, days_from_civil(2025, 3, 28), 480), utc(2025, 3, 28) + 8 * h);
        assert_eq!(local_to_utc(Tz::London, days_from_civil(2025, 3, 31), 480), utc(2025, 3, 31) + 7 * h);
        assert_eq!(local_to_utc(Tz::London, days_from_civil(2025, 10, 27), 480), utc(2025, 10, 27) + 8 * h);
        // Tokyo: 09:00 JST = 00:00 UTC
        assert_eq!(local_to_utc(Tz::Tokyo, days_from_civil(2025, 7, 1), 540), utc(2025, 7, 1));
        // the 18:00 NY CME re-open on a Sunday of the March switch is already EDT
        assert_eq!(local_to_utc(Tz::NewYork, days_from_civil(2025, 3, 9), 1080), utc(2025, 3, 9) + 22 * h);
        let st = session_starts(Tz::NewYork, 570, 0b0011111, utc(2025, 3, 3), utc(2025, 3, 15));
        assert_eq!(st.len(), 10);
        let fx = fixed_clock_starts(Tz::NewYork, 570, 0b0011111, utc(2025, 3, 10), utc(2025, 3, 11));
        assert_eq!(fx, vec![utc(2025, 3, 10) + 14 * h + h / 2]);
    }

    #[test]
    fn rolling_dfa_matches_direct() {
        let mut seed = 7u64;
        let mut x = vec![0.0];
        for _ in 0..1500 {
            let v = *x.last().unwrap() + 0.01 * gauss(&mut seed);
            x.push(v);
        }
        for w in [100usize, 250] {
            let h = rolling_dfa(&x, w);
            for t in [w, w + 1, 700, 1500] {
                let r: Vec<f64> = (t + 1 - w..=t).map(|i| x[i] - x[i - 1]).collect();
                let d = dfa_h(&r);
                assert!((h[t] - d).abs() < 1e-9, "w {w} t {t}: {} vs {d}", h[t]);
            }
        }
    }

    #[test]
    fn dfa_separates_persistence() {
        let mut seed = 11u64;
        let (mut hw, mut hm, mut hp) = (0.0, 0.0, 0.0);
        for _ in 0..40 {
            let e: Vec<f64> = (0..500).map(|_| gauss(&mut seed)).collect();
            let mr: Vec<f64> = (0..500).map(|i| if i == 0 { e[0] } else { e[i] - 0.8 * e[i - 1] }).collect();
            let mut pr = vec![e[0]];
            for i in 1..500 {
                let v = 0.5 * pr[i - 1] + e[i];
                pr.push(v);
            }
            hw += dfa_h(&e) / 40.0;
            hm += dfa_h(&mr) / 40.0;
            hp += dfa_h(&pr) / 40.0;
        }
        assert!((hw - 0.5).abs() < 0.08, "white {hw}");
        assert!(hm < hw - 0.1, "MA(1) {hm} vs {hw}");
        assert!(hp > hw + 0.1, "AR(1) {hp} vs {hw}");
    }

    #[test]
    fn wilder_atr_adx_basic() {
        let n = 60;
        let c: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
        let h: Vec<f64> = c.iter().map(|v| v + 0.5).collect();
        let l: Vec<f64> = c.iter().map(|v| v - 0.5).collect();
        let a = atr_wilder(&h, &l, &c, 14);
        assert!(a[13].is_nan());
        assert!((a[14] - 1.5).abs() < 1e-12);
        let adx = adx_wilder(&h, &l, &c, 14);
        assert!(adx[26].is_nan() && adx[27].is_finite());
        assert!((adx[40] - 100.0).abs() < 1e-9, "pure up-trend ADX {}", adx[40]);
    }

    fn flat_ser(c: Vec<f64>, h: Vec<f64>, l: Vec<f64>) -> Ser {
        let n = c.len();
        Ser { ts: (0..n as i64).map(|i| i * 60_000).collect(), o: c.clone(), h, l, c, fill: vec![0.001; n], cost: vec![0.001; n],
              maker: vec![0.0002; n], thr: vec![0.0; n], tier: vec![1; n], funds: vec![], bar_ms: 60_000 }
    }

    #[test]
    fn grid_trade_through_and_tp() {
        // P0 = 100, a = 1 %: buy level 1 at 99.0099; bar 1 low 99.0 fills it, bar 2 high 100.1 takes profit at 100.
        let c = vec![100.0, 99.5, 100.0, 100.0];
        let h = vec![100.0, 99.9, 100.1, 100.0];
        let l = vec![100.0, 99.0, 99.8, 100.0];
        let s = flat_ser(c, h, l);
        let tr = grid_window(&s, 0, 4, 100.0, 0.01, 2, &Trade::default());
        assert_eq!(tr.len(), 1);
        assert_eq!(tr[0].reason, reason::TP);
        assert!((tr[0].gross - (100.0f64 / (100.0 / 1.01)).ln()).abs() < 1e-12);
        assert!((tr[0].cost - 0.0004).abs() < 1e-12);
        // touching the level exactly (no trade-through) does not fill
        let s2 = flat_ser(vec![100.0, 99.5, 100.0], vec![100.0, 99.9, 100.2], vec![100.0, 100.0 / 1.01, 99.9]);
        let mut s2 = s2;
        s2.thr = vec![1e-6; 3];
        assert!(grid_window(&s2, 0, 3, 100.0, 0.01, 2, &Trade::default()).is_empty());
    }

    #[test]
    fn grid_flattens_at_window_end() {
        let s = flat_ser(vec![100.0, 98.5, 98.0], vec![100.0, 99.0, 98.6], vec![100.0, 98.3, 97.9]);
        let tr = grid_window(&s, 0, 3, 100.0, 0.01, 2, &Trade::default());
        assert_eq!(tr.len(), 2); // levels 1 and 2 filled on bar 1, both closed at bar 2's close
        assert!(tr.iter().all(|t| t.reason == reason::END && t.side == 1));
    }

    #[test]
    fn walk_stop_before_tp_in_same_bar() {
        let s = flat_ser(vec![100.0, 100.0, 100.0], vec![100.0, 103.0, 100.0], vec![100.0, 97.0, 100.0]);
        let ex = walk(&s, 1, 1, 102.0, 98.0, 10);
        assert_eq!(ex.reason, reason::SL);
        assert_eq!(ex.px, 98.0);
    }

    #[test]
    fn pair_is_log_ratio() {
        let a = flat_ser(vec![10.0, 11.0], vec![10.0, 11.0], vec![10.0, 11.0]);
        let b = flat_ser(vec![5.0, 5.0], vec![5.0, 5.0], vec![5.0, 5.0]);
        let p = pair(&a, &b);
        assert!((p.c[1].ln() - (11.0f64 / 5.0).ln()).abs() < 1e-12);
        assert!((p.fill[0] - 0.002).abs() < 1e-12);
    }
}
