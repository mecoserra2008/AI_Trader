//! WKMMT (`atx-wkmmt`): tick-by-tick and queue-aware replay of WKMMR's rule R* (the close-anchored, side-restricted
//! weekend ladder) on real Bybit books and the public tick tape (block WKMMT in research/hypotheses.yaml; research only:
//! no network, no orders, no keys).
//!
//!   atx-wkmmt --spec spec.json --out DIR
//!
//! The market (book rebuild from ob200 / orderbook.50, 1 m closes, mids), the queue accounting (`Queue`, pro-rata or
//! behind-first cancels) and the tape reader are `at_wkmmq`'s, used unchanged (the at-wkmmr pattern). This crate adds:
//!
//! * **Variants** = fill model x order latency x decision clock, all run in one pass over the same events:
//!   - `through` (T-through): a print at least one quote tick through our price fills us (the bar rule at tick level);
//!   - `touch` (T-touch): a print at our price with the taker on the other side, or any print through it, fills us;
//!   - `queue` (Q): we join behind the displayed size at our price; prints at our price on our side eat the queue ahead
//!     first, then us; prints through our price or a real order crossing our level fill us; unexplained level decreases
//!     are cancels taken pro rata from ahead and behind (WKMMQ's calibrated model). RPI / off-grid prints never fill Q.
//!   - `latency_ms`: an order goes live (after a post-only check against the real book) `latency_ms` after the decision,
//!     and a cancel takes effect `latency_ms` after it is sent; an unchanged target price keeps its queue place.
//!   - `clock_ms` = 60000: decisions on 1 m boundaries B = start + k min (k >= 1) from the close of [B - 1 min, B), WKMMR's
//!     clock exactly; any other value: decisions every `clock_ms` from start + 1 min, from the last print before B.
//! * **Rule R** (as WKMMR): S_k = ceil(P_ref exp(+k D sigma)), B_k = floor(P_ref exp(-k D sigma)) on the quote tick, k =
//!   1..L, m fills per level; with inventory x lots the ask sits at level k_a = max(1, ceil((max(-x,0)+1)/m)) (if k_a <= L)
//!   at max(S_k_a, C + 1 quote tick), the bid at k_b at min(B_k_b, C - 1 quote tick); one lot per order; caps `max_lots`.
//!   A price set by the clamp rather than the level is flagged `clamped`.
//! * **Exit** at `end_ms` (T_e): every order is cancelled and the inventory is crossed by walking the real book (bids for a
//!   long, asks for a short) level by level, plus the taker fee. The touch price and the walked VWAP are both reported.
//! * **Outputs**: summary.json (per variant: net, fees, exit cost (walk and touch), fills by kind, funnel, clamped fills,
//!   max drawdown of the minute equity at the mid, mean / max |inventory|), fills.csv.gz (every fill with the mid then and
//!   at each markout horizon), l1m.csv.gz (1-minute book summary: touch, sizes, USD depth within 10 / 50 bp of the mid,
//!   last print, prints and volume in the minute) and, with `trace`, l1s.csv.gz (1-second touch) and orders.csv.gz (every
//!   order of every variant: placed, live, closed, price, clamped, filled).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::bail;
use at_core::types::InstrumentRules;
use at_match::{Grid, L2, Side};
use at_wkmmq::MultiJson;
use at_wkmmq::market::{Market, Queue, QueueModel, Tr, read_trades};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MIN_MS: i64 = 60_000;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Variant {
    pub name: String,
    /// queue | through | touch
    pub model: String,
    /// prorata | none (queue model only)
    #[serde(default = "prorata")]
    pub cancel: String,
    #[serde(default = "two_fifty")]
    pub latency_ms: i64,
    /// 60000 = WKMMR's 1 m clock; otherwise decisions every clock_ms from the last print.
    #[serde(default = "minute")]
    pub clock_ms: i64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Trace {
    pub from_ms: i64,
    pub to_ms: i64,
    #[serde(default = "thousand")]
    pub every_ms: i64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Spec {
    pub symbol: String,
    pub tick_size: f64,
    pub qty_step: f64,
    #[serde(default)]
    pub quote_tick: f64,
    #[serde(default)]
    pub lot_qty: f64,
    pub start_ms: i64,
    pub end_ms: i64,
    #[serde(default)]
    pub book_files: Vec<PathBuf>,
    #[serde(default)]
    pub trades_file: Option<PathBuf>,
    pub p_ref: f64,
    pub sigma: f64,
    #[serde(default)]
    pub maker_fee: f64,
    #[serde(default)]
    pub taker_fee: f64,
    #[serde(default = "two_hundred")]
    pub depth: usize,
    #[serde(default = "three")]
    pub max_lots: i64,
    /// Ladder: spacing in sigma units, levels per side, fills per level.
    pub d: f64,
    #[serde(default = "one")]
    pub l: i64,
    #[serde(default = "one")]
    pub m: i64,
    #[serde(default)]
    pub variants: Vec<Variant>,
    #[serde(default = "markouts")]
    pub markouts_s: Vec<i64>,
    /// Book messages are read until end_ms + tail_ms (markouts after the window).
    #[serde(default = "tail")]
    pub tail_ms: i64,
    /// Write the 1-minute book summary (l1m.csv.gz).
    #[serde(default = "yes")]
    pub l1m: bool,
    #[serde(default)]
    pub trace: Option<Trace>,
}

fn prorata() -> String {
    "prorata".into()
}
fn two_fifty() -> i64 {
    250
}
fn minute() -> i64 {
    MIN_MS
}
fn thousand() -> i64 {
    1000
}
fn two_hundred() -> usize {
    200
}
fn three() -> i64 {
    3
}
fn one() -> i64 {
    1
}
fn yes() -> bool {
    true
}
fn markouts() -> Vec<i64> {
    vec![60, 300, 900, 3600]
}
fn tail() -> i64 {
    3_900_000
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Model {
    Queue(QueueModel),
    Through,
    Touch,
}

#[derive(Clone, Debug)]
struct Ord {
    id: u64,
    side: Side,
    tick: i64,
    price: f64,
    leaves: i64,
    placed_ms: i64,
    active_ms: i64,
    active: bool,
    cancel_ms: Option<i64>,
    closed: bool,
    closed_ms: i64,
    q: Queue,
    ahead0: f64,
    clamped: bool,
    filled: i64,
    rejected: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct FillRec {
    pub ts: i64,
    pub side: i8,
    pub price: f64,
    pub qty: f64,
    pub kind: &'static str,
    pub ahead0: f64,
    pub age_ms: i64,
    pub pos_after: f64,
    pub clamped: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Funnel {
    pub decisions: u64,
    pub placed: u64,
    pub activated: u64,
    pub postonly_rejects: u64,
    pub cancels: u64,
    pub kept: u64,
    pub fills_queue: u64,
    pub fills_through: u64,
    pub fills_cross: u64,
    pub fills_touch: u64,
    pub fills_clamped: u64,
    pub clamped_ask_decisions: u64,
    pub clamped_bid_decisions: u64,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Walk {
    /// Volume-weighted price of the walked levels.
    pub vwap: f64,
    /// The touch price (first level).
    pub touch: f64,
    /// Levels used.
    pub levels: usize,
    /// Lots that found no displayed liquidity (priced at the last level seen).
    pub short_lots: i64,
}

/// Walk `levels` (best first; (tick, lots)) for `lots` lots; None when the side is empty.
pub fn walk_levels(levels: &[(i64, i64)], lots: i64, grid: &Grid) -> Option<Walk> {
    let first = levels.first()?;
    let (mut left, mut usd, mut used) = (lots, 0.0, 0usize);
    let mut last_px = grid.price(first.0);
    for &(t, q) in levels {
        if left <= 0 {
            break;
        }
        let take = q.min(left).max(0);
        if take == 0 {
            continue;
        }
        last_px = grid.price(t);
        usd += take as f64 * last_px;
        left -= take;
        used += 1;
    }
    let short = left.max(0);
    usd += short as f64 * last_px;
    Some(Walk { vwap: usd / lots.max(1) as f64, touch: grid.price(first.0), levels: used, short_lots: short })
}

fn floor_tick(x: f64) -> i64 {
    let r = x.round();
    if (x - r).abs() < 1e-6 { r as i64 } else { x.floor() as i64 }
}

fn ceil_tick(x: f64) -> i64 {
    let r = x.round();
    if (x - r).abs() < 1e-6 { r as i64 } else { x.ceil() as i64 }
}

/// 1-based ladder level of the next order (side +1 = bid, -1 = ask) for inventory `x` lots and `m` fills per level.
pub fn level_index(x: i64, m: i64, side: i64) -> i64 {
    let held = (side * x).max(0);
    let m = m.max(1);
    ((held + 1 + m - 1) / m).max(1)
}

/// (sells, buys) ladder prices on the quote tick `qt`.
pub fn ladder(p_ref: f64, sigma: f64, d: f64, l: i64, qt: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut s, mut b) = (vec![], vec![]);
    for k in 1..=l.max(0) {
        let off = k as f64 * d * sigma;
        s.push(((p_ref * off.exp()) / qt - 1e-9).ceil() * qt);
        b.push(((p_ref * (-off).exp()) / qt + 1e-9).floor() * qt);
    }
    (s, b)
}

pub struct Quoter {
    pub v: Variant,
    model: Model,
    latency: i64,
    clock: i64,
    end: i64,
    lot: i64,
    max_lots: i64,
    l: i64,
    m: i64,
    qt: f64,
    maker: f64,
    taker: f64,
    depth: usize,
    pub sells: Vec<f64>,
    pub buys: Vec<f64>,
    pub pos: i64,
    pub cash: f64,
    pub fees: f64,
    pub exit_cost: f64,
    pub exit_cost_touch: f64,
    pub exit_pos: i64,
    pub exit_walk: Option<Walk>,
    exit_mid: f64,
    orders: Vec<Ord>,
    done_orders: Vec<Ord>,
    keep_orders: bool,
    next_id: u64,
    pub fills: Vec<FillRec>,
    pub funnel: Funnel,
    next_dec: i64,
    next_mark: i64,
    peak: f64,
    pub max_dd: f64,
    abs_pos_sum: f64,
    marks: u64,
    pub max_abs_pos: i64,
    pub finished: bool,
    /// (ts, px) of the last print and of the last print at an earlier ms.
    last: (i64, f64),
    prev: (i64, f64),
}

impl Quoter {
    pub fn new(spec: &Spec, v: Variant, grid: &Grid, keep_orders: bool) -> anyhow::Result<Self> {
        let model = match (v.model.as_str(), v.cancel.as_str()) {
            ("queue", "prorata") => Model::Queue(QueueModel::Prorata),
            ("queue", "none") => Model::Queue(QueueModel::Pessimistic),
            ("through", _) => Model::Through,
            ("touch", _) => Model::Touch,
            (m, c) => bail!("unknown fill model {m}/{c}"),
        };
        anyhow::ensure!(spec.p_ref > 0.0 && spec.sigma > 0.0, "p_ref and sigma must be positive");
        anyhow::ensure!(v.clock_ms > 0, "clock_ms must be positive");
        let qt = if spec.quote_tick > 0.0 { spec.quote_tick } else { spec.tick_size };
        let lot = if spec.lot_qty > 0.0 { grid.lots_nearest(spec.lot_qty).max(1) } else { 1 };
        let (sells, buys) = ladder(spec.p_ref, spec.sigma, spec.d, spec.l, qt);
        let first = spec.start_ms + MIN_MS;
        Ok(Self {
            latency: v.latency_ms.max(0),
            clock: v.clock_ms,
            v,
            model,
            end: spec.end_ms,
            lot,
            max_lots: spec.max_lots,
            l: spec.l,
            m: spec.m,
            qt,
            maker: spec.maker_fee,
            taker: spec.taker_fee,
            depth: spec.depth.max(1),
            sells,
            buys,
            pos: 0,
            cash: 0.0,
            fees: 0.0,
            exit_cost: 0.0,
            exit_cost_touch: 0.0,
            exit_pos: 0,
            exit_walk: None,
            exit_mid: f64::NAN,
            orders: vec![],
            done_orders: vec![],
            keep_orders,
            next_id: 0,
            fills: vec![],
            funnel: Funnel::default(),
            next_dec: first,
            next_mark: first,
            peak: 0.0,
            max_dd: 0.0,
            abs_pos_sum: 0.0,
            marks: 0,
            max_abs_pos: 0,
            finished: false,
            last: (i64::MIN, f64::NAN),
            prev: (i64::MIN, f64::NAN),
        })
    }

    /// Every public print (also outside the window): the last-print price used by the fast clock.
    pub fn note_print(&mut self, ts: i64, px: f64) {
        if ts != self.last.0 {
            self.prev = self.last;
        }
        self.last = (ts, px);
    }

    fn print_before(&self, now: i64) -> f64 {
        if self.last.0 < now {
            self.last.1
        } else if self.prev.0 < now {
            self.prev.1
        } else {
            f64::NAN
        }
    }

    /// Fire every timer strictly before `t`: activations, effective cancels, equity marks, decisions and the exit.
    pub fn advance(&mut self, t: i64, m: &Market) {
        loop {
            if self.finished {
                return;
            }
            let mut next = self.end;
            for o in self.orders.iter().filter(|o| !o.closed) {
                if !o.active {
                    next = next.min(o.active_ms);
                }
                if let Some(c) = o.cancel_ms {
                    next = next.min(c);
                }
            }
            next = next.min(self.next_mark);
            if self.next_dec < self.end {
                next = next.min(self.next_dec);
            }
            if next >= t {
                break;
            }
            for i in 0..self.orders.len() {
                if self.orders[i].closed {
                    continue;
                }
                if self.orders[i].cancel_ms.is_some_and(|c| c <= next) {
                    self.close(i, next);
                    continue;
                }
                if !self.orders[i].active && self.orders[i].active_ms <= next {
                    self.activate(i, m, next);
                }
            }
            if self.next_mark <= next && self.next_mark <= self.end {
                self.next_mark += MIN_MS;
                self.mark(m);
            }
            if self.next_dec <= next && self.next_dec < self.end {
                let now = self.next_dec;
                self.next_dec += self.clock;
                self.decide(now, m);
            }
            if self.end <= next {
                self.flatten(m);
            }
        }
    }

    fn close(&mut self, i: usize, ts: i64) {
        let o = &mut self.orders[i];
        if !o.closed {
            o.closed = true;
            o.closed_ms = ts;
        }
    }

    fn mark(&mut self, m: &Market) {
        let Some(mid) = m.mid() else { return };
        let q = m.grid().qty(self.pos);
        let eq = self.cash - self.fees + q * mid;
        self.peak = self.peak.max(eq);
        self.max_dd = self.max_dd.min(eq - self.peak);
        self.abs_pos_sum += (self.pos.abs() as f64) / self.lot as f64;
        self.marks += 1;
    }

    fn activate(&mut self, i: usize, m: &Market, ts: i64) {
        let (side, tick) = (self.orders[i].side, self.orders[i].tick);
        let crosses = match side {
            Side::Buy => m.book.best_ask().is_some_and(|a| tick >= a.0),
            Side::Sell => m.book.best_bid().is_some_and(|b| tick <= b.0),
        };
        if crosses {
            self.funnel.postonly_rejects += 1;
            self.orders[i].rejected = true;
            self.close(i, ts);
            return;
        }
        let vis = m.visible(side, tick);
        let lvl = m.book.level_qty(side, tick) as f64;
        let o = &mut self.orders[i];
        o.active = true;
        o.q = if vis { Queue { ahead: lvl, behind: 0.0, known: true } } else { Queue::default() };
        o.ahead0 = if vis { lvl } else { f64::NAN };
        self.funnel.activated += 1;
    }

    fn place(&mut self, side: Side, tick: i64, lots: i64, clamped: bool, now: i64, grid: &Grid) {
        if lots <= 0 || tick <= 0 {
            return;
        }
        self.funnel.placed += 1;
        self.next_id += 1;
        self.orders.push(Ord {
            id: self.next_id,
            side,
            tick,
            price: grid.price(tick),
            leaves: lots,
            placed_ms: now,
            active_ms: now + self.latency,
            active: false,
            cancel_ms: None,
            closed: false,
            closed_ms: i64::MAX,
            q: Queue::default(),
            ahead0: f64::NAN,
            clamped,
            filled: 0,
            rejected: false,
        });
    }

    fn cancel_idx(&mut self, i: usize, now: i64) {
        if self.orders[i].cancel_ms.is_none() && !self.orders[i].closed {
            self.orders[i].cancel_ms = Some(now + self.latency);
            self.funnel.cancels += 1;
        }
    }

    fn fill_order(&mut self, i: usize, lots: i64, ts: i64, kind: &'static str, grid: &Grid) {
        let f = lots.min(self.orders[i].leaves);
        if f <= 0 {
            return;
        }
        self.orders[i].leaves -= f;
        self.orders[i].filled += f;
        if self.orders[i].leaves == 0 {
            self.close(i, ts);
        }
        let o = &self.orders[i];
        let (side, price, a0, age, clamped) = (o.side, o.price, o.ahead0, ts - o.active_ms, o.clamped);
        let q = grid.qty(f);
        let sgn: i64 = if side == Side::Buy { 1 } else { -1 };
        self.pos += sgn * f;
        self.cash -= sgn as f64 * q * price;
        self.fees += q * price * self.maker;
        self.max_abs_pos = self.max_abs_pos.max(self.pos.abs());
        match kind {
            "queue" => self.funnel.fills_queue += 1,
            "through" => self.funnel.fills_through += 1,
            "cross" => self.funnel.fills_cross += 1,
            _ => self.funnel.fills_touch += 1,
        }
        if clamped {
            self.funnel.fills_clamped += 1;
        }
        self.fills.push(FillRec { ts, side: sgn as i8, price, qty: q, kind, ahead0: a0, age_ms: age, pos_after: grid.qty(self.pos), clamped });
    }

    /// A public trade inside the quoting window.
    pub fn on_trade(&mut self, tr: &Tr, m: &Market) {
        if self.finished {
            return;
        }
        let g = *m.grid();
        let qt_ticks = ((self.qt / g.tick_size()).round() as i64).max(1);
        for i in 0..self.orders.len() {
            let o = &self.orders[i];
            if o.closed || !o.active || o.leaves <= 0 {
                continue;
            }
            let (side, tick, leaves) = (o.side, o.tick, o.leaves);
            match self.model {
                Model::Through => {
                    let hit = match side {
                        Side::Buy => tr.tick <= tick - qt_ticks,
                        Side::Sell => tr.tick >= tick + qt_ticks,
                    };
                    if hit {
                        self.fill_order(i, leaves, tr.ts, "through", &g);
                    }
                }
                Model::Touch => {
                    let ours = if side == Side::Buy { !tr.buy } else { tr.buy };
                    let hit = match side {
                        Side::Buy => tr.tick < tick || (ours && tr.tick == tick),
                        Side::Sell => tr.tick > tick || (ours && tr.tick == tick),
                    };
                    if hit {
                        self.fill_order(i, leaves, tr.ts, "touch", &g);
                    }
                }
                Model::Queue(_) => {
                    if tr.rpi {
                        continue;
                    }
                    let ours = if side == Side::Buy { !tr.buy } else { tr.buy };
                    if !ours {
                        continue;
                    }
                    let through = match side {
                        Side::Buy => tr.tick < tick,
                        Side::Sell => tr.tick > tick,
                    };
                    if through {
                        self.orders[i].q = Queue { ahead: 0.0, behind: 0.0, known: true };
                        self.fill_order(i, leaves, tr.ts, "through", &g);
                    } else if tr.tick == tick {
                        let f = if self.orders[i].q.known {
                            self.orders[i].q.on_trade_at(tr.lots as f64, leaves)
                        } else {
                            self.orders[i].q = Queue { ahead: 0.0, behind: 0.0, known: true };
                            0
                        };
                        if f > 0 {
                            self.fill_order(i, f, tr.ts, "queue", &g);
                        }
                    }
                }
            }
        }
    }

    /// A book message (queue model only): orders crossed by real resting orders fill; touched levels reconcile.
    pub fn on_book(&mut self, m: &Market, cts: i64) {
        let Model::Queue(qm) = self.model else { return };
        if self.finished || self.orders.iter().all(|o| o.closed || !o.active) {
            return;
        }
        let g = *m.grid();
        for i in 0..self.orders.len() {
            let o = &self.orders[i];
            if o.closed || !o.active || o.leaves <= 0 {
                continue;
            }
            let (side, tick, leaves) = (o.side, o.tick, o.leaves);
            let opp = side.opposite();
            let crossing = match (side, m.book.best_ask(), m.book.best_bid()) {
                (Side::Buy, Some(a), _) if a.0 <= tick => Some(a.0),
                (Side::Sell, _, Some(b)) if b.0 >= tick => Some(b.0),
                _ => None,
            };
            if let Some(best) = crossing {
                let (lo, hi) = if side == Side::Buy { (best, tick) } else { (tick, best) };
                let mut lots = 0;
                for t in lo..=hi {
                    lots += m.book.level_qty(opp, t);
                    if lots >= leaves {
                        break;
                    }
                }
                self.orders[i].q = Queue { ahead: 0.0, behind: 0.0, known: true };
                self.fill_order(i, lots.max(1), cts, "cross", &g);
                continue;
            }
            let touched = m.snapshot_msg || m.changed.iter().any(|c| c.0 == side && c.1 == tick);
            if touched && m.visible(side, tick) {
                let lvl = m.book.level_qty(side, tick) as f64;
                self.orders[i].q.on_level(lvl, qm);
            }
        }
    }

    fn decide(&mut self, now: i64, m: &Market) {
        self.funnel.decisions += 1;
        let g = *m.grid();
        let c = if self.clock == MIN_MS {
            let b = now.div_euclid(MIN_MS) * MIN_MS;
            m.closes(b - 16 * MIN_MS, b).last().copied().unwrap_or(f64::NAN)
        } else {
            self.print_before(now)
        };
        if !c.is_finite() || c <= 0.0 {
            return self.sync(&[], now, &g);
        }
        let ts = g.tick_size();
        let qt = self.qt;
        let x = (self.pos as f64 / self.lot as f64).round() as i64;
        let ml = self.max_lots;
        let mut want: Vec<(Side, i64, i64, bool)> = vec![];
        let ka = level_index(x, self.m, -1);
        if ka <= self.l && x > -ml {
            let lvl = self.sells[(ka - 1) as usize];
            let clamped = c + qt > lvl;
            if clamped {
                self.funnel.clamped_ask_decisions += 1;
            }
            want.push((Side::Sell, ceil_tick(lvl.max(c + qt) / ts), self.lot, clamped));
        }
        let kb = level_index(x, self.m, 1);
        if kb <= self.l && x < ml {
            let lvl = self.buys[(kb - 1) as usize];
            let clamped = c - qt < lvl;
            let bid = lvl.min(c - qt);
            if clamped {
                self.funnel.clamped_bid_decisions += 1;
            }
            if bid > 0.0 {
                want.push((Side::Buy, floor_tick(bid / ts), self.lot, clamped));
            }
        }
        self.sync(&want, now, &g);
    }

    fn sync(&mut self, want: &[(Side, i64, i64, bool)], now: i64, g: &Grid) {
        let mut used = vec![false; want.len()];
        for i in 0..self.orders.len() {
            let o = &self.orders[i];
            if o.closed || o.cancel_ms.is_some() {
                continue;
            }
            let hit = want.iter().enumerate().position(|(k, w)| !used[k] && w.0 == o.side && w.1 == o.tick);
            match hit {
                Some(k) => {
                    used[k] = true;
                    self.funnel.kept += 1;
                }
                None => self.cancel_idx(i, now),
            }
        }
        for (k, w) in want.iter().enumerate() {
            if !used[k] {
                self.place(w.0, w.1, w.2, w.3, now, g);
            }
        }
        if self.orders.len() > 64 {
            if self.keep_orders {
                self.done_orders.extend(self.orders.iter().filter(|o| o.closed).cloned());
            }
            self.orders.retain(|o| !o.closed);
        }
    }

    /// T_e: cancel everything and cross the inventory by walking the real book, plus the taker fee.
    fn flatten(&mut self, m: &Market) {
        self.finished = true;
        for i in 0..self.orders.len() {
            self.close(i, self.end);
        }
        self.exit_pos = self.pos;
        self.exit_mid = m.mid().unwrap_or(f64::NAN);
        if self.pos == 0 {
            return;
        }
        let g = *m.grid();
        let lots = self.pos.abs();
        let mut l2 = L2::default();
        m.book.snapshot_into(self.depth, &mut l2);
        let (levels, side) = if self.pos > 0 { (&l2.bids, -1i8) } else { (&l2.asks, 1i8) };
        let last = self.fills.last().map(|f| f.price).unwrap_or(f64::NAN);
        let w = walk_levels(levels, lots, &g).unwrap_or(Walk { vwap: m.mid().unwrap_or(last), touch: m.mid().unwrap_or(last), levels: 0, short_lots: lots });
        let q = g.qty(lots);
        let mid = m.mid().unwrap_or(w.touch);
        let fee = q * w.vwap * self.taker;
        self.cash += -(side as f64) * q * w.vwap;
        self.fees += fee;
        self.exit_cost = q * (w.vwap - mid).abs() + fee;
        self.exit_cost_touch = q * (w.touch - mid).abs() + q * w.touch * self.taker;
        self.fills.push(FillRec { ts: self.end, side, price: w.vwap, qty: q, kind: "exit", ahead0: f64::NAN, age_ms: 0, pos_after: 0.0, clamped: false });
        self.exit_walk = Some(w);
        self.pos = 0;
    }

    pub fn summary(&self) -> Value {
        let maker: Vec<&FillRec> = self.fills.iter().filter(|f| f.kind != "exit").collect();
        let buys = maker.iter().filter(|f| f.side > 0).count();
        json!({
            "name": self.v.name, "model": self.v.model, "cancel": self.v.cancel, "latency_ms": self.v.latency_ms,
            "clock_ms": self.v.clock_ms, "net": self.cash - self.fees, "fees": self.fees, "exit_cost": self.exit_cost,
            "exit_cost_touch": self.exit_cost_touch, "exit_pos_lots": self.exit_pos as f64 / self.lot as f64,
            "exit_mid": self.exit_mid, "exit_walk": self.exit_walk,
            "fills": maker.len(), "buys": buys, "sells": maker.len() - buys,
            "maker_usd": maker.iter().map(|f| f.qty * f.price).sum::<f64>(),
            "max_dd": self.max_dd, "mean_abs_lots": if self.marks > 0 { self.abs_pos_sum / self.marks as f64 } else { 0.0 },
            "max_abs_lots": self.max_abs_pos as f64 / self.lot as f64, "lot_lots": self.lot,
            "sell_levels": self.sells, "buy_levels": self.buys, "funnel": self.funnel,
        })
    }

    fn all_orders(&self) -> impl Iterator<Item = &Ord> {
        self.done_orders.iter().chain(self.orders.iter())
    }
}

// ---------------------------------------------------------------- book summaries

struct Sampler {
    next: i64,
    stop: i64,
    every: i64,
    rows: Vec<String>,
    n: u64,
    vol: f64,
    last_px: f64,
    full: bool,
}

impl Sampler {
    fn new(from: i64, stop: i64, every: i64, full: bool) -> Self {
        Self { next: from.div_euclid(every) * every + every, stop, every, rows: vec![], n: 0, vol: 0.0, last_px: f64::NAN, full }
    }

    fn on_trade(&mut self, tr: &Tr, g: &Grid) {
        self.n += 1;
        self.vol += g.qty(tr.lots) * tr.px;
        self.last_px = tr.px;
    }

    /// Record every sample time strictly before `t` from the current book.
    fn advance(&mut self, t: i64, m: &Market, l2: &mut L2) {
        while self.next < t && self.next <= self.stop {
            let g = *m.grid();
            let (b, a) = (m.book.best_bid(), m.book.best_ask());
            let px = |x: Option<(i64, i64)>| x.map(|v| g.price(v.0)).unwrap_or(f64::NAN);
            let qy = |x: Option<(i64, i64)>| x.map(|v| g.qty(v.1)).unwrap_or(f64::NAN);
            if self.full {
                let mid = m.mid().unwrap_or(f64::NAN);
                m.book.snapshot_into(200, l2);
                let dep = |lv: &[(i64, i64)], bp: f64| -> f64 {
                    lv.iter().filter(|(t, _)| (g.price(*t) / mid - 1.0).abs() * 1e4 <= bp).map(|(t, q)| g.price(*t) * g.qty(*q)).sum()
                };
                self.rows.push(format!(
                    "{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{},{},{:.2}",
                    self.next,
                    px(b),
                    px(a),
                    qy(b),
                    qy(a),
                    dep(&l2.bids, 10.0),
                    dep(&l2.asks, 10.0),
                    dep(&l2.bids, 50.0),
                    dep(&l2.asks, 50.0),
                    self.last_px,
                    self.n,
                    self.vol
                ));
            } else {
                self.rows.push(format!("{},{},{},{},{},{}", self.next, px(b), px(a), qy(b), qy(a), self.last_px));
            }
            self.n = 0;
            self.vol = 0.0;
            self.next += self.every;
        }
    }
}

fn write_gz(path: &Path, header: &str, rows: &[String]) -> anyhow::Result<()> {
    let mut w = GzEncoder::new(BufWriter::new(File::create(path)?), Compression::default());
    writeln!(w, "{header}")?;
    for r in rows {
        writeln!(w, "{r}")?;
    }
    w.finish()?.flush()?;
    Ok(())
}

// ---------------------------------------------------------------- driver

pub fn run_spec(spec: &Spec, out: &Path) -> anyhow::Result<Value> {
    anyhow::ensure!(!spec.symbol.to_ascii_uppercase().contains("SPY"), "SPY symbols are refused");
    anyhow::ensure!(spec.end_ms > spec.start_ms + MIN_MS, "window too short");
    let rules = InstrumentRules {
        symbol: spec.symbol.clone(),
        tick_size: spec.tick_size,
        qty_step: spec.qty_step,
        min_qty: spec.qty_step,
        max_qty: 0.0,
        max_mkt_qty: 0.0,
        min_notional: 0.0,
        max_leverage: 1.0,
    };
    let mut m = Market::new(&rules, spec.depth)?;
    let grid = *m.grid();
    let trades: Vec<Tr> = match &spec.trades_file {
        Some(t) => read_trades(t, &grid)?,
        None => vec![],
    };
    let mut src = MultiJson::new(spec.book_files.clone());
    let keep = spec.trace.is_some();
    let mut qs = spec.variants.iter().map(|v| Quoter::new(spec, v.clone(), &grid, keep)).collect::<anyhow::Result<Vec<_>>>()?;
    let stop_at = spec.end_ms + spec.tail_ms;
    let mut l1m = Sampler::new(spec.start_ms - MIN_MS, stop_at, MIN_MS, true);
    let mut l1s = spec.trace.as_ref().map(|t| Sampler::new(t.from_ms - t.every_ms, t.to_ms, t.every_ms.max(1), false));
    let mut l2 = L2::default();
    let mut ti = 0usize;
    let t0 = std::time::Instant::now();
    let mut n_book = 0u64;
    let mut n_win_trades = 0u64;
    let mut step_trade = |m: &mut Market, qs: &mut [Quoter], tr: &Tr, l1m: &mut Sampler, l1s: &mut Option<Sampler>, l2: &mut L2| {
        for q in qs.iter_mut() {
            q.advance(tr.ts, m);
        }
        l1m.advance(tr.ts, m, l2);
        if let Some(s) = l1s.as_mut() {
            s.advance(tr.ts, m, l2);
        }
        m.on_trade(tr);
        l1m.on_trade(tr, &grid);
        if let Some(s) = l1s.as_mut() {
            s.on_trade(tr, &grid);
        }
        let inside = tr.ts >= spec.start_ms && tr.ts < spec.end_ms;
        n_win_trades += inside as u64;
        for q in qs.iter_mut() {
            q.note_print(tr.ts, tr.px);
            if inside {
                q.on_trade(tr, m);
            }
        }
    };
    while let Some((cts, msg)) = src.next_msg()? {
        while ti < trades.len() && trades[ti].ts <= cts {
            step_trade(&mut m, &mut qs[..], &trades[ti], &mut l1m, &mut l1s, &mut l2);
            ti += 1;
        }
        for q in qs.iter_mut() {
            q.advance(cts, &m);
        }
        l1m.advance(cts, &m, &mut l2);
        if let Some(s) = l1s.as_mut() {
            s.advance(cts, &m, &mut l2);
        }
        m.apply_book(&msg, cts)?;
        n_book += 1;
        if cts >= spec.start_ms && cts < spec.end_ms {
            for q in qs.iter_mut() {
                q.on_book(&m, cts);
            }
        }
        if cts > stop_at {
            break;
        }
    }
    while ti < trades.len() && trades[ti].ts <= stop_at {
        step_trade(&mut m, &mut qs[..], &trades[ti], &mut l1m, &mut l1s, &mut l2);
        ti += 1;
    }
    for q in qs.iter_mut() {
        q.advance(spec.end_ms + 1, &m);
    }
    std::fs::create_dir_all(out)?;
    let mut w = GzEncoder::new(BufWriter::new(File::create(out.join("fills.csv.gz"))?), Compression::default());
    write!(w, "variant,ts,side,price,qty,kind,ahead0,age_ms,pos_after,clamped,mid0")?;
    for h in &spec.markouts_s {
        write!(w, ",mid_{h}")?;
    }
    writeln!(w)?;
    for q in &qs {
        for f in &q.fills {
            let mid0 = m.mid_at(f.ts).unwrap_or(f64::NAN);
            write!(w, "{},{},{},{},{},{},{},{},{},{},{}", q.v.name, f.ts, f.side, f.price, f.qty, f.kind, f.ahead0, f.age_ms, f.pos_after, f.clamped as u8, mid0)?;
            for h in &spec.markouts_s {
                write!(w, ",{}", m.mid_at(f.ts + h * 1000).unwrap_or(f64::NAN))?;
            }
            writeln!(w)?;
        }
    }
    w.finish()?.flush()?;
    if spec.l1m {
        write_gz(&out.join("l1m.csv.gz"), "ts,bid,ask,bid_qty,ask_qty,dep10_bid,dep10_ask,dep50_bid,dep50_ask,last,n,usd", &l1m.rows)?;
    }
    if let Some(s) = &l1s {
        write_gz(&out.join("l1s.csv.gz"), "ts,bid,ask,bid_qty,ask_qty,last", &s.rows)?;
        let mut rows = vec![];
        for q in &qs {
            for o in q.all_orders() {
                rows.push(format!(
                    "{},{},{},{},{},{},{},{},{},{}",
                    q.v.name,
                    o.id,
                    o.placed_ms,
                    if o.active || o.rejected { o.active_ms } else { -1 },
                    if o.closed { o.closed_ms } else { -1 },
                    if o.side == Side::Buy { 1 } else { -1 },
                    o.price,
                    o.clamped as u8,
                    o.filled,
                    o.rejected as u8
                ));
            }
        }
        write_gz(&out.join("orders.csv.gz"), "variant,id,placed_ms,active_ms,closed_ms,side,price,clamped,filled_lots,postonly_reject", &rows)?;
    }
    let summary = json!({
        "symbol": spec.symbol, "start_ms": spec.start_ms, "end_ms": spec.end_ms, "p_ref": spec.p_ref, "sigma": spec.sigma,
        "quote_tick": spec.quote_tick, "lot_qty": spec.lot_qty,
        "market": {"book_msgs": n_book, "bad_lines": src.bad, "trades": m.n_trades, "window_trades": n_win_trades, "rpi": m.n_rpi,
                   "crossed_msgs": m.crossed_msgs, "check_mismatch": m.check_mismatch, "touch_changes": m.mids.len(),
                   "trades_outside_touch": m.trades_outside_touch},
        "secs": t0.elapsed().as_secs_f64(),
        "variants": qs.iter().map(|q| q.summary()).collect::<Vec<_>>(),
    });
    std::fs::write(out.join("summary.json"), serde_json::to_vec_pretty(&summary)?)?;
    Ok(summary)
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_index_and_ladder() {
        let xs = [0, -1, 1];
        let a: Vec<i64> = xs.iter().map(|&x| level_index(x, 1, -1)).collect();
        assert_eq!(a, vec![1, 2, 1]);
        let b: Vec<i64> = xs.iter().map(|&x| level_index(x, 1, 1)).collect();
        assert_eq!(b, vec![1, 1, 2]);
        let (s, bb) = ladder(100.0, 0.001, 2.0, 1, 0.01);
        assert!((s[0] - 100.21).abs() < 1e-9, "{s:?}");
        assert!((bb[0] - 99.80).abs() < 1e-9, "{bb:?}");
    }

    #[test]
    fn walk_prices_depth() {
        let g = Grid::new(0.01, 0.1).unwrap();
        // bids: 2 lots at 99.99, 3 lots at 99.98
        let lv = vec![(9999, 2), (9998, 3)];
        let w = walk_levels(&lv, 4, &g).unwrap();
        assert_eq!(w.levels, 2);
        assert!((w.vwap - (2.0 * 99.99 + 2.0 * 99.98) / 4.0).abs() < 1e-9);
        assert!((w.touch - 99.99).abs() < 1e-12);
        let w2 = walk_levels(&lv, 7, &g).unwrap();
        assert_eq!(w2.short_lots, 2);
        assert!(walk_levels(&[], 1, &g).is_none());
    }

    fn book_line(ts: i64, bids: &[(f64, f64)], asks: &[(f64, f64)], u: i64) -> String {
        let f = |v: &[(f64, f64)]| v.iter().map(|(p, q)| format!("[\"{p:.2}\",\"{q:.1}\"]")).collect::<Vec<_>>().join(",");
        format!(r#"{{"topic":"orderbook.200.TESTUSDT","type":"snapshot","ts":{ts},"cts":{ts},"data":{{"s":"TESTUSDT","b":[{}],"a":[{}],"u":{u},"seq":{u}}}}}"#, f(bids), f(asks))
    }

    fn spec(dir: &Path, variants: Vec<Variant>, start: i64) -> Spec {
        Spec {
            symbol: "TESTUSDT".into(),
            tick_size: 0.01,
            qty_step: 0.1,
            quote_tick: 0.01,
            lot_qty: 0.1,
            start_ms: start,
            end_ms: start + 30 * MIN_MS,
            book_files: vec![dir.join("book.jsonl")],
            trades_file: Some(dir.join("trades.csv")),
            p_ref: 100.0,
            sigma: 0.001,
            maker_fee: 0.0,
            taker_fee: 2.75e-4,
            depth: 50,
            max_lots: 3,
            d: 2.0,
            l: 1,
            m: 1,
            variants,
            markouts_s: vec![60],
            tail_ms: 0,
            l1m: true,
            trace: Some(Trace { from_ms: start, to_ms: start + 30 * MIN_MS, every_ms: 1000 }),
        }
    }

    fn v(name: &str, model: &str, lat: i64, clock: i64) -> Variant {
        Variant { name: name.into(), model: model.into(), cancel: "prorata".into(), latency_ms: lat, clock_ms: clock }
    }

    /// A print exactly AT the sell level S_1 = 100.21: T-touch fills, T-through does not; Q fills only once the queue
    /// ahead (5 lots displayed at 100.21) has traded; a long-ago print through the level fills every model.
    #[test]
    fn touch_through_and_queue() {
        let dir = std::env::temp_dir().join(format!("wkmmt_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let start = 1_700_000_040_000i64 - 1_700_000_040_000i64 % MIN_MS;
        {
            let mut fb = File::create(dir.join("book.jsonl")).unwrap();
            let mut ft = File::create(dir.join("trades.csv")).unwrap();
            writeln!(ft, "timestamp,side,size,price").unwrap();
            writeln!(fb, "{}", book_line(start - 1000, &[(100.19, 5.0)], &[(100.21, 0.5)], 1)).unwrap();
            writeln!(ft, "{:.3},Sell,0.1,100.19", (start + 30_000) as f64 / 1000.0).unwrap();
            // minute 3: buy-taker prints AT 100.21, 0.3 then 0.4 (queue ahead 0.5 = 5 lots, our order 1 lot)
            writeln!(ft, "{:.3},Buy,0.3,100.21", (start + 3 * MIN_MS + 10_000) as f64 / 1000.0).unwrap();
            writeln!(fb, "{}", book_line(start + 3 * MIN_MS + 10_001, &[(100.19, 5.0)], &[(100.21, 0.2)], 2)).unwrap();
            writeln!(ft, "{:.3},Buy,0.4,100.21", (start + 3 * MIN_MS + 20_000) as f64 / 1000.0).unwrap();
            writeln!(fb, "{}", book_line(start + 3 * MIN_MS + 20_001, &[(100.19, 5.0)], &[(100.22, 1.0)], 3)).unwrap();
            writeln!(fb, "{}", book_line(start + 29 * MIN_MS, &[(100.19, 5.0)], &[(100.22, 1.0)], 4)).unwrap();
            writeln!(fb, "{}", book_line(start + 31 * MIN_MS, &[(100.19, 5.0)], &[(100.22, 1.0)], 5)).unwrap();
        }
        let sp = spec(&dir, vec![v("TT", "through", 250, MIN_MS), v("TO", "touch", 250, MIN_MS), v("Q", "queue", 250, MIN_MS), v("Qf", "queue", 1000, 1000)], start);
        let s = run_spec(&sp, &dir).unwrap();
        let get = |n: &str| s["variants"].as_array().unwrap().iter().find(|q| q["name"] == n).unwrap().clone();
        assert_eq!(get("TT")["sells"].as_u64().unwrap(), 0);
        assert_eq!(get("TO")["sells"].as_u64().unwrap(), 1);
        // Q: 3 + 4 lots printed at our price vs 5 ahead -> 2 lots reach us; we hold 1 lot -> filled by queue
        let q = get("Q");
        assert_eq!(q["sells"].as_u64().unwrap(), 1);
        assert_eq!(q["funnel"]["fills_queue"].as_u64().unwrap(), 1);
        // the short is crossed at T_e at the best ask 100.22 (walk = touch here)
        assert!((q["exit_walk"]["vwap"].as_f64().unwrap() - 100.22).abs() < 1e-9);
        assert!(dir.join("orders.csv.gz").is_file() && dir.join("l1m.csv.gz").is_file());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An order is not live before its latency: a through print 100 ms after the decision does not fill a 250 ms order.
    #[test]
    fn latency_blocks_early_prints() {
        let dir = std::env::temp_dir().join(format!("wkmmt_lat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let start = 1_700_000_040_000i64 - 1_700_000_040_000i64 % MIN_MS;
        {
            let mut fb = File::create(dir.join("book.jsonl")).unwrap();
            let mut ft = File::create(dir.join("trades.csv")).unwrap();
            writeln!(ft, "timestamp,side,size,price").unwrap();
            writeln!(fb, "{}", book_line(start - 1000, &[(100.19, 5.0)], &[(100.21, 0.5)], 1)).unwrap();
            writeln!(ft, "{:.3},Sell,0.1,100.19", (start + 30_000) as f64 / 1000.0).unwrap();
            writeln!(ft, "{:.3},Buy,0.1,100.25", (start + MIN_MS + 100) as f64 / 1000.0).unwrap();
            writeln!(ft, "{:.3},Sell,0.1,100.19", (start + MIN_MS + 200) as f64 / 1000.0).unwrap();
            writeln!(fb, "{}", book_line(start + 31 * MIN_MS, &[(100.19, 5.0)], &[(100.21, 1.0)], 2)).unwrap();
        }
        let sp = spec(&dir, vec![v("TT250", "through", 250, MIN_MS), v("TT50", "through", 50, MIN_MS)], start);
        let s = run_spec(&sp, &dir).unwrap();
        let a = s["variants"].as_array().unwrap();
        assert_eq!(a[0]["sells"].as_u64().unwrap(), 0);
        assert_eq!(a[1]["sells"].as_u64().unwrap(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }
}
