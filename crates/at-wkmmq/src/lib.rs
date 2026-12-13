//! WKMMQ (`atx-wkmmq`): queue-aware replay of the WKMM / WKMMF weekend quoting rules on a real Bybit order book
//! (research only: no network, no orders, no keys).
//!
//!   atx-wkmmq --spec spec.json --out DIR
//!
//! Market: `market::Market` (the rules of `atx mm-replay`'s Market: ob200 or orderbook.50 snapshot + deltas through `at_match::Ob200Replayer` into an
//! `at_match::OrderBook`, all levels), and the public trade tape merged by time (a trade with time <= a book message's
//! matching-engine time is applied first). Book files are read in the given order (quote-saver day archives, or the
//! WKMMQ recorder's hourly files); a snapshot inside the stream resets the book.
//!
//! Quoters: every strategy x fill model in the spec runs on its own virtual orders. Our orders never change the book
//! (minimum lots), so every quoter sees the same market.
//!
//! Strategies (decisions on 1 m boundaries B = start + k min, k >= 1, from the close of the minute [B - 1 min, B), as in
//! the WKMM bar replay; the touch quoter decides every `decision_ms` from the live book):
//! - "mm": WKMM book D. Centre ln C - skew x sigma; bid floor(exp(centre - k_bid sigma)), ask ceil(exp(centre + k_ask
//!   sigma)) on the quote tick, clamped to C -/+ 1 tick; one lot per side.
//! - "grid": WKMMF grid (geometric, `spacing_bp`, re-anchored every `roll_min` minutes so that L(-x) = C). Resting buys
//!   at L(-x-1), L(-x-2), .. and sells at L(-x+1), .., one lot per level, up to the caps; post-only clamp.
//! - "touch": join the best bid and the best ask (one lot each); an order whose price is still the touch keeps its place.
//! - "orders": exogenous orders (calibration on live fills), each placed at `place_ms` and cancelled at `cancel_ms`.
//!
//! Overlays: `gate` "H" (reduce-only on both sides while the minute gate row is on), `mom` (the side aligned with the
//! last 15 min close-to-close move is reduce-only: bid after a rise, ask after a fall). Caps: `max_lots` lots per symbol
//! (the book-wide 200 USD cap is not modelled: one symbol per run). An order whose target price is unchanged at a
//! decision keeps its queue place; any other is cancelled and replaced.
//!
//! Fill models (per quoter):
//! - "queue": an order becomes live `latency_ms` after it is sent (PostOnly check against the real book then; a
//!   crossing order is rejected) and joins the back of its level: ahead = the level's size at that moment. A trade at
//!   our price on our side consumes ahead, then us; a trade through our price fills us fully; a real resting order on
//!   the other side at or through our price fills us. Level decreases the tape did not explain are cancels, taken
//!   pro-rata from ahead / behind (`cancel` "prorata") or from behind us first ("none": nothing ahead of us cancels
//!   unless the level falls below what is ahead). A level outside the depth window is unknown: all of it counts as
//!   ahead when it enters. RPI / off-grid prints do not touch the visible queue. Cancels take effect after the latency.
//! - "through": the bar rule at tick resolution: any print at least one quote tick through our price fills us.
//! - "touch": any print at our price (our side) or through it fills us (optimistic bound).
//!
//! End of window: every order is cancelled at `end_ms` and the inventory is crossed at the touch (best bid for a long,
//! best ask for a short) plus the taker fee. Maker fee `maker_fee` on every passive fill.
//!
//! Outputs in --out: summary.json (per quoter: P&L, fees, exit cost, fills by kind, the order funnel, max drawdown of
//! the minute equity marked at the mid, mean and max |inventory|), fills.csv.gz (every fill with the mid then and 1 /
//! 15 / 60 min later), orders.csv (mode "orders": simulated fill per exogenous order and fill model). Deterministic.

pub mod market;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::bail;
use at_core::types::InstrumentRules;
use at_match::Side;
use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::market::{Market, Queue, QueueModel, Tr, open_lines, read_trades};

const MIN_MS: i64 = 60_000;

// ---------------------------------------------------------------- spec

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct StratSpec {
    pub name: String,
    /// mm | grid | touch | orders
    pub kind: String,
    #[serde(default = "four")]
    pub k_bid: f64,
    #[serde(default = "four")]
    pub k_ask: f64,
    #[serde(default = "half")]
    pub skew: f64,
    /// "H" = the minute gate rows of the spec; None = no gate.
    #[serde(default)]
    pub gate: Option<String>,
    #[serde(default)]
    pub mom: bool,
    #[serde(default = "fifty")]
    pub spacing_bp: f64,
    #[serde(default = "sixty")]
    pub roll_min: i64,
    #[serde(default = "one_s")]
    pub decision_ms: i64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FillSpec {
    pub name: String,
    /// queue | through | touch
    pub model: String,
    /// prorata | none (queue model only)
    #[serde(default = "prorata")]
    pub cancel: String,
    #[serde(default = "hundred")]
    pub latency_ms: i64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ExoOrder {
    pub id: String,
    pub side: String,
    pub price: f64,
    pub qty: f64,
    pub place_ms: i64,
    #[serde(default)]
    pub cancel_ms: Option<i64>,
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
    #[serde(default)]
    pub sigma: f64,
    #[serde(default)]
    pub maker_fee: f64,
    #[serde(default)]
    pub taker_fee: f64,
    #[serde(default = "two_hundred")]
    pub depth: usize,
    #[serde(default = "three")]
    pub max_lots: i64,
    /// (decision time B ms, 1 = gate on) rows, sorted; the row at or before B applies.
    #[serde(default)]
    pub gate_h: Vec<(i64, u8)>,
    #[serde(default)]
    pub strategies: Vec<StratSpec>,
    #[serde(default)]
    pub fills: Vec<FillSpec>,
    #[serde(default)]
    pub orders: Vec<ExoOrder>,
    #[serde(default = "markouts")]
    pub markouts_s: Vec<i64>,
    /// Book messages are read until end_ms + tail_ms (markouts after the window).
    #[serde(default = "tail")]
    pub tail_ms: i64,
}

fn four() -> f64 {
    4.0
}
fn half() -> f64 {
    0.5
}
fn fifty() -> f64 {
    50.0
}
fn sixty() -> i64 {
    60
}
fn one_s() -> i64 {
    1000
}
fn prorata() -> String {
    "prorata".into()
}
fn hundred() -> i64 {
    100
}
fn two_hundred() -> usize {
    200
}
fn three() -> i64 {
    3
}
fn markouts() -> Vec<i64> {
    vec![60, 900, 3600]
}
fn tail() -> i64 {
    3_660_000
}

// ---------------------------------------------------------------- book sources

/// JSON lines from several files in order (quote-saver zips, gz or plain), time = `cts`, else `ts`, never decreasing.
pub struct MultiJson {
    files: Vec<PathBuf>,
    k: usize,
    rd: Option<Box<dyn BufRead>>,
    line: String,
    last: i64,
    pub n: u64,
    /// Lines that did not parse (a torn last line of a recorder file after a crash); reported in summary.json.
    pub bad: u64,
}

impl MultiJson {
    pub fn new(files: Vec<PathBuf>) -> Self {
        Self { files, k: 0, rd: None, line: String::new(), last: i64::MIN, n: 0, bad: 0 }
    }

    /// The next (matching-engine time, message), or None at the end of the last file.
    pub fn next_msg(&mut self) -> anyhow::Result<Option<(i64, Value)>> {
        loop {
            if self.rd.is_none() {
                if self.k >= self.files.len() {
                    return Ok(None);
                }
                self.rd = Some(open_lines(&self.files[self.k])?);
                self.k += 1;
            }
            self.line.clear();
            let n = self.rd.as_mut().map(|r| r.read_line(&mut self.line)).transpose()?.unwrap_or(0);
            if n == 0 {
                self.rd = None;
                continue;
            }
            let s = self.line.trim();
            if s.is_empty() {
                continue;
            }
            let msg: Value = match serde_json::from_str(s) {
                Ok(v) => v,
                Err(_) => {
                    self.bad += 1;
                    continue;
                }
            };
            if msg.get("data").is_none() || msg.get("type").is_none() {
                continue;
            }
            self.n += 1;
            let cts = msg["cts"].as_i64().or_else(|| msg["ts"].as_i64()).unwrap_or(self.last).max(self.last);
            self.last = cts;
            return Ok(Some((cts, msg)));
        }
    }
}

// ---------------------------------------------------------------- quoter

#[derive(Clone, Debug)]
struct Ord {
    side: Side,
    tick: i64,
    price: f64,
    leaves: i64,
    active_ms: i64,
    active: bool,
    cancel_ms: Option<i64>,
    closed: bool,
    q: Queue,
    ahead0: f64,
    filled: i64,
    /// Exogenous order index + 1 (mode "orders"), else 0.
    tag: usize,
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
    pub tag: usize,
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
    pub ahead0_sum: f64,
    pub ahead0_n: u64,
    pub ahead0_unknown: u64,
    pub gate_h_decisions: u64,
    pub mom_bid_decisions: u64,
    pub mom_ask_decisions: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Model {
    Queue(QueueModel),
    Through,
    Touch,
}

pub struct Quoter {
    pub name: String,
    pub strat: StratSpec,
    pub fill: FillSpec,
    model: Model,
    latency: i64,
    start: i64,
    end: i64,
    lot: i64,
    max_lots: i64,
    qt_ticks: i64,
    quote_tick: f64,
    sigma: f64,
    maker: f64,
    taker: f64,
    pub pos: i64,
    pub cash: f64,
    pub fees: f64,
    pub exit_cost: f64,
    pub exit_pos: i64,
    orders: Vec<Ord>,
    pub fills: Vec<FillRec>,
    pub funnel: Funnel,
    next_dec: i64,
    next_mark: i64,
    anchor: f64,
    // equity marks
    peak: f64,
    pub max_dd: f64,
    abs_pos_sum: f64,
    marks: u64,
    pub max_abs_pos: i64,
    exo_next: usize,
    exo: std::rc::Rc<Vec<ExoOrder>>,
    exo_cancels: Vec<(i64, usize)>,
    pub finished: bool,
}

fn floor_tick(x: f64) -> i64 {
    let r = x.round();
    if (x - r).abs() < 1e-6 { r as i64 } else { x.floor() as i64 }
}

fn ceil_tick(x: f64) -> i64 {
    let r = x.round();
    if (x - r).abs() < 1e-6 { r as i64 } else { x.ceil() as i64 }
}

impl Quoter {
    pub fn new(spec: &Spec, strat: StratSpec, fill: FillSpec, grid: &at_match::Grid, exo: std::rc::Rc<Vec<ExoOrder>>) -> anyhow::Result<Self> {
        let model = match (fill.model.as_str(), fill.cancel.as_str()) {
            ("queue", "prorata") => Model::Queue(QueueModel::Prorata),
            ("queue", "none") => Model::Queue(QueueModel::Pessimistic),
            ("through", _) => Model::Through,
            ("touch", _) => Model::Touch,
            (m, c) => bail!("unknown fill model {m}/{c}"),
        };
        let quote_tick = if spec.quote_tick > 0.0 { spec.quote_tick } else { spec.tick_size };
        let qt_ticks = ((quote_tick / grid.tick_size()).round() as i64).max(1);
        let lot = if spec.lot_qty > 0.0 { grid.lots_nearest(spec.lot_qty).max(1) } else { 1 };
        let first = spec.start_ms + MIN_MS;
        Ok(Self {
            name: format!("{}|{}", strat.name, fill.name),
            strat,
            fill: fill.clone(),
            model,
            latency: fill.latency_ms.max(0),
            start: spec.start_ms,
            end: spec.end_ms,
            lot,
            max_lots: spec.max_lots,
            qt_ticks,
            quote_tick,
            sigma: spec.sigma,
            maker: spec.maker_fee,
            taker: spec.taker_fee,
            pos: 0,
            cash: 0.0,
            fees: 0.0,
            exit_cost: 0.0,
            exit_pos: 0,
            orders: vec![],
            fills: vec![],
            funnel: Funnel::default(),
            next_dec: first,
            next_mark: first,
            anchor: f64::NAN,
            peak: 0.0,
            max_dd: 0.0,
            abs_pos_sum: 0.0,
            marks: 0,
            max_abs_pos: 0,
            exo_next: 0,
            exo,
            exo_cancels: vec![],
            finished: false,
        })
    }

    fn cap(&self) -> i64 {
        self.max_lots * self.lot
    }

    /// Fire every timer strictly before `t`, in time order: order activations and effective cancels, exogenous orders,
    /// equity marks and decisions.
    pub fn advance(&mut self, t: i64, m: &Market, gate_h: &[(i64, u8)]) {
        loop {
            let mut next = i64::MAX;
            for o in self.orders.iter().filter(|o| !o.closed) {
                if !o.active {
                    next = next.min(o.active_ms);
                }
                if let Some(c) = o.cancel_ms {
                    next = next.min(c);
                }
            }
            if let Some(x) = self.exo.get(self.exo_next) {
                next = next.min(x.place_ms);
            }
            if let Some(x) = self.exo_cancels.iter().map(|x| x.0).min() {
                next = next.min(x);
            }
            if !self.finished {
                next = next.min(self.next_mark).min(self.end);
                if self.strat.kind != "orders" && self.next_dec < self.end {
                    next = next.min(self.next_dec);
                }
            }
            if next >= t || next == i64::MAX {
                break;
            }
            for i in 0..self.orders.len() {
                if self.orders[i].closed {
                    continue;
                }
                if self.orders[i].cancel_ms.is_some_and(|c| c <= next) {
                    self.orders[i].closed = true;
                    continue;
                }
                if !self.orders[i].active && self.orders[i].active_ms <= next {
                    self.activate(i, m);
                }
            }
            while self.exo.get(self.exo_next).is_some_and(|x| x.place_ms <= next) {
                let k = self.exo_next;
                self.exo_next += 1;
                self.place_exo(k, m);
            }
            if self.exo_cancels.iter().any(|x| x.0 <= next) {
                let due: Vec<usize> = self.exo_cancels.iter().filter(|x| x.0 <= next).map(|x| x.1).collect();
                self.exo_cancels.retain(|x| x.0 > next);
                for k in due {
                    if let Some(i) = self.orders.iter().position(|o| o.tag == k + 1) {
                        self.cancel_idx(i, next);
                    }
                }
            }
            if !self.finished && self.next_mark <= next && self.next_mark <= self.end {
                self.next_mark += MIN_MS;
                self.mark(m);
            }
            if !self.finished && self.strat.kind != "orders" && self.next_dec <= next && self.next_dec < self.end {
                let now = self.next_dec;
                self.next_dec += if self.strat.kind == "touch" { self.strat.decision_ms.max(1) } else { MIN_MS };
                self.decide(now, m, gate_h);
            }
            if !self.finished && self.end <= next {
                self.finish(m);
            }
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

    fn activate(&mut self, i: usize, m: &Market) {
        let (side, tick) = (self.orders[i].side, self.orders[i].tick);
        let crosses = match side {
            Side::Buy => m.book.best_ask().is_some_and(|a| tick >= a.0),
            Side::Sell => m.book.best_bid().is_some_and(|b| tick <= b.0),
        };
        if crosses {
            self.funnel.postonly_rejects += 1;
            self.orders[i].closed = true;
            return;
        }
        let vis = m.visible(side, tick);
        let lvl = m.book.level_qty(side, tick) as f64;
        let o = &mut self.orders[i];
        o.active = true;
        o.q = if vis { Queue { ahead: lvl, behind: 0.0, known: true } } else { Queue::default() };
        o.ahead0 = if vis { lvl } else { f64::NAN };
        self.funnel.activated += 1;
        if vis {
            self.funnel.ahead0_sum += lvl;
            self.funnel.ahead0_n += 1;
        } else {
            self.funnel.ahead0_unknown += 1;
        }
    }

    fn place(&mut self, side: Side, tick: i64, lots: i64, now: i64, grid: &at_match::Grid, tag: usize) {
        if lots <= 0 || tick <= 0 {
            return;
        }
        self.funnel.placed += 1;
        self.orders.push(Ord {
            side,
            tick,
            price: grid.price(tick),
            leaves: lots,
            active_ms: now + self.latency,
            active: false,
            cancel_ms: None,
            closed: false,
            q: Queue::default(),
            ahead0: f64::NAN,
            filled: 0,
            tag,
        });
    }

    fn place_exo(&mut self, k: usize, m: &Market) {
        let x = self.exo[k].clone();
        let side = if x.side.eq_ignore_ascii_case("buy") { Side::Buy } else { Side::Sell };
        let g = *m.grid();
        let tick = (x.price / g.tick_size()).round() as i64;
        let lots = g.lots_nearest(x.qty);
        self.place(side, tick, lots, x.place_ms, &g, k + 1);
        if let Some(c) = x.cancel_ms {
            self.exo_cancels.push((c.max(x.place_ms), k));
        }
    }

    fn cancel_idx(&mut self, i: usize, now: i64) {
        if self.orders[i].cancel_ms.is_none() && !self.orders[i].closed {
            self.orders[i].cancel_ms = Some(now + self.latency);
            self.funnel.cancels += 1;
        }
    }

    fn fill_order(&mut self, i: usize, lots: i64, ts: i64, kind: &'static str, grid: &at_match::Grid) {
        let o = &mut self.orders[i];
        let f = lots.min(o.leaves);
        if f <= 0 {
            return;
        }
        o.leaves -= f;
        o.filled += f;
        if o.leaves == 0 {
            o.closed = true;
        }
        let (side, price, a0, age, tag) = (o.side, o.price, o.ahead0, ts - o.active_ms, o.tag);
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
        self.fills.push(FillRec { ts, side: sgn as i8, price, qty: q, kind, ahead0: a0, age_ms: age, pos_after: grid.qty(self.pos), tag });
    }

    /// A public trade.
    pub fn on_trade(&mut self, tr: &Tr, m: &Market) {
        let g = *m.grid();
        for i in 0..self.orders.len() {
            let o = &self.orders[i];
            if o.closed || !o.active || o.leaves <= 0 {
                continue;
            }
            let (side, tick, leaves) = (o.side, o.tick, o.leaves);
            match self.model {
                Model::Through => {
                    let hit = match side {
                        Side::Buy => tr.tick <= tick - self.qt_ticks,
                        Side::Sell => tr.tick >= tick + self.qt_ticks,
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
                        // a trade through our price swept our level: we are filled in full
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
        if self.orders.iter().all(|o| o.closed || !o.active) {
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

    /// Lots this side may add: the full cap rule, or reduce-only when `ro`.
    fn room(&self, side: Side, ro: bool) -> i64 {
        let cap = self.cap();
        match (side, ro) {
            (Side::Buy, false) => (cap - self.pos).clamp(0, self.lot),
            (Side::Sell, false) => (cap + self.pos).clamp(0, self.lot),
            (Side::Buy, true) => (-self.pos).clamp(0, self.lot),
            (Side::Sell, true) => self.pos.clamp(0, self.lot),
        }
    }

    /// Close of the minute [B - 1 min, B) and the close-to-close log move over the last 15 minutes (NaN if unknown).
    fn closes(m: &Market, b: i64) -> (f64, f64) {
        let v = m.closes(b - 16 * MIN_MS, b);
        let c = v.last().copied().unwrap_or(f64::NAN);
        let r15 = if v.len() >= 16 { (c / v[v.len() - 16]).ln() } else { f64::NAN };
        (c, r15)
    }

    fn decide(&mut self, now: i64, m: &Market, gate_h: &[(i64, u8)]) {
        self.funnel.decisions += 1;
        let g = *m.grid();
        let b = now.div_euclid(MIN_MS) * MIN_MS;
        let (c, r15) = Self::closes(m, b);
        let gh = self.strat.gate.as_deref() == Some("H") && {
            let i = gate_h.partition_point(|x| x.0 <= now);
            i > 0 && gate_h[i - 1].1 == 1
        };
        if gh {
            self.funnel.gate_h_decisions += 1;
        }
        let (mut ro_bid, mut ro_ask) = (gh, gh);
        if self.strat.mom && r15.is_finite() {
            if r15 > 0.0 {
                ro_bid = true;
                self.funnel.mom_bid_decisions += 1;
            } else if r15 < 0.0 {
                ro_ask = true;
                self.funnel.mom_ask_decisions += 1;
            }
        }
        let ts = g.tick_size();
        let qt = self.quote_tick;
        // desired orders: (side, tick, lots)
        let mut want: Vec<(Side, i64, i64)> = vec![];
        match self.strat.kind.as_str() {
            "mm" => {
                if !c.is_finite() || c <= 0.0 {
                    return self.sync(&[], now, &g);
                }
                let x = self.pos as f64 / self.lot as f64;
                let centre = c.ln() - self.strat.skew * x * self.sigma;
                let bid = ((centre - self.strat.k_bid * self.sigma).exp() / qt).floor() * qt;
                let ask = ((centre + self.strat.k_ask * self.sigma).exp() / qt).ceil() * qt;
                let bid = bid.min(c - qt);
                let ask = ask.max(c + qt);
                let lb = self.room(Side::Buy, ro_bid);
                let la = self.room(Side::Sell, ro_ask);
                if lb > 0 && bid > 0.0 {
                    want.push((Side::Buy, floor_tick(bid / ts), lb));
                }
                if la > 0 {
                    want.push((Side::Sell, ceil_tick(ask / ts), la));
                }
            }
            "grid" => {
                if !c.is_finite() || c <= 0.0 {
                    return self.sync(&[], now, &g);
                }
                let s = self.strat.spacing_bp / 1e4;
                let x = (self.pos as f64 / self.lot as f64).round() as i64;
                let t_idx = (now - self.start) / MIN_MS - 1;
                if !self.anchor.is_finite() {
                    self.anchor = c;
                } else if self.strat.roll_min > 0 && t_idx > 0 && t_idx % self.strat.roll_min == 0 {
                    self.anchor = c * (1.0 + s).powi(x as i32);
                }
                let a = self.anchor;
                let ml = self.max_lots;
                for k in 1..=(2 * ml) {
                    let braw = (a * (1.0 + s).powi(-(x + k) as i32) / qt).floor() * qt;
                    let bid = braw.min(c - qt);
                    let ok = (k == 1 || braw < c - qt) && x + k <= ml && bid > 0.0 && (!ro_bid || x + k <= 0);
                    if ok {
                        want.push((Side::Buy, floor_tick(bid / ts), self.lot));
                    }
                    let araw = (a * (1.0 + s).powi(-(x - k) as i32) / qt).ceil() * qt;
                    let ask = araw.max(c + qt);
                    let ok = (k == 1 || araw > c + qt) && x - k >= -ml && (!ro_ask || x - k >= 0);
                    if ok {
                        want.push((Side::Sell, ceil_tick(ask / ts), self.lot));
                    }
                }
            }
            "touch" => {
                let (Some(bb), Some(ba)) = (m.book.best_bid(), m.book.best_ask()) else {
                    return self.sync(&[], now, &g);
                };
                if ba.0 <= bb.0 {
                    return self.sync(&[], now, &g);
                }
                let lb = self.room(Side::Buy, ro_bid);
                let la = self.room(Side::Sell, ro_ask);
                if lb > 0 {
                    want.push((Side::Buy, bb.0, lb));
                }
                if la > 0 {
                    want.push((Side::Sell, ba.0, la));
                }
            }
            _ => {}
        }
        self.sync(&want, now, &g);
    }

    /// Keep live orders whose (side, price) is wanted, cancel the others, send the missing ones.
    fn sync(&mut self, want: &[(Side, i64, i64)], now: i64, g: &at_match::Grid) {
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
                self.place(w.0, w.1, w.2, now, g, 0);
            }
        }
        if self.orders.len() > 64 {
            self.orders.retain(|o| !o.closed);
        }
    }

    /// End of the window: cancel everything, cross the inventory at the touch plus the taker fee.
    fn finish(&mut self, m: &Market) {
        self.finished = true;
        for o in self.orders.iter_mut() {
            o.closed = true;
        }
        self.exit_pos = self.pos;
        if self.pos != 0 {
            let g = *m.grid();
            let q = g.qty(self.pos.abs());
            let last = m.mid().unwrap_or(f64::NAN);
            let (px, side) = if self.pos > 0 {
                (m.book.best_bid().map(|b| g.price(b.0)).unwrap_or(last), -1i8)
            } else {
                (m.book.best_ask().map(|a| g.price(a.0)).unwrap_or(last), 1i8)
            };
            let mid = m.mid().unwrap_or(px);
            let fee = q * px * self.taker;
            self.cash += -(side as f64) * q * px;
            self.fees += fee;
            self.exit_cost = q * (px - mid).abs() + fee;
            self.fills.push(FillRec { ts: self.end, side, price: px, qty: q, kind: "exit", ahead0: f64::NAN, age_ms: 0, pos_after: 0.0, tag: 0 });
            self.pos = 0;
        }
    }

    pub fn summary(&self) -> Value {
        let maker: Vec<&FillRec> = self.fills.iter().filter(|f| f.kind != "exit").collect();
        let buys = maker.iter().filter(|f| f.side > 0).count();
        json!({
            "name": self.name, "strat": self.strat.name, "fill": self.fill.name, "model": self.fill.model,
            "cancel": self.fill.cancel, "latency_ms": self.latency,
            "net": self.cash - self.fees, "fees": self.fees, "exit_cost": self.exit_cost, "exit_pos_lots": self.exit_pos as f64 / self.lot as f64,
            "fills": maker.len(), "buys": buys, "sells": maker.len() - buys,
            "maker_usd": maker.iter().map(|f| f.qty * f.price).sum::<f64>(),
            "max_dd": self.max_dd, "mean_abs_lots": if self.marks > 0 { self.abs_pos_sum / self.marks as f64 } else { 0.0 },
            "max_abs_lots": self.max_abs_pos as f64 / self.lot as f64, "lot_lots": self.lot,
            "funnel": self.funnel,
        })
    }
}

// ---------------------------------------------------------------- driver

pub fn run_spec(spec: &Spec, out: &Path) -> anyhow::Result<Value> {
    anyhow::ensure!(!spec.symbol.to_ascii_uppercase().contains("SPY"), "SPY symbols are refused");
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
    let exo = std::rc::Rc::new({
        let mut v = spec.orders.clone();
        v.sort_by_key(|x| x.place_ms);
        v
    });
    let mut qs = vec![];
    for s in &spec.strategies {
        for f in &spec.fills {
            qs.push(Quoter::new(spec, s.clone(), f.clone(), &grid, exo.clone())?);
        }
    }
    let stop_at = spec.end_ms + spec.tail_ms;
    let gate = &spec.gate_h;
    let mut ti = 0usize;
    let t0 = std::time::Instant::now();
    let step_trade = |m: &mut Market, qs: &mut [Quoter], tr: &Tr| {
        if tr.ts < spec.end_ms + 1 {
            for q in qs.iter_mut() {
                q.advance(tr.ts, m, gate);
            }
        }
        m.on_trade(tr);
        if tr.ts >= spec.start_ms && tr.ts < spec.end_ms {
            for q in qs.iter_mut() {
                q.on_trade(tr, m);
            }
        }
    };
    let mut n_book = 0u64;
    while let Some((cts, msg)) = src.next_msg()? {
        while ti < trades.len() && trades[ti].ts <= cts {
            step_trade(&mut m, &mut qs[..], &trades[ti]);
            ti += 1;
        }
        if cts <= spec.end_ms {
            for q in qs.iter_mut() {
                q.advance(cts, &m, gate);
            }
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
        step_trade(&mut m, &mut qs[..], &trades[ti]);
        ti += 1;
    }
    for q in qs.iter_mut() {
        q.advance(spec.end_ms + 1, &m, gate);
    }
    std::fs::create_dir_all(out)?;
    // fills with mids at fill time and the markout horizons
    let mut w = GzEncoder::new(BufWriter::new(File::create(out.join("fills.csv.gz"))?), Compression::default());
    write!(w, "quoter,ts,side,price,qty,kind,ahead0,age_ms,pos_after,tag,mid0")?;
    for h in &spec.markouts_s {
        write!(w, ",mid_{h}")?;
    }
    writeln!(w)?;
    for q in &qs {
        for f in &q.fills {
            let mid0 = m.mid_at(f.ts).unwrap_or(f64::NAN);
            write!(w, "{},{},{},{},{},{},{},{},{},{},{}", q.name, f.ts, f.side, f.price, f.qty, f.kind, f.ahead0, f.age_ms, f.pos_after, f.tag, mid0)?;
            for h in &spec.markouts_s {
                write!(w, ",{}", m.mid_at(f.ts + h * 1000).unwrap_or(f64::NAN))?;
            }
            writeln!(w)?;
        }
    }
    w.finish()?.flush()?;
    if !spec.orders.is_empty() {
        let mut w = BufWriter::new(File::create(out.join("orders.csv"))?);
        writeln!(w, "quoter,id,filled_qty,first_fill_ms,first_kind")?;
        for q in &qs {
            let mut agg: BTreeMap<usize, (f64, i64, &'static str)> = BTreeMap::new();
            for f in q.fills.iter().filter(|f| f.tag > 0) {
                let e = agg.entry(f.tag).or_insert((0.0, f.ts, f.kind));
                e.0 += f.qty;
            }
            for (k, x) in exo.iter().enumerate() {
                let (qf, t, kd) = agg.get(&(k + 1)).copied().unwrap_or((0.0, -1, ""));
                writeln!(w, "{},{},{},{},{}", q.name, x.id, qf, t, kd)?;
            }
        }
        w.flush()?;
    }
    let summary = json!({
        "symbol": spec.symbol, "start_ms": spec.start_ms, "end_ms": spec.end_ms,
        "market": {"book_msgs": n_book, "bad_lines": src.bad, "trades": m.n_trades, "rpi": m.n_rpi, "engine_trades": m.engine_trades,
                   "engine_rejects": m.engine_rejects, "crossed_msgs": m.crossed_msgs, "checks": m.checks,
                   "check_mismatch": m.check_mismatch, "trades_outside_touch": m.trades_outside_touch,
                   "touch_changes": m.mids.len()},
        "secs": t0.elapsed().as_secs_f64(),
        "quoters": qs.iter().map(|q| q.summary()).collect::<Vec<_>>(),
    });
    std::fs::write(out.join("summary.json"), serde_json::to_vec_pretty(&summary)?)?;
    Ok(summary)
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(strats: Vec<StratSpec>, fills: Vec<FillSpec>, book: &Path, trades: &Path) -> Spec {
        Spec {
            symbol: "TESTUSDT".into(),
            tick_size: 0.01,
            qty_step: 0.01,
            quote_tick: 0.01,
            lot_qty: 0.01,
            start_ms: 0,
            end_ms: 10 * MIN_MS,
            book_files: vec![book.to_path_buf()],
            trades_file: Some(trades.to_path_buf()),
            sigma: 0.0005,
            maker_fee: 0.0,
            taker_fee: 0.0,
            depth: 200,
            max_lots: 3,
            gate_h: vec![],
            strategies: strats,
            fills,
            orders: vec![],
            markouts_s: vec![60],
            tail_ms: 0,
        }
    }

    fn touch() -> StratSpec {
        StratSpec { name: "TJ".into(), kind: "touch".into(), k_bid: 4.0, k_ask: 4.0, skew: 0.5, gate: None, mom: false, spacing_bp: 50.0, roll_min: 60, decision_ms: 1000 }
    }

    fn fs(model: &str, cancel: &str) -> FillSpec {
        FillSpec { name: format!("{model}_{cancel}"), model: model.into(), cancel: cancel.into(), latency_ms: 100 }
    }

    fn write(dir: &Path, name: &str, s: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, s).unwrap();
        p
    }

    /// Book: bid 99.99 x 5 lots, ask 100.01 x 5. At 70 s, 3 lots sell at the bid (queue ahead 5 -> 2 left ahead),
    /// at 80 s 3 more (fills our 1 lot), so the touch quoter buys 1 lot at 99.99 under the queue model; under "through"
    /// nothing trades below 99.99 so it never fills; under "touch" the first print fills it.
    #[test]
    fn queue_vs_through_vs_touch() {
        let dir = std::env::temp_dir().join(format!("wkmmq_t1_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let book = write(&dir, "b.jsonl", concat!(
            r#"{"type":"snapshot","cts":1000,"data":{"b":[["99.99","0.05"],["99.98","0.10"]],"a":[["100.01","0.05"],["100.02","0.10"]]}}"#, "\n",
            r#"{"type":"delta","cts":70001,"data":{"b":[["99.99","0.02"]],"a":[]}}"#, "\n",
            r#"{"type":"delta","cts":80001,"data":{"b":[["99.99","0.00"]],"a":[]}}"#, "\n",
            r#"{"type":"delta","cts":599000,"data":{"b":[["99.99","0.03"]],"a":[]}}"#, "\n",
        ));
        let trades = write(&dir, "t.csv", "timestamp,side,size,price,RPI\n70.0,Sell,0.03,99.99,0\n80.0,Sell,0.03,99.99,0\n");
        let sp = spec(vec![touch()], vec![fs("queue", "prorata"), fs("through", ""), fs("touch", "")], &book, &trades);
        let s = run_spec(&sp, &dir.join("out")).unwrap();
        let q = s["quoters"].as_array().unwrap();
        assert_eq!(q[0]["buys"], 1, "queue fills at 80 s: {}", q[0]);
        assert_eq!(q[0]["funnel"]["fills_queue"], 1);
        assert_eq!(q[1]["fills"], 0, "through never fills: {}", q[1]);
        // touch: the first print fills the first bid, the re-joined bid at 99.99 is filled by the second print
        assert_eq!(q[2]["buys"], 2, "touch fills on any print at the price: {}", q[2]);
        // inventory crossed at the touch at the end (bid 99.99 after the refill): buy 99.99, sell 99.99 -> 0
        assert!((q[0]["net"].as_f64().unwrap()).abs() < 1e-9, "{}", q[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Pro-rata vs no cancels ahead: we join 99.99 behind 5 lots, 5 lots join behind us, then 4 lots cancel.
    /// Pro-rata takes 2 of them from ahead (ahead 3), "none" takes all 4 from behind (ahead 5). A 4-lot sell print then
    /// fills us under pro-rata only.
    #[test]
    fn cancel_models_differ() {
        let dir = std::env::temp_dir().join(format!("wkmmq_t2_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let book = write(&dir, "b.jsonl", concat!(
            r#"{"type":"snapshot","cts":1000,"data":{"b":[["99.99","0.05"]],"a":[["100.01","0.05"]]}}"#, "\n",
            r#"{"type":"delta","cts":62000,"data":{"b":[["99.99","0.10"]],"a":[]}}"#, "\n",
            r#"{"type":"delta","cts":63000,"data":{"b":[["99.99","0.06"]],"a":[]}}"#, "\n",
        ));
        let trades = write(&dir, "t.csv", "timestamp,side,size,price,RPI\n70.0,Sell,0.04,99.99,0\n");
        let sp = spec(vec![touch()], vec![fs("queue", "prorata"), fs("queue", "none")], &book, &trades);
        let s = run_spec(&sp, &dir.join("out")).unwrap();
        let q = s["quoters"].as_array().unwrap();
        assert_eq!(q[0]["buys"], 1, "{}", q[0]);
        assert_eq!(q[1]["buys"], 0, "{}", q[1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The mm rule quotes k sigma around the minute close and fills on a trade-through under "through".
    #[test]
    fn mm_rule_through() {
        let dir = std::env::temp_dir().join(format!("wkmmq_t3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let book = write(&dir, "b.jsonl", concat!(
            r#"{"type":"snapshot","cts":1000,"data":{"b":[["99.99","0.05"],["99.70","0.05"]],"a":[["100.01","0.05"]]}}"#, "\n",
        ));
        // close of minute 0 = 100.00 -> bid = floor(100 e^{-4 x 0.0005} / 0.01) 0.01 = 99.80; a print at 99.70 at 90 s
        // (through by 10 ticks) fills it.
        let trades = write(&dir, "t.csv", "timestamp,side,size,price,RPI\n30.0,Buy,0.01,100.00,0\n90.0,Sell,0.01,99.70,0\n");
        let mm = StratSpec { name: "D".into(), kind: "mm".into(), ..touch() };
        let sp = spec(vec![mm], vec![fs("through", "")], &book, &trades);
        let s = run_spec(&sp, &dir.join("out")).unwrap();
        let q = &s["quoters"][0];
        assert_eq!(q["buys"], 1, "{q}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
