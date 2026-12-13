//! WKMMR (`atx-wkmmr`): queue-aware replay of rule R, the close-anchored side-restricted weekend ladder (block WKMMR in
//! research/hypotheses.yaml; research only: no network, no orders, no keys).
//!
//!   atx-wkmmr --spec spec.json --out DIR
//!
//! The market, the queue accounting and the fill models are `at_wkmmq`'s (`market::Market`, `market::Queue`,
//! `MultiJson`, `read_trades`), used unchanged; this crate only adds the ladder quoter. The order mechanics (latency,
//! post-only check at activation, queue join at the back of the level, prints at / through our price, crossing real
//! orders, pro-rata or behind-first cancels, keep-place when the target price is unchanged) follow `at_wkmmq::Quoter`
//! line by line, so a ladder fill here is exactly what a WKMMQ quote at the same price and time would get.
//!
//! Rule R (decisions on 1 m boundaries B = start + k min, k >= 1, from the close of the minute [B - 1 min, B)):
//! sell levels S_k = ceil(P_ref exp(+k D sigma)), buy levels B_k = floor(P_ref exp(-k D sigma)) on the quote tick,
//! k = 1..L, m fills per level. With inventory x lots the ask sits at level k_a = max(1, ceil((max(-x,0)+1)/m)) if
//! k_a <= L, at max(S_k_a, C + 1 tick); the bid at k_b = max(1, ceil((max(x,0)+1)/m)) at min(B_k_b, C - 1 tick).
//! One lot per order, caps `max_lots`. Gate rows (time ms, bits): bit 1 = bid reduce-only, bit 2 = ask reduce-only, from
//! that decision time until the next row.
//!
//! Exit: E1 (`flatten_ms` = null or <= end_ms): at `end_ms` every order is cancelled and the inventory crossed at the
//! touch (best bid for a long, best ask for a short) plus the taker fee. E2 (`flatten_ms` > end_ms): quoting stops at
//! `end_ms`, the inventory is held and crossed at the touch at `flatten_ms`.
//!
//! Outputs: summary.json (per quoter: net, fees, exit cost, fills by kind, funnel, max drawdown of the minute equity at
//! the mid, mean / max |inventory|) and fills.csv.gz (fills with the mid then and after the markout horizons).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::bail;
use at_core::types::InstrumentRules;
use at_match::Side;
use at_wkmmq::MultiJson;
use at_wkmmq::market::{Market, Queue, QueueModel, Tr, read_trades};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MIN_MS: i64 = 60_000;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LadderSpec {
    pub name: String,
    /// Level spacing in sigma units.
    pub d: f64,
    /// Levels per side.
    pub l: i64,
    /// Fills allowed per level.
    pub m: i64,
    /// (decision time ms, bits) rows, sorted: bit 1 = bid reduce-only, bit 2 = ask reduce-only.
    #[serde(default)]
    pub gates: Vec<(i64, u8)>,
    /// E2 flatten time (ms); None or <= end_ms = E1.
    #[serde(default)]
    pub flatten_ms: Option<i64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FillSpec {
    pub name: String,
    /// queue | through | touch
    pub model: String,
    #[serde(default = "prorata")]
    pub cancel: String,
    #[serde(default = "hundred")]
    pub latency_ms: i64,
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
    #[serde(default)]
    pub ladders: Vec<LadderSpec>,
    #[serde(default)]
    pub fills: Vec<FillSpec>,
    #[serde(default = "markouts")]
    pub markouts_s: Vec<i64>,
    #[serde(default = "tail")]
    pub tail_ms: i64,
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Model {
    Queue(QueueModel),
    Through,
    Touch,
}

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
    pub ro_bid_decisions: u64,
    pub ro_ask_decisions: u64,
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

pub struct Ladder {
    pub name: String,
    pub spec: LadderSpec,
    pub fill: FillSpec,
    model: Model,
    latency: i64,
    end: i64,
    flat: i64,
    lot: i64,
    max_lots: i64,
    qt: f64,
    maker: f64,
    taker: f64,
    sells: Vec<f64>,
    buys: Vec<f64>,
    pub pos: i64,
    pub cash: f64,
    pub fees: f64,
    pub exit_cost: f64,
    pub exit_pos: i64,
    exit_mid: f64,
    orders: Vec<Ord>,
    pub fills: Vec<FillRec>,
    pub funnel: Funnel,
    next_dec: i64,
    next_mark: i64,
    peak: f64,
    pub max_dd: f64,
    abs_pos_sum: f64,
    marks: u64,
    pub max_abs_pos: i64,
    quoting_done: bool,
    pub finished: bool,
}

impl Ladder {
    pub fn new(spec: &Spec, l: LadderSpec, fill: FillSpec, grid: &at_match::Grid) -> anyhow::Result<Self> {
        let model = match (fill.model.as_str(), fill.cancel.as_str()) {
            ("queue", "prorata") => Model::Queue(QueueModel::Prorata),
            ("queue", "none") => Model::Queue(QueueModel::Pessimistic),
            ("through", _) => Model::Through,
            ("touch", _) => Model::Touch,
            (m, c) => bail!("unknown fill model {m}/{c}"),
        };
        anyhow::ensure!(spec.p_ref > 0.0 && spec.sigma > 0.0, "p_ref and sigma must be positive");
        let qt = if spec.quote_tick > 0.0 { spec.quote_tick } else { spec.tick_size };
        let lot = if spec.lot_qty > 0.0 { grid.lots_nearest(spec.lot_qty).max(1) } else { 1 };
        let mut sells = vec![];
        let mut buys = vec![];
        for k in 1..=l.l.max(0) {
            let off = k as f64 * l.d * spec.sigma;
            sells.push(((spec.p_ref * off.exp()) / qt - 1e-9).ceil() * qt);
            buys.push(((spec.p_ref * (-off).exp()) / qt + 1e-9).floor() * qt);
        }
        let flat = l.flatten_ms.filter(|f| *f > spec.end_ms).unwrap_or(spec.end_ms);
        let first = spec.start_ms + MIN_MS;
        Ok(Self {
            name: format!("{}|{}", l.name, fill.name),
            spec: l,
            fill: fill.clone(),
            model,
            latency: fill.latency_ms.max(0),
            end: spec.end_ms,
            flat,
            lot,
            max_lots: spec.max_lots,
            qt,
            maker: spec.maker_fee,
            taker: spec.taker_fee,
            sells,
            buys,
            pos: 0,
            cash: 0.0,
            fees: 0.0,
            exit_cost: 0.0,
            exit_pos: 0,
            exit_mid: f64::NAN,
            orders: vec![],
            fills: vec![],
            funnel: Funnel::default(),
            next_dec: first,
            next_mark: first,
            peak: 0.0,
            max_dd: 0.0,
            abs_pos_sum: 0.0,
            marks: 0,
            max_abs_pos: 0,
            quoting_done: false,
            finished: false,
        })
    }

    pub fn flatten_ms(&self) -> i64 {
        self.flat
    }

    /// Fire every timer strictly before `t`: activations, effective cancels, equity marks, decisions, end of quoting
    /// and the flatten.
    pub fn advance(&mut self, t: i64, m: &Market) {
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
            if !self.quoting_done {
                next = next.min(self.next_mark).min(self.end);
                if self.next_dec < self.end {
                    next = next.min(self.next_dec);
                }
            }
            if !self.finished {
                next = next.min(self.flat);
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
            if !self.quoting_done && self.next_mark <= next && self.next_mark <= self.end {
                self.next_mark += MIN_MS;
                self.mark(m);
            }
            if !self.quoting_done && self.next_dec <= next && self.next_dec < self.end {
                let now = self.next_dec;
                self.next_dec += MIN_MS;
                self.decide(now, m);
            }
            if !self.quoting_done && self.end <= next {
                self.stop_quoting();
                if self.flat <= self.end {
                    self.flatten(m);
                }
            }
            if !self.finished && self.flat <= next && self.quoting_done {
                self.flatten(m);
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
    }

    fn place(&mut self, side: Side, tick: i64, lots: i64, now: i64, grid: &at_match::Grid) {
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
        });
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
        if o.leaves == 0 {
            o.closed = true;
        }
        let (side, price, a0, age) = (o.side, o.price, o.ahead0, ts - o.active_ms);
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
        self.fills.push(FillRec { ts, side: sgn as i8, price, qty: q, kind, ahead0: a0, age_ms: age, pos_after: grid.qty(self.pos) });
    }

    /// A public trade (inside the quoting window).
    pub fn on_trade(&mut self, tr: &Tr, m: &Market) {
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

    fn gate_bits(&self, now: i64) -> u8 {
        let g = &self.spec.gates;
        let i = g.partition_point(|x| x.0 <= now);
        if i > 0 { g[i - 1].1 } else { 0 }
    }

    fn decide(&mut self, now: i64, m: &Market) {
        self.funnel.decisions += 1;
        let g = *m.grid();
        let b = now.div_euclid(MIN_MS) * MIN_MS;
        let v = m.closes(b - 16 * MIN_MS, b);
        let c = v.last().copied().unwrap_or(f64::NAN);
        if !c.is_finite() || c <= 0.0 {
            return self.sync(&[], now, &g);
        }
        let bits = self.gate_bits(now);
        let (ro_bid, ro_ask) = (bits & 1 != 0, bits & 2 != 0);
        if ro_bid {
            self.funnel.ro_bid_decisions += 1;
        }
        if ro_ask {
            self.funnel.ro_ask_decisions += 1;
        }
        let ts = g.tick_size();
        let qt = self.qt;
        let x = (self.pos as f64 / self.lot as f64).round() as i64;
        let ml = self.max_lots;
        let mut want: Vec<(Side, i64, i64)> = vec![];
        let ka = level_index(x, self.spec.m, -1);
        if ka <= self.spec.l && x > -ml && (!ro_ask || x > 0) {
            let ask = self.sells[(ka - 1) as usize].max(c + qt);
            want.push((Side::Sell, ceil_tick(ask / ts), self.lot));
        }
        let kb = level_index(x, self.spec.m, 1);
        if kb <= self.spec.l && x < ml && (!ro_bid || x < 0) {
            let bid = self.buys[(kb - 1) as usize].min(c - qt);
            if bid > 0.0 {
                want.push((Side::Buy, floor_tick(bid / ts), self.lot));
            }
        }
        self.sync(&want, now, &g);
    }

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
                self.place(w.0, w.1, w.2, now, g);
            }
        }
        if self.orders.len() > 64 {
            self.orders.retain(|o| !o.closed);
        }
    }

    fn stop_quoting(&mut self) {
        self.quoting_done = true;
        for o in self.orders.iter_mut() {
            o.closed = true;
        }
    }

    /// Cross the inventory at the touch plus the taker fee (E1 at end_ms, E2 at flatten_ms).
    fn flatten(&mut self, m: &Market) {
        self.finished = true;
        self.exit_pos = self.pos;
        self.exit_mid = m.mid().unwrap_or(f64::NAN);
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
            self.fills.push(FillRec { ts: self.flat, side, price: px, qty: q, kind: "exit", ahead0: f64::NAN, age_ms: 0, pos_after: 0.0 });
            self.pos = 0;
        }
    }

    pub fn summary(&self) -> Value {
        let maker: Vec<&FillRec> = self.fills.iter().filter(|f| f.kind != "exit").collect();
        let buys = maker.iter().filter(|f| f.side > 0).count();
        json!({
            "name": self.name, "strat": self.spec.name, "fill": self.fill.name, "model": self.fill.model,
            "net": self.cash - self.fees, "fees": self.fees, "exit_cost": self.exit_cost,
            "exit_pos_lots": self.exit_pos as f64 / self.lot as f64, "exit_ms": self.flat, "exit_mid": self.exit_mid,
            "fills": maker.len(), "buys": buys, "sells": maker.len() - buys,
            "maker_usd": maker.iter().map(|f| f.qty * f.price).sum::<f64>(),
            "max_dd": self.max_dd, "mean_abs_lots": if self.marks > 0 { self.abs_pos_sum / self.marks as f64 } else { 0.0 },
            "max_abs_lots": self.max_abs_pos as f64 / self.lot as f64, "lot_lots": self.lot,
            "sell_levels": self.sells, "buy_levels": self.buys, "funnel": self.funnel,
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
    let mut qs = vec![];
    for l in &spec.ladders {
        for f in &spec.fills {
            qs.push(Ladder::new(spec, l.clone(), f.clone(), &grid)?);
        }
    }
    let last = qs.iter().map(|q| q.flatten_ms()).max().unwrap_or(spec.end_ms).max(spec.end_ms);
    let stop_at = last + spec.tail_ms;
    let mut ti = 0usize;
    let t0 = std::time::Instant::now();
    let step_trade = |m: &mut Market, qs: &mut [Ladder], tr: &Tr| {
        if tr.ts <= last {
            for q in qs.iter_mut() {
                q.advance(tr.ts, m);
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
        if cts <= last {
            for q in qs.iter_mut() {
                q.advance(cts, &m);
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
        q.advance(last + 1, &m);
    }
    std::fs::create_dir_all(out)?;
    let mut w = GzEncoder::new(BufWriter::new(File::create(out.join("fills.csv.gz"))?), Compression::default());
    write!(w, "quoter,ts,side,price,qty,kind,ahead0,age_ms,pos_after,mid0")?;
    for h in &spec.markouts_s {
        write!(w, ",mid_{h}")?;
    }
    writeln!(w)?;
    for q in &qs {
        for f in &q.fills {
            let mid0 = m.mid_at(f.ts).unwrap_or(f64::NAN);
            write!(w, "{},{},{},{},{},{},{},{},{},{}", q.name, f.ts, f.side, f.price, f.qty, f.kind, f.ahead0, f.age_ms, f.pos_after, mid0)?;
            for h in &spec.markouts_s {
                write!(w, ",{}", m.mid_at(f.ts + h * 1000).unwrap_or(f64::NAN))?;
            }
            writeln!(w)?;
        }
    }
    w.finish()?.flush()?;
    let summary = json!({
        "symbol": spec.symbol, "start_ms": spec.start_ms, "end_ms": spec.end_ms, "p_ref": spec.p_ref, "sigma": spec.sigma,
        "market": {"book_msgs": n_book, "bad_lines": src.bad, "trades": m.n_trades, "rpi": m.n_rpi,
                   "crossed_msgs": m.crossed_msgs, "check_mismatch": m.check_mismatch, "touch_changes": m.mids.len()},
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

    #[test]
    fn level_index_matches_python() {
        let xs = [0, -1, -2, -3, 1, 2, 3];
        let a: Vec<i64> = xs.iter().map(|&x| level_index(x, 1, -1)).collect();
        assert_eq!(a, vec![1, 2, 3, 4, 1, 1, 1]);
        let b: Vec<i64> = xs.iter().map(|&x| level_index(x, 1, 1)).collect();
        assert_eq!(b, vec![1, 1, 1, 1, 2, 3, 4]);
        let c: Vec<i64> = xs.iter().map(|&x| level_index(x, 3, -1)).collect();
        assert_eq!(c, vec![1, 1, 1, 2, 1, 1, 1]);
    }

    fn book_line(ts: i64, kind: &str, bids: &[(f64, f64)], asks: &[(f64, f64)], u: i64) -> String {
        let f = |v: &[(f64, f64)]| v.iter().map(|(p, q)| format!("[\"{p:.2}\",\"{q:.1}\"]")).collect::<Vec<_>>().join(",");
        format!(r#"{{"topic":"orderbook.200.TESTUSDT","type":"{kind}","ts":{ts},"cts":{ts},"data":{{"s":"TESTUSDT","b":[{}],"a":[{}],"u":{u},"seq":{u}}}}}"#, f(bids), f(asks))
    }

    /// A rally through S_1: the ladder sells only above P_ref, ends short, and is flattened at the best ask (E1).
    #[test]
    fn sells_above_pref_and_flattens_at_ask() {
        let dir = std::env::temp_dir().join(format!("wkmmr_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let book = dir.join("book.jsonl");
        let trades = dir.join("trades.csv");
        let start = 1_700_000_000_000i64;
        let mut fb = File::create(&book).unwrap();
        let mut ft = File::create(&trades).unwrap();
        writeln!(ft, "timestamp,side,size,price").unwrap();
        writeln!(fb, "{}", book_line(start - 1000, "snapshot", &[(99.99, 5.0)], &[(100.01, 5.0)], 1)).unwrap();
        // the price climbs 2 cents a minute for 60 minutes: 100.00 -> 101.20
        for k in 0..60i64 {
            let t = start + k * MIN_MS + 30_000;
            let px = 100.0 + 0.02 * k as f64;
            writeln!(fb, "{}", book_line(t - 10, "snapshot", &[(px - 0.01, 5.0)], &[(px + 0.01, 5.0)], 2 + k)).unwrap();
            writeln!(ft, "{:.3},Buy,1.0,{:.2}", t as f64 / 1000.0, px + 0.01).unwrap();
            writeln!(ft, "{:.3},Buy,1.0,{:.2}", (t + 1000) as f64 / 1000.0, px + 0.03).unwrap();
        }
        drop(fb);
        drop(ft);
        let spec = Spec {
            symbol: "TESTUSDT".into(),
            tick_size: 0.01,
            qty_step: 0.1,
            quote_tick: 0.01,
            lot_qty: 0.1,
            start_ms: start,
            end_ms: start + 60 * MIN_MS,
            book_files: vec![book],
            trades_file: Some(trades),
            p_ref: 100.0,
            sigma: 0.001,
            maker_fee: 0.0,
            taker_fee: 2.75e-4,
            depth: 50,
            max_lots: 3,
            ladders: vec![LadderSpec { name: "R".into(), d: 2.0, l: 3, m: 1, gates: vec![], flatten_ms: None }],
            fills: vec![FillSpec { name: "TT".into(), model: "through".into(), cancel: "prorata".into(), latency_ms: 100 }],
            markouts_s: vec![60],
            tail_ms: 0,
        };
        let s = run_spec(&spec, &dir).unwrap();
        let q = &s["quoters"][0];
        assert!(q["sells"].as_u64().unwrap() >= 1);
        assert_eq!(q["buys"].as_u64().unwrap(), 0);
        assert!(q["exit_pos_lots"].as_f64().unwrap() < 0.0);
        std::fs::remove_dir_all(&dir).ok();
    }
}
