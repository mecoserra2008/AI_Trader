//! The replayed market of one symbol: the real book rebuilt from ob200 / orderbook.50 messages in an `at_match::OrderBook`
//! (through `at_match::Ob200Replayer`), 1 m last-price bars from the public tape, and the mid at every touch change.
//!
//! Same rules as `atx mm-replay`'s `Market` and `Queue` (crates/atx/src/mm_replay.rs), kept in this small crate so the
//! WKMMQ replay builds without recompiling the `atx` crate (a memory-bounded build on the research machine).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{Context, bail};
use at_core::types::InstrumentRules;
use at_match::{Grid, InputEvent, NewOrder, Ob200Replayer, OrderBook, Side, Tif};
use at_risk::FeeRates;
use flate2::read::{DeflateDecoder, MultiGzDecoder};
use serde_json::Value;

const MIN_MS: i64 = 60_000;

/// How unexplained level decreases (cancels) are split between the lots ahead of and behind our order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueModel {
    /// From behind us first; from ahead only when the level falls below what is ahead ("none ahead").
    Pessimistic,
    /// In proportion to the lots ahead of and behind us.
    Prorata,
}

/// Others' lots ahead of and behind one of our resting orders at its price; `known` = false while the level is outside
/// the replayed depth window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Queue {
    pub ahead: f64,
    pub behind: f64,
    pub known: bool,
}

impl Queue {
    /// A trade of `lots` at our price on our side: consumes ahead, then us (returns our filled lots, at most `ours`,
    /// whole lots), then behind.
    pub fn on_trade_at(&mut self, lots: f64, ours: i64) -> i64 {
        let a = self.ahead.min(lots);
        self.ahead -= a;
        let mut x = lots - a;
        let f = ((x + 1e-9).floor() as i64).clamp(0, ours.max(0));
        x -= f as f64;
        self.behind = (self.behind - x).max(0.0);
        f
    }

    /// The level now shows `level` lots of others: growth joins behind us; a decrease is cancels split by `model`.
    pub fn on_level(&mut self, level: f64, model: QueueModel) {
        if !self.known {
            *self = Queue { ahead: level.max(0.0), behind: 0.0, known: true };
            return;
        }
        let cur = self.ahead + self.behind;
        let d = level - cur;
        if d >= 0.0 {
            self.behind += d;
            return;
        }
        let c = -d;
        let from_ahead = match model {
            QueueModel::Pessimistic => (c - self.behind).max(0.0),
            QueueModel::Prorata => {
                if cur > 0.0 {
                    c * self.ahead / cur
                } else {
                    0.0
                }
            }
        };
        self.ahead = (self.ahead - from_ahead).max(0.0);
        self.behind = (self.behind - (c - from_ahead)).max(0.0);
    }
}

/// One public trade: ms, price, tick, lots, aggressor side (buy = true), RPI / off-grid flag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tr {
    pub ts: i64,
    pub px: f64,
    pub tick: i64,
    pub lots: i64,
    pub buy: bool,
    pub rpi: bool,
}

/// Streams the first member of a .zip (deflate or stored), a .gz (multi-member), or a plain file.
pub fn open_lines(path: &Path) -> anyhow::Result<Box<dyn BufRead>> {
    let f = File::open(path).with_context(|| path.display().to_string())?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")) {
        let mut h = [0u8; 30];
        r.read_exact(&mut h)?;
        anyhow::ensure!(&h[0..4] == b"PK\x03\x04", "{}: not a zip local file header", path.display());
        let method = u16::from_le_bytes([h[8], h[9]]);
        let csize = u32::from_le_bytes([h[18], h[19], h[20], h[21]]) as u64;
        let skip = u16::from_le_bytes([h[26], h[27]]) as usize + u16::from_le_bytes([h[28], h[29]]) as usize;
        let mut buf = vec![0u8; skip];
        r.read_exact(&mut buf)?;
        return match method {
            8 => Ok(Box::new(BufReader::with_capacity(1 << 20, DeflateDecoder::new(r)))),
            0 if csize != 0xFFFF_FFFF && csize > 0 => Ok(Box::new(BufReader::new(r.take(csize)))),
            m => bail!("{}: unsupported zip member (method {m})", path.display()),
        };
    }
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gz")) {
        return Ok(Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(r))));
    }
    Ok(Box::new(r))
}

/// Reads a public.bybit.com-format trade CSV (timestamp [s], side Buy/Sell = taker, size, price, optional RPI),
/// stable-sorted by ms. A print off the book's tick grid is flagged like an RPI print (hidden liquidity).
pub fn read_trades(path: &Path, grid: &Grid) -> anyhow::Result<Vec<Tr>> {
    let mut rdr = csv::Reader::from_reader(open_lines(path)?);
    let h = rdr.headers()?.clone();
    let col = |n: &str| h.iter().position(|x| x == n);
    let (c_ts, c_side, c_size, c_px) =
        (col("timestamp").context("no timestamp")?, col("side").context("no side")?, col("size").context("no size")?, col("price").context("no price")?);
    let c_rpi = col("RPI");
    let mut out = Vec::new();
    let mut rec = csv::StringRecord::new();
    while rdr.read_record(&mut rec)? {
        let secs: f64 = rec[c_ts].parse()?;
        let px: f64 = rec[c_px].parse()?;
        let size: f64 = rec[c_size].parse()?;
        let buy = match &rec[c_side] {
            "Buy" => true,
            "Sell" => false,
            s => bail!("unknown side {s:?}"),
        };
        let (tick, off_grid) = match grid.ticks(px) {
            Some(t) => (t, false),
            None => ((px / grid.tick_size()).round() as i64, true),
        };
        let lots = grid.lots_nearest(size);
        let rpi = off_grid || c_rpi.is_some_and(|c| rec.get(c).is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true")));
        out.push(Tr { ts: (secs * 1000.0).round() as i64, px, tick, lots, buy, rpi });
    }
    out.sort_by_key(|t| t.ts);
    Ok(out)
}

pub struct Market {
    pub book: OrderBook,
    grid: Grid,
    rp: Ob200Replayer,
    evs: Vec<InputEvent>,
    out: Vec<at_match::Event>,
    pub depth: usize,
    /// 1 m bar closes (minute start ms -> last price).
    closes: BTreeMap<i64, f64>,
    /// (time, mid) at every change of the touch.
    pub mids: Vec<(i64, f64)>,
    last_top: (i64, i64),
    pub n_msgs: u64,
    pub n_trades: u64,
    pub n_rpi: u64,
    pub engine_trades: u64,
    pub engine_rejects: u64,
    pub crossed_msgs: u64,
    pub trades_outside_touch: u64,
    pub checks: u64,
    pub check_mismatch: u64,
    /// Levels the last book message touched, and whether it was a snapshot.
    pub changed: Vec<(Side, i64)>,
    pub snapshot_msg: bool,
}

impl Market {
    pub fn new(rules: &InstrumentRules, depth: usize) -> anyhow::Result<Self> {
        // The market book holds others' liquidity only: no min qty / notional / max qty filters.
        let mut r = rules.clone();
        r.min_qty = r.qty_step;
        r.min_notional = 0.0;
        r.max_qty = 0.0;
        r.max_mkt_qty = 0.0;
        let book = OrderBook::new(&r, FeeRates { maker_bps: 0.0, taker_bps: 0.0, slippage_bps: 0.0 }).map_err(|e| anyhow::anyhow!(e))?;
        let grid = *book.grid();
        Ok(Self {
            book,
            grid,
            rp: Ob200Replayer::new(grid, 1, 1),
            evs: vec![],
            out: vec![],
            depth,
            closes: BTreeMap::new(),
            mids: vec![],
            last_top: (i64::MIN, i64::MIN),
            n_msgs: 0,
            n_trades: 0,
            n_rpi: 0,
            engine_trades: 0,
            engine_rejects: 0,
            crossed_msgs: 0,
            trades_outside_touch: 0,
            checks: 0,
            check_mismatch: 0,
            changed: vec![],
            snapshot_msg: false,
        })
    }

    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    pub fn top(&self) -> Option<(i64, i64)> {
        match (self.book.best_bid(), self.book.best_ask()) {
            (Some(b), Some(a)) if a.0 > b.0 => Some((b.0, a.0)),
            _ => None,
        }
    }

    pub fn mid(&self) -> Option<f64> {
        self.top().map(|(b, a)| 0.5 * (self.grid.price(b) + self.grid.price(a)))
    }

    /// Is `tick` on `side` inside the replayed depth window (or is the whole side visible)?
    pub fn visible(&self, side: Side, tick: i64) -> bool {
        let n = match side {
            Side::Buy => self.book.n_levels().0,
            Side::Sell => self.book.n_levels().1,
        };
        if n < self.depth {
            return true;
        }
        match (side, self.book.worst_price(side)) {
            (Side::Buy, Some(w)) => tick >= w,
            (Side::Sell, Some(w)) => tick <= w,
            _ => true,
        }
    }

    /// Apply one book message at `cts`; `changed` lists the levels it touched.
    pub fn apply_book(&mut self, msg: &Value, cts: i64) -> anyhow::Result<()> {
        self.n_msgs += 1;
        self.changed.clear();
        self.snapshot_msg = msg["type"] == "snapshot";
        for (side, key) in [(Side::Buy, "b"), (Side::Sell, "a")] {
            for lv in msg["data"][key].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
                let p = match &lv[0] {
                    Value::String(s) => s.parse::<f64>().ok(),
                    v => v.as_f64(),
                };
                if let Some(t) = p.and_then(|p| self.grid.ticks(p)) {
                    self.changed.push((side, t));
                }
            }
        }
        self.evs.clear();
        self.rp.apply(msg, cts, &mut self.evs).map_err(|e| anyhow::anyhow!("book message {}: {e}", self.n_msgs))?;
        for e in &self.evs {
            self.out.clear();
            match e {
                InputEvent::New { ts, id, owner, side, price, qty, .. } => {
                    self.book.submit_into(&NewOrder::limit(*ts, *id, *owner as u32, *side, Tif::GTC, price.unwrap_or(0.0), *qty), &mut self.out)
                }
                InputEvent::Cancel { ts, id } => self.book.cancel_into(*ts, *id, &mut self.out),
                InputEvent::Amend { ts, id, price, qty } => self.book.amend_into(*ts, *id, *price, *qty, &mut self.out),
            }
            for o in &self.out {
                match o {
                    at_match::Event::Trade(_) => self.engine_trades += 1,
                    at_match::Event::Reject(_) => self.engine_rejects += 1,
                    _ => {}
                }
            }
        }
        if let (Some(b), Some(a)) = (self.book.best_bid(), self.book.best_ask())
            && a.0 <= b.0
        {
            self.crossed_msgs += 1;
        }
        if let Some((b, a)) = self.top()
            && (b, a) != self.last_top
        {
            self.last_top = (b, a);
            self.mids.push((cts, 0.5 * (self.grid.price(b) + self.grid.price(a))));
        }
        if self.n_msgs % 20_000 == 1 {
            self.checks += 1;
            if self.rp.book() != self.book.snapshot(usize::MAX) {
                self.check_mismatch += 1;
            }
        }
        Ok(())
    }

    /// A public trade: 1 m bars and counters.
    pub fn on_trade(&mut self, t: &Tr) {
        self.n_trades += 1;
        self.n_rpi += t.rpi as u64;
        if !t.rpi
            && let Some((b, a)) = self.top()
            && (t.tick < b || t.tick > a)
        {
            self.trades_outside_touch += 1;
        }
        self.closes.insert(t.ts.div_euclid(MIN_MS) * MIN_MS, t.px);
    }

    /// Closes of the closed 1 m bars opening in [from, now - 1 min]; minutes without trades repeat the previous close.
    pub fn closes(&self, from: i64, now: i64) -> Vec<f64> {
        let (a, b) = ((from + MIN_MS - 1).div_euclid(MIN_MS) * MIN_MS, (now - MIN_MS).div_euclid(MIN_MS) * MIN_MS);
        let mut last = self.closes.range(..a).next_back().map(|x| *x.1);
        let mut out = vec![];
        let mut it = self.closes.range(a..=b).peekable();
        let mut m = a;
        while m <= b {
            if let Some((k, c)) = it.peek()
                && **k == m
            {
                last = Some(**c);
                it.next();
            }
            if let Some(c) = last {
                out.push(c);
            }
            m += MIN_MS;
        }
        out
    }

    /// Mid at or before `t` (the first mid when `t` is earlier).
    pub fn mid_at(&self, t: i64) -> Option<f64> {
        let i = self.mids.partition_point(|x| x.0 <= t);
        if i == 0 { self.mids.first().map(|x| x.1) } else { Some(self.mids[i - 1].1) }
    }
}
