//! `atx-gx`: public recorder for Bybit XAUT options (GX stage 1, research only; no keys, no orders).
//!
//!   atx-gx record --until 2027-01-31T00:00:00Z [--out data/research/gx/raw] [--poll-s 2] [--snap-s 30] ...
//!   atx-gx snapshot [--out data/research/gx/snapshot]      one full chain (all expiries) + depth + trades, now
//!
//! A crate of its own (not an `atx` subcommand) so it builds within a small memory budget and never touches a binary
//! the desk runs. It depends on no config or secrets code: paths are relative to `--root` (default: the current dir).
//!
//! Every `poll_s` one public REST call (`/v5/market/tickers?category=option&baseCoin=XAUT`) returns the whole chain
//! (top of book, sizes, bid/ask/mark IV, greeks, underlying and index). The same tick fetches, concurrently, the
//! XAUTUSDT and XAUUSDT perp tickers and the XAUTUSDT spot ticker (synchronous hedge legs). Rows written:
//!
//! * `quotes`: focus expiries (delivery within `focus_days`): one row whenever a symbol's top of book (bid, bid size,
//!   ask, ask size) changed since its last row (kind `c`: book and bid/ask IV only, other fields NaN; first
//!   sighting `n`), plus a full row every `snap_s` (kind `s`).
//!   Other expiries: one row every `far_snap_s` (kind `s`). A price of 0 means no order on that side (Bybit's encoding).
//! * `under`: per poll and expiry: underlying (forward) price, index, number of strikes, number two-sided.
//! * `ref`: per poll: XAUTUSDT / XAUUSDT perps and XAUTUSDT spot (bid, ask, sizes, last, mark, index, funding, OI).
//! * `trades`: public option trades (`/v5/market/recent-trade`, baseCoin, last 1000) every `trades_s`, deduplicated on
//!   execId; each carries Bybit's mark, index, mark IV and trade IV at the trade.
//! * `depth`: every `depth_every_s`, the order book (up to `depth_levels` per side) of every symbol whose delivery is
//!   within `depth_days` (the 0DTE / 1DTE chain), long format (one row per level), fetched by a side task paced at
//!   200 ms between books so the chain poll never stalls.
//! * Rate limits: a 10006 ("too many visits") on the chain call pauses polling for 5 s.
//! * `delivery`: the settlement price of every expiry seen while running, fetched after its delivery time.
//! * `instruments/`: the raw instruments-info JSON (gzip) at start and whenever new symbols are listed.
//!
//! Files: `<out>/<table>/date=YYYY-MM-DD/HH_<run>.parquet` (zstd 9), one per UTC hour and run. Rows are flushed to
//! `HH_<run>_pNNN.parquet` parts every `flush_s` (a crash loses at most that) and merged when the hour rolls; parts
//! of a dead run are merged at the next start. `<run>` is the start time (epoch s), so restarts never overwrite.
//! Clean stop: Ctrl-C, `--until`, `--minutes`, or the file `<out>/STOP_gx` (removed at exit). One instance at a time.
//! Heartbeat every 60 s to `logs/gx_rec.log`. Nothing here reads credentials; the HTTP client is unauthenticated.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use chrono::{DateTime, Datelike, NaiveDate, TimeZone, Timelike, Utc};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde_json::Value;

pub fn now_ms() -> i64 {
    Utc::now().timestamp_millis()
}

pub fn to_datetime(ms: i64) -> DateTime<Utc> {
    Utc.timestamp_millis_opt(ms).single().unwrap_or_default()
}

/// `YYYY-MM-DD` (midnight UTC) or RFC 3339.
pub fn parse_ts(s: &str) -> anyhow::Result<i64> {
    if let Ok(d) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        return Ok(d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp_millis());
    }
    Ok(DateTime::parse_from_rfc3339(s)?.timestamp_millis())
}

const API: &str = "https://api.bybit.com";
const HOUR_MS: i64 = 3_600_000;
const DAY_MS: i64 = 86_400_000;

// ---------------------------------------------------------------------------------------------------------------------
// CLI

#[derive(clap::Subcommand)]
pub enum GxCmd {
    /// Always-on recorder (run it under the desk loop; one instance).
    Record(RecordArgs),
    /// One snapshot of the full chain now (all expiries), order books of the nearest expiries, recent trades.
    Snapshot(SnapArgs),
}

#[derive(clap::Args, Clone)]
pub struct RecordArgs {
    /// Stop time (RFC 3339).
    #[arg(long)]
    pub until: String,
    /// Stop after N minutes (smoke tests).
    #[arg(long)]
    pub minutes: Option<u64>,
    #[arg(long, default_value = "data/research/gx/raw")]
    pub out: PathBuf,
    #[arg(long, default_value = "XAUT")]
    pub base: String,
    /// Chain poll period (s).
    #[arg(long, default_value_t = 2.0)]
    pub poll_s: f64,
    /// Full row per focus symbol every N s (mark, IV, greeks), on top of the change rows.
    #[arg(long, default_value_t = 60)]
    pub snap_s: i64,
    /// Full row per non-focus symbol every N s.
    #[arg(long, default_value_t = 120)]
    pub far_snap_s: i64,
    /// Expiries delivering within this many days are "focus" (change-driven rows).
    #[arg(long, default_value_t = 8.0)]
    pub focus_days: f64,
    /// Public option trades poll period (s).
    #[arg(long, default_value_t = 20)]
    pub trades_s: i64,
    /// Order-book poll period for the nearest expiries (s); 0 disables.
    #[arg(long, default_value_t = 300)]
    pub depth_every_s: i64,
    /// Order books are taken for expiries delivering within this many days.
    #[arg(long, default_value_t = 1.5)]
    pub depth_days: f64,
    #[arg(long, default_value_t = 10)]
    pub depth_levels: usize,
    /// Part-file flush period (s).
    #[arg(long, default_value_t = 300)]
    pub flush_s: i64,
    #[arg(long, default_value = "logs/gx_rec.log")]
    pub log: PathBuf,
}

#[derive(clap::Args, Clone)]
pub struct SnapArgs {
    #[arg(long, default_value = "data/research/gx/snapshot")]
    pub out: PathBuf,
    #[arg(long, default_value = "XAUT")]
    pub base: String,
    /// Order books for expiries delivering within this many days.
    #[arg(long, default_value_t = 2.5)]
    pub depth_days: f64,
}

pub async fn run(root: &Path, c: GxCmd) -> anyhow::Result<()> {
    match c {
        GxCmd::Record(a) => record(root, a).await,
        GxCmd::Snapshot(a) => snapshot(root, a).await,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Parsing

/// Bybit numeric strings -> f64 (empty or invalid -> NaN).
fn num(v: &Value, k: &str) -> f64 {
    match &v[k] {
        Value::String(s) => s.parse().unwrap_or(f64::NAN),
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

fn int(v: &Value, k: &str) -> i64 {
    match &v[k] {
        Value::String(s) => s.parse().unwrap_or(0),
        Value::Number(n) => n.as_i64().unwrap_or(0),
        _ => 0,
    }
}

fn st<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}

/// `XAUT-6DEC26-3730-C-USDT` -> (delivery ms at 08:00 UTC, strike, "C"|"P").
pub fn parse_option_symbol(sym: &str) -> Option<(i64, f64, &str)> {
    let p: Vec<&str> = sym.split('-').collect();
    if p.len() < 4 {
        return None;
    }
    let d = p[1];
    let (day, rest) = d.split_at(d.len().checked_sub(5)?);
    let (mon, yy) = rest.split_at(3);
    let m = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"].iter().position(|x| x.eq_ignore_ascii_case(mon))? as u32 + 1;
    let date = NaiveDate::from_ymd_opt(2000 + yy.parse::<i32>().ok()?, m, day.parse().ok()?)?;
    let ms = date.and_hms_opt(8, 0, 0)?.and_utc().timestamp_millis();
    let strike = p[2].parse().ok()?;
    let cp = match p[3] {
        "C" => "C",
        "P" => "P",
        _ => return None,
    };
    Some((ms, strike, cp))
}

/// Top of book as stored (bid, bid size, ask, ask size); the change key of the `quotes` table.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Top {
    pub bid: f64,
    pub bid_sz: f64,
    pub ask: f64,
    pub ask_sz: f64,
}

impl Top {
    fn of(t: &Value) -> Self {
        Top { bid: num(t, "bid1Price"), bid_sz: num(t, "bid1Size"), ask: num(t, "ask1Price"), ask_sz: num(t, "ask1Size") }
    }
    fn two_sided(&self) -> bool {
        self.bid > 0.0 && self.ask > 0.0
    }
    /// NaN-safe equality (two NaNs are equal).
    fn same(&self, o: &Top) -> bool {
        let eq = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
        eq(self.bid, o.bid) && eq(self.bid_sz, o.bid_sz) && eq(self.ask, o.ask) && eq(self.ask_sz, o.ask_sz)
    }
}

/// Per-symbol writer state: decides whether a polled ticker produces a `quotes` row and of which kind.
#[derive(Default)]
pub struct QuoteGate {
    last: HashMap<String, (Top, i64)>, // last written top and the time of the last full (scheduled) row
}

impl QuoteGate {
    /// `None` = no row. `n` new symbol, `c` top of book changed, `s` scheduled full row.
    pub fn decide(&mut self, sym: &str, top: Top, now: i64, focus: bool, snap_ms: i64, far_ms: i64) -> Option<char> {
        match self.last.get_mut(sym) {
            None => {
                self.last.insert(sym.to_string(), (top, now));
                Some('n')
            }
            Some((prev, snap_t)) => {
                let period = if focus { snap_ms } else { far_ms };
                if now - *snap_t >= period {
                    *prev = top;
                    *snap_t = now;
                    Some('s')
                } else if focus && !prev.same(&top) {
                    *prev = top;
                    Some('c')
                } else {
                    None
                }
            }
        }
    }
    /// Forget symbols no longer listed (expired), so memory stays flat.
    pub fn retain(&mut self, live: &HashSet<String>) {
        self.last.retain(|k, _| live.contains(k));
    }
}

/// execId dedup over a bounded window.
pub struct Dedup {
    seen: HashSet<String>,
    order: VecDeque<String>,
    cap: usize,
}

impl Dedup {
    pub fn new(cap: usize) -> Self {
        Dedup { seen: HashSet::new(), order: VecDeque::new(), cap }
    }
    /// True if the id is new (and records it).
    pub fn insert(&mut self, id: &str) -> bool {
        if self.seen.contains(id) {
            return false;
        }
        self.seen.insert(id.to_string());
        self.order.push_back(id.to_string());
        while self.order.len() > self.cap {
            if let Some(o) = self.order.pop_front() {
                self.seen.remove(&o);
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Columnar tables

#[derive(Clone, Copy)]
enum Kind {
    I64,
    F64,
    Str,
    Bool,
}

enum Buf {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str(Vec<String>),
    Bool(Vec<bool>),
}

pub enum V<'a> {
    I(i64),
    F(f64),
    S(&'a str),
    B(bool),
}

pub struct Table {
    pub name: &'static str,
    schema: SchemaRef,
    cols: Vec<Buf>,
    pub rows: usize,
}

impl Table {
    fn new(name: &'static str, fields: &[(&str, Kind)]) -> Self {
        let schema = Arc::new(Schema::new(
            fields
                .iter()
                .map(|(n, k)| {
                    let dt = match k {
                        Kind::I64 => DataType::Int64,
                        Kind::F64 => DataType::Float64,
                        Kind::Str => DataType::Utf8,
                        Kind::Bool => DataType::Boolean,
                    };
                    Field::new(*n, dt, false)
                })
                .collect::<Vec<_>>(),
        ));
        let cols = fields
            .iter()
            .map(|(_, k)| match k {
                Kind::I64 => Buf::I64(vec![]),
                Kind::F64 => Buf::F64(vec![]),
                Kind::Str => Buf::Str(vec![]),
                Kind::Bool => Buf::Bool(vec![]),
            })
            .collect();
        Table { name, schema, cols, rows: 0 }
    }

    pub fn push(&mut self, row: &[V]) {
        assert_eq!(row.len(), self.cols.len(), "table {}: row width", self.name);
        for (c, v) in self.cols.iter_mut().zip(row) {
            match (c, v) {
                (Buf::I64(b), V::I(x)) => b.push(*x),
                (Buf::F64(b), V::F(x)) => b.push(*x),
                (Buf::Str(b), V::S(x)) => b.push((*x).to_string()),
                (Buf::Bool(b), V::B(x)) => b.push(*x),
                _ => panic!("table {}: column type mismatch", self.name),
            }
        }
        self.rows += 1;
    }

    fn take_batch(&mut self) -> anyhow::Result<RecordBatch> {
        let arrays: Vec<ArrayRef> = self
            .cols
            .iter_mut()
            .map(|c| -> ArrayRef {
                match c {
                    Buf::I64(b) => Arc::new(Int64Array::from(std::mem::take(b))),
                    Buf::F64(b) => Arc::new(Float64Array::from(std::mem::take(b))),
                    Buf::Str(b) => Arc::new(StringArray::from(std::mem::take(b))),
                    Buf::Bool(b) => Arc::new(BooleanArray::from(std::mem::take(b))),
                }
            })
            .collect();
        self.rows = 0;
        Ok(RecordBatch::try_new(self.schema.clone(), arrays)?)
    }
}

fn props() -> anyhow::Result<WriterProperties> {
    Ok(WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::try_new(9)?)).build())
}

fn write_parquet(path: &Path, batches: &[RecordBatch]) -> anyhow::Result<()> {
    let Some(first) = batches.first() else { return Ok(()) };
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("parquet.tmp");
    {
        let mut w = ArrowWriter::try_new(File::create(&tmp)?, first.schema(), Some(props()?))?;
        for b in batches {
            w.write(b)?;
        }
        w.close()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Merge part files into `dest` (streaming, one batch in memory), then delete the parts.
fn merge_parts(parts: &[PathBuf], dest: &Path) -> anyhow::Result<()> {
    if parts.is_empty() {
        return Ok(());
    }
    if !dest.exists() {
        let tmp = dest.with_extension("parquet.tmp");
        let mut w: Option<ArrowWriter<File>> = None;
        for p in parts {
            let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?.build()?;
            for b in rd {
                let b = b?;
                if w.is_none() {
                    w = Some(ArrowWriter::try_new(File::create(&tmp)?, b.schema(), Some(props()?))?);
                }
                w.as_mut().unwrap().write(&b)?;
            }
        }
        if let Some(w) = w {
            w.close()?;
            std::fs::rename(&tmp, dest)?;
        }
    }
    for p in parts {
        let _ = std::fs::remove_file(p);
    }
    Ok(())
}

/// A table with its hourly file rotation under `<out>/<name>/date=YYYY-MM-DD/`.
pub struct Sink {
    pub table: Table,
    dir: PathBuf,
    run: i64,
    hour: Option<i64>, // hour (epoch ms, floored) of the buffered rows
    part: u32,
    pub written: u64,
}

fn hour_paths(dir: &Path, hour: i64, run: i64) -> (PathBuf, String) {
    let dt = to_datetime(hour);
    let d = dir.join(format!("date={:04}-{:02}-{:02}", dt.year(), dt.month(), dt.day()));
    (d, format!("{:02}_{run}", dt.hour()))
}

impl Sink {
    fn new(out: &Path, table: Table, run: i64) -> Self {
        let dir = out.join(table.name);
        Sink { table, dir, run, hour: None, part: 0, written: 0 }
    }

    /// Push a row stamped `ts`; rolls the hour first if needed.
    pub fn push(&mut self, ts: i64, row: &[V]) -> anyhow::Result<()> {
        let h = ts - ts.rem_euclid(HOUR_MS);
        if let Some(cur) = self.hour
            && cur != h
        {
            self.roll()?;
        }
        self.hour = Some(h);
        self.table.push(row);
        Ok(())
    }

    fn flush(&mut self) -> anyhow::Result<()> {
        let Some(h) = self.hour else { return Ok(()) };
        if self.table.rows == 0 {
            return Ok(());
        }
        let n = self.table.rows as u64;
        let b = self.table.take_batch()?;
        let (d, stem) = hour_paths(&self.dir, h, self.run);
        write_parquet(&d.join(format!("{stem}_p{:03}.parquet", self.part)), &[b])?;
        self.part += 1;
        self.written += n;
        Ok(())
    }

    /// Flush and merge the current hour's parts.
    fn roll(&mut self) -> anyhow::Result<()> {
        self.flush()?;
        if let Some(h) = self.hour {
            let (d, stem) = hour_paths(&self.dir, h, self.run);
            let parts = list_parts(&d, &stem)?;
            merge_parts(&parts, &d.join(format!("{stem}.parquet")))?;
        }
        self.hour = None;
        self.part = 0;
        Ok(())
    }
}

fn list_parts(d: &Path, stem: &str) -> anyhow::Result<Vec<PathBuf>> {
    let mut v = vec![];
    if let Ok(rd) = std::fs::read_dir(d) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.starts_with(&format!("{stem}_p")) && n.ends_with(".parquet") {
                v.push(e.path());
            }
        }
    }
    v.sort();
    Ok(v)
}

/// Merge the leftover parts of dead runs (any run id other than `run`) under `root/<table>/date=*/`.
pub fn recover(root: &Path, run: i64) -> anyhow::Result<usize> {
    let mut merged = 0;
    let Ok(tables) = std::fs::read_dir(root) else { return Ok(0) };
    for t in tables.flatten().filter(|e| e.path().is_dir()) {
        for d in std::fs::read_dir(t.path())?.flatten().filter(|e| e.path().is_dir()) {
            let mut stems: HashMap<String, Vec<PathBuf>> = HashMap::new();
            for f in std::fs::read_dir(d.path())?.flatten() {
                let n = f.file_name().to_string_lossy().to_string();
                if n.ends_with(".parquet.tmp") {
                    let _ = std::fs::remove_file(f.path());
                    continue;
                }
                if let Some(i) = n.find("_p")
                    && n.ends_with(".parquet")
                {
                    let stem = n[..i].to_string();
                    if stem.ends_with(&format!("_{run}")) {
                        continue;
                    }
                    stems.entry(stem).or_default().push(f.path());
                }
            }
            for (stem, mut parts) in stems {
                parts.sort();
                merge_parts(&parts, &d.path().join(format!("{stem}.parquet")))?;
                merged += 1;
            }
        }
    }
    Ok(merged)
}

fn quotes_table() -> Table {
    use Kind::*;
    Table::new(
        "quotes",
        &[
            ("recv_ts", I64),
            ("srv_ts", I64),
            ("symbol", Str),
            ("expiry_ms", I64),
            ("strike", F64),
            ("cp", Str),
            ("kind", Str),
            ("bid", F64),
            ("bid_sz", F64),
            ("bid_iv", F64),
            ("ask", F64),
            ("ask_sz", F64),
            ("ask_iv", F64),
            ("last", F64),
            ("mark", F64),
            ("mark_iv", F64),
            ("under", F64),
            ("index", F64),
            ("delta", F64),
            ("gamma", F64),
            ("vega", F64),
            ("theta", F64),
            ("oi", F64),
            ("vol24", F64),
            ("turn24", F64),
            ("pred_delivery", F64),
        ],
    )
}

fn push_quote(s: &mut Sink, recv: i64, srv: i64, t: &Value, kind: &str) -> anyhow::Result<()> {
    let sym = st(t, "symbol");
    let (exp, k, cp) = parse_option_symbol(sym).unwrap_or((0, f64::NAN, "?"));
    // Change rows (`c`) carry the book and its bid/ask IVs; mark, greeks and the other fields (mark, greeks, underlying, OI, volume) are NaN
    // there and come from the full rows (`n`, `s`) every snap_s and from the `under` table every poll (storage).
    let full = kind != "c";
    let f = |key| V::F(num(t, key));
    let g = |key| if full { V::F(num(t, key)) } else { V::F(f64::NAN) };
    s.push(
        recv,
        &[
            V::I(recv),
            V::I(srv),
            V::S(sym),
            V::I(exp),
            V::F(k),
            V::S(cp),
            V::S(kind),
            f("bid1Price"),
            f("bid1Size"),
            f("bid1Iv"),
            f("ask1Price"),
            f("ask1Size"),
            f("ask1Iv"),
            g("lastPrice"),
            g("markPrice"),
            g("markIv"),
            g("underlyingPrice"),
            g("indexPrice"),
            g("delta"),
            g("gamma"),
            g("vega"),
            g("theta"),
            g("openInterest"),
            g("volume24h"),
            g("turnover24h"),
            g("predictedDeliveryPrice"),
        ],
    )
}

fn under_table() -> Table {
    use Kind::*;
    Table::new(
        "under",
        &[("recv_ts", I64), ("srv_ts", I64), ("expiry_ms", I64), ("under", F64), ("index", F64), ("n", I64), ("n_two_sided", I64), ("lat_ms", I64)],
    )
}

fn ref_table() -> Table {
    use Kind::*;
    Table::new(
        "ref",
        &[
            ("recv_ts", I64),
            ("srv_ts", I64),
            ("category", Str),
            ("symbol", Str),
            ("bid", F64),
            ("bid_sz", F64),
            ("ask", F64),
            ("ask_sz", F64),
            ("last", F64),
            ("mark", F64),
            ("index", F64),
            ("funding", F64),
            ("next_funding_ms", I64),
            ("oi", F64),
            ("usd_index", F64),
            ("lat_ms", I64),
        ],
    )
}

fn push_ref(s: &mut Sink, recv: i64, srv: i64, cat: &str, t: &Value, lat: i64) -> anyhow::Result<()> {
    let f = |key| V::F(num(t, key));
    s.push(
        recv,
        &[
            V::I(recv),
            V::I(srv),
            V::S(cat),
            V::S(st(t, "symbol")),
            f("bid1Price"),
            f("bid1Size"),
            f("ask1Price"),
            f("ask1Size"),
            f("lastPrice"),
            f("markPrice"),
            f("indexPrice"),
            f("fundingRate"),
            V::I(int(t, "nextFundingTime")),
            f("openInterest"),
            f("usdIndexPrice"),
            V::I(lat),
        ],
    )
}

fn trades_table() -> Table {
    use Kind::*;
    Table::new(
        "trades",
        &[
            ("recv_ts", I64),
            ("trade_ts", I64),
            ("exec_id", Str),
            ("symbol", Str),
            ("expiry_ms", I64),
            ("strike", F64),
            ("cp", Str),
            ("side", Str),
            ("price", F64),
            ("size", F64),
            ("mark", F64),
            ("index", F64),
            ("mark_iv", F64),
            ("iv", F64),
            ("block", Bool),
            ("seq", I64),
        ],
    )
}

fn push_trade(s: &mut Sink, recv: i64, t: &Value) -> anyhow::Result<()> {
    let sym = st(t, "symbol");
    let (exp, k, cp) = parse_option_symbol(sym).unwrap_or((0, f64::NAN, "?"));
    let side = if st(t, "side") == "Buy" { "B" } else { "S" };
    s.push(
        recv,
        &[
            V::I(recv),
            V::I(int(t, "time")),
            V::S(st(t, "execId")),
            V::S(sym),
            V::I(exp),
            V::F(k),
            V::S(cp),
            V::S(side),
            V::F(num(t, "price")),
            V::F(num(t, "size")),
            V::F(num(t, "mP")),
            V::F(num(t, "iP")),
            V::F(num(t, "mIv")),
            V::F(num(t, "iv")),
            V::B(t["isBlockTrade"].as_bool().unwrap_or(false)),
            V::I(int(t, "seq")),
        ],
    )
}

fn depth_table() -> Table {
    use Kind::*;
    Table::new(
        "depth",
        &[("recv_ts", I64), ("book_ts", I64), ("symbol", Str), ("expiry_ms", I64), ("side", Str), ("level", I64), ("price", F64), ("size", F64)],
    )
}

fn push_depth(s: &mut Sink, recv: i64, book: &Value, levels: usize) -> anyhow::Result<()> {
    let sym = st(book, "s");
    let exp = parse_option_symbol(sym).map(|x| x.0).unwrap_or(0);
    let ts = int(book, "ts");
    for (side, key) in [("B", "b"), ("A", "a")] {
        if let Some(arr) = book[key].as_array() {
            for (i, lv) in arr.iter().take(levels).enumerate() {
                let p = lv[0].as_str().and_then(|x| x.parse().ok()).unwrap_or(f64::NAN);
                let q = lv[1].as_str().and_then(|x| x.parse().ok()).unwrap_or(f64::NAN);
                s.push(recv, &[V::I(recv), V::I(ts), V::S(sym), V::I(exp), V::S(side), V::I(i as i64), V::F(p), V::F(q)])?;
            }
        }
    }
    Ok(())
}

fn delivery_table() -> Table {
    use Kind::*;
    Table::new("delivery", &[("recv_ts", I64), ("symbol", Str), ("expiry_ms", I64), ("delivery_price", F64), ("delivery_ms", I64)])
}

// ---------------------------------------------------------------------------------------------------------------------
// HTTP (public only)

#[derive(Clone)]
struct Http {
    c: reqwest::Client,
}

impl Http {
    fn new() -> anyhow::Result<Self> {
        Ok(Http { c: reqwest::Client::builder().timeout(Duration::from_secs(8)).user_agent("ai-trader-gx/0.1").gzip(true).build()? })
    }
    /// GET a public v5 endpoint -> (result, server time ms, latency ms).
    async fn get(&self, path: &str) -> anyhow::Result<(Value, i64, i64)> {
        let t0 = now_ms();
        let v: Value = self.c.get(format!("{API}{path}")).send().await?.error_for_status()?.json().await.with_context(|| path.to_string())?;
        let code = v["retCode"].as_i64().unwrap_or(-1);
        if code != 0 {
            bail!("{path}: retCode {code} {}", v["retMsg"].as_str().unwrap_or(""));
        }
        Ok((v["result"].clone(), v["time"].as_i64().unwrap_or(0), now_ms() - t0))
    }
}

fn list(v: &Value) -> &[Value] {
    v["list"].as_array().map(|a| a.as_slice()).unwrap_or(&[])
}

fn write_gz_json(path: &Path, v: &Value) -> anyhow::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut g = flate2::write::GzEncoder::new(File::create(path)?, flate2::Compression::new(6));
    g.write_all(serde_json::to_string(v)?.as_bytes())?;
    g.finish()?;
    Ok(())
}

fn stamp(ms: i64) -> String {
    to_datetime(ms).format("%Y%m%dT%H%M%SZ").to_string()
}

struct Log {
    f: File,
}

impl Log {
    fn open(p: &Path) -> anyhow::Result<Self> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        Ok(Log { f: std::fs::OpenOptions::new().create(true).append(true).open(p)? })
    }
    fn line(&mut self, s: &str) {
        let l = format!("{} {s}\n", to_datetime(now_ms()).format("%Y-%m-%dT%H:%M:%SZ"));
        let _ = self.f.write_all(l.as_bytes());
        print!("{l}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Recorder

async fn record(root: &Path, a: RecordArgs) -> anyhow::Result<()> {
    let out = if a.out.is_absolute() { a.out.clone() } else { root.join(&a.out) };
    let mut log = Log::open(&if a.log.is_absolute() { a.log.clone() } else { root.join(&a.log) })?;
    let until = parse_ts(&a.until)?;
    let deadline = a.minutes.map(|m| now_ms() + m as i64 * 60_000).unwrap_or(i64::MAX).min(until);
    if a.base.to_ascii_uppercase().contains("SPY") {
        bail!("SPY is never recorded here");
    }
    std::fs::create_dir_all(&out)?;
    let stop_flag = out.join("STOP_gx");
    let _ = std::fs::remove_file(&stop_flag);
    let run = now_ms() / 1000;
    let rec = recover(&out, run)?;
    log.line(&format!(
        "gx start run={run} base={} poll={}s snap={}s far={}s focus<={}d trades={}s depth={}s(<={}d,{} lv) flush={}s until={} recovered_hours={rec}",
        a.base, a.poll_s, a.snap_s, a.far_snap_s, a.focus_days, a.trades_s, a.depth_every_s, a.depth_days, a.depth_levels, a.flush_s, a.until
    ));
    let http = Http::new()?;
    let base = a.base.to_ascii_uppercase();
    let mut quotes = Sink::new(&out, quotes_table(), run);
    let mut under = Sink::new(&out, under_table(), run);
    let mut refs = Sink::new(&out, ref_table(), run);
    let mut trades = Sink::new(&out, trades_table(), run);
    let mut depth = Sink::new(&out, depth_table(), run);
    let mut deliv = Sink::new(&out, delivery_table(), run);

    let mut gate = QuoteGate::default();
    let mut dedup = Dedup::new(20_000);
    let mut known: HashSet<String> = HashSet::new();
    let mut expiry_sym: HashMap<i64, String> = HashMap::new(); // one symbol per expiry seen, for its delivery price
    let mut delivered: HashSet<i64> = HashSet::new();
    let mut last_instr = 0i64;
    let (mut last_trades, mut last_depth, mut last_flush, mut last_hb, mut last_deliv) = (0i64, 0i64, now_ms(), now_ms(), 0i64);
    let (mut polls, mut errs, mut trade_new, mut max_gap, mut last_ok) = (0u64, 0u64, 0u64, 0i64, now_ms());
    let mut lat_sum = 0i64;

    // Depth side task: receives a symbol list, fetches each book (~5/s), sends rows back; never blocks the chain poll.
    let (depth_req, mut depth_req_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<String>>();
    let (depth_tx, mut depth_rx) = tokio::sync::mpsc::unbounded_channel::<Result<(i64, Value), String>>();
    let depth_busy = Arc::new(AtomicUsize::new(0));
    {
        let http = http.clone();
        let busy = depth_busy.clone();
        tokio::spawn(async move {
            while let Some(syms) = depth_req_rx.recv().await {
                for s in syms {
                    let r = http.get(&format!("/v5/market/orderbook?category=option&symbol={s}&limit=25")).await;
                    let limited = matches!(&r, Err(e) if format!("{e:#}").contains("10006"));
                    let _ = depth_tx.send(r.map(|(v, _, _)| (now_ms(), v)).map_err(|e| format!("{s}: {e:#}")));
                    busy.fetch_sub(1, Ordering::Relaxed);
                    tokio::time::sleep(Duration::from_millis(if limited { 3000 } else { 200 })).await;
                }
            }
        });
    }
    let mut cool_until = 0i64;

    let mut tick = tokio::time::interval(Duration::from_secs_f64(a.poll_s.max(0.5)));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);
    let opt_path = format!("/v5/market/tickers?category=option&baseCoin={base}");
    loop {
        tokio::select! {
            _ = &mut ctrl_c => { log.line("ctrl-c: stopping"); break; }
            _ = tick.tick() => {}
        }
        let now = now_ms();
        if now >= deadline || stop_flag.exists() {
            log.line("deadline or STOP_gx: stopping");
            break;
        }
        if now < cool_until {
            continue;
        }
        // One chain call + the three hedge legs, concurrently.
        let (o, p1, p2, sp) = tokio::join!(
            http.get(&opt_path),
            http.get("/v5/market/tickers?category=linear&symbol=XAUTUSDT"),
            http.get("/v5/market/tickers?category=linear&symbol=XAUUSDT"),
            http.get("/v5/market/tickers?category=spot&symbol=XAUTUSDT"),
        );
        let recv = now_ms();
        for (cat, r) in [("linear", &p1), ("linear", &p2), ("spot", &sp)] {
            match r {
                Ok((v, srv, lat)) => {
                    for t in list(v) {
                        push_ref(&mut refs, recv, *srv, cat, t, *lat)?;
                    }
                }
                Err(e) => {
                    errs += 1;
                    if errs <= 20 || errs % 100 == 0 {
                        log.line(&format!("ref error: {e:#}"));
                    }
                }
            }
        }
        match o {
            Ok((v, srv, lat)) => {
                polls += 1;
                lat_sum += lat;
                max_gap = max_gap.max(recv - last_ok);
                last_ok = recv;
                let rows = list(&v);
                let mut live = HashSet::with_capacity(rows.len());
                let mut per_exp: HashMap<i64, (f64, f64, i64, i64)> = HashMap::new();
                let mut new_syms = false;
                for t in rows {
                    let sym = st(t, "symbol");
                    let Some((exp, _, _)) = parse_option_symbol(sym) else { continue };
                    live.insert(sym.to_string());
                    if !known.contains(sym) {
                        known.insert(sym.to_string());
                        new_syms = true;
                    }
                    expiry_sym.entry(exp).or_insert_with(|| sym.to_string());
                    let top = Top::of(t);
                    let e = per_exp.entry(exp).or_insert((num(t, "underlyingPrice"), num(t, "indexPrice"), 0, 0));
                    e.2 += 1;
                    e.3 += top.two_sided() as i64;
                    let focus = (exp - recv) as f64 <= a.focus_days * DAY_MS as f64;
                    if let Some(k) = gate.decide(sym, top, recv, focus, a.snap_s * 1000, a.far_snap_s * 1000) {
                        push_quote(&mut quotes, recv, srv, t, &k.to_string())?;
                    }
                }
                let mut exps: Vec<_> = per_exp.into_iter().collect();
                exps.sort_by_key(|x| x.0);
                for (exp, (u, ix, n, two)) in exps {
                    under.push(recv, &[V::I(recv), V::I(srv), V::I(exp), V::F(u), V::F(ix), V::I(n), V::I(two), V::I(lat)])?;
                }
                gate.retain(&live);
                known.retain(|k| live.contains(k));
                if new_syms && recv - last_instr >= 300_000 {
                    last_instr = recv;
                    match http.get(&format!("/v5/market/instruments-info?category=option&baseCoin={base}&limit=1000")).await {
                        Ok((iv, _, _)) => {
                            let dt = to_datetime(recv);
                            let p = out.join("instruments").join(format!("date={}", dt.format("%Y-%m-%d"))).join(format!("instruments_{}.json.gz", stamp(recv)));
                            write_gz_json(&p, &iv)?;
                        }
                        Err(e) => log.line(&format!("instruments error: {e:#}")),
                    }
                }
            }
            Err(e) => {
                errs += 1;
                let msg = format!("{e:#}");
                if msg.contains("10006") {
                    cool_until = now_ms() + 5_000;
                }
                if errs <= 20 || errs % 100 == 0 {
                    log.line(&format!("chain error: {msg}"));
                }
            }
        }
        // Public trades.
        if recv - last_trades >= a.trades_s * 1000 {
            last_trades = recv;
            match http.get(&format!("/v5/market/recent-trade?category=option&baseCoin={base}&limit=1000")).await {
                Ok((v, _, _)) => {
                    let mut fresh: Vec<&Value> = list(&v).iter().filter(|t| dedup.insert(st(t, "execId"))).collect();
                    fresh.sort_by_key(|t| (int(t, "time"), int(t, "seq")));
                    if fresh.len() == list(&v).len() && trade_new > 0 && fresh.len() >= 1000 {
                        log.line("trades: whole page new, a gap is possible (poll faster)");
                    }
                    trade_new += fresh.len() as u64;
                    let now2 = now_ms();
                    for t in fresh {
                        push_trade(&mut trades, now2, t)?;
                    }
                }
                Err(e) => log.line(&format!("trades error: {e:#}")),
            }
        }
        // Order books of the nearest expiries: handed to the side task, results drained here.
        if a.depth_every_s > 0 && recv - last_depth >= a.depth_every_s * 1000 && depth_busy.load(Ordering::Relaxed) == 0 {
            last_depth = recv;
            let mut syms: Vec<String> = gate.last.keys().filter(|s| parse_option_symbol(s).is_some_and(|(e, _, _)| ((e - recv) as f64) <= a.depth_days * DAY_MS as f64 && e > recv)).cloned().collect();
            syms.sort();
            depth_busy.store(syms.len(), Ordering::Relaxed);
            let _ = depth_req.send(syms);
        }
        while let Ok(r) = depth_rx.try_recv() {
            match r {
                Ok((recv_b, v)) => push_depth(&mut depth, recv_b, &v, a.depth_levels)?,
                Err(e) => {
                    errs += 1;
                    if errs <= 20 || errs % 100 == 0 {
                        log.line(&format!("depth error: {e}"));
                    }
                }
            }
        }
        // Settlement prices of expiries that have delivered (retried every 2 min until published).
        if recv - last_deliv >= 120_000 {
            last_deliv = recv;
            let due: Vec<(i64, String)> = expiry_sym.iter().filter(|(e, _)| **e + 60_000 <= recv && !delivered.contains(*e)).map(|(e, s)| (*e, s.clone())).collect();
            for (exp, sym) in due {
                match http.get(&format!("/v5/market/delivery-price?category=option&symbol={sym}")).await {
                    Ok((v, _, _)) => {
                        if let Some(d) = list(&v).first() {
                            deliv.push(recv, &[V::I(recv), V::S(&sym), V::I(exp), V::F(num(d, "deliveryPrice")), V::I(int(d, "deliveryTime"))])?;
                            log.line(&format!("delivery {sym}: {}", st(d, "deliveryPrice")));
                            delivered.insert(exp);
                        } else if recv - exp > 6 * HOUR_MS {
                            log.line(&format!("delivery {sym}: not published after 6 h, giving up"));
                            delivered.insert(exp);
                        }
                    }
                    Err(e) => log.line(&format!("delivery error {sym}: {e:#}")),
                }
            }
            expiry_sym.retain(|e, _| !delivered.contains(e));
            delivered.retain(|e| *e + DAY_MS > recv);
        }
        if recv - last_flush >= a.flush_s * 1000 {
            last_flush = recv;
            for s in [&mut quotes, &mut under, &mut refs, &mut trades, &mut depth, &mut deliv] {
                s.flush()?;
            }
        }
        if recv - last_hb >= 60_000 {
            last_hb = recv;
            log.line(&format!(
                "hb polls={polls} errs={errs} lat_avg={}ms max_gap={}ms live_syms={} rows: quotes={} under={} ref={} trades={} (new {trade_new}) depth={} delivery={}",
                lat_sum / polls.max(1) as i64,
                max_gap,
                gate.last.len(),
                quotes.written + quotes.table.rows as u64,
                under.written + under.table.rows as u64,
                refs.written + refs.table.rows as u64,
                trades.written + trades.table.rows as u64,
                depth.written + depth.table.rows as u64,
                deliv.written + deliv.table.rows as u64,
            ));
            max_gap = 0;
        }
    }
    for s in [&mut quotes, &mut under, &mut refs, &mut trades, &mut depth, &mut deliv] {
        s.roll()?;
    }
    let _ = std::fs::remove_file(&stop_flag);
    log.line(&format!("gx stopped: polls={polls} errs={errs} quotes={} trades={}", quotes.written, trades.written));
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// One-shot snapshot

async fn snapshot(root: &Path, a: SnapArgs) -> anyhow::Result<()> {
    let out = if a.out.is_absolute() { a.out.clone() } else { root.join(&a.out) };
    std::fs::create_dir_all(&out)?;
    let base = a.base.to_ascii_uppercase();
    let http = Http::new()?;
    let t0 = now_ms();
    let tag = stamp(t0);
    let (chain, srv, _) = http.get(&format!("/v5/market/tickers?category=option&baseCoin={base}")).await?;
    let recv = now_ms();
    let (instr, _, _) = http.get(&format!("/v5/market/instruments-info?category=option&baseCoin={base}&limit=1000")).await?;
    let (tr, _, _) = http.get(&format!("/v5/market/recent-trade?category=option&baseCoin={base}&limit=1000")).await?;
    let mut refs_raw = vec![];
    for p in ["/v5/market/tickers?category=linear&symbol=XAUTUSDT", "/v5/market/tickers?category=linear&symbol=XAUUSDT", "/v5/market/tickers?category=spot&symbol=XAUTUSDT"] {
        refs_raw.push(http.get(p).await?);
    }
    let run = recv / 1000;
    let mut q = Sink::new(&out, quotes_table(), run);
    for t in list(&chain) {
        push_quote(&mut q, recv, srv, t, "s")?;
    }
    let mut r = Sink::new(&out, ref_table(), run);
    for ((v, s, lat), cat) in refs_raw.iter().zip(["linear", "linear", "spot"]) {
        for t in list(v) {
            push_ref(&mut r, recv, *s, cat, t, *lat)?;
        }
    }
    let mut trd = Sink::new(&out, trades_table(), run);
    let mut ts: Vec<&Value> = list(&tr).iter().collect();
    ts.sort_by_key(|t| (int(t, "time"), int(t, "seq")));
    for t in ts {
        push_trade(&mut trd, recv, t)?;
    }
    let mut dep = Sink::new(&out, depth_table(), run);
    let mut books = vec![];
    let mut syms: Vec<&str> = list(&chain).iter().map(|t| st(t, "symbol")).filter(|s| parse_option_symbol(s).is_some_and(|(e, _, _)| e > recv && ((e - recv) as f64) <= a.depth_days * DAY_MS as f64)).collect();
    syms.sort();
    for s in &syms {
        let (v, _, _) = http.get(&format!("/v5/market/orderbook?category=option&symbol={s}&limit=25")).await?;
        push_depth(&mut dep, now_ms(), &v, 25)?;
        books.push(v);
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    // Single files per table: <out>/<table>_<tag>.parquet (the snapshot is not partitioned by hour).
    for (s, name) in [(&mut q, "chain"), (&mut r, "ref"), (&mut trd, "trades"), (&mut dep, "depth")] {
        let b = s.table.take_batch()?;
        write_parquet(&out.join(format!("{name}_{tag}.parquet")), &[b])?;
    }
    write_gz_json(&out.join(format!("raw_{tag}.json.gz")), &serde_json::json!({"chain": chain, "srv_ts": srv, "recv_ts": recv, "instruments": instr, "trades": tr, "books": books}))?;
    println!("gx snapshot {tag}: {} tickers, {} trades, {} order books -> {}", list(&chain).len(), list(&tr).len(), syms.len(), out.display());
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_option_symbols() {
        let (e, k, cp) = parse_option_symbol("XAUT-6DEC26-3730-C-USDT").unwrap();
        assert_eq!(e, parse_ts("2026-12-06T08:00:00Z").unwrap());
        assert_eq!(k, 3730.0);
        assert_eq!(cp, "C");
        let (e, k, cp) = parse_option_symbol("XAUT-29JAN27-4800-P-USDT").unwrap();
        assert_eq!(e, parse_ts("2027-01-29T08:00:00Z").unwrap());
        assert_eq!((k, cp), (4800.0, "P"));
        assert!(parse_option_symbol("XAUTUSDT").is_none());
        assert!(parse_option_symbol("XAUT-6XYZ26-3730-C-USDT").is_none());
        assert!(parse_option_symbol("XAUT-6DEC26-3730-X-USDT").is_none());
    }

    #[test]
    fn numbers_from_strings() {
        let v = serde_json::json!({"a": "1.5", "b": "", "c": 2, "t": "1796473203018"});
        assert_eq!(num(&v, "a"), 1.5);
        assert!(num(&v, "b").is_nan());
        assert!(num(&v, "missing").is_nan());
        assert_eq!(num(&v, "c"), 2.0);
        assert_eq!(int(&v, "t"), 1_796_473_203_018);
    }

    #[test]
    fn gate_writes_changes_and_scheduled_rows() {
        let mut g = QuoteGate::default();
        let t1 = Top { bid: 1.0, bid_sz: 2.0, ask: 1.5, ask_sz: 2.0 };
        let t2 = Top { bid: 1.1, ..t1 };
        assert_eq!(g.decide("A", t1, 0, true, 30_000, 120_000), Some('n'));
        assert_eq!(g.decide("A", t1, 2_000, true, 30_000, 120_000), None);
        assert_eq!(g.decide("A", t2, 4_000, true, 30_000, 120_000), Some('c'));
        assert_eq!(g.decide("A", t2, 6_000, true, 30_000, 120_000), None);
        assert_eq!(g.decide("A", t2, 30_000, true, 30_000, 120_000), Some('s'));
        // Far expiries: no change rows, only the slow schedule.
        assert_eq!(g.decide("F", t1, 0, false, 30_000, 120_000), Some('n'));
        assert_eq!(g.decide("F", t2, 2_000, false, 30_000, 120_000), None);
        assert_eq!(g.decide("F", t2, 120_000, false, 30_000, 120_000), Some('s'));
        // NaN sizes compare equal (no spurious change rows).
        let tn = Top { bid_sz: f64::NAN, ..t1 };
        assert_eq!(g.decide("N", tn, 0, true, 30_000, 120_000), Some('n'));
        assert_eq!(g.decide("N", tn, 2_000, true, 30_000, 120_000), None);
        g.retain(&HashSet::from(["A".to_string()]));
        assert_eq!(g.last.len(), 1);
    }

    #[test]
    fn dedup_is_bounded() {
        let mut d = Dedup::new(2);
        assert!(d.insert("a"));
        assert!(!d.insert("a"));
        assert!(d.insert("b"));
        assert!(d.insert("c")); // evicts a
        assert!(d.insert("a"));
        assert!(!d.insert("c"));
    }

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gx_test_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn count_rows(p: &Path) -> usize {
        ParquetRecordBatchReaderBuilder::try_new(File::open(p).unwrap()).unwrap().build().unwrap().map(|b| b.unwrap().num_rows()).sum()
    }

    #[test]
    fn sink_rolls_hours_and_merges_parts() {
        let out = tmpdir("sink");
        let mut s = Sink::new(&out, delivery_table(), 42);
        let h0 = parse_ts("2026-12-05T23:00:00Z").unwrap();
        s.push(h0 + 1, &[V::I(h0 + 1), V::S("X"), V::I(0), V::F(1.0), V::I(0)]).unwrap();
        s.flush().unwrap();
        s.push(h0 + 2, &[V::I(h0 + 2), V::S("Y"), V::I(0), V::F(2.0), V::I(0)]).unwrap();
        // next hour (and next day) -> rolls: two parts merged into one file
        s.push(h0 + HOUR_MS, &[V::I(h0 + HOUR_MS), V::S("Z"), V::I(0), V::F(3.0), V::I(0)]).unwrap();
        let d0 = out.join("delivery").join("date=2026-12-05");
        assert_eq!(count_rows(&d0.join("23_42.parquet")), 2);
        assert!(list_parts(&d0, "23_42").unwrap().is_empty());
        s.roll().unwrap();
        assert_eq!(count_rows(&out.join("delivery").join("date=2026-12-06").join("00_42.parquet")), 1);
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn recover_merges_dead_runs_only() {
        let out = tmpdir("recover");
        let h0 = parse_ts("2026-12-05T10:00:00Z").unwrap();
        for run in [7, 8] {
            let mut s = Sink::new(&out, delivery_table(), run);
            for i in 0..3 {
                s.push(h0 + i, &[V::I(h0 + i), V::S("X"), V::I(0), V::F(1.0), V::I(0)]).unwrap();
                s.flush().unwrap();
            }
        }
        let d = out.join("delivery").join("date=2026-12-05");
        assert_eq!(recover(&out, 8).unwrap(), 1);
        assert_eq!(count_rows(&d.join("10_7.parquet")), 3);
        assert_eq!(list_parts(&d, "10_8").unwrap().len(), 3); // the live run's parts are untouched
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn quote_and_depth_rows() {
        let out = tmpdir("rows");
        let mut q = Sink::new(&out, quotes_table(), 1);
        let t = serde_json::json!({"symbol": "XAUT-6DEC26-3730-C-USDT", "bid1Price": "35.3", "bid1Size": "1", "ask1Price": "0", "ask1Size": "0",
            "markPrice": "25.06", "markIv": "0.1416", "underlyingPrice": "3752.5", "indexPrice": "3752.0", "delta": "0.4"});
        push_quote(&mut q, 1_000, 999, &t, "n").unwrap();
        push_quote(&mut q, 3_000, 2_999, &t, "c").unwrap();
        assert_eq!(q.table.rows, 2);
        let mut d = Sink::new(&out, depth_table(), 1);
        let b = serde_json::json!({"s": "XAUT-6DEC26-3730-C-USDT", "ts": 5, "b": [["35.3", "1"], ["35.0", "2"]], "a": [["36", "0.5"]]});
        push_depth(&mut d, 1_000, &b, 1).unwrap();
        assert_eq!(d.table.rows, 2); // one level per side
        let batch = q.table.take_batch().unwrap();
        assert_eq!(batch.num_columns(), 26);
        let col = |n: &str| batch.column_by_name(n).unwrap().as_any().downcast_ref::<Float64Array>().unwrap().clone();
        assert_eq!(col("mark").value(0), 25.06); // full row keeps the mark
        assert!(col("mark").value(1).is_nan()); // change row: slow fields are NaN
        assert_eq!(col("bid").value(1), 35.3);
        assert!(col("delta").value(1).is_nan());
        assert_eq!(col("delta").value(0), 0.4);
        let _ = std::fs::remove_dir_all(&out);
    }
}
