//! Hourly Parquet files under `<root>/<dataset>/YYYY-MM-DD/<CUR>_<HH>.parquet` (zstd).
//!
//! Rows are buffered per (currency, UTC hour). Every flush rewrites the whole hour file from memory
//! (temp file + rename, so a reader never sees a half-written file); an hour that ended more than
//! `grace` ago is written one last time and dropped from memory. On first touch of an hour whose
//! file already exists (a restart inside the hour, or a late trade backfill) the file is read back
//! first, so a restart never truncates it. If its schema differs (a recorder upgrade) the old file is
//! renamed to `<CUR>_<HH>.pre<ms>.parquet` and kept; readers union by column name.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array, StringArray, TimestampMillisecondArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;
use at_core::time::{DAY, HOUR, Ms, to_datetime};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::parse::TradeRow;

pub const DATASETS: [&str; 3] = ["trades", "tob", "fwd"];

/// One dataset's rows: schema, columnar conversion and the timestamp that picks the hour file.
pub trait Rows: Sized {
    const DATASET: &'static str;
    fn schema() -> SchemaRef;
    fn batch(rows: &[Self]) -> anyhow::Result<RecordBatch>;
    fn hour_key_ts(&self) -> Ms;
}

fn ts_field(name: &str, nullable: bool) -> Field {
    Field::new(name, DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())), nullable)
}
fn ts_arr(v: Vec<Option<Ms>>) -> ArrayRef {
    Arc::new(TimestampMillisecondArray::from(v).with_timezone("UTC"))
}
fn f64_arr(v: Vec<Option<f64>>) -> ArrayRef {
    Arc::new(Float64Array::from(v))
}
fn str_arr(v: Vec<Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from(v))
}
fn i32_arr(v: Vec<Option<i32>>) -> ArrayRef {
    Arc::new(Int32Array::from(v))
}
fn i64_arr(v: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(Int64Array::from(v))
}

impl Rows for TradeRow {
    const DATASET: &'static str = "trades";
    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            ts_field("event_ts", false),
            ts_field("recv_ts", false),
            Field::new("instrument", DataType::Utf8, false),
            Field::new("trade_id", DataType::Utf8, false),
            Field::new("trade_seq", DataType::Int64, true),
            Field::new("direction", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
            Field::new("amount", DataType::Float64, false),
            Field::new("contracts", DataType::Float64, true),
            Field::new("iv", DataType::Float64, true),
            Field::new("mark_price", DataType::Float64, true),
            Field::new("index_price", DataType::Float64, true),
            Field::new("tick_direction", DataType::Int32, true),
            Field::new("liquidation", DataType::Utf8, true),
            Field::new("block_trade_id", DataType::Utf8, true),
            Field::new("block_trade_leg_count", DataType::Int32, true),
            Field::new("block_rfq_id", DataType::Int64, true),
            Field::new("combo_id", DataType::Utf8, true),
            Field::new("combo_trade_id", DataType::Utf8, true),
            Field::new("source", DataType::Utf8, false),
        ]))
    }
    fn batch(r: &[Self]) -> anyhow::Result<RecordBatch> {
        let cols: Vec<ArrayRef> = vec![
            ts_arr(r.iter().map(|x| Some(x.event_ts)).collect()),
            ts_arr(r.iter().map(|x| Some(x.recv_ts)).collect()),
            str_arr(r.iter().map(|x| Some(x.instrument.clone())).collect()),
            str_arr(r.iter().map(|x| Some(x.trade_id.clone())).collect()),
            i64_arr(r.iter().map(|x| x.trade_seq).collect()),
            str_arr(r.iter().map(|x| Some(x.direction.clone())).collect()),
            f64_arr(r.iter().map(|x| Some(x.price)).collect()),
            f64_arr(r.iter().map(|x| Some(x.amount)).collect()),
            f64_arr(r.iter().map(|x| x.contracts).collect()),
            f64_arr(r.iter().map(|x| x.iv).collect()),
            f64_arr(r.iter().map(|x| x.mark_price).collect()),
            f64_arr(r.iter().map(|x| x.index_price).collect()),
            i32_arr(r.iter().map(|x| x.tick_direction).collect()),
            str_arr(r.iter().map(|x| x.liquidation.clone()).collect()),
            str_arr(r.iter().map(|x| x.block_trade_id.clone()).collect()),
            i32_arr(r.iter().map(|x| x.block_trade_leg_count).collect()),
            i64_arr(r.iter().map(|x| x.block_rfq_id).collect()),
            str_arr(r.iter().map(|x| x.combo_id.clone()).collect()),
            str_arr(r.iter().map(|x| x.combo_trade_id.clone()).collect()),
            str_arr(r.iter().map(|x| Some(x.source.to_string())).collect()),
        ];
        Ok(RecordBatch::try_new(Self::schema(), cols)?)
    }
    fn hour_key_ts(&self) -> Ms {
        self.event_ts
    }
}

/// One instrument at one minute boundary. Every component was received (local clock) at or before `snap_ts`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TobRow {
    pub snap_ts: Ms,
    pub instrument: String,
    pub expiry_ts: Ms,
    pub strike: f64,
    pub option_type: &'static str,
    pub bid_price: Option<f64>,
    pub bid_amount: Option<f64>,
    pub ask_price: Option<f64>,
    pub ask_amount: Option<f64>,
    pub quote_ts: Option<Ms>,
    pub quote_recv_ts: Option<Ms>,
    /// quote.{instrument} messages since the previous snapshot (activity / requote rate).
    pub quote_updates: i32,
    pub mark_price: Option<f64>,
    pub mark_iv: Option<f64>,
    pub mark_ts: Option<Ms>,
    pub mark_recv_ts: Option<Ms>,
    pub underlying_price: Option<f64>,
    pub underlying_index: Option<String>,
    pub open_interest: Option<f64>,
    pub volume_24h: Option<f64>,
    pub interest_rate: Option<f64>,
    pub summary_ts: Option<Ms>,
    pub summary_recv_ts: Option<Ms>,
    pub index_price: Option<f64>,
    pub index_ts: Option<Ms>,
}

impl Rows for TobRow {
    const DATASET: &'static str = "tob";
    fn schema() -> SchemaRef {
        let f = |n: &str| Field::new(n, DataType::Float64, true);
        Arc::new(Schema::new(vec![
            ts_field("snap_ts", false),
            Field::new("instrument", DataType::Utf8, false),
            ts_field("expiry_ts", false),
            Field::new("strike", DataType::Float64, false),
            Field::new("option_type", DataType::Utf8, false),
            f("bid_price"),
            f("bid_amount"),
            f("ask_price"),
            f("ask_amount"),
            ts_field("quote_ts", true),
            ts_field("quote_recv_ts", true),
            Field::new("quote_updates", DataType::Int32, false),
            f("mark_price"),
            f("mark_iv"),
            ts_field("mark_ts", true),
            ts_field("mark_recv_ts", true),
            f("underlying_price"),
            Field::new("underlying_index", DataType::Utf8, true),
            f("open_interest"),
            f("volume_24h"),
            f("interest_rate"),
            ts_field("summary_ts", true),
            ts_field("summary_recv_ts", true),
            f("index_price"),
            ts_field("index_ts", true),
        ]))
    }
    fn batch(r: &[Self]) -> anyhow::Result<RecordBatch> {
        let cols: Vec<ArrayRef> = vec![
            ts_arr(r.iter().map(|x| Some(x.snap_ts)).collect()),
            str_arr(r.iter().map(|x| Some(x.instrument.clone())).collect()),
            ts_arr(r.iter().map(|x| Some(x.expiry_ts)).collect()),
            f64_arr(r.iter().map(|x| Some(x.strike)).collect()),
            str_arr(r.iter().map(|x| Some(x.option_type.to_string())).collect()),
            f64_arr(r.iter().map(|x| x.bid_price).collect()),
            f64_arr(r.iter().map(|x| x.bid_amount).collect()),
            f64_arr(r.iter().map(|x| x.ask_price).collect()),
            f64_arr(r.iter().map(|x| x.ask_amount).collect()),
            ts_arr(r.iter().map(|x| x.quote_ts).collect()),
            ts_arr(r.iter().map(|x| x.quote_recv_ts).collect()),
            i32_arr(r.iter().map(|x| Some(x.quote_updates)).collect()),
            f64_arr(r.iter().map(|x| x.mark_price).collect()),
            f64_arr(r.iter().map(|x| x.mark_iv).collect()),
            ts_arr(r.iter().map(|x| x.mark_ts).collect()),
            ts_arr(r.iter().map(|x| x.mark_recv_ts).collect()),
            f64_arr(r.iter().map(|x| x.underlying_price).collect()),
            str_arr(r.iter().map(|x| x.underlying_index.clone()).collect()),
            f64_arr(r.iter().map(|x| x.open_interest).collect()),
            f64_arr(r.iter().map(|x| x.volume_24h).collect()),
            f64_arr(r.iter().map(|x| x.interest_rate).collect()),
            ts_arr(r.iter().map(|x| x.summary_ts).collect()),
            ts_arr(r.iter().map(|x| x.summary_recv_ts).collect()),
            f64_arr(r.iter().map(|x| x.index_price).collect()),
            ts_arr(r.iter().map(|x| x.index_ts).collect()),
        ];
        Ok(RecordBatch::try_new(Self::schema(), cols)?)
    }
    fn hour_key_ts(&self) -> Ms {
        self.snap_ts
    }
}

/// Per-expiry forward at one minute boundary: the underlying Deribit prices that expiry's options off
/// (`underlying_index` = a future such as `BTC-26MAR27`, or `SYN.<expiry>` for a synthetic forward).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FwdRow {
    pub snap_ts: Ms,
    pub expiry_ts: Ms,
    pub underlying_index: Option<String>,
    /// Median underlying_price over the expiry's instruments in the latest book summary.
    pub underlying_price: Option<f64>,
    pub estimated_delivery_price: Option<f64>,
    pub index_price: Option<f64>,
    pub summary_recv_ts: Option<Ms>,
    pub n_instruments: i32,
    /// Instruments with both a bid and an ask at the snapshot.
    pub n_two_sided: i32,
    pub open_interest: Option<f64>,
    /// Latest estimate of exchange clock minus local clock (ms), from `usOut` of heartbeat replies: biased low by the
    /// one-way latency. Positive = the local clock is behind Deribit.
    pub clock_offset_ms: Option<f64>,
}

impl Rows for FwdRow {
    const DATASET: &'static str = "fwd";
    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            ts_field("snap_ts", false),
            ts_field("expiry_ts", false),
            Field::new("underlying_index", DataType::Utf8, true),
            Field::new("underlying_price", DataType::Float64, true),
            Field::new("estimated_delivery_price", DataType::Float64, true),
            Field::new("index_price", DataType::Float64, true),
            ts_field("summary_recv_ts", true),
            Field::new("n_instruments", DataType::Int32, false),
            Field::new("n_two_sided", DataType::Int32, false),
            Field::new("open_interest", DataType::Float64, true),
            Field::new("clock_offset_ms", DataType::Float64, true),
        ]))
    }
    fn batch(r: &[Self]) -> anyhow::Result<RecordBatch> {
        let cols: Vec<ArrayRef> = vec![
            ts_arr(r.iter().map(|x| Some(x.snap_ts)).collect()),
            ts_arr(r.iter().map(|x| Some(x.expiry_ts)).collect()),
            str_arr(r.iter().map(|x| x.underlying_index.clone()).collect()),
            f64_arr(r.iter().map(|x| x.underlying_price).collect()),
            f64_arr(r.iter().map(|x| x.estimated_delivery_price).collect()),
            f64_arr(r.iter().map(|x| x.index_price).collect()),
            ts_arr(r.iter().map(|x| x.summary_recv_ts).collect()),
            i32_arr(r.iter().map(|x| Some(x.n_instruments)).collect()),
            i32_arr(r.iter().map(|x| Some(x.n_two_sided)).collect()),
            f64_arr(r.iter().map(|x| x.open_interest).collect()),
            f64_arr(r.iter().map(|x| x.clock_offset_ms).collect()),
        ];
        Ok(RecordBatch::try_new(Self::schema(), cols)?)
    }
    fn hour_key_ts(&self) -> Ms {
        self.snap_ts
    }
}

pub fn hour_floor(ts: Ms) -> Ms {
    ts.div_euclid(HOUR) * HOUR
}

/// `<root>/<dataset>/YYYY-MM-DD/<CUR>_<HH>.parquet`
pub fn hour_path(root: &Path, dataset: &str, cur: &str, hour_ts: Ms) -> PathBuf {
    let dt = to_datetime(hour_ts);
    root.join(dataset).join(dt.format("%Y-%m-%d").to_string()).join(format!("{cur}_{}.parquet", dt.format("%H")))
}

fn same_schema(a: &Schema, b: &Schema) -> bool {
    a.fields().len() == b.fields().len()
        && a.fields().iter().zip(b.fields()).all(|(x, y)| x.name() == y.name() && x.data_type() == y.data_type() && x.is_nullable() == y.is_nullable())
}

/// Write `batches` to `path` atomically: `<path>.tmp` then rename (retried: on Windows a reader holding the file blocks the replace).
pub fn write_atomic(path: &Path, schema: SchemaRef, batches: &[RecordBatch]) -> anyhow::Result<u64> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    let tmp = path.with_extension("parquet.tmp");
    {
        let props = WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::try_new(6)?)).set_max_row_group_size(256 * 1024).build();
        let f = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let mut w = ArrowWriter::try_new(f, schema, Some(props))?;
        for b in batches {
            w.write(b)?;
        }
        w.close()?;
    }
    let size = std::fs::metadata(&tmp)?.len();
    let mut last = None;
    for attempt in 0..5 {
        match std::fs::rename(&tmp, path) {
            Ok(()) => return Ok(size),
            Err(e) => {
                last = Some(e);
                std::thread::sleep(std::time::Duration::from_millis(100 * (attempt + 1)));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(anyhow::anyhow!("rename {} -> {}: {:?}", tmp.display(), path.display(), last))
}

/// Read an hour file back. A schema mismatch moves the old file aside (kept, never deleted) and returns nothing.
pub fn load_existing(path: &Path, schema: &Schema, now: Ms) -> anyhow::Result<Vec<RecordBatch>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(f)?;
    if !same_schema(builder.schema(), schema) {
        drop(builder);
        let aside = path.with_extension(format!("pre{now}.parquet"));
        std::fs::rename(path, &aside)?;
        tracing::warn!(old = %path.display(), aside = %aside.display(), "hour file schema differs: moved aside");
        return Ok(Vec::new());
    }
    let reader = builder.build()?;
    let mut out = Vec::new();
    for b in reader {
        // Re-wrap with our schema object (identical fields) so later writes see one schema.
        let b = b?;
        out.push(RecordBatch::try_new(Arc::new(schema.clone()), b.columns().to_vec())?);
    }
    Ok(out)
}

struct HourBuf<R> {
    done: Vec<RecordBatch>,
    done_rows: usize,
    pending: Vec<R>,
}

#[derive(Debug, Default, Clone)]
pub struct FlushReport {
    pub files: usize,
    pub rows: usize,
    pub bytes: u64,
    pub evicted: usize,
    pub dropped_rows: usize,
    pub errors: usize,
}

/// Buffers and writes one dataset.
pub struct HourStore<R: Rows> {
    root: PathBuf,
    bufs: BTreeMap<(String, Ms), HourBuf<R>>,
}

impl<R: Rows> HourStore<R> {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), bufs: BTreeMap::new() }
    }

    fn buf(&mut self, cur: &str, hour: Ms, now: Ms) -> &mut HourBuf<R> {
        let root = self.root.clone();
        self.bufs.entry((cur.to_string(), hour)).or_insert_with(|| {
            let path = hour_path(&root, R::DATASET, cur, hour);
            let done = load_existing(&path, &R::schema(), now).unwrap_or_else(|e| {
                // Unreadable (e.g. truncated by a crash before the atomic-rename era): keep it aside, start fresh.
                let aside = path.with_extension(format!("bad{now}.parquet"));
                let _ = std::fs::rename(&path, &aside);
                tracing::error!(path = %path.display(), error = %e, "unreadable hour file moved aside");
                Vec::new()
            });
            let done_rows = done.iter().map(|b| b.num_rows()).sum();
            HourBuf { done, done_rows, pending: Vec::new() }
        })
    }

    pub fn push(&mut self, cur: &str, row: R, now: Ms) {
        let hour = hour_floor(row.hour_key_ts());
        self.buf(cur, hour, now).pending.push(row);
    }

    /// Already-written batches of one hour (loading the file if needed). Used to seed trade dedup after a restart.
    pub fn loaded(&mut self, cur: &str, hour: Ms, now: Ms) -> &[RecordBatch] {
        &self.buf(cur, hour, now).done
    }

    pub fn pending_rows(&self) -> usize {
        self.bufs.values().map(|b| b.pending.len()).sum()
    }

    pub fn hours_in_memory(&self) -> usize {
        self.bufs.len()
    }

    /// Write every hour with pending rows (or drop them when `write_enabled` is false: disk guard),
    /// then evict hours that ended more than `grace_ms` before `now`.
    pub fn flush(&mut self, now: Ms, write_enabled: bool, grace_ms: Ms) -> FlushReport {
        let mut rep = FlushReport::default();
        let root = self.root.clone();
        for ((cur, hour), b) in self.bufs.iter_mut() {
            if b.pending.is_empty() {
                continue;
            }
            if !write_enabled {
                rep.dropped_rows += b.pending.len();
                b.pending.clear();
                continue;
            }
            let batch = match R::batch(&b.pending) {
                Ok(x) => x,
                Err(e) => {
                    tracing::error!(error = %e, "building batch");
                    rep.errors += 1;
                    continue;
                }
            };
            let mut all = b.done.clone();
            all.push(batch.clone());
            let path = hour_path(&root, R::DATASET, cur, *hour);
            match write_atomic(&path, R::schema(), &all) {
                Ok(sz) => {
                    rep.files += 1;
                    rep.rows += b.pending.len();
                    rep.bytes += sz;
                    b.done_rows += b.pending.len();
                    b.done.push(batch);
                    b.pending.clear();
                }
                Err(e) => {
                    // Keep the rows pending; the next flush retries.
                    tracing::error!(path = %path.display(), error = %e, "hour file write failed");
                    rep.errors += 1;
                }
            }
        }
        let before = self.bufs.len();
        self.bufs.retain(|(_, hour), b| !(b.pending.is_empty() && hour + HOUR + grace_ms <= now));
        rep.evicted = before - self.bufs.len();
        rep
    }
}

/// Delete date directories older than `keep_days` (by directory name) under `<root>/<dataset>/` only:
/// only `.parquet` / `.tmp` files inside them, then the directory if it is empty. Returns files deleted.
pub fn prune(root: &Path, keep_days: i64, now: Ms) -> usize {
    let cutoff = to_datetime(now - keep_days * DAY).date_naive();
    let mut n = 0;
    for ds in DATASETS {
        let Ok(rd) = std::fs::read_dir(root.join(ds)) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Ok(d) = chrono::NaiveDate::parse_from_str(&name, "%Y-%m-%d") else { continue };
            if d >= cutoff || !e.path().is_dir() {
                continue;
            }
            if let Ok(files) = std::fs::read_dir(e.path()) {
                for f in files.flatten() {
                    let p = f.path();
                    let ext = p.extension().and_then(|x| x.to_str()).unwrap_or_default();
                    if p.is_file() && (ext == "parquet" || ext == "tmp") && std::fs::remove_file(&p).is_ok() {
                        n += 1;
                    }
                }
            }
            let _ = std::fs::remove_dir(e.path()); // only succeeds when empty
        }
    }
    n
}

/// Bytes per date directory, summed over the datasets: (date, bytes), sorted by date.
pub fn bytes_by_day(root: &Path) -> Vec<(String, u64)> {
    let mut m: BTreeMap<String, u64> = BTreeMap::new();
    for ds in DATASETS {
        let Ok(rd) = std::fs::read_dir(root.join(ds)) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if chrono::NaiveDate::parse_from_str(&name, "%Y-%m-%d").is_err() {
                continue;
            }
            let sz: u64 = std::fs::read_dir(e.path()).into_iter().flatten().flatten().filter_map(|f| f.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum();
            *m.entry(name).or_default() += sz;
        }
    }
    m.into_iter().collect()
}

/// Start of the earliest hour file of `date` (YYYY-MM-DD) in any dataset: when that day's recording began.
pub fn first_hour_of_day(root: &Path, date: &str) -> Option<Ms> {
    let day = chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").ok()?.and_hms_opt(0, 0, 0)?.and_utc().timestamp_millis();
    DATASETS
        .iter()
        .filter_map(|ds| std::fs::read_dir(root.join(ds).join(date)).ok())
        .flat_map(|rd| rd.flatten())
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            let hh: i64 = n.strip_suffix(".parquet")?.rsplit_once('_')?.1.get(..2)?.parse().ok()?;
            (0..24).contains(&hh).then_some(day + hh * HOUR)
        })
        .min()
}

/// Free bytes on the volume holding `path` (None if unknown: the guard then lets writes through).
#[cfg(windows)]
pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let p = if path.exists() { path.to_path_buf() } else { std::env::current_dir().ok()? };
    let wide: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut avail: u64 = 0;
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; the out-pointers are valid u64s or null.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, std::ptr::null_mut(), std::ptr::null_mut()) };
    if ok != 0 { Some(avail) } else { None }
}

#[cfg(not(windows))]
pub fn free_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use at_core::time::parse_ts;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("at-deribit-{tag}-{}-{}", std::process::id(), at_core::time::now_ms()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn trade(ts: Ms, id: &str) -> TradeRow {
        TradeRow {
            event_ts: ts,
            recv_ts: ts + 50,
            instrument: "BTC-26MAR27-48000-P".into(),
            trade_id: id.into(),
            trade_seq: Some(1),
            direction: "buy".into(),
            price: 0.1,
            amount: 1.0,
            contracts: Some(1.0),
            iv: Some(55.0),
            mark_price: None,
            index_price: Some(49000.0),
            tick_direction: Some(0),
            liquidation: None,
            block_trade_id: None,
            block_trade_leg_count: None,
            block_rfq_id: None,
            combo_id: None,
            combo_trade_id: None,
            source: "ws",
        }
    }

    fn rows_in(path: &Path) -> usize {
        let f = File::open(path).unwrap();
        ParquetRecordBatchReaderBuilder::try_new(f).unwrap().build().unwrap().map(|b| b.unwrap().num_rows()).sum()
    }

    #[test]
    fn paths_and_hours() {
        let t = parse_ts("2026-12-25T13:47:12Z").unwrap();
        assert_eq!(hour_floor(t), parse_ts("2026-12-25T13:00:00Z").unwrap());
        let p = hour_path(Path::new("root"), "tob", "ETH", hour_floor(t));
        assert_eq!(p, Path::new("root").join("tob").join("2026-12-25").join("ETH_13.parquet"));
    }

    #[test]
    fn rotation_flush_reload_evict() {
        let root = tmpdir("rot");
        let h13 = parse_ts("2026-12-25T13:00:00Z").unwrap();
        let mut st: HourStore<TradeRow> = HourStore::new(&root);
        st.push("BTC", trade(h13 + 10, "1"), h13 + 20);
        st.push("BTC", trade(h13 + 3_599_999, "2"), h13 + 20);
        st.push("BTC", trade(h13 + HOUR, "3"), h13 + 20); // next hour -> next file
        st.push("ETH", trade(h13 + 5, "4"), h13 + 20);
        let r = st.flush(h13 + HOUR + 1000, true, 5 * 60_000);
        assert_eq!((r.files, r.rows, r.evicted), (3, 4, 0));
        let p13 = hour_path(&root, "trades", "BTC", h13);
        assert_eq!(rows_in(&p13), 2);
        assert_eq!(rows_in(&hour_path(&root, "trades", "BTC", h13 + HOUR)), 1);
        assert!(!p13.with_extension("parquet.tmp").exists(), "no temp left behind");

        // a restart inside hour 13: the new store reads the file back before appending
        let mut st2: HourStore<TradeRow> = HourStore::new(&root);
        assert_eq!(st2.loaded("BTC", h13, h13 + 30).iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        st2.push("BTC", trade(h13 + 500, "5"), h13 + 30);
        st2.flush(h13 + 40, true, 5 * 60_000);
        assert_eq!(rows_in(&p13), 3, "restart appends, never truncates");

        // after hour end + grace, the hour is evicted from memory
        let r = st2.flush(h13 + HOUR + 6 * 60_000, true, 5 * 60_000);
        assert_eq!(r.evicted, 1);
        assert_eq!(st2.hours_in_memory(), 0);

        // disk guard: rows dropped, nothing written
        st2.push("BTC", trade(h13 + 600, "6"), h13 + 50);
        let r = st2.flush(h13 + 60, false, 5 * 60_000);
        assert_eq!((r.files, r.dropped_rows), (0, 1));
        assert_eq!(rows_in(&p13), 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn schema_mismatch_moves_file_aside() {
        let root = tmpdir("schema");
        let h = parse_ts("2026-12-25T10:00:00Z").unwrap();
        let p = hour_path(&root, "trades", "BTC", h);
        // write a fwd-shaped file where a trades file belongs
        write_atomic(&p, FwdRow::schema(), &[FwdRow::batch(&[FwdRow { snap_ts: h, expiry_ts: h, ..Default::default() }]).unwrap()]).unwrap();
        let mut st: HourStore<TradeRow> = HourStore::new(&root);
        st.push("BTC", trade(h + 1, "1"), h + 2);
        st.flush(h + 3, true, 0);
        assert_eq!(rows_in(&p), 1);
        let aside: Vec<_> = std::fs::read_dir(p.parent().unwrap()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().contains(".pre")).collect();
        assert_eq!(aside.len(), 1, "old file kept aside");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tob_and_fwd_batches() {
        let r = TobRow { snap_ts: 60_000, instrument: "ETH-1JAN27-1700-C".into(), expiry_ts: 1, strike: 1700.0, option_type: "C", bid_price: Some(0.0085), ..Default::default() };
        let b = TobRow::batch(&[r.clone(), r]).unwrap();
        assert_eq!((b.num_rows(), b.num_columns()), (2, TobRow::schema().fields().len()));
        let f = FwdRow::batch(&[FwdRow { snap_ts: 1, expiry_ts: 2, n_instruments: 3, ..Default::default() }]).unwrap();
        assert_eq!(f.num_rows(), 1);
    }

    #[test]
    fn prune_only_old_date_dirs() {
        let root = tmpdir("prune");
        let now = parse_ts("2026-12-25T12:00:00Z").unwrap();
        let old = root.join("tob").join("2026-10-20");
        let keep = root.join("tob").join("2026-11-30");
        let other = root.join("tob").join("notes");
        for d in [&old, &keep, &other] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(old.join("BTC_00.parquet"), b"x").unwrap();
        std::fs::write(old.join("README.txt"), b"keep me").unwrap();
        std::fs::write(keep.join("BTC_00.parquet"), b"x").unwrap();
        std::fs::write(other.join("BTC_00.parquet"), b"x").unwrap();
        std::fs::write(root.join("gaps.jsonl"), b"{}").unwrap();
        assert_eq!(prune(&root, 60, now), 1);
        assert!(!old.join("BTC_00.parquet").exists());
        assert!(old.join("README.txt").exists(), "non-data files are never deleted (so the dir stays)");
        assert!(keep.join("BTC_00.parquet").exists());
        assert!(other.join("BTC_00.parquet").exists());
        assert!(root.join("gaps.jsonl").exists());
        assert_eq!(first_hour_of_day(&root, "2026-11-30"), Some(parse_ts("2026-11-30T00:00:00Z").unwrap()));
        std::fs::write(keep.join("ETH_07.pre123.parquet"), b"x").unwrap();
        std::fs::create_dir_all(root.join("trades").join("2026-11-30")).unwrap();
        std::fs::write(root.join("trades").join("2026-11-30").join("BTC_05.parquet"), b"x").unwrap();
        std::fs::remove_file(keep.join("BTC_00.parquet")).unwrap();
        assert_eq!(first_hour_of_day(&root, "2026-11-30"), Some(parse_ts("2026-11-30T05:00:00Z").unwrap()));
        assert_eq!(first_hour_of_day(&root, "2026-01-01"), None);
        assert_eq!(bytes_by_day(&root).iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["2026-10-20", "2026-11-30"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn free_disk_is_known_on_windows() {
        if cfg!(windows) {
            assert!(free_disk_bytes(Path::new(".")).unwrap() > 0);
        }
    }
}
