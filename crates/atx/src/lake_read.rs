//! Read-only access to the Parquet lake for the paper/replay executor: bars and instrument rules.
//! Revisions are rows with a later `known_ts`; the latest known version of each key wins, and only
//! rows with `known_ts <= as_of` are used (point in time).
//!
//! Rows of one key are ordered exactly as in Python (`src/ai_trader/storage/pit_order.py`, LAKE-TIEBREAK 2026-12-28):
//! `known_ts` DESC, then the table's completeness keys DESC (bars: volume, turnover), then every stored value column
//! in schema order DESC; NULL is lowest (DESC NULLS LAST), NaN is above every number (DuckDB / Polars), strings by
//! bytes. File names and file order play no part, so the pick is the same in both languages, for any file order and
//! after compaction. Primary-key columns are constant within a key, so including them changes nothing.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::Context;
use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringArray};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use at_core::time::Ms;
use at_core::types::InstrumentRules;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    /// Bar open time.
    pub ts: Ms,
    pub close_ts: Ms,
    pub known_ts: Ms,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

fn parquet_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut v: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "parquet")).collect();
    v.sort();
    v
}

fn read_file(path: &Path) -> anyhow::Result<Vec<RecordBatch>> {
    let f = File::open(path).with_context(|| path.display().to_string())?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(f).with_context(|| path.display().to_string())?.build()?;
    reader.collect::<Result<Vec<_>, _>>().with_context(|| path.display().to_string())
}

fn col(rb: &RecordBatch, name: &str, ty: &DataType) -> anyhow::Result<ArrayRef> {
    let a = rb.column_by_name(name).with_context(|| format!("column {name} missing"))?;
    Ok(cast(a, ty)?)
}

fn strings(rb: &RecordBatch, name: &str) -> anyhow::Result<Vec<Option<String>>> {
    let a = col(rb, name, &DataType::Utf8)?;
    let a = a.as_any().downcast_ref::<StringArray>().context("utf8")?;
    Ok((0..a.len()).map(|i| (!a.is_null(i)).then(|| a.value(i).to_string())).collect())
}

fn floats(rb: &RecordBatch, name: &str) -> anyhow::Result<Vec<f64>> {
    let a = col(rb, name, &DataType::Float64)?;
    let a = a.as_any().downcast_ref::<Float64Array>().context("f64")?;
    Ok((0..a.len()).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) }).collect())
}

fn ints(rb: &RecordBatch, name: &str) -> anyhow::Result<Vec<i64>> {
    let a = col(rb, name, &DataType::Int64)?;
    let a = a.as_any().downcast_ref::<Int64Array>().context("i64")?;
    Ok((0..a.len()).map(|i| if a.is_null(i) { i64::MIN } else { a.value(i) }).collect())
}

/// Nullable f64 column; a column absent from the file is all NULL (as DuckDB's `union_by_name`).
fn opt_floats(rb: &RecordBatch, name: &str) -> anyhow::Result<Vec<Option<f64>>> {
    if rb.column_by_name(name).is_none() {
        return Ok(vec![None; rb.num_rows()]);
    }
    let a = col(rb, name, &DataType::Float64)?;
    let a = a.as_any().downcast_ref::<Float64Array>().context("f64")?;
    Ok((0..a.len()).map(|i| (!a.is_null(i)).then(|| a.value(i))).collect())
}

/// One stored value in the per-key order.
#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Null,
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Str,
    Int,
    Float,
}

/// Ascending order of one value: NULL < numbers < NaN (equal NaNs tie; -0.0 == 0.0, as DuckDB), strings by bytes.
fn val_cmp(a: &Val, b: &Val) -> Ordering {
    match (a, b) {
        (Val::Null, Val::Null) => Ordering::Equal,
        (Val::Null, _) => Ordering::Less,
        (_, Val::Null) => Ordering::Greater,
        (Val::Int(x), Val::Int(y)) => x.cmp(y),
        (Val::Float(x), Val::Float(y)) => match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        },
        (Val::Str(x), Val::Str(y)) => x.as_bytes().cmp(y.as_bytes()),
        // mixed kinds never occur for one schema column; any fixed order keeps this total
        (x, y) => rank(x).cmp(&rank(y)),
    }
}

fn rank(v: &Val) -> u8 {
    match v {
        Val::Null => 0,
        Val::Int(_) => 1,
        Val::Float(_) => 2,
        Val::Str(_) => 3,
    }
}

/// Lexicographic comparison of two order keys (see the module doc). `Greater` = `a` is the preferred revision.
pub fn pit_cmp(a: &[Val], b: &[Val]) -> Ordering {
    a.iter().zip(b).map(|(x, y)| val_cmp(x, y)).find(|o| o.is_ne()).unwrap_or_else(|| a.len().cmp(&b.len()))
}

/// bars: completeness (volume, turnover) then the stored value columns in schema order (partition columns and known_ts
/// excluded); `schema_lists_match_config_schema` keeps these in step with config/schema.yaml.
const BARS_COMPLETENESS: [&str; 2] = ["volume", "turnover"];
#[cfg(test)]
const BARS_VALUES: &[(&str, Kind)] = &[
    ("symbol", Kind::Str),
    ("event_ts", Kind::Int),
    ("close_ts", Kind::Int),
    ("open", Kind::Float),
    ("high", Kind::Float),
    ("low", Kind::Float),
    ("close", Kind::Float),
    ("volume", Kind::Float),
    ("turnover", Kind::Float),
];
/// instruments: no completeness keys; the stored value columns in schema order.
const INSTRUMENT_VALUES: &[(&str, Kind)] = &[
    ("category", Kind::Str),
    ("symbol", Kind::Str),
    ("base", Kind::Str),
    ("quote", Kind::Str),
    ("settle", Kind::Str),
    ("contract_type", Kind::Str),
    ("symbol_type", Kind::Str),
    ("status", Kind::Str),
    ("launch_ts", Kind::Int),
    ("tick_size", Kind::Float),
    ("qty_step", Kind::Float),
    ("min_qty", Kind::Float),
    ("max_qty", Kind::Float),
    ("max_mkt_qty", Kind::Float),
    ("min_notional", Kind::Float),
    ("max_leverage", Kind::Float),
    ("funding_interval_min", Kind::Int),
    ("event_ts", Kind::Int),
];

/// A column as order values; absent from the file = all NULL.
fn vals(rb: &RecordBatch, name: &str, kind: Kind) -> anyhow::Result<Vec<Val>> {
    let n = rb.num_rows();
    let Some(a) = rb.column_by_name(name) else { return Ok(vec![Val::Null; n]) };
    let ty = match kind {
        Kind::Str => DataType::Utf8,
        Kind::Int => DataType::Int64,
        Kind::Float => DataType::Float64,
    };
    let a = cast(a, &ty)?;
    Ok(match kind {
        Kind::Str => {
            let a = a.as_any().downcast_ref::<StringArray>().context("utf8")?;
            (0..n).map(|i| if a.is_null(i) { Val::Null } else { Val::Str(a.value(i).to_string()) }).collect()
        }
        Kind::Int => {
            let a = a.as_any().downcast_ref::<Int64Array>().context("i64")?;
            (0..n).map(|i| if a.is_null(i) { Val::Null } else { Val::Int(a.value(i)) }).collect()
        }
        Kind::Float => {
            let a = a.as_any().downcast_ref::<Float64Array>().context("f64")?;
            (0..n).map(|i| if a.is_null(i) { Val::Null } else { Val::Float(a.value(i)) }).collect()
        }
    })
}

fn opt(x: Option<f64>) -> Val {
    x.map_or(Val::Null, Val::Float)
}

/// The order key of a bar row: known_ts, volume, turnover (completeness), then BARS_VALUES without symbol (constant
/// within a key, it would compare equal).
fn bar_key(b: &Bar, volume: Option<f64>, turnover: Option<f64>) -> [Val; 11] {
    [
        Val::Int(b.known_ts),
        opt(volume),
        opt(turnover),
        Val::Int(b.ts),
        Val::Int(b.close_ts),
        Val::Float(b.open),
        Val::Float(b.high),
        Val::Float(b.low),
        Val::Float(b.close),
        opt(volume),
        opt(turnover),
    ]
}

/// The incumbent bar of a key with its volume and turnover (completeness keys of the order).
type BestBar = (Bar, Option<f64>, Option<f64>);

/// Bars `bars/venue=V/price_type=P/freq=F/year=Y/*.parquet` for `symbols` with `ts >= from` and
/// `known_ts <= as_of`, deduplicated (latest known revision), sorted by time.
pub fn read_bars(lake: &Path, venue: &str, price_type: &str, freq: &str, symbols: &HashSet<String>, from: Ms, as_of: Ms) -> anyhow::Result<HashMap<String, Vec<Bar>>> {
    let base = lake.join("bars").join(format!("venue={venue}")).join(format!("price_type={price_type}")).join(format!("freq={freq}"));
    let from_year = at_core::time::to_datetime(from).format("%Y").to_string().parse::<i32>().unwrap_or(0);
    let mut best: HashMap<String, BTreeMap<Ms, BestBar>> = HashMap::new();
    let Ok(rd) = std::fs::read_dir(&base) else { return Ok(HashMap::new()) };
    let mut years: Vec<(i32, PathBuf)> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.strip_prefix("year=").and_then(|y| y.parse::<i32>().ok()).map(|y| (y, e.path()))
        })
        .filter(|(y, _)| *y >= from_year)
        .collect();
    years.sort();
    for (_, dir) in years {
        for f in parquet_files(&dir) {
            for rb in read_file(&f)? {
                let sym = strings(&rb, "symbol")?;
                let ts = ints(&rb, "event_ts")?;
                let cts = ints(&rb, "close_ts")?;
                let kts = ints(&rb, "known_ts")?;
                let (o, h, l, c) = (floats(&rb, "open")?, floats(&rb, "high")?, floats(&rb, "low")?, floats(&rb, "close")?);
                let (vol, turn) = (opt_floats(&rb, BARS_COMPLETENESS[0])?, opt_floats(&rb, BARS_COMPLETENESS[1])?);
                for i in 0..rb.num_rows() {
                    let Some(s) = sym[i].as_ref() else { continue };
                    if !symbols.contains(s) || ts[i] < from || kts[i] > as_of {
                        continue;
                    }
                    let bar = Bar { ts: ts[i], close_ts: cts[i], known_ts: kts[i], open: o[i], high: h[i], low: l[i], close: c[i] };
                    if ![bar.open, bar.high, bar.low, bar.close].iter().all(|x| x.is_finite() && *x > 0.0) {
                        continue;
                    }
                    let m = best.entry(s.clone()).or_default();
                    // keep the incumbent unless the new row is strictly preferred (equal keys = identical stored values)
                    match m.get(&bar.ts) {
                        Some((prev, pv, pt)) if pit_cmp(&bar_key(&bar, vol[i], turn[i]), &bar_key(prev, *pv, *pt)) != Ordering::Greater => {}
                        _ => {
                            m.insert(bar.ts, (bar, vol[i], turn[i]));
                        }
                    }
                }
            }
        }
    }
    Ok(best.into_iter().map(|(k, v)| (k, v.into_values().map(|x| x.0).collect())).collect())
}

/// Latest instrument snapshot per symbol known at `as_of`, for `category`. Also returns the venue
/// `symbol_type` ('' = crypto; ETF | stock | commodity = TradFi).
pub fn read_instruments(lake: &Path, venue: &str, category: &str, as_of: Ms) -> anyhow::Result<(HashMap<String, InstrumentRules>, HashMap<String, String>)> {
    let dir = lake.join("instruments").join(format!("venue={venue}"));
    let mut best: HashMap<String, (Vec<Val>, InstrumentRules, String)> = HashMap::new();
    for f in parquet_files(&dir) {
        for rb in read_file(&f)? {
            let sym = strings(&rb, "symbol")?;
            let cat = strings(&rb, "category")?;
            let st = strings(&rb, "symbol_type").unwrap_or_else(|_| vec![None; rb.num_rows()]);
            let kts = ints(&rb, "known_ts")?;
            let (tick, step, minq, maxq, maxm, minn, lev) =
                (floats(&rb, "tick_size")?, floats(&rb, "qty_step")?, floats(&rb, "min_qty")?, floats(&rb, "max_qty")?, floats(&rb, "max_mkt_qty")?, floats(&rb, "min_notional")?, floats(&rb, "max_leverage")?);
            let cols = INSTRUMENT_VALUES.iter().map(|(n, k)| vals(&rb, n, *k)).collect::<anyhow::Result<Vec<_>>>()?;
            for i in 0..rb.num_rows() {
                let (Some(s), Some(c)) = (sym[i].as_ref(), cat[i].as_ref()) else { continue };
                if c != category || kts[i] > as_of {
                    continue;
                }
                let key: Vec<Val> = std::iter::once(Val::Int(kts[i])).chain(cols.iter().map(|v| v[i].clone())).collect();
                if best.get(s).is_some_and(|(k, _, _)| pit_cmp(&key, k) != Ordering::Greater) {
                    continue;
                }
                let r = InstrumentRules { symbol: s.clone(), tick_size: tick[i], qty_step: step[i], min_qty: minq[i], max_qty: maxq[i], max_mkt_qty: maxm[i], min_notional: minn[i], max_leverage: lev[i] };
                best.insert(s.clone(), (key, r, st[i].clone().unwrap_or_default()));
            }
        }
    }
    let types = best.iter().map(|(k, v)| (k.clone(), v.2.clone())).collect();
    Ok((best.into_iter().map(|(k, v)| (k, v.1)).collect(), types))
}

/// `<dir>/<SYMBOL>.csv` with header `ts_ms,open,high,low,close[,...]` (bar open time in ms).
pub fn read_bars_csv(dir: &Path, symbols: &HashSet<String>, bar_ms: Ms) -> anyhow::Result<HashMap<String, Vec<Bar>>> {
    let mut out = HashMap::new();
    for s in symbols {
        let p = dir.join(format!("{s}.csv"));
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header: Vec<String> = lines.next().unwrap_or_default().split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
        let idx = |n: &str| header.iter().position(|h| h == n).with_context(|| format!("{}: no column {n}", p.display()));
        let (it, io, ih, il, ic) = (idx("ts_ms")?, idx("open")?, idx("high")?, idx("low")?, idx("close")?);
        let mut bars = vec![];
        for (n, l) in lines.enumerate() {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let num = |i: usize| f.get(i).and_then(|x| x.parse::<f64>().ok()).with_context(|| format!("{} line {}", p.display(), n + 2));
            let ts = num(it)? as Ms;
            bars.push(Bar { ts, close_ts: ts + bar_ms, known_ts: ts + bar_ms, open: num(io)?, high: num(ih)?, low: num(il)?, close: num(ic)? });
        }
        bars.sort_by_key(|b| b.ts);
        bars.dedup_by_key(|b| b.ts);
        out.insert(s.clone(), bars);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_bars_parse_sort_and_dedup() {
        let dir = std::env::temp_dir().join(format!("atx-bars-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ETHUSDT.csv"), "ts_ms,open,high,low,close\n3600000,2,3,1,2.5\n0,1,2,0.5,1.5\n0,9,9,9,9\n").unwrap();
        let m = read_bars_csv(&dir, &HashSet::from(["ETHUSDT".to_string(), "NONE".to_string()]), 3_600_000).unwrap();
        let b = &m["ETHUSDT"];
        assert_eq!(b.len(), 2);
        assert_eq!((b[0].ts, b[0].close_ts, b[1].open), (0, 3_600_000, 2.0));
        assert!(!m.contains_key("NONE"));
        std::fs::remove_dir_all(&dir).ok();
    }

    fn f(x: f64) -> Val {
        Val::Float(x)
    }

    #[test]
    fn pit_cmp_matches_desc_nulls_last_with_nan_on_top() {
        use Ordering::*;
        // known_ts dominates everything after it
        assert_eq!(pit_cmp(&[Val::Int(2), f(0.0)], &[Val::Int(1), f(9.0)]), Greater);
        // NULL is lowest, NaN highest, -0.0 == 0.0
        assert_eq!(val_cmp(&Val::Null, &f(-1e300)), Less);
        assert_eq!(val_cmp(&f(f64::NAN), &f(f64::INFINITY)), Greater);
        assert_eq!(val_cmp(&f(f64::NAN), &f(f64::NAN)), Equal);
        assert_eq!(val_cmp(&f(-0.0), &f(0.0)), Equal);
        assert_eq!(val_cmp(&Val::Str("Trading".into()), &Val::Str("PreLaunch".into())), Greater);
        // ties fall through to the next key; full equality is Equal (the incumbent is kept)
        assert_eq!(pit_cmp(&[Val::Int(1), f(5.0), f(1.0)], &[Val::Int(1), f(5.0), f(2.0)]), Less);
        assert_eq!(pit_cmp(&[Val::Int(1), Val::Null], &[Val::Int(1), Val::Null]), Equal);
    }

    /// BARS_VALUES / INSTRUMENT_VALUES must be the stored value columns of config/schema.yaml, in schema order (the
    /// Python order, storage/pit_order.value_columns), with matching kinds.
    #[test]
    fn schema_lists_match_config_schema() {
        use at_store::schema::{ColType, Schema};
        let s = Schema::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/schema.yaml")).unwrap();
        for (table, list) in [("bars", BARS_VALUES), ("instruments", INSTRUMENT_VALUES)] {
            let t = s.table(table).unwrap();
            let want: Vec<(String, Kind)> = t
                .columns
                .iter()
                .filter(|c| !t.is_partition(&c.name) && c.name != "known_ts")
                .map(|c| {
                    let k = match c.ty {
                        ColType::Utf8 => Kind::Str,
                        ColType::F64 | ColType::F32 => Kind::Float,
                        ColType::I64 | ColType::I32 | ColType::Bool | ColType::TsMs => Kind::Int,
                    };
                    (c.name.clone(), k)
                })
                .collect();
            let got: Vec<(String, Kind)> = list.iter().map(|(n, k)| (n.to_string(), *k)).collect();
            assert_eq!(got, want, "{table}: order columns drifted from config/schema.yaml");
        }
        // bar_key = known_ts + completeness + BARS_VALUES without symbol
        let b = Bar { ts: 0, close_ts: 1, known_ts: 2, open: 1.0, high: 1.0, low: 1.0, close: 1.0 };
        assert_eq!(bar_key(&b, None, None).len(), 1 + BARS_COMPLETENESS.len() + BARS_VALUES.len() - 1);
        assert_eq!(BARS_VALUES[BARS_VALUES.len() - 2..].iter().map(|x| x.0).collect::<Vec<_>>(), BARS_COMPLETENESS.to_vec());
    }

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/lakedup")
    }

    fn num(v: &serde_json::Value) -> Option<f64> {
        match v {
            serde_json::Value::Null => None,
            serde_json::Value::String(s) if s == "NaN" => Some(f64::NAN),
            x => x.as_f64(),
        }
    }

    fn same(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || a == b
    }

    /// The fixture Python's Lake.read_asof resolved (tests/fixtures/lakedup/expected.json, make_fixture.py): the Rust
    /// readers pick the same rows, and the result does not depend on which file is read first.
    fn check_golden(lake: &Path) {
        let exp: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture().join("expected.json")).unwrap()).unwrap();
        let (as_of, from) = (exp["as_of_ms"].as_i64().unwrap(), exp["from_ms"].as_i64().unwrap());
        let syms = HashSet::from(["AAAUSDT".to_string(), "BBBUSDT".to_string()]);
        let bars = read_bars(lake, "bybit", "last", "1h", &syms, from, as_of).unwrap();
        let mut got: Vec<(String, Bar)> = bars.into_iter().flat_map(|(s, v)| v.into_iter().map(move |b| (s.clone(), b))).collect();
        got.sort_by(|a, b| (a.0.as_str(), a.1.ts).cmp(&(b.0.as_str(), b.1.ts)));
        let want = exp["bars"].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for ((s, b), w) in got.iter().zip(want) {
            assert_eq!(s, w["symbol"].as_str().unwrap());
            assert_eq!((b.ts, b.close_ts, b.known_ts), (w["ts"].as_i64().unwrap(), w["close_ts"].as_i64().unwrap(), w["known_ts"].as_i64().unwrap()), "{s} {}", b.ts);
            for (x, k) in [(b.open, "open"), (b.high, "high"), (b.low, "low"), (b.close, "close")] {
                assert!(same(x, num(&w[k]).unwrap()), "{s} {} {k}: rust {x} python {}", b.ts, w[k]);
            }
        }
        let (rules, _) = read_instruments(lake, "bybit", "linear", as_of).unwrap();
        let want = exp["instruments"].as_array().unwrap();
        assert_eq!(rules.len(), want.len());
        for w in want {
            let r = &rules[w["symbol"].as_str().unwrap()];
            assert_eq!(r.tick_size, w["tick_size"].as_f64().unwrap(), "{}", r.symbol);
        }
    }

    #[test]
    fn golden_fixture_matches_python() {
        check_golden(&fixture().join("lake"));
    }

    #[test]
    fn golden_fixture_is_independent_of_file_order() {
        // the same two files with their names swapped (b is read first): same picks
        let src = fixture().join("lake");
        let dst = std::env::temp_dir().join(format!("atx-tiebreak-{}", std::process::id()));
        std::fs::remove_dir_all(&dst).ok();
        for rel in ["bars/venue=bybit/price_type=last/freq=1h/year=2026", "instruments/venue=bybit"] {
            std::fs::create_dir_all(dst.join(rel)).unwrap();
            std::fs::copy(src.join(rel).join("part-1000-a.parquet"), dst.join(rel).join("part-2000-a.parquet")).unwrap();
            std::fs::copy(src.join(rel).join("part-2000-b.parquet"), dst.join(rel).join("part-1000-b.parquet")).unwrap();
        }
        check_golden(&dst);
        std::fs::remove_dir_all(&dst).ok();
    }

    /// Reads the real lake if it is present (skips silently on a fresh checkout).
    #[test]
    fn lake_instruments_and_bars_are_readable() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lake");
        if !root.join("instruments").is_dir() {
            return;
        }
        let now = at_core::time::now_ms();
        let (rules, _) = read_instruments(&root, "bybit", "linear", now).unwrap();
        if let Some(r) = rules.get("BTCUSDT") {
            assert!(r.tick_size > 0.0 && r.qty_step > 0.0);
        }
        let bars = read_bars(&root, "bybit", "last", "1d", &HashSet::from(["BTCUSDT".to_string()]), now - 30 * at_core::time::DAY, now).unwrap();
        if let Some(b) = bars.get("BTCUSDT") {
            assert!(b.windows(2).all(|w| w[0].ts < w[1].ts));
            assert!(b.iter().all(|x| x.known_ts <= now));
        }
    }
}
