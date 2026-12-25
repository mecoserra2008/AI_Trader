//! The always-on recorder.
//!
//! One websocket per currency (public, no auth) subscribed to
//!   `trades.option.{CUR}.100ms`   every option print (the `raw` channel needs auth; 100ms batches but drops nothing),
//!   `quote.{instrument}`          best bid/ask price + size of every live option (event-driven, ~30 KB/s for all BTC options),
//!   `markprice.options.{cur}_usd` mark price + mark IV of every option in one ~1 s message,
//!   `deribit_price_index.{cur}_usd`.
//! `ticker.{instrument}.agg2` would add bid/ask IV and greeks but costs ~450 KB/s for BTC alone, so it is not used.
//! Once a minute (at hh:mm:50) `public/get_book_summary_by_currency` adds open interest, volume and the
//! per-expiry underlying (forward) price; at each minute boundary the latest state of every instrument is
//! written as one `tob` row and one `fwd` row per expiry. Every component of a snapshot row was received
//! at or before `snap_ts` (point in time by construction); both exchange and local timestamps are kept.
//!
//! Instruments are refreshed every 10 minutes (new listings subscribed, expired ones unsubscribed). The
//! server heartbeat (`public/set_heartbeat`, 30 s) is answered with `public/test`; a connection silent for
//! 90 s is torn down. Reconnects back off 1 s -> 60 s. After a reconnect (and at start-up, from the last
//! trade on disk) missed trades are backfilled from `public/get_last_trades_by_currency_and_time`
//! (deduplicated by trade_id). Every disconnect / reconnect / backfill / disk-guard event goes to
//! `<root>/gaps.jsonl`; `<root>/status.json` carries counters and the storage estimate.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, bail};
use arrow::array::{Array, AsArray};
use arrow::datatypes::TimestampMillisecondType;
use at_core::time::{HOUR, MINUTE, Ms, now_ms};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

use crate::parse::{self, Frame, Instrument, Mark, Quote, Summary, TradeRow};
use crate::store::{self, FwdRow, HourStore, TobRow};

const WS_URL: &str = "wss://www.deribit.com/ws/api/v2";
const REST: &str = "https://www.deribit.com/api/v2";
/// Channels per subscribe request (Deribit accepts larger requests; 200 keeps each frame small).
const SUB_CHUNK: usize = 200;
const HEARTBEAT_S: u64 = 30;
const SILENCE_MS: Ms = 90_000;
const SUMMARY_SECOND: i64 = 50;
const INSTRUMENT_REFRESH_MS: Ms = 10 * MINUTE;
/// Every minute, so a crash loses at most one snapshot (quotes cannot be backfilled; trades are).
const FLUSH_MS: Ms = MINUTE;
const EVICT_GRACE_MS: Ms = 5 * MINUTE;
const BACKFILL_MAX_MS: Ms = 6 * HOUR;
const DEDUP_KEEP_MS: Ms = 8 * HOUR;

#[derive(Clone, Debug)]
pub struct RecCfg {
    pub root: PathBuf,
    pub currencies: Vec<String>,
    pub retention_days: i64,
    pub min_free_gb: f64,
    pub run_for: Option<Duration>,
}

#[derive(Debug)]
enum Cmd {
    Sub(Vec<String>),
    Unsub(Vec<String>),
}

#[derive(Debug)]
enum Ev {
    Up { ci: usize, at: Ms, channels: usize },
    Down { ci: usize, at: Ms, last_msg: Ms, reason: String },
    Note { ci: usize, channel: String, recv: Ms, data: Value },
    Summary { ci: usize, rows: Vec<(String, Summary)> },
    Instruments { ci: usize, rows: Vec<Instrument> },
    Backfill { ci: usize, rows: Vec<TradeRow>, from: Ms, to: Ms, pages: usize, error: Option<String> },
    Clock { ci: usize, offset_ms: f64 },
}

/// Public REST GET, JSON-RPC `result`.
async fn rest(client: &reqwest::Client, method: &str, query: &[(&str, String)]) -> anyhow::Result<Value> {
    let r = client.get(format!("{REST}/{method}")).query(query).timeout(Duration::from_secs(20)).send().await?;
    let st = r.status();
    let v: Value = r.json().await.with_context(|| format!("{method}: decoding ({st})"))?;
    if let Some(e) = v.get("error") {
        bail!("{method}: {e}");
    }
    Ok(v["result"].clone())
}

async fn fetch_instruments(client: &reqwest::Client, cur: &str) -> anyhow::Result<Vec<Instrument>> {
    let r = rest(client, "public/get_instruments", &[("currency", cur.into()), ("kind", "option".into()), ("expired", "false".into())]).await?;
    let v = parse::parse_instruments(&r);
    if v.is_empty() {
        bail!("{cur}: no live option instruments");
    }
    Ok(v)
}

/// Trades in [from, to] (asc), paginated; capped at 50 pages of 1000.
async fn fetch_trades(client: &reqwest::Client, cur: &str, from: Ms, to: Ms) -> (Vec<TradeRow>, usize, Option<String>) {
    let mut out = Vec::new();
    let mut start = from;
    for page in 1..=50 {
        let q = [
            ("currency", cur.to_string()),
            ("kind", "option".to_string()),
            ("start_timestamp", start.to_string()),
            ("end_timestamp", to.to_string()),
            ("count", "1000".to_string()),
            ("sorting", "asc".to_string()),
        ];
        match rest(client, "public/get_last_trades_by_currency_and_time", &q).await {
            Ok(r) => {
                let rows = parse::parse_trades(&r["trades"], now_ms(), "rest");
                let last = rows.last().map(|t| t.event_ts);
                let n = rows.len();
                out.extend(rows);
                match (r["has_more"].as_bool(), last) {
                    (Some(true), Some(l)) if n > 0 && l > start => start = l,
                    (Some(true), Some(l)) if n > 0 => start = l + 1, // a full page inside one ms: step past it
                    _ => return (out, page, None),
                }
            }
            Err(e) => return (out, page, Some(e.to_string())),
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    (out, 50, Some("page cap reached".into()))
}

/// One websocket session: heartbeat, subscribe, forward notifications, apply subscription changes.
async fn session(ci: usize, desired: &Arc<Mutex<BTreeSet<String>>>, cmd_rx: &mut mpsc::Receiver<Cmd>, tx: &mpsc::Sender<Ev>, last_msg: &mut Ms) -> anyhow::Result<()> {
    // Changes queued while disconnected are already in `desired`.
    while cmd_rx.try_recv().is_ok() {}
    let (ws, _) = connect_async(WS_URL).await.context("connecting")?;
    let (mut write, mut read) = ws.split();
    let mut id: i64 = 1;
    let mut send = |method: &str, params: Value| {
        id += 1;
        json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string()
    };
    write.send(Message::Text(send("public/set_heartbeat", json!({"interval": HEARTBEAT_S})))).await?;
    let channels: Vec<String> = desired.lock().unwrap().iter().cloned().collect();
    let mut pending_acks = 0usize;
    for chunk in channels.chunks(SUB_CHUNK) {
        write.send(Message::Text(send("public/subscribe", json!({"channels": chunk})))).await?;
        pending_acks += 1;
    }
    *last_msg = now_ms();
    let mut acked = 0usize;
    let mut up_sent = false;
    let mut check = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            m = read.next() => {
                let m = match m {
                    Some(m) => m?,
                    None => bail!("stream closed by server"),
                };
                let recv = now_ms();
                match m {
                    Message::Text(t) => {
                        *last_msg = recv;
                        let v: Value = serde_json::from_str(&t)?;
                        match parse::classify(v) {
                            Frame::Notification { channel, data } => {
                                if tx.send(Ev::Note { ci, channel, recv, data }).await.is_err() {
                                    return Ok(());
                                }
                            }
                            Frame::TestRequest => write.send(Message::Text(send("public/test", json!({})))).await?,
                            Frame::Reply { error: Some(e), id, .. } => {
                                tracing::warn!(conn = ci, id, error = %e, "deribit request failed");
                                if e["code"].as_i64() == Some(10028) {
                                    bail!("rate limited (too_many_requests)");
                                }
                                // A rejected subscribe chunk must not block the snapshots of everything else.
                                if pending_acks > 0 {
                                    pending_acks -= 1;
                                    if !up_sent && pending_acks == 0 {
                                        up_sent = true;
                                        let _ = tx.send(Ev::Up { ci, at: recv, channels: acked }).await;
                                    }
                                }
                            }
                            Frame::Reply { result, us_out, .. } => {
                                if let Some(us) = us_out {
                                    let _ = tx.try_send(Ev::Clock { ci, offset_ms: us as f64 / 1000.0 - recv as f64 });
                                }
                                if let Some(a) = result.as_array().filter(|a| a.first().is_some_and(|x| x.is_string())) {
                                    acked += a.len();
                                    pending_acks = pending_acks.saturating_sub(1);
                                    if !up_sent && pending_acks == 0 {
                                        up_sent = true;
                                        let _ = tx.send(Ev::Up { ci, at: recv, channels: acked }).await;
                                    }
                                }
                            }
                            Frame::Heartbeat | Frame::Other => {}
                        }
                    }
                    Message::Ping(p) => write.send(Message::Pong(p)).await?,
                    Message::Close(f) => bail!("server closed: {f:?}"),
                    _ => {}
                }
            }
            c = cmd_rx.recv() => {
                let Some(c) = c else { return Ok(()) };
                let (method, chans) = match c {
                    Cmd::Sub(v) => ("public/subscribe", v),
                    Cmd::Unsub(v) => ("public/unsubscribe", v),
                };
                for chunk in chans.chunks(SUB_CHUNK) {
                    write.send(Message::Text(send(method, json!({"channels": chunk})))).await?;
                }
            }
            _ = check.tick() => {
                // Wall clock on purpose: a resume from standby jumps it, so a dead TCP session is caught at once.
                let quiet = now_ms() - *last_msg;
                if quiet > SILENCE_MS {
                    bail!("silent for {} s", quiet / 1000);
                }
            }
        }
    }
}

/// Run one currency's connection forever with backoff (1 s doubling to 60 s; reset after a 2-minute healthy session).
async fn conn_task(ci: usize, desired: Arc<Mutex<BTreeSet<String>>>, mut cmd_rx: mpsc::Receiver<Cmd>, tx: mpsc::Sender<Ev>) {
    let mut backoff = Duration::from_secs(1);
    loop {
        let started = now_ms();
        let mut last_msg = started;
        let reason = match session(ci, &desired, &mut cmd_rx, &tx, &mut last_msg).await {
            Ok(()) => return, // main loop gone
            Err(e) => e.to_string(),
        };
        if now_ms() - started > 2 * MINUTE {
            backoff = Duration::from_secs(1);
        }
        tracing::warn!(conn = ci, reason = %reason, backoff_s = backoff.as_secs(), "deribit websocket down; reconnecting");
        if tx.send(Ev::Down { ci, at: now_ms(), last_msg, reason }).await.is_err() {
            return;
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(60));
    }
}

#[derive(Default)]
struct CurState {
    cur: String,
    instruments: BTreeMap<String, Instrument>,
    quotes: HashMap<String, Quote>,
    quote_updates: HashMap<String, i32>,
    marks: HashMap<String, Mark>,
    summaries: HashMap<String, Summary>,
    index: Option<(f64, Ms)>,
    clock_offset_ms: Option<f64>,
    up: bool,
    down_since: Option<Ms>,
    last_trade_ts: Option<Ms>,
    seen: HashSet<String>,
    seen_order: VecDeque<(Ms, String)>,
    // counters (since start)
    n_msgs: u64,
    n_quotes: u64,
    n_marks: u64,
    n_trades: u64,
    n_dup: u64,
    n_backfilled: u64,
    n_tob_rows: u64,
    n_reconnects: u64,
    n_skipped_snaps: u64,
    // per-heartbeat window
    w_msgs: u64,
    w_trades: u64,
    w_quotes: u64,
}

impl CurState {
    /// True if new (and remembers it); old ids are forgotten after DEDUP_KEEP_MS.
    fn remember(&mut self, id: &str, ts: Ms) -> bool {
        if !self.seen.insert(id.to_string()) {
            return false;
        }
        self.seen_order.push_back((ts, id.to_string()));
        while let Some((t, _)) = self.seen_order.front() {
            if *t + DEDUP_KEEP_MS < ts {
                let (_, old) = self.seen_order.pop_front().unwrap();
                self.seen.remove(&old);
            } else {
                break;
            }
        }
        true
    }

    fn accept_trades(&mut self, rows: Vec<TradeRow>) -> (Vec<TradeRow>, u64) {
        let mut out = Vec::with_capacity(rows.len());
        let mut dup = 0;
        for r in rows {
            if self.remember(&r.trade_id, r.event_ts) {
                self.last_trade_ts = Some(self.last_trade_ts.map_or(r.event_ts, |t| t.max(r.event_ts)));
                out.push(r);
            } else {
                dup += 1;
            }
        }
        (out, dup)
    }
}

/// Build the snapshot rows of one currency at `snap_ts`. Only state received at or before `snap_ts` is used.
fn snapshot(st: &mut CurState, snap_ts: Ms) -> (Vec<TobRow>, Vec<FwdRow>) {
    let mut tob = Vec::with_capacity(st.instruments.len());
    let idx = st.index.filter(|(_, ts)| *ts <= snap_ts + 5_000); // exchange clock may lead slightly
    let mut by_exp: BTreeMap<Ms, Vec<usize>> = BTreeMap::new();
    for (name, ins) in &st.instruments {
        let q = st.quotes.get(name).filter(|q| q.recv_ts <= snap_ts);
        let m = st.marks.get(name).filter(|m| m.recv_ts <= snap_ts);
        let s = st.summaries.get(name).filter(|s| s.recv_ts <= snap_ts);
        by_exp.entry(ins.expiry_ts).or_default().push(tob.len());
        tob.push(TobRow {
            snap_ts,
            instrument: name.clone(),
            expiry_ts: ins.expiry_ts,
            strike: ins.strike,
            option_type: ins.option_type,
            bid_price: q.and_then(|q| q.bid_price),
            bid_amount: q.and_then(|q| q.bid_amount),
            ask_price: q.and_then(|q| q.ask_price),
            ask_amount: q.and_then(|q| q.ask_amount),
            quote_ts: q.map(|q| q.ts),
            quote_recv_ts: q.map(|q| q.recv_ts),
            quote_updates: st.quote_updates.get(name).copied().unwrap_or(0),
            mark_price: m.map(|m| m.mark_price),
            mark_iv: m.and_then(|m| m.mark_iv),
            mark_ts: m.map(|m| m.ts),
            mark_recv_ts: m.map(|m| m.recv_ts),
            underlying_price: s.and_then(|s| s.underlying_price),
            underlying_index: s.and_then(|s| s.underlying_index.clone()),
            open_interest: s.and_then(|s| s.open_interest),
            volume_24h: s.and_then(|s| s.volume),
            interest_rate: s.and_then(|s| s.interest_rate),
            summary_ts: s.and_then(|s| s.ts),
            summary_recv_ts: s.map(|s| s.recv_ts),
            index_price: idx.map(|x| x.0),
            index_ts: idx.map(|x| x.1),
        });
    }
    st.quote_updates.clear();
    let mut fwd = Vec::with_capacity(by_exp.len());
    for (exp, ix) in by_exp {
        let rows: Vec<&TobRow> = ix.iter().map(|&i| &tob[i]).collect();
        let mut up: Vec<f64> = rows.iter().filter_map(|r| r.underlying_price).collect();
        up.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = if up.is_empty() { None } else { Some(if up.len() % 2 == 1 { up[up.len() / 2] } else { 0.5 * (up[up.len() / 2 - 1] + up[up.len() / 2]) }) };
        let first_s = rows.iter().find_map(|r| st.summaries.get(&r.instrument).filter(|s| s.recv_ts <= snap_ts));
        let oi: f64 = rows.iter().filter_map(|r| r.open_interest).sum();
        fwd.push(FwdRow {
            snap_ts,
            expiry_ts: exp,
            underlying_index: rows.iter().find_map(|r| r.underlying_index.clone()),
            underlying_price: med,
            estimated_delivery_price: first_s.and_then(|s| s.estimated_delivery_price),
            index_price: idx.map(|x| x.0),
            summary_recv_ts: first_s.map(|s| s.recv_ts),
            n_instruments: rows.len() as i32,
            n_two_sided: rows.iter().filter(|r| r.bid_amount.unwrap_or(0.0) > 0.0 && r.ask_amount.unwrap_or(0.0) > 0.0).count() as i32,
            open_interest: if rows.iter().any(|r| r.open_interest.is_some()) { Some(oi) } else { None },
            clock_offset_ms: st.clock_offset_ms,
        });
    }
    (tob, fwd)
}

struct GapLog(PathBuf);
impl GapLog {
    fn log(&self, v: Value) {
        let line = v.to_string();
        let r = std::fs::OpenOptions::new().create(true).append(true).open(&self.0).and_then(|mut f| writeln!(f, "{line}"));
        if let Err(e) = r {
            tracing::error!(error = %e, "gap log write failed");
        }
    }
}

fn iso(ms: Ms) -> String {
    at_core::time::to_datetime(ms).format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()
}

/// Seed dedup + last trade time from the trade files of the current and previous hour (restart inside an hour).
fn seed_from_disk(trades: &mut HourStore<TradeRow>, st: &mut CurState, now: Ms) {
    for hour in [store::hour_floor(now) - HOUR, store::hour_floor(now)] {
        let batches = trades.loaded(&st.cur, hour, now).to_vec();
        for b in batches {
            let (Some(ts), Some(ids)) = (b.column_by_name("event_ts"), b.column_by_name("trade_id")) else { continue };
            let ts = ts.as_primitive::<TimestampMillisecondType>();
            let ids = ids.as_string::<i32>();
            for i in 0..b.num_rows() {
                if ts.is_valid(i) && ids.is_valid(i) {
                    st.remember(ids.value(i), ts.value(i));
                    st.last_trade_ts = Some(st.last_trade_ts.map_or(ts.value(i), |t| t.max(ts.value(i))));
                }
            }
        }
    }
}

pub async fn run(cfg: RecCfg) -> anyhow::Result<()> {
    std::fs::create_dir_all(&cfg.root)?;
    let gaps = GapLog(cfg.root.join("gaps.jsonl"));
    let client = reqwest::Client::builder().user_agent("ai-trader-deribit-rec/0.1").build()?;
    let started = now_ms();
    let deadline = cfg.run_for.map(|d| started + d.as_millis() as Ms);

    let mut trades: HourStore<TradeRow> = HourStore::new(&cfg.root);
    let mut tob: HourStore<TobRow> = HourStore::new(&cfg.root);
    let mut fwd: HourStore<FwdRow> = HourStore::new(&cfg.root);

    let (tx, mut rx) = mpsc::channel::<Ev>(200_000);
    let mut states: Vec<CurState> = Vec::new();
    let mut cmd_txs = Vec::new();
    let mut desireds = Vec::new();
    for (ci, cur) in cfg.currencies.iter().enumerate() {
        let mut st = CurState { cur: cur.clone(), ..Default::default() };
        // Instruments first (retry until the REST API answers), so the first session subscribes to everything.
        let mut wait = Duration::from_secs(2);
        let ins = loop {
            match fetch_instruments(&client, cur).await {
                Ok(v) => break v,
                Err(e) => {
                    tracing::warn!(cur = %cur, error = %e, "get_instruments failed; retrying");
                    tokio::time::sleep(wait).await;
                    wait = (wait * 2).min(Duration::from_secs(60));
                }
            }
        };
        let mut chans: BTreeSet<String> = parse::currency_channels(cur).into_iter().collect();
        for i in &ins {
            chans.insert(parse::quote_channel(&i.name));
            st.instruments.insert(i.name.clone(), i.clone());
        }
        seed_from_disk(&mut trades, &mut st, started);
        tracing::info!(cur = %cur, instruments = ins.len(), channels = chans.len(), seeded_trade_ids = st.seen.len(), last_trade = ?st.last_trade_ts.map(iso), "deribit recorder: currency ready");
        let desired = Arc::new(Mutex::new(chans));
        let (ctx, crx) = mpsc::channel::<Cmd>(64);
        tokio::spawn(conn_task(ci, desired.clone(), crx, tx.clone()));
        states.push(st);
        cmd_txs.push(ctx);
        desireds.push(desired);
    }
    gaps.log(json!({"ts": iso(started), "kind": "start", "currencies": cfg.currencies, "pid": std::process::id()}));

    let min_free = (cfg.min_free_gb * 1e9) as u64;
    let mut write_enabled = true;
    let mut last_snap_min = now_ms().div_euclid(MINUTE);
    let mut last_summary_min = i64::MIN;
    let mut last_refresh = now_ms();
    let mut last_flush = now_ms();
    let mut last_prune_day = i64::MIN;
    let mut last_beat = now_ms();
    let mut tick = tokio::time::interval(Duration::from_millis(250));
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    loop {
        tokio::select! {
            _ = &mut ctrl_c => {
                tracing::info!("ctrl-c: final flush");
                break;
            }
            ev = rx.recv() => {
                let Some(ev) = ev else { break };
                let now = now_ms();
                match ev {
                    Ev::Note { ci, channel, recv, data } => {
                        let st = &mut states[ci];
                        st.n_msgs += 1;
                        st.w_msgs += 1;
                        if channel.starts_with("quote.") {
                            if let Some((name, q)) = parse::parse_quote(&data, recv) {
                                st.n_quotes += 1;
                                st.w_quotes += 1;
                                *st.quote_updates.entry(name.clone()).or_default() += 1;
                                st.quotes.insert(name, q);
                            }
                        } else if channel.starts_with("markprice.options.") {
                            for (name, m) in parse::parse_markprices(&data, recv) {
                                st.n_marks += 1;
                                st.marks.insert(name, m);
                            }
                        } else if channel.starts_with("trades.option.") {
                            let (rows, dup) = st.accept_trades(parse::parse_trades(&data, recv, "ws"));
                            st.n_dup += dup;
                            st.n_trades += rows.len() as u64;
                            st.w_trades += rows.len() as u64;
                            let cur = st.cur.clone();
                            for r in rows {
                                trades.push(&cur, r, now);
                            }
                        } else if channel.starts_with("deribit_price_index.") {
                            st.index = parse::parse_index(&data).or(st.index);
                        }
                    }
                    Ev::Up { ci, at, channels } => {
                        let st = &mut states[ci];
                        st.up = true;
                        let down = st.down_since.take();
                        tracing::info!(cur = %st.cur, channels, "deribit websocket subscribed");
                        gaps.log(json!({"ts": iso(at), "kind": "up", "cur": st.cur, "channels": channels, "down_since": down.map(iso), "gap_s": down.map(|d| (at - d) as f64 / 1000.0)}));
                        // Backfill trades missed while down (or since the last trade on disk at start-up).
                        if let Some(last) = st.last_trade_ts {
                            let from = last.max(at - BACKFILL_MAX_MS);
                            if last < at - BACKFILL_MAX_MS {
                                gaps.log(json!({"ts": iso(at), "kind": "backfill_truncated", "cur": st.cur, "last_trade": iso(last), "from": iso(from)}));
                            }
                            let (c, cur, tx2) = (client.clone(), st.cur.clone(), tx.clone());
                            tokio::spawn(async move {
                                let (rows, pages, error) = fetch_trades(&c, &cur, from, at).await;
                                let _ = tx2.send(Ev::Backfill { ci, rows, from, to: at, pages, error }).await;
                            });
                        }
                    }
                    Ev::Down { ci, at, last_msg, reason } => {
                        let st = &mut states[ci];
                        if st.up {
                            st.n_reconnects += 1;
                        }
                        st.up = false;
                        st.down_since.get_or_insert(last_msg);
                        // Quote state is stale once disconnected; the resubscribe snapshot rebuilds it.
                        st.quotes.clear();
                        st.marks.clear();
                        gaps.log(json!({"ts": iso(at), "kind": "down", "cur": st.cur, "last_msg": iso(last_msg), "reason": reason}));
                    }
                    Ev::Backfill { ci, rows, from, to, pages, error } => {
                        let st = &mut states[ci];
                        let got = rows.len();
                        let (rows, dup) = st.accept_trades(rows);
                        st.n_backfilled += rows.len() as u64;
                        let cur = st.cur.clone();
                        let n_new = rows.len();
                        for r in rows {
                            trades.push(&cur, r, now);
                        }
                        tracing::info!(cur = %cur, fetched = got, new = n_new, dup, pages, error = ?error, "trade backfill");
                        gaps.log(json!({"ts": iso(now), "kind": "trade_backfill", "cur": cur, "from": iso(from), "to": iso(to), "fetched": got, "new": n_new, "pages": pages, "error": error}));
                    }
                    Ev::Clock { ci, offset_ms } => {
                        // EMA over heartbeat replies (one every 30 s); the first sample seeds it.
                        let st = &mut states[ci];
                        st.clock_offset_ms = Some(st.clock_offset_ms.map_or(offset_ms, |o| 0.8 * o + 0.2 * offset_ms));
                    }
                    Ev::Summary { ci, rows } => {
                        let st = &mut states[ci];
                        for (name, s) in rows {
                            st.summaries.insert(name, s);
                        }
                    }
                    Ev::Instruments { ci, rows } => {
                        let st = &mut states[ci];
                        let new: BTreeMap<String, Instrument> = rows.into_iter().map(|i| (i.name.clone(), i)).collect();
                        let added: Vec<String> = new.keys().filter(|k| !st.instruments.contains_key(*k)).cloned().collect();
                        let removed: Vec<String> = st.instruments.keys().filter(|k| !new.contains_key(*k)).cloned().collect();
                        if !added.is_empty() || !removed.is_empty() {
                            tracing::info!(cur = %st.cur, added = added.len(), removed = removed.len(), live = new.len(), "instrument rollover");
                            gaps.log(json!({"ts": iso(now), "kind": "instruments", "cur": st.cur, "added": added.len(), "removed": removed.len(), "live": new.len()}));
                            {
                                let mut d = desireds[ci].lock().unwrap();
                                for n in &added { d.insert(parse::quote_channel(n)); }
                                for n in &removed { d.remove(&parse::quote_channel(n)); }
                            }
                            for n in &removed {
                                st.quotes.remove(n);
                                st.marks.remove(n);
                                st.summaries.remove(n);
                            }
                            if !added.is_empty() { let _ = cmd_txs[ci].try_send(Cmd::Sub(added.iter().map(|n| parse::quote_channel(n)).collect())); }
                            if !removed.is_empty() { let _ = cmd_txs[ci].try_send(Cmd::Unsub(removed.iter().map(|n| parse::quote_channel(n)).collect())); }
                            st.instruments = new;
                        }
                    }
                }
            }
            _ = tick.tick() => {
                let now = now_ms();
                let minute = now.div_euclid(MINUTE);
                // Minute snapshot (missed minutes after a standby are skipped, never fabricated).
                if minute > last_snap_min {
                    last_snap_min = minute;
                    let snap_ts = minute * MINUTE;
                    for st in states.iter_mut() {
                        if !st.up {
                            st.n_skipped_snaps += 1;
                            st.quote_updates.clear();
                            continue;
                        }
                        let (t, f) = snapshot(st, snap_ts);
                        st.n_tob_rows += t.len() as u64;
                        let cur = st.cur.clone();
                        for r in t { tob.push(&cur, r, now); }
                        for r in f { fwd.push(&cur, r, now); }
                    }
                }
                // Book summary at hh:mm:50 so it is in hand at the next boundary.
                if now.rem_euclid(MINUTE) >= SUMMARY_SECOND * 1000 && minute != last_summary_min {
                    last_summary_min = minute;
                    for (ci, cur) in cfg.currencies.iter().enumerate() {
                        let (c, cur, tx2) = (client.clone(), cur.clone(), tx.clone());
                        tokio::spawn(async move {
                            match rest(&c, "public/get_book_summary_by_currency", &[("currency", cur.clone()), ("kind", "option".into())]).await {
                                Ok(r) => { let recv = now_ms(); let _ = tx2.send(Ev::Summary { ci, rows: parse::parse_summaries(&r, recv) }).await; }
                                Err(e) => tracing::warn!(cur = %cur, error = %e, "book summary failed"),
                            }
                        });
                    }
                }
                if now - last_refresh >= INSTRUMENT_REFRESH_MS {
                    last_refresh = now;
                    for (ci, cur) in cfg.currencies.iter().enumerate() {
                        let (c, cur, tx2) = (client.clone(), cur.clone(), tx.clone());
                        tokio::spawn(async move {
                            match fetch_instruments(&c, &cur).await {
                                Ok(rows) => { let _ = tx2.send(Ev::Instruments { ci, rows }).await; }
                                Err(e) => tracing::warn!(cur = %cur, error = %e, "instrument refresh failed"),
                            }
                        });
                    }
                }
                if now - last_beat >= MINUTE {
                    last_beat = now;
                    for st in states.iter_mut() {
                        tracing::info!(cur = %st.cur, up = st.up, msgs = st.w_msgs, quotes = st.w_quotes, trades = st.w_trades, instruments = st.instruments.len(),
                            tob_rows_total = st.n_tob_rows, reconnects = st.n_reconnects, clock_offset_ms = ?st.clock_offset_ms.map(|x| x.round()), pending = trades.pending_rows() + tob.pending_rows() + fwd.pending_rows(), "heartbeat");
                        st.w_msgs = 0; st.w_trades = 0; st.w_quotes = 0;
                    }
                }
                // Flush 3 s after each minute's snapshot (FLUSH_MS-aligned), which also closes each finished hour promptly.
                if now.div_euclid(FLUSH_MS) > last_flush.div_euclid(FLUSH_MS) && now.rem_euclid(FLUSH_MS) >= 3_000 {
                    last_flush = now;
                    let free = store::free_disk_bytes(&cfg.root);
                    let ok = free.is_none_or(|f| f >= min_free);
                    if ok != write_enabled {
                        write_enabled = ok;
                        tracing::error!(free_gb = free.map(|f| f as f64 / 1e9), write_enabled, "disk guard changed state");
                        gaps.log(json!({"ts": iso(now), "kind": "disk_guard", "write_enabled": write_enabled, "free_gb": free.map(|f| f as f64 / 1e9)}));
                    }
                    let rt = trades.flush(now, write_enabled, EVICT_GRACE_MS);
                    let rb = tob.flush(now, write_enabled, EVICT_GRACE_MS);
                    let rf = fwd.flush(now, write_enabled, EVICT_GRACE_MS);
                    let day = now.div_euclid(at_core::time::DAY);
                    let mut pruned = 0;
                    if day != last_prune_day {
                        last_prune_day = day;
                        pruned = store::prune(&cfg.root, cfg.retention_days, now);
                        if pruned > 0 {
                            gaps.log(json!({"ts": iso(now), "kind": "prune", "files_deleted": pruned, "retention_days": cfg.retention_days}));
                        }
                    }
                    write_status(&cfg, &states, started, now, free, write_enabled, &rt, &rb, &rf);
                    tracing::info!(trade_rows = rt.rows, tob_rows = rb.rows, fwd_rows = rf.rows, files = rt.files + rb.files + rf.files,
                        mb = (rt.bytes + rb.bytes + rf.bytes) as f64 / 1e6, dropped = rt.dropped_rows + rb.dropped_rows + rf.dropped_rows,
                        errors = rt.errors + rb.errors + rf.errors, pruned, free_gb = free.map(|f| f as f64 / 1e9), "flush");
                }
                if deadline.is_some_and(|d| now >= d) {
                    tracing::info!("run time reached: final flush");
                    break;
                }
            }
        }
    }
    let now = now_ms();
    let free = store::free_disk_bytes(&cfg.root);
    let ok = free.is_none_or(|f| f >= min_free);
    let rt = trades.flush(now, ok, EVICT_GRACE_MS);
    let rb = tob.flush(now, ok, EVICT_GRACE_MS);
    let rf = fwd.flush(now, ok, EVICT_GRACE_MS);
    write_status(&cfg, &states, started, now, free, ok, &rt, &rb, &rf);
    gaps.log(json!({"ts": iso(now), "kind": "stop"}));
    tracing::info!(trade_rows = rt.rows, tob_rows = rb.rows, fwd_rows = rf.rows, "deribit recorder stopped");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_status(cfg: &RecCfg, states: &[CurState], started: Ms, now: Ms, free: Option<u64>, write_enabled: bool, rt: &store::FlushReport, rb: &store::FlushReport, rf: &store::FlushReport) {
    let days = store::bytes_by_day(&cfg.root);
    // Storage estimate: the last complete day if there is one, else today's bytes scaled to 24 h.
    let today = at_core::time::format_date(now);
    let est_mb_day = days.iter().rev().find(|(d, _)| *d != today).map(|(_, b)| *b as f64 / 1e6).or_else(|| {
        let b = days.iter().find(|(d, _)| *d == today)?.1 as f64;
        let first = store::first_hour_of_day(&cfg.root, &today).unwrap_or(started);
        let since = (now - first).max(MINUTE);
        Some(b / 1e6 * at_core::time::DAY as f64 / since as f64)
    });
    let curs: Vec<Value> = states
        .iter()
        .map(|s| {
            json!({"cur": s.cur, "up": s.up, "instruments": s.instruments.len(), "msgs": s.n_msgs, "quotes": s.n_quotes, "marks": s.n_marks,
                   "trades_ws": s.n_trades, "trades_backfilled": s.n_backfilled, "trade_dups": s.n_dup, "tob_rows": s.n_tob_rows,
                   "reconnects": s.n_reconnects, "skipped_snapshots": s.n_skipped_snaps, "clock_offset_ms": s.clock_offset_ms, "last_trade": s.last_trade_ts.map(iso)})
        })
        .collect();
    let v = json!({
        "updated": iso(now), "started": iso(started), "pid": std::process::id(), "write_enabled": write_enabled,
        "free_gb": free.map(|f| f as f64 / 1e9), "min_free_gb": cfg.min_free_gb, "retention_days": cfg.retention_days,
        "last_flush": {"trade_rows": rt.rows, "tob_rows": rb.rows, "fwd_rows": rf.rows, "bytes": rt.bytes + rb.bytes + rf.bytes},
        "est_mb_per_day": est_mb_day, "total_mb": days.iter().map(|d| d.1).sum::<u64>() as f64 / 1e6,
        "mb_by_day": days.iter().map(|(d, b)| (d.clone(), json!((*b as f64 / 1e4).round() / 100.0))).collect::<serde_json::Map<_, _>>(),
        "currencies": curs,
    });
    let p = cfg.root.join("status.json");
    let tmp = cfg.root.join("status.json.tmp");
    if std::fs::write(&tmp, serde_json::to_string_pretty(&v).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(&tmp, &p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ins(name: &str) -> Instrument {
        parse::parse_instrument_name(name).unwrap()
    }

    #[test]
    fn snapshot_is_point_in_time() {
        let mut st = CurState { cur: "BTC".into(), ..Default::default() };
        for n in ["BTC-8JAN27-58000-P", "BTC-8JAN27-58000-C", "BTC-26MAR27-48000-C"] {
            st.instruments.insert(n.into(), ins(n));
        }
        let snap = 1_000 * MINUTE;
        st.quotes.insert("BTC-8JAN27-58000-P".into(), Quote { bid_price: Some(0.18), bid_amount: Some(10.0), ask_price: Some(0.19), ask_amount: Some(5.0), ts: snap - 10, recv_ts: snap - 5 });
        // received after the boundary: must not leak into this snapshot
        st.quotes.insert("BTC-8JAN27-58000-C".into(), Quote { bid_price: Some(0.01), bid_amount: Some(1.0), ask_price: Some(0.02), ask_amount: Some(1.0), ts: snap + 1, recv_ts: snap + 2 });
        st.quote_updates.insert("BTC-8JAN27-58000-P".into(), 3);
        st.marks.insert("BTC-8JAN27-58000-P".into(), Mark { mark_price: 0.185, mark_iv: Some(58.1), ts: snap - 900, recv_ts: snap - 800 });
        let s = |u: f64| Summary { underlying_price: Some(u), underlying_index: Some("BTC-8JAN27".into()), open_interest: Some(2.0), recv_ts: snap - 10_000, ..Default::default() };
        st.summaries.insert("BTC-8JAN27-58000-P".into(), s(49_100.0));
        st.summaries.insert("BTC-8JAN27-58000-C".into(), s(49_102.0));
        st.index = Some((49_000.0, snap - 300));
        let (t, f) = snapshot(&mut st, snap);
        assert_eq!(t.len(), 3);
        let p = t.iter().find(|r| r.instrument == "BTC-8JAN27-58000-P").unwrap();
        assert_eq!((p.bid_price, p.ask_amount, p.quote_updates, p.mark_iv), (Some(0.18), Some(5.0), 3, Some(58.1)));
        let c = t.iter().find(|r| r.instrument == "BTC-8JAN27-58000-C").unwrap();
        assert_eq!(c.bid_price, None, "late quote is not used");
        assert!(t.iter().all(|r| r.quote_recv_ts.is_none_or(|x| x <= snap) && r.mark_recv_ts.is_none_or(|x| x <= snap) && r.summary_recv_ts.is_none_or(|x| x <= snap)));
        assert_eq!(f.len(), 2);
        let jan = f.iter().find(|r| r.n_instruments == 2).unwrap();
        assert_eq!(jan.underlying_price, Some(49_101.0), "median of the expiry's underlying prices");
        assert_eq!(jan.n_two_sided, 1);
        assert_eq!(jan.open_interest, Some(4.0));
        assert_eq!(jan.underlying_index.as_deref(), Some("BTC-8JAN27"));
        assert!(st.quote_updates.is_empty(), "update counters reset each snapshot");
    }

    #[test]
    fn trade_dedup_and_forgetting() {
        let mut st = CurState::default();
        let t = |id: &str, ts: Ms| parse::parse_trades(&json!([{"timestamp": ts, "instrument_name": "X", "trade_id": id, "direction": "buy", "price": 0.1, "amount": 1.0}]), ts, "ws");
        let (a, d) = st.accept_trades(t("1", 1_000));
        assert_eq!((a.len(), d), (1, 0));
        let (a, d) = st.accept_trades(t("1", 1_000));
        assert_eq!((a.len(), d), (0, 1), "replayed trade is dropped");
        assert_eq!(st.last_trade_ts, Some(1_000));
        st.accept_trades(t("2", 1_000 + DEDUP_KEEP_MS + 1));
        assert!(!st.seen.contains("1"), "ids older than the dedup window are forgotten");
        assert_eq!(st.last_trade_ts, Some(1_000 + DEDUP_KEEP_MS + 1));
    }
}
