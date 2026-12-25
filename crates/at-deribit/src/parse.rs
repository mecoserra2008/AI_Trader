//! Deribit JSON -> typed rows. Pure functions, unit-tested against captured payloads.
//!
//! Units are Deribit's: option prices in the base coin (BTC / ETH per contract), amounts in contracts,
//! `iv` / `mark_iv` in percent. The `markprice.options.*` channel reports `iv` as a fraction; it is
//! converted to percent here so every IV column in the recorder has the same unit.

use at_core::time::Ms;
use chrono::NaiveDate;
use serde_json::Value;

/// Deribit options expire at 08:00 UTC.
const EXPIRY_HOUR_MS: Ms = 8 * 3_600_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Instrument {
    pub name: String,
    pub expiry_ts: Ms,
    pub strike: f64,
    /// "C" | "P"
    pub option_type: &'static str,
}

/// Parse an instrument name such as `BTC-8JAN27-58000-P` (strike may use `d` as the decimal point, e.g. `2d5`).
pub fn parse_instrument_name(name: &str) -> Option<Instrument> {
    let mut it = name.split('-');
    let _cur = it.next()?;
    let exp = it.next()?;
    let strike = it.next()?;
    let ty = it.next()?;
    if it.next().is_some() {
        return None;
    }
    let date = NaiveDate::parse_from_str(&format!("{exp:0>7}"), "%d%b%y").ok()?;
    let expiry_ts = date.and_hms_opt(0, 0, 0)?.and_utc().timestamp_millis() + EXPIRY_HOUR_MS;
    let strike: f64 = strike.replace('d', ".").parse().ok()?;
    let option_type = match ty {
        "C" => "C",
        "P" => "P",
        _ => return None,
    };
    Some(Instrument { name: name.to_string(), expiry_ts, strike, option_type })
}

/// Rows of `public/get_instruments` (kind=option). Falls back to the name when a field is missing.
pub fn parse_instruments(result: &Value) -> Vec<Instrument> {
    result
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            let name = x["instrument_name"].as_str()?;
            if x["kind"].as_str().is_some_and(|k| k != "option") {
                return None;
            }
            let mut ins = parse_instrument_name(name)?;
            if let Some(e) = x["expiration_timestamp"].as_i64() {
                ins.expiry_ts = e;
            }
            if let Some(s) = x["strike"].as_f64() {
                ins.strike = s;
            }
            Some(ins)
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct TradeRow {
    pub event_ts: Ms,
    pub recv_ts: Ms,
    pub instrument: String,
    pub trade_id: String,
    pub trade_seq: Option<i64>,
    /// Taker side: "buy" | "sell".
    pub direction: String,
    pub price: f64,
    pub amount: f64,
    pub contracts: Option<f64>,
    pub iv: Option<f64>,
    pub mark_price: Option<f64>,
    pub index_price: Option<f64>,
    pub tick_direction: Option<i32>,
    /// "M" (maker side liquidated) | "T" (taker) | "MT" (both); absent for normal trades.
    pub liquidation: Option<String>,
    pub block_trade_id: Option<String>,
    pub block_trade_leg_count: Option<i32>,
    pub block_rfq_id: Option<i64>,
    pub combo_id: Option<String>,
    pub combo_trade_id: Option<String>,
    /// "ws" (live) | "rest" (gap backfill from public/get_last_trades_by_currency_and_time).
    pub source: &'static str,
}

fn s_or_num(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Parse an array of trades (the `trades.option.{CUR}.100ms` payload or the REST `result.trades`).
pub fn parse_trades(data: &Value, recv_ts: Ms, source: &'static str) -> Vec<TradeRow> {
    data.as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            Some(TradeRow {
                event_ts: x["timestamp"].as_i64()?,
                recv_ts,
                instrument: x["instrument_name"].as_str()?.to_string(),
                trade_id: s_or_num(&x["trade_id"])?,
                trade_seq: x["trade_seq"].as_i64(),
                direction: x["direction"].as_str()?.to_string(),
                price: x["price"].as_f64()?,
                amount: x["amount"].as_f64()?,
                contracts: x["contracts"].as_f64(),
                iv: x["iv"].as_f64(),
                mark_price: x["mark_price"].as_f64(),
                index_price: x["index_price"].as_f64(),
                tick_direction: x["tick_direction"].as_i64().map(|v| v as i32),
                liquidation: x["liquidation"].as_str().map(str::to_string),
                block_trade_id: s_or_num(&x["block_trade_id"]),
                block_trade_leg_count: x["block_trade_leg_count"].as_i64().map(|v| v as i32),
                block_rfq_id: x["block_rfq_id"].as_i64(),
                combo_id: s_or_num(&x["combo_id"]),
                combo_trade_id: s_or_num(&x["combo_trade_id"]),
                source,
            })
        })
        .collect()
}

/// Latest top of book of one instrument from `quote.{instrument}`. A price of 0 / amount 0 = that side is empty.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Quote {
    pub bid_price: Option<f64>,
    pub bid_amount: Option<f64>,
    pub ask_price: Option<f64>,
    pub ask_amount: Option<f64>,
    pub ts: Ms,
    pub recv_ts: Ms,
}

pub fn parse_quote(data: &Value, recv_ts: Ms) -> Option<(String, Quote)> {
    let name = data["instrument_name"].as_str()?.to_string();
    let q = Quote {
        bid_price: data["best_bid_price"].as_f64(),
        bid_amount: data["best_bid_amount"].as_f64(),
        ask_price: data["best_ask_price"].as_f64(),
        ask_amount: data["best_ask_amount"].as_f64(),
        ts: data["timestamp"].as_i64()?,
        recv_ts,
    };
    Some((name, q))
}

/// Mark price and mark IV (percent) of one instrument from `markprice.options.{index}`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mark {
    pub mark_price: f64,
    pub mark_iv: Option<f64>,
    pub ts: Ms,
    pub recv_ts: Ms,
}

pub fn parse_markprices(data: &Value, recv_ts: Ms) -> Vec<(String, Mark)> {
    data.as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            Some((
                x["instrument_name"].as_str()?.to_string(),
                Mark { mark_price: x["mark_price"].as_f64()?, mark_iv: x["iv"].as_f64().map(|f| f * 100.0), ts: x["timestamp"].as_i64()?, recv_ts },
            ))
        })
        .collect()
}

/// One row of `public/get_book_summary_by_currency` (kind=option).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub underlying_price: Option<f64>,
    pub underlying_index: Option<String>,
    pub open_interest: Option<f64>,
    pub volume: Option<f64>,
    pub interest_rate: Option<f64>,
    pub mark_iv: Option<f64>,
    pub estimated_delivery_price: Option<f64>,
    pub ts: Option<Ms>,
    pub recv_ts: Ms,
}

pub fn parse_summaries(result: &Value, recv_ts: Ms) -> Vec<(String, Summary)> {
    result
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            Some((
                x["instrument_name"].as_str()?.to_string(),
                Summary {
                    underlying_price: x["underlying_price"].as_f64(),
                    underlying_index: x["underlying_index"].as_str().map(str::to_string),
                    open_interest: x["open_interest"].as_f64(),
                    volume: x["volume"].as_f64(),
                    interest_rate: x["interest_rate"].as_f64(),
                    mark_iv: x["mark_iv"].as_f64(),
                    estimated_delivery_price: x["estimated_delivery_price"].as_f64(),
                    ts: x["creation_timestamp"].as_i64(),
                    recv_ts,
                },
            ))
        })
        .collect()
}

/// `deribit_price_index.{index}` -> (price, exchange ts).
pub fn parse_index(data: &Value) -> Option<(f64, Ms)> {
    Some((data["price"].as_f64()?, data["timestamp"].as_i64()?))
}

/// A websocket frame, classified.
#[derive(Debug, PartialEq)]
pub enum Frame {
    /// `method: subscription` notification.
    Notification { channel: String, data: Value },
    /// Server heartbeat asking for a `public/test` reply.
    TestRequest,
    /// Server heartbeat that needs no reply.
    Heartbeat,
    /// Reply to one of our requests.
    /// `us_out`: server send time in microseconds (clock-offset estimate).
    Reply { id: i64, result: Value, error: Option<Value>, us_out: Option<i64> },
    Other,
}

pub fn classify(v: Value) -> Frame {
    match v["method"].as_str() {
        Some("subscription") => {
            let Value::Object(mut m) = v else { return Frame::Other };
            let Some(Value::Object(mut p)) = m.remove("params") else { return Frame::Other };
            let channel = p.get("channel").and_then(Value::as_str).unwrap_or_default().to_string();
            Frame::Notification { channel, data: p.remove("data").unwrap_or(Value::Null) }
        }
        Some("heartbeat") => {
            if v["params"]["type"].as_str() == Some("test_request") {
                Frame::TestRequest
            } else {
                Frame::Heartbeat
            }
        }
        _ => match v["id"].as_i64() {
            Some(id) => Frame::Reply { id, result: v["result"].clone(), error: v.get("error").cloned(), us_out: v["usOut"].as_i64() },
            None => Frame::Other,
        },
    }
}

/// The websocket channels for one currency's option instruments plus the currency-wide streams.
pub fn currency_channels(cur: &str) -> Vec<String> {
    let idx = format!("{}_usd", cur.to_ascii_lowercase());
    vec![format!("trades.option.{cur}.100ms"), format!("markprice.options.{idx}"), format!("deribit_price_index.{idx}")]
}

pub fn quote_channel(instrument: &str) -> String {
    format!("quote.{instrument}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn instrument_names() {
        let i = parse_instrument_name("BTC-8JAN27-58000-P").unwrap();
        assert_eq!(i.strike, 58000.0);
        assert_eq!(i.option_type, "P");
        assert_eq!(i.expiry_ts, at_core::time::parse_ts("2027-01-08T08:00:00Z").unwrap());
        let j = parse_instrument_name("XRP_USDC-27DEC26-2d5-C").unwrap();
        assert_eq!(j.strike, 2.5);
        assert_eq!(parse_instrument_name("ETH-26DEC26-3000-C").unwrap().expiry_ts, at_core::time::parse_ts("2026-12-26T08:00:00Z").unwrap());
        assert!(parse_instrument_name("BTC-PERPETUAL").is_none());
        assert!(parse_instrument_name("BTC-8JAN27-58000-X").is_none());
    }

    #[test]
    fn trades_payload() {
        let d = json!([{"timestamp":1798156936481u64,"iv":59.19,"price":0.1025,"direction":"buy","index_price":49102.64,"instrument_name":"BTC-26MAR27-48000-P","trade_seq":310,"amount":0.1,"mark_price":0.10257898,"tick_direction":2,"trade_id":"497549291","contracts":0.1},
                       {"timestamp":1798156936500u64,"price":0.2,"direction":"sell","instrument_name":"BTC-26MAR27-48000-C","amount":25.0,"trade_id":"497549292","block_trade_id":"154","block_trade_leg_count":2,"liquidation":"T","combo_id":"BTC-CS-26MAR27-48000_50000","combo_trade_id":123},
                       {"timestamp":1,"price":0.2}]);
        let r = parse_trades(&d, 1798156936600, "ws");
        assert_eq!(r.len(), 2, "incomplete rows are dropped");
        assert_eq!(r[0].trade_id, "497549291");
        assert_eq!(r[0].iv, Some(59.19));
        assert_eq!(r[0].tick_direction, Some(2));
        assert_eq!(r[0].liquidation, None);
        assert_eq!(r[1].block_trade_id.as_deref(), Some("154"));
        assert_eq!(r[1].block_trade_leg_count, Some(2));
        assert_eq!(r[1].liquidation.as_deref(), Some("T"));
        assert_eq!(r[1].combo_trade_id.as_deref(), Some("123"));
        assert_eq!(r[1].recv_ts, 1798156936600);
    }

    #[test]
    fn quote_mark_summary_index() {
        let (n, q) = parse_quote(&json!({"timestamp":1798156995469u64,"instrument_name":"BTC-8JAN27-58000-P","best_ask_price":0.187,"best_bid_price":0.182,"best_ask_amount":37.4,"best_bid_amount":37.4}), 5).unwrap();
        assert_eq!(n, "BTC-8JAN27-58000-P");
        assert_eq!((q.bid_price, q.ask_amount, q.ts, q.recv_ts), (Some(0.182), Some(37.4), 1798156995469, 5));
        let m = parse_markprices(&json!([{"timestamp":10,"iv":0.8901,"instrument_name":"BTC-29JAN27-102000-C","mark_price":0.0005}]), 11);
        assert_eq!(m.len(), 1);
        assert!((m[0].1.mark_iv.unwrap() - 89.01).abs() < 1e-9, "fraction -> percent");
        let s = parse_summaries(&json!([{"instrument_name":"ETH-1JAN27-1700-C","open_interest":1992.0,"creation_timestamp":1798157132015u64,"underlying_index":"ETH-1JAN27","underlying_price":1559.37,"mark_iv":64.95,"volume":159.0}]), 7);
        assert_eq!(s[0].1.underlying_index.as_deref(), Some("ETH-1JAN27"));
        assert_eq!(s[0].1.open_interest, Some(1992.0));
        assert_eq!(parse_index(&json!({"index_name":"btc_usd","price":49100.5,"timestamp":3})), Some((49100.5, 3)));
    }

    #[test]
    fn frames() {
        let f = classify(json!({"jsonrpc":"2.0","method":"subscription","params":{"channel":"quote.X","data":{"a":1}}}));
        assert_eq!(f, Frame::Notification { channel: "quote.X".into(), data: json!({"a":1}) });
        assert_eq!(classify(json!({"jsonrpc":"2.0","method":"heartbeat","params":{"type":"test_request"}})), Frame::TestRequest);
        assert_eq!(classify(json!({"jsonrpc":"2.0","method":"heartbeat","params":{"type":"heartbeat"}})), Frame::Heartbeat);
        match classify(json!({"jsonrpc":"2.0","id":7,"error":{"code":13778,"message":"raw_subscriptions_not_available_for_unauthorized"},"usOut":1798156862858564u64})) {
            Frame::Reply { id, error, us_out, .. } => assert!(id == 7 && error.is_some() && us_out == Some(1798156862858564)),
            f => panic!("{f:?}"),
        }
        assert_eq!(currency_channels("ETH")[1], "markprice.options.eth_usd");
    }

    #[test]
    fn instruments_result() {
        let r = json!([{"instrument_name":"ETH-25DEC26-500-C","kind":"option","expiration_timestamp":1798185600000u64,"strike":500.0,"option_type":"call"},
                       {"instrument_name":"ETH-PERPETUAL","kind":"future"}]);
        let v = parse_instruments(&r);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].expiry_ts, 1798185600000);
        assert_eq!(v[0].option_type, "C");
    }
}
