//! `part-depth <ob200.zip | lines.jsonl> <ts_ms[,ts_ms...]> [--clip-usd 300]`
//!
//! JUMPX book-thinness reducer. Replays a Bybit ob200 archive (snapshot + deltas) and, for every requested timestamp,
//! prints one JSON line with the book state as of that time (all messages with `ts <= t` applied): best bid / ask,
//! relative spread, quoted notional within +-0.5 / 1 / 2 % of the mid per side, and the walk-the-book cost of a
//! `clip-usd` market buy / sell (VWAP vs mid, bp). Stops reading after the last requested time. Research only.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{Context, bail};
use flate2::read::DeflateDecoder;

fn open_lines(path: &Path) -> anyhow::Result<Box<dyn BufRead>> {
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
    Ok(Box::new(r))
}

/// Price-keyed two-sided book (positive f64 bit patterns are order preserving).
#[derive(Default)]
struct Book {
    bids: BTreeMap<u64, f64>,
    asks: BTreeMap<u64, f64>,
    ready: bool,
}

impl Book {
    fn apply(&mut self, snapshot: bool, bids: &[(&str, &str)], asks: &[(&str, &str)]) {
        if snapshot {
            self.bids.clear();
            self.asks.clear();
            self.ready = true;
        } else if !self.ready {
            return;
        }
        for (side, lv) in [(&mut self.bids, bids), (&mut self.asks, asks)] {
            for (p, s) in lv {
                let (Ok(p), Ok(s)) = (p.parse::<f64>(), s.parse::<f64>()) else { continue };
                if p <= 0.0 {
                    continue;
                }
                if s > 0.0 {
                    side.insert(p.to_bits(), s);
                } else {
                    side.remove(&p.to_bits());
                }
            }
        }
    }

    /// JSON object for the current state (null fields if the book is not ready or one-sided).
    fn state(&self, t: i64, last_ts: i64, clip: f64) -> String {
        let (Some((kb, _)), Some((ka, _))) = (self.bids.iter().next_back(), self.asks.iter().next()) else {
            return format!("{{\"t\":{t},\"ok\":false,\"last_ts\":{last_ts}}}");
        };
        let (b1, a1) = (f64::from_bits(*kb), f64::from_bits(*ka));
        let mid = 0.5 * (b1 + a1);
        let mut s = format!(
            "{{\"t\":{t},\"ok\":true,\"last_ts\":{last_ts},\"bid1\":{b1},\"ask1\":{a1},\"spread_bp\":{},\"n_bid\":{},\"n_ask\":{}",
            (a1 - b1) / mid * 1e4,
            self.bids.len(),
            self.asks.len()
        );
        for pct in [0.5f64, 1.0, 2.0] {
            let (lo, hi) = (mid * (1.0 - pct / 100.0), mid * (1.0 + pct / 100.0));
            let db: f64 = self.bids.iter().rev().map(|(k, q)| (f64::from_bits(*k), *q)).take_while(|(p, _)| *p >= lo).map(|(p, q)| p * q).sum();
            let da: f64 = self.asks.iter().map(|(k, q)| (f64::from_bits(*k), *q)).take_while(|(p, _)| *p <= hi).map(|(p, q)| p * q).sum();
            let tag = (pct * 10.0).round() as i64;
            s.push_str(&format!(",\"dep_b_{tag}\":{db},\"dep_a_{tag}\":{da}"));
        }
        let walk = |it: &mut dyn Iterator<Item = (f64, f64)>| -> f64 {
            let (mut notional, mut qty) = (0.0, 0.0);
            for (p, q) in it {
                let take = ((clip - notional) / p).min(q);
                notional += take * p;
                qty += take;
                if notional >= clip * (1.0 - 1e-9) {
                    return notional / qty;
                }
            }
            f64::NAN
        };
        let vb = walk(&mut self.asks.iter().map(|(k, q)| (f64::from_bits(*k), *q)));
        let vs = walk(&mut self.bids.iter().rev().map(|(k, q)| (f64::from_bits(*k), *q)));
        let f = |x: f64| if x.is_finite() { format!("{x}") } else { "null".to_string() };
        s.push_str(&format!(",\"buy_cost_bp\":{},\"sell_cost_bp\":{}}}", f((vb / mid - 1.0) * 1e4), f((1.0 - vs / mid) * 1e4)));
        s
    }
}

#[derive(serde::Deserialize)]
struct Msg<'a> {
    ts: i64,
    #[serde(rename = "type", borrow)]
    kind: &'a str,
    #[serde(borrow)]
    data: Data<'a>,
}

#[derive(serde::Deserialize)]
struct Data<'a> {
    #[serde(default, borrow)]
    b: Vec<(&'a str, &'a str)>,
    #[serde(default, borrow)]
    a: Vec<(&'a str, &'a str)>,
}

fn run<R: BufRead>(mut rd: R, targets: &[i64], clip: f64, mut out: impl FnMut(String)) -> anyhow::Result<()> {
    let mut book = Book::default();
    let mut k = 0usize;
    let mut last_ts = 0i64;
    let mut line = String::new();
    while k < targets.len() {
        line.clear();
        if rd.read_line(&mut line)? == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        let Ok(m) = serde_json::from_str::<Msg>(s) else { continue };
        while k < targets.len() && m.ts > targets[k] {
            out(book.state(targets[k], last_ts, clip));
            k += 1;
        }
        book.apply(m.kind == "snapshot", &m.data.b, &m.data.a);
        last_ts = m.ts;
    }
    while k < targets.len() {
        out(book.state(targets[k], last_ts, clip));
        k += 1;
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        bail!("usage: part-depth <ob200.zip> <ts_ms[,ts_ms...]> [--clip-usd 300]");
    }
    let mut targets: Vec<i64> = args[2].split(',').map(|x| x.trim().parse::<i64>()).collect::<Result<_, _>>()?;
    targets.sort_unstable();
    let mut clip = 300.0;
    if args.len() >= 5 && args[3] == "--clip-usd" {
        clip = args[4].parse()?;
    }
    let rd = open_lines(Path::new(&args[1]))?;
    run(rd, &targets, clip, |s| println!("{s}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_at_targets() {
        let lines = concat!(
            "{\"ts\":1000,\"type\":\"snapshot\",\"data\":{\"b\":[[\"99\",\"10\"],[\"98\",\"10\"]],\"a\":[[\"101\",\"1\"],[\"102\",\"5\"]],\"u\":1}}\n",
            "{\"ts\":2000,\"type\":\"delta\",\"data\":{\"b\":[[\"99\",\"0\"]],\"a\":[[\"101\",\"3\"]],\"u\":2}}\n",
            "{\"ts\":3000,\"type\":\"delta\",\"data\":{\"b\":[[\"100\",\"2\"]],\"a\":[],\"u\":3}}\n"
        );
        let mut got = Vec::new();
        run(std::io::Cursor::new(lines), &[500, 1500, 2000, 9000], 300.0, |s| got.push(s)).unwrap();
        assert_eq!(got.len(), 4);
        assert!(got[0].contains("\"ok\":false"));
        // at 1500: bid 99, ask 101, mid 100; +-1 % = [99, 101]: bid 99*10 = 990, ask 101*1 = 101
        assert!(got[1].contains("\"bid1\":99,") && got[1].contains("\"dep_b_10\":990,") && got[1].contains("\"dep_a_10\":101,"));
        // buy 300 USD walks 101 x1 then 102 x (199/102): vwap = 300 / (1 + 199/102)
        let v: serde_json::Value = serde_json::from_str(&got[1]).unwrap();
        let vwap = 300.0 / (1.0 + 199.0 / 102.0);
        assert!((v["buy_cost_bp"].as_f64().unwrap() - (vwap / 100.0 - 1.0) * 1e4).abs() < 1e-6);
        // at 2000 the delta stamped 2000 is applied (ts <= t): best bid 98, ask 101 x3
        let v: serde_json::Value = serde_json::from_str(&got[2]).unwrap();
        assert_eq!(v["bid1"].as_f64().unwrap(), 98.0);
        let v: serde_json::Value = serde_json::from_str(&got[3]).unwrap();
        assert_eq!(v["bid1"].as_f64().unwrap(), 100.0);
        assert_eq!(v["last_ts"].as_i64().unwrap(), 3000);
    }
}
