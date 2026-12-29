"""Desk snapshot orchestration: fetch (public REST + lake + local stores), cut as_of, build every domain, write files.

    research/desk/<UTC date>/<HHMM>/{xs,geometry,news,sentiment,tape,account}.json + <domain>.md digests + index.json
    (+ challenge.md, and feeds.md / feeds.json: desk_start.sh loop liveness from ai_trader.ops.liveness)
    research/desk/LATEST.json -> the newest snapshot directory

Point in time: all network fetches finish first; as_of = the time the last response was received (the data cut), so
every fetched value has known_ts <= as_of; the domain builders then drop anything after as_of (bars must have closed,
lake rows need known_ts <= as_of, stores need seen_ts <= as_of). Resource limits: <= 2 worker threads, POLARS and
DuckDB at 2 threads, DuckDB memory 512 MB.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import polars as pl

from ai_trader.desk import DESK_VERSION
from ai_trader.desk import funding_cache as FC
from ai_trader.desk import geometry as G
from ai_trader.desk import news as N
from ai_trader.desk import sentiment as S
from ai_trader.desk import tape as T
from ai_trader.desk import xs as X
from ai_trader.desk.public import Bybit, Deribit, Http, pmap, resample
from ai_trader.storage import pit_order

N_XS, N_GEO, N_TAPE, MAX_GEO, MAX_TAPE = 60, 20, 10, 30, 25
DIGEST_MAX = 60
ACCOUNT_FILE = Path("data") / "state" / "live_status.json"


def _lake():
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET threads = 2")
    lake.con.execute("SET memory_limit = '512MB'")
    return lake


def lake_bars_1h(lake, symbols: list[str], as_of: datetime, days: int = 200) -> dict[str, pl.DataFrame]:
    d = lake.read_asof("bars", as_of, symbols=symbols, start=as_of - timedelta(days=days),
                       filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                       columns=["symbol", "event_ts", "close_ts", "open", "high", "low", "close", "volume", "known_ts"])
    if d.height == 0:
        return {}
    return {s: g.drop("symbol").sort("event_ts") for (s,), g in d.group_by(["symbol"])}


def recent_files(table_dir: Path, since: datetime, margin: timedelta = timedelta(minutes=15)) -> list[str]:
    """Parquet parts written at or after `since - margin` (parts are named part-<write ms>-<hash>.parquet by the Rust
    writer). Selecting by name avoids opening every file of a partition; rows are still filtered by event_ts / known_ts."""
    lo = int((since - margin).timestamp() * 1000)
    out = []
    for p in table_dir.rglob("part-*.parquet"):
        try:
            ms = int(p.name.split("-")[1])
        except (IndexError, ValueError):
            out.append(p.as_posix())
            continue
        if ms >= lo:
            out.append(p.as_posix())
    return sorted(out)


def read_recent(con, files: list[str], cols: str, pk: str, symbols: list[str], start: datetime, as_of: datetime,
                table: str = "flow_3s") -> dict[str, pl.DataFrame]:
    """Rows with event_ts >= start and known_ts <= as_of, latest revision per primary key (the Lake.read_asof rule and
    per-key order, storage.pit_order)."""
    if not files:
        return {}
    source = f"read_parquet({files!r}, union_by_name = true)"

    def sql(order: str) -> str:
        return f"""SELECT {cols} FROM (SELECT *, row_number() OVER (PARTITION BY {pk} ORDER BY {order}) AS _rn
              FROM {source} WHERE known_ts <= ? AND event_ts >= ? AND symbol IN (SELECT unnest(?)))
              WHERE _rn = 1 ORDER BY symbol, event_ts"""

    d = pl.from_arrow(pit_order.query(con, table, source, sql, [as_of, start, list(symbols)]))
    return {sym: g.drop("symbol") for (sym,), g in d.group_by(["symbol"])} if d.height else {}


def read_flow_3s(root: Path, symbols: list[str], start: datetime, as_of: datetime, con) -> dict[str, pl.DataFrame]:
    cols = "symbol, event_ts, buy_notional, sell_notional, n_buy, n_sell, spread_bps, depth_bid_25, depth_ask_25, obi_5, known_ts"
    files = recent_files(root / "flow_3s" / "venue=bybit" / "category=linear", start)
    return read_recent(con, files, cols, "symbol, event_ts", symbols, start, as_of, table="flow_3s")


def read_alive_minutes(root: Path, start: datetime, as_of: datetime, con, probe: str = "BTCUSDT"):
    """Collector-alive epoch minutes in [start, as_of]: minutes with a `probe` flow_3s candle known at as_of (the
    collector-alive rule of live.gates / DCHK-9). Used only for the tape card's liquidation coverage (D-LQ-COV)."""
    import numpy as np

    files = recent_files(root / "flow_3s" / "venue=bybit" / "category=linear", start)
    if not files:
        return np.zeros(0, dtype=np.int64)
    r = con.execute(f"SELECT DISTINCT (epoch(event_ts) // 60)::BIGINT AS m FROM read_parquet({files!r}, union_by_name = true) "
                    "WHERE symbol = ? AND known_ts <= ? AND event_ts >= ? AND event_ts <= ?", [probe, as_of, start, as_of]).fetchnumpy()["m"]
    return np.sort(np.asarray(r, dtype=np.int64))


def read_liquidations(root: Path, symbols: list[str], start: datetime, as_of: datetime, con) -> dict[str, pl.DataFrame]:
    files = recent_files(root / "liquidations" / "venue=bybit", start)
    return read_recent(con, files, "symbol, event_ts, side, price, size, known_ts", "symbol, event_ts, side, price, size", symbols, start,
                       as_of, table="liquidations")


def lake_funding(lake, symbols: list[str], as_of: datetime) -> dict[str, pl.DataFrame]:
    d = lake.read_asof("funding", as_of, symbols=symbols, start=as_of - timedelta(days=91), filters={"venue": "bybit"},
                       columns=["symbol", "event_ts", "rate", "known_ts"])
    return {sym: g.drop("symbol").sort("event_ts") for (sym,), g in d.group_by(["symbol"])} if d.height else {}


def read_account(root: Path, as_of: datetime, path: Path | None = None) -> dict:
    """Read-only hook for agent LIVE: `atx live status` writes the JSON file; this never calls an exchange endpoint."""
    p = path or (root / ACCOUNT_FILE)
    base = {"domain": "account", "as_of": as_of.isoformat(), "source": "atx live status (agent LIVE)", "file": str(p.relative_to(root)) if p.is_relative_to(root) else str(p),
            "expected_fields": ["as_of", "environment", "equity_usd", "day_pnl_usd", "trades_opened_today", "open_positions[symbol, side, entry, stop, take_profit, upl_usd]",
                                "open_orders", "limits{max_loss_per_trade_usd, daily_loss_stop_usd, max_entries_per_day, max_open, max_same_side, max_gross_usd}", "remaining{...}", "halted"]}
    if not p.is_file():
        return {**base, "status": "pending agent LIVE (no status file yet)"}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {**base, "status": "unreadable status file"}
    ts = d.get("as_of")
    if not ts or datetime.fromisoformat(ts.replace("Z", "+00:00")) > as_of:
        return {**base, "status": "status file newer than as_of or unstamped; not used"}
    return {**base, "status": "ok", "account": d}


# ---------------------------------------------------------------- digests

def _p(x, nd=1, sign=True):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


SHORT_WINDOW_D = 80.0


def _fpct(f: dict) -> str:
    """'p95', or 'p95/33d' when the funding window was shorter than SHORT_WINDOW_D days (READAUD D-XS-1)."""
    if f.get("pct") is None:
        return "-"
    w = f.get("window_days")
    return f"p{100 * f['pct']:.0f}" + (f"/{w:.0f}d" if w is not None and w < SHORT_WINDOW_D else "")


def _px(x):
    if x is None:
        return "-"
    return f"{x:,.0f}" if x >= 1000 else (f"{x:,.2f}" if x >= 10 else f"{x:.4g}")


def _usd(x):
    if x is None:
        return "-"
    x = float(x)
    return f"{x / 1e6:.1f}M" if abs(x) >= 1e6 else (f"{x / 1e3:.0f}k" if abs(x) >= 1e3 else f"{x:.0f}")


def _hm(ts: str | None) -> str:
    return ts[11:16] if ts else "-"


def digest_xs(x: dict) -> list[str]:
    b = x["basket"]
    toks = x["tokens"]
    L = [f"# XS {x['as_of'][:16]}Z (1h bars to {_hm(x['bar_close'])}) - {x['note']}",
         f"Crypto EW basket n={b['crypto_members']}: " + " | ".join(f"{k} {_p(v, 0)}bp" for k, v in b["crypto_ret_bp"].items())
         + (f"; TradFi EW n={b['tradfi_members']}: " + " | ".join(f"{k} {_p(v, 0)}" for k, v in b["tradfi_ret_bp"].items()) if b["tradfi_members"] else ""),
         ("rs = Delta ln(P / EW basket) in bp (sd = vol-standardised); fund = last-print run-rate ann % (pct of the 90d window; "
          "'/Nd' = the window was only N days); OI log %; basis 1e4 ln(mark/index)")]
    cells: dict[str, int] = {}
    for t in toks:
        c = t["regime"].get("cell")
        if c:
            cells[c] = cells.get(c, 0) + 1
    L.append("v0 cells: " + (", ".join(f"{k} x{v}" for k, v in sorted(cells.items(), key=lambda kv: -kv[1])) or "none") + f" (of {len(toks)}; others not in lake / short)")
    hdr = "| sym | sec | cell | rs1h | rs4h | rs24h (sd) | rs7d | fund run-rate ann% (pct) | OI24h | basis |"
    crypto = [t for t in toks if t["asset_class"] == "crypto" and t["rs_bp"].get("24h") is not None]
    crypto.sort(key=lambda t: -t["rs_bp"]["24h"])

    def row(t):
        f = t["funding"]
        pct = _fpct(f)
        return (f"| {t['symbol'][:-4]} | {t['sector'][:8]} | {t['regime'].get('cell') or '-'} | {_p(t['rs_bp'].get('1h'), 0)} | {_p(t['rs_bp'].get('4h'), 0)} | "
                f"{_p(t['rs_bp'].get('24h'), 0)} ({_p(t['rs_sigma'].get('24h'))}) | {_p(t['rs_bp'].get('7d'), 0)} | {_p(f.get('ann_pct_last'))} ({pct}) | "
                f"{_p(t['oi'].get('chg_pct', {}).get('24h'))} | {_p(t['basis_bp'].get('mark_index'))} |")
    L += ["## Strongest 24h (crypto)", hdr, "|" + "---|" * 10] + [row(t) for t in crypto[:7]]
    L += ["## Weakest 24h (crypto)", hdr, "|" + "---|" * 10] + [row(t) for t in crypto[-7:][::-1]]
    tf = [t for t in toks if t["asset_class"] == "tradfi" and t["rs_bp"].get("24h") is not None]
    if tf:
        tf.sort(key=lambda t: -t["rs_bp"]["24h"])
        L.append("TradFi rs24h vs TradFi basket: " + ", ".join(f"{t['symbol'][:-4]} {_p(t['rs_bp']['24h'], 0)}" for t in tf[:10]))
    fu = [t for t in toks if t["funding"].get("pct") is not None]
    fu.sort(key=lambda t: t["funding"].get("ann_pct_last") or 0.0)
    L.append("## Funding (ann %, + = longs pay; pct of the 90d window)")
    L.append("last / pred = last-print and predicted RUN-RATES, not holding costs (READAUD H-AUD-FREAD: 15-35 % of the last-print "
             "run-rate is paid over 24h-7d at decile extremes); 7d = settled sum x 365/7; dec24h = decay-adjusted next-24h cost "
             "(AR(1) 0.85 / 8h toward the window mean), annualised")

    def fline(t):
        f = t["funding"]
        return (f"{t['symbol'][:-4]} last {_p(f.get('ann_pct_last'))} pred {_p(f.get('ann_pct_predicted'))} 7d {_p(f.get('ann_pct_7d'))} "
                f"dec24h {_p(f.get('ann_pct_decay_24h'))} ({_fpct(f)})")
    L.append("Most negative: " + ", ".join(fline(t) for t in fu[:6]))
    L.append("Most positive: " + ", ".join(fline(t) for t in fu[::-1][:6]))
    short = [t for t in toks if t["funding"].get("window_days") is not None and t["funding"]["window_days"] < SHORT_WINDOW_D]
    if short:
        L.append(f"Funding window < {SHORT_WINDOW_D:.0f} d on {len(short)} tokens (young contract or paging failed): "
                 + ", ".join(f"{t['symbol'][:-4]} {t['funding']['window_days']:.0f}d" for t in sorted(short, key=lambda t: t["funding"]["window_days"])[:10]))
    oi = [t for t in toks if t["oi"].get("chg_pct", {}).get("24h") is not None]
    oi.sort(key=lambda t: -abs(t["oi"]["chg_pct"]["24h"]))
    L.append("OI 24h movers: " + ", ".join(f"{t['symbol'][:-4]} {_p(t['oi']['chg_pct']['24h'])}% (px {_p((t['ret_bp'].get('24h') or 0) / 100)}%)" for t in oi[:8]))
    ba = [t for t in toks if t["basis_bp"].get("mark_index") is not None]
    ba.sort(key=lambda t: -abs(t["basis_bp"]["mark_index"]))
    L.append("Basis extremes (mark vs index bp): " + ", ".join(f"{t['symbol'][:-4]} {_p(t['basis_bp']['mark_index'])}" for t in ba[:6]))
    L.append("## Sectors (mean rs bp 4h / 24h / 7d; funding ann % median; OI24h mean)")
    for s in x["sectors"][:12]:
        r = s["rs_bp_mean"]
        L.append(f"- {s['sector']} (n {s['n']}): {_p(r.get('4h'), 0)} / {_p(r.get('24h'), 0)} / {_p(r.get('7d'), 0)}; fund {_p(s['funding_ann_pct_median'])}; OI {_p(s['oi_24h_pct_mean'])}%")
    v3 = x.get("v3")
    if v3 and v3.get("stale"):           # DESKFIX-8 D-XS3-PIN: a line past the stale cut prints no bands
        L.append(f"## v3 context: line stale ({v3['id']}, {v3['age_min']:.0f} min old > {v3.get('stale_after_min', X.V3_STALE_MIN):.0f}); bands suppressed")
    elif v3:
        r4 = sorted((t for t in toks if t.get("v3") and t["v3"].get("rank_4h")), key=lambda t: t["v3"]["rank_4h"])
        L.append(f"## v3 context ({v3['id']}, {v3['age_min']:.0f} min old; low-vol ranking, not a signal, R-XS-2/3)")
        L.append("4h rel median top: " + ", ".join(f"{t['symbol'][:-4]} {_p(t['v3']['rel_4h_q50_bp'], 0)}" for t in r4[:5])
                 + " | bottom: " + ", ".join(f"{t['symbol'][:-4]} {_p(t['v3']['rel_4h_q50_bp'], 0)}" for t in r4[-5:]))
    else:
        L.append("## v3 context: no line known at as_of")
    fl = [t for t in toks if t["flags"]]
    L.append(f"## Flags ({len(fl)}; rules {x['flag_rules']}): geometry looks at these too")
    L += [f"- {t['symbol']}: " + "; ".join(t["flags"]) for t in fl[:12]]
    return L[:DIGEST_MAX]


def _lvl(r: dict) -> str:
    return f"{_px(r['price'])} {r['kind']} ({_p(r['dist_pct'], 2)}%, {_p(r['dist_atr_1h'])}A)"


def _zone_cards(syms: list[str], as_of: datetime) -> dict:
    """SRZ zone cards (research/reports/srz_stageA_2026-12-06.md) for the watched symbols only (~2-3 s each): touch odds
    from the frozen in-sample model, hold odds descriptive. Zones are places, not biases (H-SRZ-2/3/4/5)."""
    out: dict = {}
    if not syms:
        return out
    try:
        from ai_trader.research.srz.card import card_lines, zone_card
    except Exception as e:  # noqa: BLE001
        return {"status": f"unavailable: {type(e).__name__}"}
    for s in syms:
        try:
            c = zone_card(s, as_of)
            out[s] = {"card": c, "lines": card_lines(c)}
        except Exception as e:  # noqa: BLE001
            out[s] = {"card": {"symbol": s, "status": f"error {type(e).__name__}: {e}"[:160]}, "lines": [f"{s[:-4]} zones: error {type(e).__name__}"]}
    return out


def digest_geometry(g: dict) -> list[str]:
    L = [f"# Geometry {g['as_of'][:16]}Z - {g['note']}",
         ("Per token: price | ATR14 1h (% of price) | 24h POC [VAL-VAH] | 7d POC | largest est. liq cluster below (L) / above (S) (a model; "
          f"{G.LIQ_EST_LABEL}); then the "
          "nearest live levels (unswept swings, untouched leg origins, periods, profile, round) above / below: dist log %, A = 1h ATRs")]
    f = g.get("btc_field")
    if f:
        h1, h4 = f["horizons"].get("1h", {}), f["horizons"].get("4h", {})
        age = f", {f['line_age_min']:.0f} min old" if f.get("line_age_min") is not None else ""
        anc = f", anchor {_px(f.get('close'))}" + (f" ({f['anchor_off_pct']:+.2f}% vs now)" if f.get("anchor_off_pct") is not None else "")
        L.append(f"BTC field ({f['line']}, as of {str(f.get('line_as_of', ''))[11:16]}Z{age}{anc}, cell {f['cell']}): touch 1h +-1% "
                 f"{h1.get('p_touch', {}).get('+1%', 0):.0%}/{h1.get('p_touch', {}).get('-1%', 0):.0%}, "
                 f"4h +-1% {h4.get('p_touch', {}).get('+1%', 0):.0%}/{h4.get('p_touch', {}).get('-1%', 0):.0%}, +-2% {h4.get('p_touch', {}).get('+2%', 0):.0%}/"
                 f"{h4.get('p_touch', {}).get('-2%', 0):.0%} of the anchor (R-FLD-3: not direction)" + (f" STALE: {'; '.join(f['stale'])}" if f.get("stale") else ""))
    room = (DIGEST_MAX - len(L) - 1) // 2
    for t in g["tokens"][:room]:
        if "error" in t:
            L.append(f"- {t['symbol']}: error {t['error'][:80]}")
            continue
        a = t["atr14"]["1h"]
        p24, p7 = (t["profile"].get("24h") or {}), (t["profile"].get("7d") or {})
        lm = t.get("liq_map", {})
        lq = ""
        if lm.get("status") == "ok":
            lb, sa = lm["long_liq_below"][:1], lm["short_liq_above"][:1]
            lq = " | est liq (upper bound): " + (f"L {_px(lb[0]['price'])} ${_usd(lb[0]['est_usd'])}" if lb else "L -") + " / " + (f"S {_px(sa[0]['price'])} ${_usd(sa[0]['est_usd'])}" if sa else "S -")
        why = f" [{'; '.join(t['why'])}]" if t.get("why") else ""
        L.append(f"**{t['symbol'][:-4]}** {_px(t['price'])} | ATR1h {_px(a)} ({_p(100 * a / t['price'] if a else None, 2, False)}%) | "
                 f"24h POC {_px(p24.get('poc'))} [{_px(p24.get('val'))}-{_px(p24.get('vah'))}] | 7d POC {_px(p7.get('poc'))}{lq}{why}")
        n = t["nearest"]
        L.append("  up: " + "; ".join(_lvl(r) for r in n["above"][:3]) + " || dn: " + "; ".join(_lvl(r) for r in n["below"][:3]))
        zc = (g.get("zones") or {}).get(t["symbol"])
        if zc:
            c = zc["card"]
            if c.get("origin"):  # zones are measured from the last closed 1h bar, not the live price
                L.append(f"  zones from the {c['origin'][11:16]} close {_px(c['price'])} (SRZ: touch ~ vol model, zones break slightly more than random prices; places, not biases)")
            L += zc["lines"][1:]
    if len(g["tokens"]) > room:
        L.append(f"(+{len(g['tokens']) - room} more tokens in geometry.json: " + ", ".join(t["symbol"] for t in g["tokens"][room:]) + ")")
    return L[:DIGEST_MAX]


def _liq_cell(w: dict | None, cov: float | None) -> str:
    """'long/short' USD of one liquidation window; '?' where unknown (collector down), '~' when partly covered."""
    w = w or {}
    if w.get("long_usd") is None and cov is not None:
        return "?/?"
    return f"{_usd(w.get('long_usd'))}/{_usd(w.get('short_usd'))}" + ("~" if cov is not None and cov < 0.995 else "")


def digest_tape(t: dict) -> list[str]:
    cov24 = [((r.get("liq") or {}).get("coverage") or {}).get("24h") for r in t["tokens"]]
    cov24 = next((c for c in cov24 if c is not None), None)
    L = [f"# Tape {t['as_of'][:16]}Z - {t['note']}",
         ("liquidation coverage (collector alive): " + (f"{cov24:.2f} of the last 24 h" if cov24 is not None else "unknown")
          + ("; ~ = window partly uncovered, ? = no covered minute (downtime is unknown, not zero)" if cov24 is not None and cov24 < 0.995 else "")),
         "| sym | last | 1m | 5m | 15m | 1h | sprd bp | depth25 bid/ask | liq 1h L/S | liq 24h L/S | flow 15m imb (cov, lag s) | players |",
         "|" + "---|" * 12]
    for r in t["tokens"]:
        m = r["moves"].get("pct", {})
        b = r["book"]
        d25 = (b.get("depth_usd") or {}).get("25bp", {})
        lq = r["liq"]
        lcov = lq.get("coverage") or {}
        fw = (r["flow"].get("windows") or {}).get("15m", {})
        cl = " CLUSTER" if (lq.get("cluster_60m") or {}).get("fired") else ""
        pl_ = (r.get("players") or {}).get("pattern", "-")
        L.append(f"| {r['symbol'][:-4]} | {_px(r['price']['last'])} | {_p(m.get('1m'), 2)} | {_p(m.get('5m'), 2)} | {_p(m.get('15m'), 2)} | {_p(m.get('60m'), 2)} | "
                 f"{_p(b.get('spread_bp'), 2, False)} | {_usd(d25.get('bid'))}/{_usd(d25.get('ask'))}{'*' if d25.get('truncated') else ''} | "
                 f"{_liq_cell(lq.get('1h'), lcov.get('1h'))}{cl} | {_liq_cell(lq.get('24h'), lcov.get('24h'))} | "
                 f"{_p(fw.get('imbalance'), 2)} ({_p(fw.get('coverage'), 2, False)}, {r['flow'].get('lag_s', '-')}) | {pl_[:90]} |")
    L.append("moves = 100 ln(last / close m minutes ago); * = book received did not reach 25 bp; imb = (buy - sell)/(buy + sell) taker notional (flow_3s);"
             " liq L/S = liquidated longs / shorts USD; R-FLOW-2: never fade a CLUSTER within 60 min")
    return L[:DIGEST_MAX]


def digest_news(n: dict) -> list[str]:
    c = n["collector"]
    L = [f"# News {n['as_of'][:16]}Z - {n['note']}",
         (f"Collector: last poll {c.get('last_collect') or 'never'}, last new item {c['last_item_seen'] or 'never'}"
          f"{' (STALE: no successful poll in 45 min; start scripts/desk_collect.py)' if c['stale'] else ''}; "
          f"24h items {n['counts_24h']['items']} by feed {n['counts_24h']['by_feed']}"),
         "Tickers in 24h headlines: " + ", ".join(f"{k} {v}" for k, v in list(n["counts_24h"]["by_ticker"].items())[:12])]
    L.append("## Latest headlines (published MM-DD HH:MM UTC, feed, tone, tickers; all first seen <= as_of)")
    for r in n["items"][:15]:
        pt = r.get("pub_ts") or r["seen_ts"]
        L.append(f"- {pt[5:16]} {r['feed']} {_p(r.get('tone'), 2)} {','.join(r.get('tickers') or []) or '-'}: {(r.get('title') or '')[:110]}")
    L.append("## Scheduled next 24h (calendar / events table)")
    L += [f"- {e['ts'][5:16]} [{e.get('importance', e.get('kind', ''))}] {e['name']}" for e in n["scheduled_24h"][:8]] or ["- none known (calendar files: " + ", ".join(n["calendar_coverage"]) + ")"]
    L.append("## Recurring next 24h")
    fu = [e for e in n["recurring_24h"] if e.get("kind") == "funding"]
    if fu:
        L.append("- funding settlements (UTC, n perps): " + ", ".join(f"{e['ts'][11:16]} ({e['name'].split('(')[1].split()[0]})" for e in fu))
    L += [f"- {e['ts'][5:16]} {e['name']}" for e in n["recurring_24h"] if e.get("kind") != "funding"][:8]
    o = n.get("options", {})
    L.append("## Deribit options (OI by expiry; max pain; put/call OI)")
    for cur, v in (o.items() if isinstance(o, dict) and o.get("status") is None else []):
        for e in (v.get("expiries") or [])[:2]:
            L.append(f"- {cur} {e['expiry'][:10]} ({e['hours_to']:.0f}h): OI ${_usd(e['oi_usd'])}, P/C {e['put_call_oi']}, max pain {_px(e['max_pain'])}, "
                     f"top C {[x['strike'] for x in e['top_call_strikes']]} P {[x['strike'] for x in e['top_put_strikes']]}")
    fg, al = n["fear_greed"], n["alt_attention"]
    L.append(f"Fear & Greed: {fg.get('value', '-')} ({fg.get('day', '-')}; prev {fg.get('prev_7', [])}) | attention: "
             + (", ".join(f"{k} {al.get(k)}" for k in ("wp_btc", "wp_ind", "hn_story", "hn_comment")) if al.get("status") == "ok" else al.get("status", "-")))
    return L[:DIGEST_MAX]


def digest_sentiment(s: dict) -> list[str]:
    src = (s.get("method") or {}).get("sources") or "-"
    L = [f"# Sentiment {s['as_of'][:16]}Z - {s['reddit']} - sources: {src} - {s['note']}",
         f"Keys: {s['keys']}; collected since {s['collected_since'] or 'never'}; last collect {s['last_collect'] or 'never'}; items {s['items_known']} (reddit {s['reddit_items_known']})",
         f"Method: {s['method']['z']}; tone {s['method']['tone']}",
         f"Rising: {', '.join(s['rising']) or '-'} | Falling: {', '.join(s['falling']) or '-'}",
         "| ticker | mentions 24h | reddit | news | tone 24h | /h recent | z mentions | z tone | trend | baseline h |", "|" + "---|" * 10]
    for r in s["tickers"][:20]:
        if r["mentions_24h"] == 0:
            continue
        L.append(f"| {r['ticker']} | {r['mentions_24h']} | {r['reddit_24h']} | {r['news_24h']} | {_p(r['tone_24h'], 2)} | {r['mentions_recent_per_h'] if r['mentions_recent_per_h'] is not None else '-'} | "
                 f"{_p(r['z_mentions'])} | {_p(r['z_tone'])} | {r['trend']} | {r['baseline_hours']} |")
    return L[:DIGEST_MAX]


def digest_account(a: dict) -> list[str]:
    L = [f"# Account {a['as_of'][:16]}Z - {a['status']}", f"Source: {a['source']} via {a['file']} (read-only; no exchange call from the desk layer)"]
    acc = a.get("account")
    if acc:
        L.append(f"equity {acc.get('equity_usd')} | day pnl {acc.get('day_pnl_usd')} | trades today {acc.get('trades_opened_today')} | halted {acc.get('halted')}")
        for p in (acc.get("open_positions") or [])[:5]:
            L.append(f"- {p.get('symbol')} {p.get('side')} entry {p.get('entry')} stop {p.get('stop')} tp {p.get('take_profit')} upl {p.get('upl_usd')}")
        L.append(f"remaining: {acc.get('remaining')}")
    return L


# ---------------------------------------------------------------- run

def _vec(results: list, items: list[str], what: str, errors: list) -> dict:
    out = {}
    for s, r in zip(items, results, strict=True):
        if isinstance(r, Exception):
            errors.append(f"{what} {s}: {type(r).__name__}: {str(r)[:100]}")
        else:
            out[s] = r
    return out


def run(root: Path | None = None, *, out_root: Path | None = None, watch: list[str] | None = None, n_xs: int = N_XS, n_geo: int = N_GEO,
        n_tape: int = N_TAPE, http: Http | None = None, write: bool = True, log=print) -> dict:
    from ai_trader.core.config import load

    root = root or load().root
    t0 = time.monotonic()
    started = datetime.now(UTC)
    timings, errors = {}, []
    http = http or Http()
    by = Bybit(http)
    lake = _lake()

    def lap(k, t=[t0]):  # noqa: B006
        timings[k] = round(time.monotonic() - t[0], 2)
        t[0] = time.monotonic()

    tickers, tk_known = by.tickers()
    instruments = by.instruments()
    universe = X.select_universe(tickers, instruments, n_xs)
    syms = [u["symbol"] for u in universe]
    lap("universe")
    # lake first (bulk, local): 1h bars (regime, RS, 4h / 1d resamples), funding history
    t_lake = datetime.now(UTC)
    lb = lake_bars_1h(lake, syms, t_lake)
    lfund = lake_funding(lake, syms, t_lake)
    hour = t_lake.replace(minute=0, second=0, microsecond=0)
    fresh = {s for s, b in lb.items() if b.height >= 400 and b["close_ts"].max() >= hour}
    fund_fresh = {s for s, f in lfund.items() if f.height and f["event_ts"].max() >= t_lake - timedelta(hours=9)}
    regimes = X.regime_cells(lb, t_lake)
    lap("lake_bars_regime")
    need1h = [s for s in syms if s not in fresh]
    needf = [s for s in syms if s not in fund_fresh]
    b1h = {s: lb[s].tail(400) for s in fresh}
    b1h.update(_vec(pmap(lambda s: by.kline(s, "1h", 400), need1h), need1h, "kline1h", errors))
    fund = {s: lfund[s] for s in fund_fresh}
    # REST perps: paged back to 91 days through the per-symbol cache (READAUD D-XS-1: one 200-print page was 22-66 days)
    rest_fund, _fi = FC.funding_rest(by, root, needf, t_lake, pmap=pmap, errors=errors, write=write)
    fund.update(rest_fund)
    fund_rest_info = {"symbols": len(needf), "pages": sum(m.get("pages", 0) for m in _fi.values()),
                      "incomplete": sorted(s for s, m in _fi.items() if m.get("reached") in ("max_pages", "error"))}
    oi = _vec(pmap(lambda s: by.open_interest(s, "1h", 200), syms), syms, "oi", errors)
    lap("xs_rest")
    v3 = X.v3_context(X.read_v3_lines(root / "data" / "journal" / "live_xs_v3", t_lake), t_lake)
    ysec = X.load_sectors(root)
    pre = X.build_xs(datetime.now(UTC), universe, b1h, fund, oi, ticker_known=tk_known, regimes=regimes, v3=v3, yaml_sectors=ysec)
    flagged = [t["symbol"] for t in pre["tokens"] if t["flags"]]
    watch = [w.upper() for w in (watch or []) if w.upper() in syms]
    reasons: dict[str, list[str]] = {}
    for i, s in enumerate(syms):
        if i < n_geo:
            reasons.setdefault(s, []).append(f"top{n_geo} turnover")
    for t in pre["tokens"]:
        if t["flags"]:
            reasons.setdefault(t["symbol"], []).extend(t["flags"])
    for w in watch:
        reasons.setdefault(w, []).append("watch")
    acc_pre = read_account(root, datetime.now(UTC))
    pos = [p.get("symbol") for p in ((acc_pre.get("account") or {}).get("open_positions") or []) if p.get("symbol") in syms]
    for p in pos:
        reasons.setdefault(p, []).append("open position")
    geo_syms = list(dict.fromkeys(syms[:n_geo] + flagged + watch + pos))[:MAX_GEO]
    tape_syms = list(dict.fromkeys(syms[:n_tape] + watch + pos + flagged))[:MAX_TAPE]
    lap("select")

    def geo_fetch(s):
        out = {"1m": by.kline_n(s, "1m", 1440), "15m": by.kline(s, "15m", 1000)}
        if s in lb and lb[s].height >= 24 * 120:        # 4h / 1d from the lake's 1h bars (exact OHLCV aggregation)
            out["4h"], out["1d"] = resample(lb[s], "4h"), resample(lb[s], "1d")
        else:
            out["4h"], out["1d"] = by.kline(s, "4h", 500), by.kline(s, "1d", 400)
        return out
    gb = _vec(pmap(geo_fetch, geo_syms), geo_syms, "geometry bars", errors)
    lap("geo_rest")
    books = _vec(pmap(lambda s: by.orderbook(s, 200), tape_syms), tape_syms, "orderbook", errors)
    need1m = [s for s in tape_syms if s not in gb]
    k1m = {s: gb[s]["1m"] for s in tape_syms if s in gb}
    k1m.update(_vec(pmap(lambda s: by.kline(s, "1m", 70), need1m), need1m, "kline1m", errors))
    der = Deribit(http)
    opts = {}
    for cur in ("BTC", "ETH"):
        try:
            opts[cur] = der.option_book(cur)
        except Exception as e:  # noqa: BLE001
            errors.append(f"deribit {cur}: {e}"[:160])
    lap("tape_rest")

    as_of = max(http.last_known or started, datetime.now(UTC))      # the data cut: every fetch above is <= as_of
    try:
        liq = read_liquidations(lake.root, tape_syms, as_of - timedelta(hours=24), as_of, lake.con)
    except Exception as e:  # noqa: BLE001
        liq = {}
        errors.append(f"lake liquidations: {e}"[:160])
    try:
        alive_min = read_alive_minutes(lake.root, as_of - timedelta(hours=24), as_of, lake.con)
    except Exception as e:  # noqa: BLE001
        alive_min = None                 # coverage unknown: the tape card says so
        errors.append(f"lake flow_3s alive minutes: {e}"[:160])
    try:
        flow = read_flow_3s(lake.root, tape_syms, as_of - timedelta(minutes=61), as_of, lake.con)
    except Exception as e:  # noqa: BLE001
        flow = {}
        errors.append(f"lake flow_3s: {e}"[:160])
    dv = {}
    from ai_trader.live.players import DVOL_ENTITY, dvol

    for s in DVOL_ENTITY:
        try:
            dv[s] = dvol(s, as_of, lake)
        except Exception as e:  # noqa: BLE001
            errors.append(f"dvol {s}: {e}"[:120])
    players = {s: T.player_read(as_of, regimes.get(s), funding=fund.get(s), oi=oi.get(s), liq=liq.get(s), dvol=dv.get(s), alive_min=alive_min)
               for s in tape_syms}
    lap("lake_tape")

    tk = {u["symbol"]: u["ticker"] for u in universe}
    xs = X.build_xs(as_of, universe, b1h, fund, oi, ticker_known=tk_known, regimes=regimes, v3=v3, yaml_sectors=ysec)
    lap("xs")
    gtoks = {}
    for s in geo_syms:
        if s in gb:
            last = float(tk[s]["lastPrice"])
            gtoks[s] = {"price": last, "bars": {**gb[s], "1h": b1h.get(s)}, "oi": oi.get(s)}
    btc_px = float(tk["BTCUSDT"]["lastPrice"]) if tk.get("BTCUSDT", {}).get("lastPrice") else None
    field = G.field_card(root / "data" / "journal" / "live_nn", as_of, price=btc_px)
    geo = G.build_geometry(as_of, gtoks, field=field, reasons=reasons)
    geo["zones"] = _zone_cards(watch[:4], as_of)
    lap("geometry")
    tape = T.build_tape(as_of, {s: {"ticker": tk[s], "ticker_known": tk_known, "k1m": k1m.get(s), "book": books.get(s), "liq": liq.get(s),
                                    "flow": flow.get(s), "players": players.get(s)} for s in tape_syms}, reasons=reasons, alive_min=alive_min)
    lap("tape")
    # funding settlements in the window: next + k * interval per perp
    ft = []
    for t in xs["tokens"]:
        if t.get("next_funding_ts") and t["funding"].get("interval_h"):
            nx = datetime.fromisoformat(t["next_funding_ts"])
            for k in range(25):
                tt = nx + timedelta(hours=k * t["funding"]["interval_h"])
                if tt > as_of + timedelta(hours=24):
                    break
                ft.append(tt.isoformat())
    fcount: dict[str, int] = {}
    for x in ft:
        fcount[x] = fcount.get(x, 0) + 1
    options = {cur: N.option_expiries(b, as_of, kt) for cur, (b, kt) in opts.items()}
    store = S.store_root(root)
    news = N.build_news(as_of, store, root=root, lake=lake, funding_times=sorted(fcount.items()), options=options)
    bases = {X.base_of(s): s for s in syms}
    sent = S.build_sentiment(as_of, store, bases)
    acct = read_account(root, as_of)
    lap("news_sentiment")
    domains = {"xs": xs, "geometry": geo, "news": news, "sentiment": sent, "tape": tape, "account": acct}
    digests = {"xs": digest_xs(xs), "geometry": digest_geometry(geo), "news": digest_news(news), "sentiment": digest_sentiment(sent),
               "tape": digest_tape(tape), "account": digest_account(acct)}
    try:   # the latest 72 h challenge card set known at as_of (python -m ai_trader.desk.challenge; read-only here)
        from ai_trader.desk.challenge import compact_section

        digests["challenge"] = compact_section(root, as_of)
    except Exception as e:  # noqa: BLE001
        errors.append(f"challenge section: {type(e).__name__}: {str(e)[:100]}")
    feeds_json = None
    try:   # desk_start.sh loop liveness (python -m ai_trader.ops.liveness; read-only, ~0.5 s): RED feeds every cycle
        from ai_trader.ops import liveness

        fres = liveness.check(root)
        digests["feeds"], feeds_json = liveness.digest(fres), liveness.to_json(fres)
    except Exception as e:  # noqa: BLE001
        errors.append(f"feeds section: {type(e).__name__}: {str(e)[:100]}")
        digests["feeds"] = ["# Feeds (liveness)", f"liveness check failed: {type(e).__name__}: {str(e)[:160]}"]
    lap("feeds")
    out_root = out_root or (root / "research" / "desk")
    snap_dir = out_root / as_of.strftime("%Y-%m-%d") / as_of.strftime("%H%M")
    index = {"desk_version": DESK_VERSION, "as_of": as_of.isoformat(), "started": started.isoformat(), "snapshot": snap_dir.relative_to(root).as_posix() if snap_dir.is_relative_to(root) else str(snap_dir),
             "universe": len(syms), "geometry_tokens": geo_syms, "tape_tokens": tape_syms, "http_calls": http.calls,
             "funding_rest": fund_rest_info, "runtime_s": round(time.monotonic() - t0, 1), "timings_s": timings, "errors": errors,
             "point_in_time": "every domain built at as_of = the data cut after the last network response"}
    if write:
        snap_dir.mkdir(parents=True, exist_ok=True)
        for k, v in domains.items():
            (snap_dir / f"{k}.json").write_text(json.dumps(v, default=str, separators=(",", ":")), encoding="utf-8")
            (snap_dir / f"{k}.md").write_text("\n".join(digests[k]) + "\n", encoding="utf-8")
        if "challenge" in digests:
            (snap_dir / "challenge.md").write_text("\n".join(digests["challenge"]) + "\n", encoding="utf-8")
        (snap_dir / "feeds.md").write_text("\n".join(digests["feeds"]) + "\n", encoding="utf-8")
        if feeds_json is not None:
            (snap_dir / "feeds.json").write_text(json.dumps(feeds_json, default=str, indent=1), encoding="utf-8")
        index["runtime_s"] = round(time.monotonic() - t0, 1)
        (snap_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
        (out_root / "LATEST.json").write_text(json.dumps({"snapshot": index["snapshot"], "as_of": index["as_of"]}, indent=1), encoding="utf-8")
    log(f"desk snapshot {index['snapshot']} as_of {as_of:%H:%M:%S}Z in {index['runtime_s']}s, {http.calls} calls, {len(errors)} errors")
    return {"index": index, "domains": domains, "digests": digests, "dir": snap_dir}


__all__ = ["digest_geometry", "digest_news", "digest_sentiment", "digest_tape", "digest_xs", "read_account", "read_flow_3s", "run"]
