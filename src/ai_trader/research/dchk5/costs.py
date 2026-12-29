"""D-FEE-1, D-FEE-2, D-PB-1, D-INST-1: fee classes, realised fees, paper funding, instrument-rule stability."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import polars as pl
import yaml

from ai_trader.research.dchk5 import common as C
from ai_trader.research.readaud import common as RC

ROOT = C.ROOT
LAKE_AS_OF = C.utc(2026, 12, 29, 9, 0)


def fees_yaml() -> dict:
    return yaml.safe_load((ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))


def instruments() -> pl.DataFrame:
    """Every lake instruments snapshot row (Lake.read_asof keeps only the newest row per symbol, so the history is read
    from the partition files directly), filtered to known_ts <= LAKE_AS_OF and category linear."""
    fs = sorted((ROOT / "data" / "lake" / "instruments" / "venue=bybit").glob("*.parquet"))
    d = pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed")
    return d.filter((pl.col("category") == "linear") & (pl.col("known_ts") <= LAKE_AS_OF)).with_columns(pl.col("symbol_type").fill_null(""))


def paper_class(st: str) -> str:
    """crates/atx/src/exec_intents.rs:380-385."""
    return "crypto" if st == "" else "tradfi"


def live_class(st: str) -> str:
    """crates/atx/src/live.rs:1085."""
    return "crypto" if st in ("", "innovation") else "tradfi"


def _fills_exec() -> list[dict]:
    out = []
    for p in sorted(ROOT.glob("data/exec/**/fills.jsonl")):
        for x in C.jsonl(p):
            x["_book"] = p.parent.relative_to(ROOT).as_posix()
            out.append(x)
    return out


def d_fee_2() -> dict:
    ins = instruments()
    fy = fees_yaml()
    ovr = fy.get("symbols") or {}
    newest_ts = ins["event_ts"].max()
    new = ins.filter(pl.col("event_ts") == newest_ts)
    st_new = {s: (t or "") for s, t in zip(new["symbol"].to_list(), new["symbol_type"].to_list(), strict=True)}
    ever = defaultdict(set)
    for s, t in zip(ins["symbol"].to_list(), ins["symbol_type"].to_list(), strict=True):
        ever[s].add(t or "")
    diff_new = sorted(s for s, t in st_new.items() if paper_class(t) != live_class(t) and s not in ovr)
    diff_ever = sorted(s for s, ts in ever.items() if any(paper_class(t) != live_class(t) for t in ts) and s not in ovr)
    by_type = Counter(st_new.values())
    fills = _fills_exec()
    hit = [f for f in fills if f.get("symbol") in set(diff_ever)]
    intents = []
    for p in sorted((ROOT / "data" / "exec" / "paper_book" / "intents").glob("*.jsonl")):
        intents += C.jsonl(p)
    ih = [i for i in intents if i.get("symbol") in set(diff_ever)]
    cr, tf = fy["classes"]["crypto"], fy["classes"]["tradfi"]
    rt_gap_peg = (cr["maker_bps"] + cr["taker_bps"] + cr["slippage_bps"]) - (tf["maker_bps"] + tf["taker_bps"] + tf["slippage_bps"])
    rt_gap_mkt = (cr["taker_bps"] + cr["slippage_bps"]) * 2 - (tf["taker_bps"] + tf["slippage_bps"]) * 2
    return {"result": "mismatch" if diff_ever else "match", "bug": bool(diff_ever), "latent": not hit and not ih,
            "newest_snapshot": newest_ts, "newest_symbols": len(st_new), "newest_by_symbol_type": dict(by_type),
            "class_differs_newest": len(diff_new), "class_differs_ever": len(diff_ever), "examples": diff_new[:30],
            "fees_yaml_symbol_overrides": len(ovr), "exec_fills_total": len(fills), "exec_fills_on_affected": len(hit),
            "paper_intents_total": len(intents), "paper_intents_on_affected": len(ih),
            "round_trip_under_cost_bp_limit_entry": rt_gap_peg, "round_trip_under_cost_bp_market_entry": rt_gap_mkt,
            "paper_path": "crates/atx/src/exec_intents.rs:380-385 (lake symbol_type non-empty -> tradfi; the bars_dir instruments.json branch sets no class)",
            "live_path": "crates/atx/src/live.rs:1084-1086 ('' or innovation -> crypto)",
            "other_readers": "readaud.common.TRADFI_TYPES (research) also counts innovation as TradFi; desk/xs.py:44 does not"}


def d_fee_1() -> dict:
    fy = fees_yaml()
    ins = instruments().sort("known_ts")
    types: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    for s, t, k in zip(ins["symbol"].to_list(), ins["symbol_type"].to_list(), ins["known_ts"].to_list(), strict=True):
        types[s].append((k, t or ""))
    seen, rows = set(), []
    no_fee = Counter()
    raw = 0
    for p in sorted(ROOT.glob("data/journal*/**/fill.jsonl")):
        for x in C.jsonl(p):
            env = x.get("environment")
            if "journal_mainnet" in p.as_posix():
                env = env or "mainnet"
            if env != "mainnet":
                continue
            if "exec_fee" not in x or x.get("exec_qty") in (None, 0) or not x.get("exec_price"):
                no_fee[p.parent.parent.name if "journal_mainnet" not in p.as_posix() else "journal_mainnet"] += 1
                continue
            raw += 1
            k = x.get("exec_id") or (x.get("order_id"), x.get("exec_ms"), x.get("exec_qty"))
            if k in seen:
                continue
            seen.add(k)
            rows.append(x)
    out = []
    for x in rows:
        s = x["symbol"]
        t_ms = x.get("exec_ms")
        t = datetime.fromtimestamp(t_ms / 1000, tz=C.utc(2000, 1, 1).tzinfo) if t_ms else None
        st = ""
        for k, v in types.get(s, []):
            if t is None or k <= t:
                st = v
        cls = live_class(st)
        yml = fy["classes"][cls]["maker_bps" if x.get("is_maker") else "taker_bps"]
        real = 1e4 * float(x["exec_fee"]) / (float(x["exec_price"]) * float(x["exec_qty"]))
        fr = x.get("fee_rate")
        out.append({"symbol": s, "cls": cls, "symbol_type": st, "maker": bool(x.get("is_maker")), "real_bp": real,
                    "fee_rate_bp": 1e4 * float(fr) if fr is not None else None, "yaml_bp": yml, "gap": real - yml})
    df = pl.DataFrame(out) if out else pl.DataFrame()
    res = {"result": "descriptive", "bug": False, "mainnet_fills_with_fee": len(out), "raw_fill_lines_with_fee": raw, "mainnet_fills_without_fee_field": dict(no_fee)}
    if out:
        mis = df.filter(pl.col("gap").abs() > 0.1)
        res.update({"result": "mismatch" if mis.height else "match", "bug": bool(mis.filter(pl.col("gap") > 0.1).height),
                    "fills_gap_gt_0p1bp": mis.height, "above_yaml": mis.filter(pl.col("gap") > 0).height, "below_yaml": mis.filter(pl.col("gap") < 0).height,
                    "by_class_maker": df.group_by(["cls", "maker"]).agg(pl.len().alias("n"), pl.col("real_bp").median().alias("real_med"),
                                                                       pl.col("yaml_bp").first().alias("yaml"), (pl.col("gap").abs() > 0.1).sum().alias("mis")).sort(["cls", "maker"]).to_dicts(),
                    "fee_rate_field_vs_realised_max_abs_bp": float((df.filter(pl.col("fee_rate_bp").is_not_null())["fee_rate_bp"] - df.filter(pl.col("fee_rate_bp").is_not_null())["real_bp"]).abs().max())
                    if df.filter(pl.col("fee_rate_bp").is_not_null()).height else None,
                    "mismatch_symbols": mis.group_by(["symbol", "cls", "maker"]).agg(pl.len().alias("n"), pl.col("real_bp").median().alias("real_med"),
                                                                                    pl.col("yaml_bp").first().alias("yaml")).sort("n", descending=True).head(20).to_dicts(),
                    "symbols": df["symbol"].n_unique()})
    res["note"] = ("data/journal_mainnet fill lines are MM markout records without fee fields; realised fees come from atx live fills "
                   "(data/journal/live/*/fill.jsonl, environment mainnet, de-duplicated by exec_id)")
    return res


# ------------------------------------------------------------------------------------------------ D-PB-1
def _funding(symbols: list[str]) -> pl.DataFrame:
    return RC.lake_funding(symbols, C.utc(2025, 1, 1), as_of=LAKE_AS_OF)


def _close_1h(symbols: list[str]) -> pl.DataFrame:
    return RC.lake().read_asof("bars", LAKE_AS_OF, symbols=symbols, start=C.utc(2025, 6, 1),
                               filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["symbol", "event_ts", "close"]).sort(["symbol", "event_ts"])


def _fund_sum(f: pl.DataFrame, b: pl.DataFrame, sym: str, t0: int, t1: int, px0: float) -> tuple[float, float, int]:
    """(sum rate, sum rate x price, n) over settlements with event_ts in (t0, t1] (ms)."""
    x = f.filter((pl.col("symbol") == sym) & (pl.col("event_ts").dt.epoch("ms") > t0) & (pl.col("event_ts").dt.epoch("ms") <= t1))
    if x.height == 0:
        return 0.0, 0.0, 0
    tms = x["event_ts"].dt.epoch("ms").to_numpy()
    r = x["rate"].to_numpy().astype(float)
    bb = b.filter(pl.col("symbol") == sym)
    if bb.height:
        bt = bb["event_ts"].dt.epoch("ms").to_numpy() + 3_600_000       # bar close time
        j = np.searchsorted(bt, tms, side="right") - 1
        px = np.where(j >= 0, bb["close"].to_numpy()[np.clip(j, 0, None)], px0)
    else:
        px = np.full(len(r), px0)
    return float(r.sum()), float((r * px).sum()), int(len(r))


def d_pb_1(stream_trades: list[dict] | None = None) -> dict:
    src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "crates" / "at-exec" / "src").glob("*.rs")))
    fund_terms = len(re.findall(r"fund", src, re.I))
    trades, opens = [], []
    for p in sorted(ROOT.glob("data/exec/**/trades.jsonl")):
        for x in C.jsonl(p):
            x["_book"] = p.parent.relative_to(ROOT).as_posix()
            trades.append(x)
    pos = C.read_json(ROOT / "data" / "exec" / "paper_book" / "paper" / "ai" / "positions.json") or {}
    asof_ms = C.ms(C.utc(2026, 12, 29, 8, 9))
    for x in pos.get("positions", []):
        opens.append({**x, "closed_ts": asof_ms, "_book": "data/exec/paper_book/paper/ai (open, marked)"})
    syms = sorted({t["symbol"] for t in trades + opens} | {t["symbol"] for t in (stream_trades or [])})
    f, b = _funding(syms), _close_1h(syms)
    rows = []
    for t in trades + opens:
        sd = 1 if t["side"] in ("long", "buy", 1) else -1
        sr, srp, n = _fund_sum(f, b, t["symbol"], int(t["opened_ts"]), int(t["closed_ts"]), float(t["entry_price"]))
        fusd = -sd * float(t["qty"]) * srp
        rows.append({"book": t["_book"], "symbol": t["symbol"], "strategy": t.get("strategy"), "side": sd, "settlements": n, "funding_usd": fusd,
                     "risk_usd": t.get("risk_usd"), "funding_R": fusd / float(t["risk_usd"]) if t.get("risk_usd") else None,
                     "r_multiple_booked": t.get("r_multiple", t.get("unrealised_r")), "open": "open" in t["_book"]})
    srows = []
    if stream_trades:
        from ai_trader.agent.trend_sleeves import _costs

        c = _costs()
        c_in, c_out = (c["maker"] + c["peg_slip"]) / 1e4, (c["taker"] + c["slip"]) / 1e4
        for t in stream_trades:
            sr, srp, n = _fund_sum(f, b, t["symbol"], int(t["entry_ms"]), int(t["exit_ms"]), float(t["entry"]))
            den = abs(t["entry"] - t["stop"]) + t["entry"] * (c_in + c_out)
            srows.append({"sleeve": t["sleeve"], "symbol": t["symbol"], "side": t["side"], "settlements": n, "funding_R": -t["side"] * srp / den, "R": t["R"]})

    def summ(rs, key="funding_R"):
        v = np.array([r[key] for r in rs if r.get(key) is not None], dtype=float)
        if not len(v):
            return {"n": 0}
        return {"n": int(len(v)), "mean": float(v.mean()), "sum": float(v.sum()), "min": float(v.min()), "max": float(v.max()),
                "share_abs_gt_0p05": float((np.abs(v) > 0.05).mean())}
    return {"result": "mismatch" if fund_terms == 0 else "match", "bug": fund_terms == 0, "at_exec_fund_mentions": fund_terms,
            "paper_trades": summ([r for r in rows if not r["open"]]), "paper_open_marked": summ([r for r in rows if r["open"]]),
            "paper_rows": rows, "stream_closed": summ(srows),
            "stream_by_sleeve": {k: summ([r for r in srows if r["sleeve"] == k]) for k in sorted({r["sleeve"] for r in srows})},
            "stream_rows": srows, "stream_net_r_has_funding": False,
            "note": "funding P&L = -side x qty x sum(rate x 1h close at settlement), settlements in (open, close]; stream: same per unit over net_r's denominator"}


def stream_trades_now() -> list[dict]:
    """The H-WS16-15 stream as the monitor sees it (peg results from the cached peg_checks.json, no writes)."""
    from ai_trader.agent import trend_sleeves as TS

    as_of = C.utc(2026, 12, 29, 8, 9)
    peg = TS.PegChecker(as_of, ROOT / "data" / "models" / "risk" / "trend_sleeves" / "peg_checks.json", write=False)
    st = TS.stream(as_of, peg=peg)
    out = []
    for name, v in st.items():
        out += [{**t, "sleeve": name} for t in v["closed"]]
    return out


# ------------------------------------------------------------------------------------------------ D-INST-1
def d_inst_1() -> dict:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    ins = instruments().filter(pl.col("symbol").is_in(list(UNIVERSE_L))).sort(["symbol", "event_ts"])
    cols = ["tick_size", "qty_step", "min_notional", "min_qty"]
    changes, gaps = [], []
    snaps = sorted(set(ins["event_ts"].to_list()))
    for s in UNIVERSE_L:
        d = ins.filter(pl.col("symbol") == s)
        prev = None
        for r in d.iter_rows(named=True):
            if prev is not None:
                for c in cols:
                    if r[c] != prev[c]:
                        changes.append({"symbol": s, "field": c, "from": prev[c], "to": r[c], "between": [prev["event_ts"], r["event_ts"]]})
            prev = r
    for a, b in zip(snaps[:-1], snaps[1:], strict=True):
        if (b - a).total_seconds() > 36 * 3600:
            gaps.append({"from": a, "to": b, "hours": round((b - a).total_seconds() / 3600, 1)})
    return {"result": "mismatch" if changes else "match", "bug": False, "snapshots": len(snaps), "first": snaps[0] if snaps else None,
            "last": snaps[-1] if snaps else None, "symbols": int(ins["symbol"].n_unique()), "rows": ins.height, "rule_changes": changes,
            "snapshot_gaps_gt_36h": gaps, "rest_rules_recorded": "none found in the journals (atx live does not journal instrument rules)"}
