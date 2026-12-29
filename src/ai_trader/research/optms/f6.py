"""H-OPTMS-6 (FORWARD, frozen with the OPTMS code commit): effective / true quoted half-spread of 7-day ATM screen prints on
the deribit_rec recorder, first 45 valid days from 2026-12-30.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optms.f6 collect   # cache completed days (idempotent)
    ... f6 status                                                                            # counts only
    ... f6 read                                                                              # refuses before 45 valid days

The recorder keeps 60 days; `collect` must run at least once every 50 days (any agent / the desk; no loop is added). The
cache is data/research/optms/f6_daily.parquet. `status` prints counts only (no statistic). Definitions:
research/hypotheses_pending/OPTMS.yaml (H-OPTMS-6). Point in time: trades known at max(event_ts, recv_ts) <= as_of, tob rows
with snap_ts <= as_of; the quote is strictly before the print (snap_ts < event_ts, within 120 s).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta

import duckdb
import numpy as np
import polars as pl

from ai_trader.research.optms import common as C

REC = C.ROOT / "data" / "research" / "deribit_rec"
CACHE = C.OUT / "f6_daily.parquet"
START = date(2026, 12, 30)
N_READ = 45
BACKSTOP = date(2027, 12, 31)
MAX_GAP_S = 1800.0


def _files(kind: str, coin: str, d: date) -> list[str]:
    p = REC / kind / f"{d:%Y-%m-%d}"
    return sorted(str(x) for x in p.glob(f"{coin}_*.parquet")) if p.is_dir() else []


def _q(sql: str, params: list) -> pl.DataFrame:
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone='UTC'")
        con.execute("SET memory_limit='300MB'")
        con.execute("SET threads=1")
        return pl.from_arrow(con.execute(sql, params).to_arrow_table())
    finally:
        con.close()


def trades(coin: str, d: date, as_of: datetime) -> pl.DataFrame:
    fs = _files("trades", coin, d)
    if not fs:
        return pl.DataFrame()
    s, e = datetime(d.year, d.month, d.day, tzinfo=UTC), datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1)
    df = _q("SELECT * FROM read_parquet(?, union_by_name = true) WHERE event_ts >= ? AND event_ts < ? AND greatest(event_ts, recv_ts) <= ?",
            [fs, s, e, as_of])
    if df.height == 0:
        return df
    return df.sort("recv_ts", "event_ts").unique("trade_id", keep="first", maintain_order=True).sort("event_ts")


def tob(coin: str, d: date, instruments: list[str], as_of: datetime) -> pl.DataFrame:
    fs = _files("tob", coin, d - timedelta(days=1))[-1:] + _files("tob", coin, d)   # + last hour of the previous day
    if not fs or not instruments:
        return pl.DataFrame()
    s = datetime(d.year, d.month, d.day, tzinfo=UTC) - timedelta(minutes=5)
    e = datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1)
    return _q("SELECT snap_ts, instrument, expiry_ts, strike, option_type, bid_price, ask_price, mark_price FROM read_parquet(?, union_by_name = true) "
              "WHERE snap_ts >= ? AND snap_ts < ? AND snap_ts <= ? AND list_contains(?, instrument)", [fs, s, e, as_of, instruments])


def day_stats(coin: str, d: date, as_of: datetime | None = None) -> dict:
    """Per coin-day: median r_q over primary screen prints (and information: mark-based e / q_hat, |mark - mid| / half)."""
    as_of = as_of or datetime.now(UTC)
    t = trades(coin, d, as_of)
    out = {"coin": coin, "day": d, "n_trades": t.height, "n_tob_files": len(_files("tob", coin, d)), "n_trade_files": len(_files("trades", coin, d))}
    if t.height == 0:
        return out | {"n": 0}
    p = t["instrument"].str.split("-")
    t = t.with_columns(p.list.get(2).cast(pl.Float64, strict=False).alias("K"), (p.list.get(3) == "C").alias("call"))
    tb = tob(coin, d, sorted(set(t["instrument"].to_list())), as_of)
    if tb.height == 0:
        return out | {"n": 0}
    exp = tb.group_by("instrument").agg(pl.col("expiry_ts").first())
    t = t.join(exp, on="instrument", how="left").drop_nulls(["expiry_ts", "K"])
    ev = t["event_ts"].dt.epoch("ms").to_numpy()
    dte = (t["expiry_ts"].dt.epoch("ms").to_numpy() - ev) / 86_400_000.0
    S = t["index_price"].to_numpy().astype(float)
    iv = t["iv"].to_numpy().astype(float) / 100
    K = t["K"].to_numpy().astype(float)
    call = t["call"].to_numpy()
    with np.errstate(all="ignore"):
        ok = np.isfinite(iv) & (iv > 0) & (dte > 0)
        ad = np.where(ok, C.absdelta(S, K, np.where(ok, iv, 0.5), np.maximum(dte, 1e-9) / 365, call), np.nan)
    side = np.where(t["direction"].to_numpy() == "buy", 1.0, -1.0)
    t = t.with_columns(pl.Series("dte", dte), pl.Series("absdelta", ad), pl.Series("side", side), (pl.col("amount") * pl.col("index_price")).alias("N"))
    cell = t.filter(pl.col("block_trade_id").is_null() & pl.col("combo_id").is_null() & pl.col("liquidation").is_null() & (pl.col("N") <= C.MAX_NOTIONAL)
                    & pl.col("dte").is_between(5.0, 9.0) & pl.col("absdelta").is_between(0.40, 0.60) & (pl.col("mark_price") > 0))
    if cell.height == 0:
        return out | {"n": 0}
    q = (tb.filter((pl.col("bid_price") > 0) & (pl.col("ask_price") > pl.col("bid_price")))
         .select("instrument", pl.col("snap_ts").alias("snap"), "bid_price", "ask_price", pl.col("mark_price").alias("mark_snap")).sort("snap"))
    j = cell.sort("event_ts").join_asof(q, left_on="event_ts", right_on="snap", by="instrument", strategy="backward",
                                        tolerance=timedelta(seconds=120), allow_exact_matches=False)
    j = j.drop_nulls(["bid_price"])
    if j.height == 0:
        return out | {"n": 0}
    mid = (j["bid_price"] + j["ask_price"]) / 2 + (j["mark_price"] - j["mark_snap"])
    half = (j["ask_price"] - j["bid_price"]) / 2
    rq = j["side"] * (j["price"] - mid) / half
    dev = ((j["mark_snap"] - (j["bid_price"] + j["ask_price"]) / 2) / half).abs()
    models = C.tcal_models()
    Sj = j["index_price"].to_numpy()
    qh = C.q_tcal(models[coin]["beta"], j["mark_price"].to_numpy() * Sj, Sj, j["K"].to_numpy(), j["dte"].to_numpy(), j["iv"].to_numpy() / 100)
    r_mark = (j["side"] * (j["price"] - j["mark_price"])).to_numpy() * Sj / qh
    half_over_q = half.to_numpy() * Sj / qh
    return out | {"n": j.height, "med_rq": float(rq.median()) if j.height >= 5 else float("nan"), "med_r_mark": float(np.median(r_mark)),
                  "med_mark_dev": float(dev.median()), "med_half_over_qhat": float(np.median(half_over_q)),
                  "med_half_pct": float((half / j["mark_price"]).median() * 100)}


def gap_ok(d: date, as_of: datetime) -> bool:
    p = REC / "gaps.jsonl"
    if not p.exists():
        return True
    s, e = datetime(d.year, d.month, d.day, tzinfo=UTC), datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1)
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("kind") != "up" or not g.get("gap_s") or not g.get("down_since"):
            continue
        up = datetime.fromisoformat(g["ts"].replace("Z", "+00:00"))
        down = datetime.fromisoformat(g["down_since"].replace("Z", "+00:00"))
        if up > as_of:
            continue
        if float(g["gap_s"]) > MAX_GAP_S and down < e and up > s:
            return False
    return True


def collect(as_of: datetime | None = None) -> pl.DataFrame:
    as_of = as_of or datetime.now(UTC)
    old = pl.read_parquet(CACHE) if CACHE.exists() else pl.DataFrame()
    done = set(old["day"].to_list()) if old.height else set()
    last = (as_of - timedelta(hours=2)).date() - timedelta(days=1)      # completed UTC days only
    rows = []
    d = START
    while d <= last:
        if d not in done:
            st = [day_stats(c, d, as_of) for c in C.COINS]
            n = sum(s.get("n", 0) for s in st)
            files_ok = all(s["n_tob_files"] == 24 and s["n_trade_files"] == 24 for s in st if s["n_trades"] > 0) and any(s["n_trades"] > 0 for s in st)
            meds = [s["med_rq"] for s in st if s.get("n", 0) >= 5 and np.isfinite(s.get("med_rq", np.nan))]
            rows.append({"day": d, "value": float(np.mean(meds)) if meds else float("nan"), "n_prints": n, "files_ok": files_ok,
                         "gap_ok": gap_ok(d, as_of), "valid": bool(files_ok and gap_ok(d, as_of) and n >= 5 and meds),
                         "detail": json.dumps(st, default=str), "collected_at": as_of.isoformat()})
        d += timedelta(days=1)
    new = pl.concat([old, pl.DataFrame(rows)], how="diagonal_relaxed") if rows else old
    if rows:
        C.OUT.mkdir(parents=True, exist_ok=True)
        new.sort("day").write_parquet(CACHE)
    return new


def status() -> dict:
    if not CACHE.exists():
        return {"cached_days": 0, "valid_days": 0, "needed": N_READ}
    c = pl.read_parquet(CACHE)
    return {"cached_days": c.height, "valid_days": int(c["valid"].sum()), "needed": N_READ, "first": str(c["day"].min()), "last": str(c["day"].max())}


def read(today: date | None = None) -> dict:
    today = today or datetime.now(UTC).date()
    if not CACHE.exists():
        raise RuntimeError("no cache: run `f6 collect` first")
    c = pl.read_parquet(CACHE).filter(pl.col("valid")).sort("day")
    if c.height < N_READ and today < BACKSTOP:
        raise RuntimeError(f"H-OPTMS-6 read refused: {c.height} valid days < {N_READ}")
    x = c.head(N_READ)
    r = C.nw_test(x["value"].to_numpy(), C.BAR, 5)
    v = C.seg_verdict(r["mean"], r["p_lt"], r["p_gt"], True, C.BAR)
    return {"id": "H-OPTMS-6", "segment": "clean_holdout", "verdict": v, "stats": r, "first": str(x["day"].min()), "last": str(x["day"].max())}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "status"
    if cmd == "collect":
        collect()
        print(json.dumps(status()))
    elif cmd == "status":
        print(json.dumps(status()))
    elif cmd == "read":
        print(json.dumps(read(), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
