"""H-SVIX-F1 forward paper read on the deribit_rec real quotes (block SVIX; PAPER ONLY, no orders, no keys).

Daily decision at D 08:00 UTC: S(D, 07) from the recorder prints known by 08:00:05 (block / combo excluded), OPTW2 aggregation
-> surface.snapshot -> fit_expiry (warm = the expiry's previous forward fit, else the OPTW2 / SVIX fits) -> PIT rule |r| >= 2 h0 /
Vega. Entry at the first tob snapshot >= D 08:01 at the real quote (sell at bid / buy at ask, touch size >= 1 contract, else
skipped). Exit at the first tob snapshot in [D+1 08:01, D+1 09:00] with the opposite quote of size >= 1, else mark with 2
modelled half-spreads against us (penalised); expiry before exit -> intrinsic vs the fwd estimated_delivery_price (last before
expiry) less the delivery fee. Static Black-76 hedge at mark_iv with F = underlying_price; fees 0.03 % capped at 12.5 % of
premium; hedge cost 2 bp per leg.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.svix.forward cycle     # idempotent, catch-up
    ... forward status                                                                         # descriptive read
    ... forward smoke YYYY-MM-DD                                                               # dry run into a scratch dir
Ledger: data/research/svix/forward/{decisions,exits}/<coin>_<D>.parquet, fits/<coin>_<D>.parquet (git-ignored).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import deribit_rec as DR
from ai_trader.research.deribit_ticks import parse_instrument
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import fv as FV
from ai_trader.research.optw2 import surface as SF
from ai_trader.research.svix import signals as SG
from ai_trader.research.svix.extract import b76_delta

FWD = SG.OUT / "forward"
START = date(2026, 12, 28)
READ = date(2027, 6, 30)
READ_EXT = date(2027, 12, 31)
COINS = ("BTC", "ETH")
HC_BP = 2.0
MIN_SIZE = 1.0


def _dt(d: date, hh: int, mm: int = 0, ss: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=UTC)


def beta_month(coin: str, d: date) -> date:
    """Cost-model month to use for day d: d's month if fitted, else the latest fitted month (registered fallback)."""
    m = CO.model()[coin]
    key = f"{d.year:04d}-{d.month:02d}"
    if key in m:
        return d
    last = max(m)
    return date(int(last[:4]), int(last[5:7]), 1)


def half_vec(coin: str, d: date, mid, S, K, F, dte, iv) -> np.ndarray:
    return CO.half_vec(coin, beta_month(coin, d), mid, S, K, F, np.maximum(dte, 0.25), iv, 8)


def rec_ticks(coin: str, t0: datetime, t1: datetime, as_of: datetime, root: Path | None = None) -> pl.DataFrame:
    """Recorder prints in the tick-file layout (ts, instrument, exp_ms, K, cp, price, mark, iv, index, side, amount)."""
    df = DR.read_trades(coin, t0, t1, as_of=as_of, root=root)
    if df.empty:
        return pl.DataFrame()
    df = df[df["block_trade_id"].isna() & df["combo_id"].isna()]
    rows = []
    for r in df.itertuples(index=False):
        p = parse_instrument(r.instrument, coin)
        if p is None:
            continue
        rows.append((int(r.event_ts.value // 1_000_000), r.instrument, p[0], p[1], p[2], float(r.price), float(r.mark_price), float(r.iv),
                     float(r.index_price), 1 if r.direction == "buy" else -1, float(r.amount)))
    return pl.DataFrame(rows, schema=["ts", "instrument", "exp_ms", "K", "cp", "price", "mark", "iv", "index", "side", "amount"], orient="row").sort("ts")


def warm_fits(coin: str, d: date, fdir: Path) -> dict:
    warm: dict = {}
    sm = SG.smiles(coin).filter(pl.col("kind") == "svi")
    for r in sm.iter_rows(named=True):
        warm[r["expiry"]] = (r["s_vmin"], r["s_b"], r["s_rho"], r["s_m"], r["s_s"])
    for f in sorted(fdir.glob(f"{coin}_*.parquet")):
        if f.stem.split("_")[1] < f"{d}":
            for r in pl.read_parquet(f).filter(pl.col("kind") == "svi").iter_rows(named=True):
                warm[r["expiry"]] = (r["s_vmin"], r["s_b"], r["s_rho"], r["s_m"], r["s_s"])
    return warm


def decide(coin: str, d: date, out: Path, root: Path | None = None) -> pl.DataFrame | None:
    """Signals and entries of day d (None if the recorder has no hour-07 data)."""
    a8 = _dt(d, 8)
    x = rec_ticks(coin, _dt(d, 7), a8, a8 + timedelta(seconds=5), root)
    if x.height == 0:
        return None
    raw = SG.hour_rows(x, d, 7)
    if raw.height < 4:
        return None
    s = SF.snapshot(raw)
    u = s.filter(pl.col("usable") & (pl.col("tau") * 365 >= 1.0))
    warm = warm_fits(coin, d, out / "fits")
    smd, fits = {}, []
    for (e,), ge in u.group_by(["expiry"]):
        f = SF.fit_expiry(ge, warm.get(e))
        if f is not None:
            smd[e] = f
            fits.append({"day": d, "expiry": e, **f})
    (out / "fits").mkdir(parents=True, exist_ok=True)
    if fits:
        pl.DataFrame(fits, infer_schema_length=None).write_parquet(out / "fits" / f"{coin}_{d}.parquet")
    u = u.with_columns(pl.Series("iv_svi", FV.model_iv_svi(smd, u)), pl.lit(d).alias("day"))
    u = u.filter(pl.col("iv_svi").is_finite() & pl.col("iv_mark").is_finite() & (pl.col("vega") > 0))
    if u.height == 0:
        return pl.DataFrame()
    S = u["last_index"].to_numpy().astype(float)
    h0 = half_vec(coin, d, (u["last_mark"] * u["F"]).to_numpy(), float(np.median(S)), u["strike"].to_numpy(), u["F"].to_numpy(),
                  u["tau"].to_numpy() * 365, u["iv_mark"].to_numpy())
    u = u.with_columns(pl.Series("h0", h0), (pl.col("iv_mark") - pl.col("iv_svi")).alias("r"))
    u = u.with_columns((pl.col("r").abs() * pl.col("vega") / (2 * pl.col("h0"))).alias("z"), (-pl.col("r").sign()).cast(pl.Int8).alias("q"),
                       (pl.col("expiry").cast(pl.Datetime("ms")).dt.epoch("ms") + 8 * SG.H_MS).alias("exp_ms"))
    sig = u.filter(pl.col("z") >= 1.0).select("day", "instrument", "expiry", "exp_ms", "strike", "cp", "tau", "F", "last_index", "last_mark",
                                               "iv_mark", "iv_svi", "r", "z", "q", "vega", "h0")
    rows = []
    if sig.height:
        tob = DR.read_tob(coin, _dt(d, 8, 1), _dt(d, 8, 3), as_of=_dt(d, 8, 3), instruments=sig["instrument"].to_list(), root=root)
        for r in sig.iter_rows(named=True):
            e = _entry(tob, r)
            rows.append({**r, **e})
    res = pl.DataFrame(rows, infer_schema_length=None) if rows else sig.with_columns(pl.lit("none").alias("status"))
    (out / "decisions").mkdir(parents=True, exist_ok=True)
    res.with_columns(pl.lit(coin).alias("coin"), pl.lit(int(u.height)).alias("n_rows")).write_parquet(out / "decisions" / f"{coin}_{d}.parquet")
    return res


def _entry(tob, r: dict) -> dict:
    nan = float("nan")
    if tob is None or len(tob) == 0:
        return {"status": "no_quote", "P0": nan, "S0": nan, "F0": nan, "iv0": nan, "mark0": nan, "bid0": nan, "ask0": nan, "snap0": None}
    t = tob[tob["instrument"] == r["instrument"]].sort_values("snap_ts")
    if len(t) == 0:
        return {"status": "no_quote", "P0": nan, "S0": nan, "F0": nan, "iv0": nan, "mark0": nan, "bid0": nan, "ask0": nan, "snap0": None}
    x = t.iloc[0]
    side_p, side_a = ("ask_price", "ask_amount") if r["q"] > 0 else ("bid_price", "bid_amount")
    ok = bool(np.isfinite(x[side_p]) and x[side_p] > 0 and np.isfinite(x[side_a]) and x[side_a] >= MIN_SIZE)
    return {"status": "open" if ok else "skipped_size", "P0": float(x[side_p]) if ok else nan, "S0": float(x["index_price"]), "F0": float(x["underlying_price"]),
            "iv0": float(x["mark_iv"]) / 100.0, "mark0": float(x["mark_price"]), "bid0": float(x["bid_price"]), "ask0": float(x["ask_price"]),
            "bid_amt0": float(x["bid_amount"]), "ask_amt0": float(x["ask_amount"]), "snap0": x["snap_ts"].isoformat()}


def close(coin: str, d: date, out: Path, root: Path | None = None) -> pl.DataFrame | None:
    """Exits of the positions opened on d (at D+1)."""
    f = out / "decisions" / f"{coin}_{d}.parquet"
    if not f.exists():
        return None
    dec = pl.read_parquet(f)
    if "status" not in dec.columns:
        return pl.DataFrame()
    op = dec.filter(pl.col("status") == "open")
    d1 = d + timedelta(days=1)
    rows = []
    if op.height:
        tob = DR.read_tob(coin, _dt(d1, 8, 1), _dt(d1, 9, 0, 1), as_of=_dt(d1, 9, 0, 1), instruments=op["instrument"].to_list(), root=root)
        fwd = DR.read_fwd(coin, _dt(d1, 7, 30), _dt(d1, 8, 0, 1), as_of=_dt(d1, 8, 0, 1), root=root)
        for r in op.iter_rows(named=True):
            rows.append({"day": d, "instrument": r["instrument"], **_exit(coin, d1, tob, fwd, r)})
    res = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame({"day": [], "instrument": []})
    (out / "exits").mkdir(parents=True, exist_ok=True)
    res.write_parquet(out / "exits" / f"{coin}_{d}.parquet")
    return res


def _exit(coin: str, d1: date, tob, fwd, r: dict) -> dict:
    q, K, cp = float(r["q"]), float(r["strike"]), (1.0 if r["cp"] == "C" else -1.0)
    S0, P0, F0 = float(r["S0"]), float(r["P0"]), float(r["F0"])
    tau0 = max((int(r["exp_ms"]) - int(datetime.fromisoformat(r["snap0"]).timestamp() * 1000)) / (365.0 * SG.DAY_MS), 1e-6)
    d0 = float(b76_delta(np.array([F0]), np.array([K]), np.array([tau0]), np.array([float(r["iv0"])]), np.array([cp]))[0])
    exp_dt = datetime.fromtimestamp(int(r["exp_ms"]) / 1000, tz=UTC)
    kind, dly = "regular", False
    if exp_dt <= _dt(d1, 8, 1):
        g = fwd[fwd["expiry_ts"] == exp_dt].sort_values("snap_ts") if fwd is not None and len(fwd) else fwd
        if g is None or len(g) == 0:
            return {"exit": "nodeliv", "net_bp": float("nan")}
        S1 = F1 = float(g.iloc[-1]["estimated_delivery_price"])
        P1, kind, dly, mk1 = max(0.0, cp * (S1 - K)) / S1, "settle", True, float("nan")
    else:
        t = tob[tob["instrument"] == r["instrument"]].sort_values("snap_ts") if tob is not None and len(tob) else None
        P1 = float("nan")
        if t is not None and len(t):
            side_p, side_a = ("bid_price", "bid_amount") if q > 0 else ("ask_price", "ask_amount")
            okr = t[(t[side_p] > 0) & (t[side_a] >= MIN_SIZE)]
            x = okr.iloc[0] if len(okr) else t.iloc[0]
            S1, F1, mk1 = float(x["index_price"]), float(x["underlying_price"]), float(x["mark_price"])
            if len(okr):
                P1 = float(x[side_p])
            else:
                h = float(half_vec(coin, d1, np.array([mk1 * F1]), S1, np.array([K]), np.array([F1]), np.array([max((exp_dt - _dt(d1, 8)).total_seconds() / 86400, 0.25)]),
                                   np.array([float(x["mark_iv"]) / 100.0]))[0])
                P1, kind = max(mk1 - q * 2.0 * h / S1, 0.0), "penalised"
        else:
            return {"exit": "nodata", "net_bp": float("nan")}
    opt = q * (P1 * S1 - P0 * S0)
    hedge = -q * d0 * (F1 - F0)
    fee0 = min(3e-4 * S0, 0.125 * P0 * S0)
    fee1 = (min(1.5e-4 * S1, 0.125 * P1 * S1) if P1 > 0 else 0.0) if dly else min(3e-4 * S1, 0.125 * P1 * S1)
    hc = HC_BP * 1e-4 * abs(d0) * (S0 + S1)
    return {"exit": kind, "P1": P1, "S1": S1, "F1": F1, "mark1": mk1, "delta0": d0, "gross_bp": (opt + hedge) / S0 * 1e4,
            "cost_bp": (fee0 + fee1 + hc) / S0 * 1e4, "net_bp": (opt + hedge - fee0 - fee1 - hc) / S0 * 1e4,
            "cross0_bp": q * (P0 - float(r["mark0"])) * 1e4, "h0_bp": float(r["h0"]) / float(r["last_index"]) * 1e4}


def cycle(now: datetime | None = None, out: Path = FWD, root: Path | None = None, start: date = START) -> dict:
    now = now or datetime.now(UTC)
    done = {"decided": [], "closed": []}
    d = start
    while _dt(d, 8, 10) <= now:
        for c in COINS:
            if not (out / "decisions" / f"{c}_{d}.parquet").exists():
                r = decide(c, d, out, root)
                if r is not None:
                    done["decided"].append(f"{c} {d} {r.height}")
            if _dt(d + timedelta(days=1), 9, 5) <= now and (out / "decisions" / f"{c}_{d}.parquet").exists() and not (out / "exits" / f"{c}_{d}.parquet").exists():
                r = close(c, d, out, root)
                if r is not None:
                    done["closed"].append(f"{c} {d} {r.height}")
        d += timedelta(days=1)
    print(json.dumps(done))
    return done


def status(out: Path = FWD) -> dict:
    from ai_trader.research.optw2 import stats as ST

    dec = [pl.read_parquet(f) for f in sorted((out / "decisions").glob("*.parquet"))] if (out / "decisions").exists() else []
    ex = [pl.read_parquet(f) for f in sorted((out / "exits").glob("*.parquet"))] if (out / "exits").exists() else []
    dec = [x for x in dec if x.height and "status" in x.columns]
    ex = [x for x in ex if x.height and "net_bp" in x.columns]
    res: dict = {"read_date": str(READ), "decisions": sum(x.height for x in dec)}
    if dec:
        D = pl.concat(dec, how="diagonal_relaxed")
        res["status_counts"] = dict(D["status"].value_counts().iter_rows())
    if ex:
        E = pl.concat(ex, how="diagonal_relaxed").join(pl.concat(dec, how="diagonal_relaxed").select("day", "instrument", "coin"), on=["day", "instrument"], how="left")
        E = E.filter(pl.col("net_bp").is_finite())
        res["closed"] = E.height
        if E.height:
            g = E.group_by("coin", "day").agg(pl.col("net_bp").mean()).pivot(on="coin", index="day", values="net_bp").sort("day")
            with np.errstate(all="ignore"):
                x = np.nanmean(g.drop("day").to_numpy().astype(float), axis=1)
            r = ST.nw_mean(x, 5)
            res.update({"mean_daily_bp": r["mean"], "t": r.get("t"), "p": ST.p_one(r.get("t", float("nan"))), "n_days": len(x),
                        "mean_trade_bp": float(E["net_bp"].mean()), "cross0_bp": float(E["cross0_bp"].mean()), "h0_bp": float(E["h0_bp"].mean())})
    print(json.dumps(res, indent=1, default=str))
    _ = math
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cycle":
        cycle()
    elif a[0] == "status":
        status()
    elif a[0] == "smoke":
        dd = date.fromisoformat(a[1])
        scratch = Path(a[2]) if len(a) > 2 else SG.OUT / "forward_smoke"
        cycle(now=_dt(dd + timedelta(days=1), 9, 30), out=scratch, start=dd)
        status(scratch)
