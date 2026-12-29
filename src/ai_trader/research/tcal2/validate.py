"""D-TCAL-2 step (4): out-of-sample validation on the deribit_rec 1-minute top of book (frozen in the TCAL2 registration).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal2.validate
      -> data/research/tcal2/val_rows.parquet (instrument-hours), data/research/tcal2/validate.json (tables, criterion)

Days 2026-12-25 .. 12-28 (completed UTC days after the last panel day 2026-10-01). Recorder files are read one coin-hour at a
time, read only. Per instrument-hour: >= 30 two-sided minute snapshots; real = median (ask - bid) / (ask + bid); model inputs
from the hour's first two-sided snapshot (K, F = underlying_price, dte, mark_iv, mid); e = ln(real / model share).
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import cost as CO
from ai_trader.research.tcal2 import common as C

COLS_TOB = ["snap_ts", "instrument", "expiry_ts", "strike", "bid_price", "bid_amount", "ask_price", "ask_amount", "mark_iv",
            "underlying_price", "index_price"]
MODELS = ("v2", "v2r", "v2t", "optw2_v1", "tcal_v1")


def nearest_panel_hour(hour: int) -> int:
    """optw2.cost.half_vec's mapping of a UTC hour to the design's hour."""
    return min((0, 4, 8, 12, 16, 20), key=lambda h: min(abs(h - hour), 24 - abs(h - hour)))


def instrument_hours(tob: pl.DataFrame, h0: datetime) -> pl.DataFrame:
    """Per instrument: n two-sided snapshots, the median relative half-spread and the first two-sided snapshot's inputs."""
    h1 = h0 + timedelta(hours=1)
    t = tob.filter((pl.col("snap_ts") >= h0) & (pl.col("snap_ts") < h1) & pl.col("bid_price").is_not_null() & pl.col("ask_price").is_not_null()
                   & (pl.col("bid_price") > 0) & (pl.col("ask_price") > pl.col("bid_price")))
    if t.height == 0:
        return pl.DataFrame()
    t = t.with_columns(((pl.col("ask_price") - pl.col("bid_price")) / (pl.col("ask_price") + pl.col("bid_price"))).alias("rel_half")).sort("snap_ts")
    return t.group_by("instrument").agg(pl.len().alias("n_two"), pl.col("rel_half").median().alias("real"),
                                        *[pl.col(c).first() for c in ("snap_ts", "expiry_ts", "strike", "bid_price", "ask_price", "bid_amount",
                                                                       "ask_amount", "mark_iv", "underlying_price", "index_price")])


def prepare(g: pl.DataFrame, hour: int) -> pl.DataFrame:
    """Derived inputs and the registered filters."""
    if g.height == 0:
        return g
    g = g.with_columns(((pl.col("bid_price") + pl.col("ask_price")) / 2).alias("mid"), (pl.col("mark_iv") / 100).alias("iv"),
                       ((pl.col("expiry_ts").dt.epoch("ms") - pl.col("snap_ts").dt.epoch("ms")) / 86_400_000.0).alias("dte"),
                       pl.col("instrument").str.ends_with("-C").alias("call"), pl.lit(hour).alias("hour"),
                       pl.lit(nearest_panel_hour(hour)).alias("hod"))
    g = g.filter((pl.col("n_two") >= C.MIN_TWO) & (pl.col("bid_amount") > 0) & (pl.col("ask_amount") > 0)
                 & ((pl.col("ask_price") - pl.col("bid_price")) / pl.col("mid") <= 1.0) & (pl.col("iv") >= 0.10) & (pl.col("iv") <= 3.0)
                 & (pl.col("dte") >= 0.25) & (pl.col("real") > 0) & (pl.col("real") <= C.MAX_REL_HALF)
                 & pl.col("underlying_price").is_finite() & (pl.col("underlying_price") > 0) & (pl.col("index_price") > 0))
    if g.height == 0:
        return g
    ad = C.b76_absdelta(g["underlying_price"].to_numpy(), g["strike"].to_numpy(), g["iv"].to_numpy(), g["dte"].to_numpy() / 365,
                        g["call"].to_numpy())
    return g.with_columns(pl.Series("absdelta", ad))


def shares(g: pl.DataFrame, betas: dict) -> dict[str, np.ndarray]:
    """Model relative half-spreads (with the half-tick floor) for each model version."""
    K, F, S = g["strike"].to_numpy(), g["underlying_price"].to_numpy(), g["index_price"].to_numpy()
    dte, iv, hod, mid = g["dte"].to_numpy(), g["iv"].to_numpy(), g["hod"].to_numpy(), g["mid"].to_numpy()
    floor = C.tick_floor_rel(mid)
    Xo = CO.design(np.log(K / F), dte, iv, hod)
    Xt = C.tcal_design(K, S, dte, iv)
    out = {}
    for m in MODELS:
        X = Xt if m in ("v2t", "tcal_v1") else Xo
        out[m] = np.maximum(np.exp(X @ np.asarray(betas[m])), floor)
    return out


def betas_of(doc: dict, coin: str, month: str = "2026-12") -> dict:
    return {"v2": doc["models"][coin][month]["beta"], "v2r": doc["alternate_v2r_trailing12"][coin][month]["beta"],
            "v2t": doc["tcal_form_v2t"][coin]["beta"], "optw2_v1": doc["old"]["optw2_v1"]["2026-12"][coin]["beta"],
            "tcal_v1": doc["old"]["tcal_v1"]["beta"][coin]}


def read_tob(coin: str, d: date, hour: int):
    f = C.REC / "tob" / f"{d:%Y-%m-%d}" / f"{coin}_{hour:02d}.parquet"
    if not f.exists():
        return None
    return pl.read_parquet(f, columns=COLS_TOB)


def build_rows(doc: dict, days=C.VAL_DAYS) -> pl.DataFrame:
    out = []
    for coin in C.COINS:
        b = betas_of(doc, coin)
        for ds in days:
            d = date.fromisoformat(ds)
            for hour in range(24):
                tob = read_tob(coin, d, hour)
                if tob is None:
                    continue
                g = prepare(instrument_hours(tob, datetime(d.year, d.month, d.day, hour, tzinfo=UTC)), hour)
                del tob
                if g.height == 0:
                    continue
                sh = shares(g, b)
                g = g.with_columns(pl.lit(coin).alias("coin"), pl.lit(d).alias("day"),
                                   *[pl.Series(f"e_{m}", np.log(g["real"].to_numpy() / sh[m])) for m in MODELS])
                out.append(g.drop("snap_ts", "expiry_ts"))
    rows = pl.concat(out, how="diagonal_relaxed")
    cell = C.in_cell(rows["dte"].to_numpy(), rows["absdelta"].to_numpy())
    return rows.with_columns(pl.Series("cell", cell), pl.col("hour").is_in(list(C.PANEL_HOURS)).alias("panel_hour"),
                             pl.Series("tenor", C.bucket(rows["dte"].to_numpy(), C.TEN_B, lo_closed=False)),
                             pl.Series("dbucket", C.bucket(rows["absdelta"].to_numpy(), C.DEL_B, lo_closed=True)))


def summary(x: pl.DataFrame, m: str) -> dict:
    e = x[f"e_{m}"].to_numpy()
    c = x["cell"].to_numpy()
    return {"n_cell": int(c.sum()), "mae_cell": C.med_abs(e[c]), "bias_cell": C.med(e[c]), "n_all": int(len(e)), "mae_all": C.med_abs(e),
            "bias_all": C.med(e)}


def tables(rows: pl.DataFrame) -> dict:
    R: dict = {"primary": {}, "secondary_all_hours": {}, "per_day": {}, "buckets": {}, "criterion": {}}
    for coin in C.COINS:
        r = rows.filter(pl.col("coin") == coin)
        rp = r.filter(pl.col("panel_hour"))
        R["primary"][coin] = {m: summary(rp, m) for m in MODELS}
        R["secondary_all_hours"][coin] = {m: summary(r, m) for m in MODELS}
        R["per_day"][coin] = {str(d): {m: summary(rp.filter(pl.col("day") == d), m) for m in ("v2", "optw2_v1")}
                              for d in sorted(rp["day"].unique().to_list())}
        bk = {}
        for (tn, db), g in rp.group_by("tenor", "dbucket"):
            if tn is None or db is None:
                continue
            bk[f"{tn}|{db}"] = {"n": g.height, **{f"{m}_{k}": f(g[f"e_{m}"].to_numpy()) for m in ("v2", "optw2_v1")
                                                    for k, f in (("mae", C.med_abs), ("bias", C.med))}}
        R["buckets"][coin] = dict(sorted(bk.items()))
    for m in ("v2", "v2r"):
        per = {c: {"cell": R["primary"][c][m]["mae_cell"] <= C.CRIT_CELL, "all": R["primary"][c][m]["mae_all"] <= C.CRIT_ALL} for c in C.COINS}
        R["criterion"][m] = {"per_coin": per, "pass": all(per[c]["cell"] and per[c]["all"] for c in C.COINS)}
    p2, p2r = R["criterion"]["v2"]["pass"], R["criterion"]["v2r"]["pass"]
    R["recommendation"] = "v2" if p2 else ("v2r (PROVISIONAL: chosen among two; confirm on >= 20 recorder days from 2026-12-30)" if p2r else "none")
    return R


def run() -> dict:
    doc = json.loads(C.MODEL_PATH.read_text(encoding="utf-8"))
    rows = build_rows(doc)
    C.OUT.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(C.OUT / "val_rows.parquet")
    R = tables(rows)
    R["days"] = list(C.VAL_DAYS)
    R["model_sha256"] = __import__("hashlib").sha256(C.MODEL_PATH.read_bytes()).hexdigest()
    (C.OUT / "validate.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    return R


if __name__ == "__main__":
    r = run()
    print(json.dumps({"primary": r["primary"], "criterion": r["criterion"], "recommendation": r["recommendation"]}, indent=1))
