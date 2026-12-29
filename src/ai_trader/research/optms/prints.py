"""OPTMS one-pass loop over the Deribit ticks (H-OPTMS-1 / -5 / -7, bucket tables, block / combo / liq shares).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optms.prints run [--start D] [--end D]
      -> data/research/optms/daily.parquet (coin, day, key, value, n) and data/research/optms/liq.parquet (one row per
         liquidation print)

The tick files are IRREPLACEABLE: opened read-only, one UTC day per coin at a time (plus the neighbouring days' edges for
OPTMS-5's +-2 h windows), never written. Definitions: research/hypotheses_pending/OPTMS.yaml (registered a83abe9).
"""

from __future__ import annotations

import argparse
import gc
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optms import common as C

COLS = ["ts", "instrument", "exp_ms", "K", "cp", "price", "mark", "iv", "index", "side", "amount", "block", "combo", "liq"]
H_MS = 3_600_000


def load(coin: str, d: date) -> pl.DataFrame | None:
    f = C.TICKS / coin.lower() / f"{d:%Y-%m-%d}.parquet"
    if not f.exists():
        return None
    return pl.read_parquet(f, columns=COLS)


def enrich(df: pl.DataFrame, model: dict, vbeta: list[float]) -> pl.DataFrame:
    """Per-print fields of the common definitions. Rows with unusable inputs get NaN derived fields (never dropped here)."""
    df = df.sort("ts")
    S = df["index"].to_numpy().astype(float)
    K = df["K"].to_numpy().astype(float)
    call = (df["cp"].to_numpy() > 0)
    iv = df["iv"].to_numpy().astype(float) / 100.0
    dte = (df["exp_ms"].to_numpy() - df["ts"].to_numpy()) / 86_400_000.0
    T = np.maximum(dte, 1e-9) / 365.0
    ok = np.isfinite(iv) & (iv > 0) & np.isfinite(S) & (S > 0) & (dte > 0)
    with np.errstate(all="ignore"):
        sig = np.where(ok, iv, 0.5)
        ad = np.where(ok, C.absdelta(S, K, sig, T, call), np.nan)
        vg = np.where(ok, C.vega_pt(S, K, sig, T), np.nan)
        mark, price, side = df["mark"].to_numpy(), df["price"].to_numpy(), df["side"].to_numpy().astype(float)
        mid = mark * S
        e = side * (price - mark)
        q = np.where(ok & (mark > 0), C.q_tcal(model["beta"], mid, S, K, dte, sig), np.nan)
        qv = np.where(ok & (mark > 0), C.q_volx(vbeta, mid, S, K, dte, sig), np.nan)
        fee = C.option_fee(S, mid)
        e_usd = e * S
        out = df.with_columns(
            pl.Series("dte", dte), pl.Series("N", df["amount"].to_numpy() * S), pl.Series("absdelta", ad), pl.Series("vega_pt", vg),
            pl.Series("e", e), pl.Series("e_usd", e_usd), pl.Series("e_pct", np.where(mark > 0, e / mark * 100, np.nan)),
            pl.Series("e_vol", np.where(vg > 0, e_usd / vg, np.nan)), pl.Series("q", q), pl.Series("q_pct", np.where(mid > 0, q / mid * 100, np.nan)),
            pl.Series("r", e_usd / q), pl.Series("rv", e_usd / qv), pl.Series("rb", e_usd / (0.5 * (q + qv))),
            pl.Series("r_all", (e_usd + fee) / (q + fee)), pl.Series("ok", ok & (mark > 0) & np.isfinite(q)))
    # stale-mark guard: any print of the coin in [ts - 1 s, ts) with |ln(index / index_print)| > 0.0005
    out = out.with_columns(pl.from_epoch("ts", time_unit="ms").alias("_dt"))
    out = out.with_columns(pl.col("index").rolling_max_by("_dt", window_size="1s", closed="left").alias("_imax"),
                           pl.col("index").rolling_min_by("_dt", window_size="1s", closed="left").alias("_imin"))
    jump = ((pl.col("_imax") / pl.col("index")).log().abs() > C.JUMP_LN) | ((pl.col("_imin") / pl.col("index")).log().abs() > C.JUMP_LN)
    out = out.with_columns(jump.fill_null(False).alias("jump")).drop("_dt", "_imax", "_imin")
    flags = ~pl.col("block") & ~pl.col("combo") & ~pl.col("liq")
    screen = flags & (pl.col("N") <= C.MAX_NOTIONAL) & pl.col("ok") & (pl.col("dte") > 0.02) & ~pl.col("jump")
    return out.with_columns(screen.alias("screen"), flags.alias("plain"), (pl.col("ts") // H_MS).alias("hr"))


def _med(g: pl.DataFrame, col: str, min_n: int = 5) -> tuple[float, int]:
    x = g[col].drop_nans().drop_nulls()
    return (float(x.median()), len(x)) if len(x) >= min_n else (float("nan"), len(x))


def primary_mask(df: pl.DataFrame) -> pl.Expr:
    return pl.col("screen") & pl.col("dte").is_between(5.0, 9.0) & pl.col("absdelta").is_between(0.40, 0.60)


def daily_rows(df: pl.DataFrame) -> list[tuple[str, float, int]]:
    rows: list[tuple[str, float, int]] = []

    def add(key, val, n):
        rows.append((key, float(val), int(n)))

    # counts and shares (all prints)
    add("cnt|n_all", df.height, df.height)
    add("cnt|N_all", float(df["N"].sum()), df.height)
    for nm, ex in (("block", pl.col("block")), ("combo", pl.col("combo")), ("liq", pl.col("liq")), ("block_or_combo", pl.col("block") | pl.col("combo")),
                   ("big", pl.col("plain") & (pl.col("N") > C.MAX_NOTIONAL)), ("jump", pl.col("plain") & pl.col("jump")), ("screen", pl.col("screen"))):
        g = df.filter(ex)
        add(f"cnt|n_{nm}", g.height, g.height)
        add(f"cnt|N_{nm}", float(g["N"].sum()) if g.height else 0.0, g.height)
    for nm, ex in (("block", pl.col("block") & pl.col("ok")), ("combo", pl.col("combo") & ~pl.col("block") & pl.col("ok")),
                   ("liq", pl.col("liq") & ~pl.col("block") & ~pl.col("combo") & pl.col("ok"))):
        g = df.filter(ex)
        for col in ("r", "e_pct"):
            v, n = _med(g, col, 1)
            add(f"sep|{nm}|med_{col}", v, n)
    # primary cell
    p = df.filter(primary_mask(df))
    for sd, ex in (("both", None), ("sell", pl.col("side") < 0), ("buy", pl.col("side") > 0)):
        g = p if ex is None else p.filter(ex)
        for col in ("r", "rv", "rb", "r_all", "e_pct", "q_pct", "e_vol"):
            v, n = _med(g, col)
            add(f"p1|{sd}|med_{col}", v, n)
        if g.height >= 5:
            add(f"p1|{sd}|ratio_of_medians", float(g["e_usd"].median() / g["q"].median()), g.height)
    # arms
    s = df.filter(pl.col("screen"))
    arms = {"d20-30": pl.col("dte").is_between(5.0, 9.0) & pl.col("absdelta").is_between(0.20, 0.30),
            "h07-09": primary_mask(df) & ((pl.col("ts") // H_MS % 24).is_between(7, 8)),
            "s100-500k": primary_mask(df) & (pl.col("N") >= 100_000)}
    for nm, ex in arms.items():
        g = (s if nm == "d20-30" else df).filter(ex)
        for sd, ex2 in (("both", None), ("sell", pl.col("side") < 0)):
            gg = g if ex2 is None else g.filter(ex2)
            v, n = _med(gg, "r")
            add(f"arm|{nm}|{sd}|med_r", v, n)
    # bucket tables (screen prints)
    tb = pl.lit(None, pl.Utf8)
    for lo, hi, nm in C.TEN_B:
        tb = pl.when((pl.col("dte") > lo) & (pl.col("dte") <= hi)).then(pl.lit(nm)).otherwise(tb)
    db = pl.lit(None, pl.Utf8)
    for lo, hi, nm in C.DEL_B:
        db = pl.when((pl.col("absdelta") >= lo) & (pl.col("absdelta") < hi)).then(pl.lit(nm)).otherwise(db)
    sb = pl.lit(None, pl.Utf8)
    for lo, hi, nm in C.SIZE_B:
        sb = pl.when((pl.col("N") >= lo) & (pl.col("N") < hi)).then(pl.lit(nm)).otherwise(sb)
    s = s.with_columns(tb.alias("tb"), db.alias("db"), sb.alias("sb"), pl.when(pl.col("side") > 0).then(pl.lit("buy")).otherwise(pl.lit("sell")).alias("sd"))
    for kind in ("tb", "db", "sb", "sd"):
        for (b,), g in s.group_by(kind):
            if b is None:
                continue
            for col in ("r", "r_all", "e_pct", "q_pct", "e_vol", "rv"):
                v, n = _med(g, col)
                add(f"bk|{kind}|{b}|med_{col}", v, n)
    for (t_, d_), g in s.group_by("tb", "db"):
        if t_ is None or d_ is None:
            continue
        v, n = _med(g, "r")
        add(f"bk2|{t_}|{d_}|med_r", v, n)
    # big prints (> 500k, plain, otherwise screen-eligible): their own size bucket
    big = df.filter(pl.col("plain") & (pl.col("N") > C.MAX_NOTIONAL) & pl.col("ok") & ~pl.col("jump") & (pl.col("dte") > 0.02))
    v, n = _med(big, "r", 1)
    add("bk|sb|s>500k|med_r", v, n)
    rows += o7_rows(s)
    return rows


def o7_rows(s: pl.DataFrame) -> list[tuple[str, float, int]]:
    """H-OPTMS-7: two-sided traded mid vs the contemporaneous mark in OTM wings, per instrument-hour."""
    out = []
    w = s.filter(pl.col("absdelta").is_between(0.02, 0.15, closed="left") & (pl.col("dte") > 2) & (pl.col("mark") >= 0.0005)
                 & (pl.col("vega_pt") > 0))
    w = w.with_columns(((pl.col("price") - pl.col("mark")) * pl.col("index") / pl.col("vega_pt")).alias("d"),
                       pl.when((pl.col("cp") < 0) & (pl.col("K") < pl.col("index"))).then(pl.lit("put"))
                       .when((pl.col("cp") > 0) & (pl.col("K") > pl.col("index"))).then(pl.lit("call")).otherwise(None).alias("wing"))
    w = w.filter(pl.col("wing").is_not_null() & pl.col("d").is_finite())
    if w.height == 0:
        return out
    ih = (w.group_by("wing", "instrument", "hr", "side")
          .agg(((pl.col("d") * pl.col("amount")).sum() / pl.col("amount").sum()).alias("vw"), pl.col("dte").mean().alias("dte"))
          .group_by("wing", "instrument", "hr")
          .agg(pl.col("vw").mean().alias("gap_raw"), pl.col("side").n_unique().alias("ns"), pl.col("dte").mean().alias("dte"))
          .filter(pl.col("ns") == 2)
          .with_columns(pl.col("gap_raw").clip(-20.0, 20.0).alias("gap")))
    for wing in ("put", "call"):
        g = ih.filter(pl.col("wing") == wing)
        for nm, gg in (("all", g), ("t2-10", g.filter(pl.col("dte") <= 10)), ("t10-45", g.filter((pl.col("dte") > 10) & (pl.col("dte") <= 45))),
                       ("t>45", g.filter(pl.col("dte") > 45))):
            n = gg.height
            out.append((f"o7|{wing}|{nm}|mean_gap", float(gg["gap"].mean()) if n >= 3 else float("nan"), n))
        out.append((f"o7|{wing}|all|mean_gap_unclipped", float(g["gap_raw"].mean()) if g.height >= 3 else float("nan"), g.height))
    return out


def liq_rows(cur: pl.DataFrame, ctx: pl.DataFrame, coin: str, d: date) -> list[dict]:
    """H-OPTMS-5: one row per liquidation print of `cur` (ctx = prev-day tail + cur + next-day head, enriched)."""
    lq = cur.filter(pl.col("liq") & ~pl.col("block") & ~pl.col("combo") & pl.col("vega_pt").is_finite() & (pl.col("vega_pt") > 0)
                    & pl.col("iv").is_finite() & (pl.col("iv") > 0))
    if lq.height == 0:
        return []
    pool = ctx.filter(pl.col("plain") & pl.col("e_vol").is_finite())
    by_ins = {k[0]: g for k, g in pool.group_by("instrument")}
    rows = []
    for r in lq.iter_rows(named=True):
        g = by_ins.get(r["instrument"])
        pre = g.filter((pl.col("side") == r["side"]) & (pl.col("ts") >= r["ts"] - 2 * H_MS) & (pl.col("ts") < r["ts"])) if g is not None else None
        post = g.filter((pl.col("ts") > r["ts"]) & (pl.col("ts") <= r["ts"] + H_MS) & pl.col("iv").is_finite()) if g is not None else None
        e_m = float(pre["e_vol"].median()) if pre is not None and pre.height else float("nan")
        n_size = 0
        e_ms = float("nan")
        if pre is not None and pre.height:
            sm = pre.filter((pl.col("N") / r["N"]).log().abs() < np.log(2))
            n_size = sm.height
            e_ms = float(sm["e_vol"].median()) if sm.height else float("nan")
        iv1 = float((post["iv"] * post["amount"]).sum() / post["amount"].sum()) if post is not None and post.height else float("nan")
        rows.append({"coin": coin, "day": d, "ts": r["ts"], "instrument": r["instrument"], "side": r["side"], "N": r["N"], "e_liq": r["e_vol"],
                     "e_match": e_m, "n_match": 0 if pre is None else pre.height, "e_match_size": e_ms, "n_match_size": n_size,
                     "iv_liq": r["iv"], "iv1": iv1, "n_post": 0 if post is None else post.height, "e_pct": r["e_pct"], "r": r["r"]})
    return rows


def run(start: date = C.FIRST_DAY, end: date = C.LAST_DAY) -> None:
    C.OUT.mkdir(parents=True, exist_ok=True)
    models = C.tcal_models()
    vbeta = C.volx_beta()
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    allrows, liqs = [], []
    for coin in C.COINS:
        prev, cur_raw = None, load(coin, days[0])
        cur = enrich(cur_raw, models[coin], vbeta) if cur_raw is not None else None
        for i, d in enumerate(days):
            nxt_raw = load(coin, d + timedelta(days=1)) if d < C.LAST_DAY else None
            nxt = enrich(nxt_raw, models[coin], vbeta) if nxt_raw is not None else None
            if cur is not None:
                for k, v, n in daily_rows(cur):
                    allrows.append((coin, d, k, v, n))
                parts = [x for x in (prev.filter(pl.col("ts") >= cur["ts"].min() - 2 * H_MS) if prev is not None else None, cur,
                                     nxt.filter(pl.col("ts") <= cur["ts"].max() + H_MS) if nxt is not None else None) if x is not None]
                liqs += liq_rows(cur, pl.concat(parts, how="vertical_relaxed"), coin, d)
            prev, cur = cur, nxt
            if i % 50 == 0:
                gc.collect()
                print(coin, d, len(allrows), len(liqs), flush=True)
    out = pl.DataFrame(allrows, schema={"coin": pl.Utf8, "day": pl.Date, "key": pl.Utf8, "value": pl.Float64, "n": pl.Int64}, orient="row")
    out.write_parquet(C.OUT / "daily.parquet")
    pl.DataFrame(liqs, infer_schema_length=None).write_parquet(C.OUT / "liq.parquet")
    print("daily rows", out.height, "liq prints", len(liqs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--start", default=str(C.FIRST_DAY))
    ap.add_argument("--end", default=str(C.LAST_DAY))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    run(date.fromisoformat(a.start), date.fromisoformat(a.end))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
