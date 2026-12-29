"""AUD-SVIX-INPUT (OPTREC primary; forward desk audit): does svix_fwd decide on prints what it would decide on quotes?

svix_fwd (research/svix/forward.py, H-SVIX-F1) builds S(D, 07) from the recorder's hour-07 PRINTS: per traded instrument
the mark and index at its LAST print in [07:00, 08:00) (svix/signals.py hour_rows), a put-call-parity forward per expiry
from those marks, Black-76 IVs, one svi_v2 smile per expiry (warm-started), and fires a cell iff
z = |iv_mark - iv_svi| x vega / (2 h0) >= 1 (q = -sign(r)). The marks are as old as each instrument's last print.

The QUOTE arm replaces only the price input: for the same cells, the mid (bid + ask) / 2 and the index of the recorder's
08:00:00 top-of-book snapshot (known at snap_ts <= D 08:00:05), the parity forward from those mids over the same instruments,
the same fit (same rows, same print-count weights, same warm start) and the same rule. Everything else is svix_fwd's code,
imported read-only.

    print_cells(coin, d)      the print side, replicating forward.decide up to its fire flag (checked against svix_fwd's ledger)
    quote_cells(coin, d, pc)  the quote side on the same cells
    day_cells(coin, d)        both, joined
    statistic(cells)          the registered statistic (pure; unit-tested)
    read(today)               the registered read (refuses before READ_AT or without a passed premise; RB-1)
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.deribit_ticks import parse_instrument
from ai_trader.research.optw2 import fv as FV
from ai_trader.research.optw2 import surface as SF
from ai_trader.research.svix import forward as F
from ai_trader.research.svix import signals as SG

from . import common as C

START = F.START                                       # 2026-12-28, svix_fwd's first decision day
FIRST_DAYS = 30                                       # decision days D in [START, START + 29] = [12-28, 2027-01-26]
READ_AT = datetime(2027, 1, 27, 10, tzinfo=UTC)       # after svix_fwd's 09:20 cycle has decided 2027-01-26
LAST_RUN = date(2027, 2, 25)                          # the recorder's 60-day retention prunes 12-28 on 02-27
LATER_FIRST, LATER_LAST = date(2027, 1, 27), date(2027, 3, 12)   # IP-1 later read: 45 decision days
LATER_READ_AT = datetime(2027, 3, 14, 10, tzinfo=UTC)
LATER_LAST_RUN = date(2027, 3, 27)                    # 01-27 is pruned on 03-28
QUOTE_SNAP = (8, 0, 0)                                # the 08:00:00 tob snapshot (known at 08:00:00 <= 08:00:05)
QUOTE_FALLBACK = (7, 59, 0)                           # the 07:59:00 snapshot (used when the 08:00:00 row is not two-sided)
H0_P, POINT_P = 0.5, 0.7                              # H0: P <= 0.5; pass needs lb95 > 0.5 and point >= 0.7
MIN_FIRED, MIN_DAYS = 12, 6                           # gate: print-fired quoted cells, on >= 6 decision days
MIN_DECISION_DAYS = 15                                # distinct decision days with recorder data; fewer -> inconclusive


# ============================================================================ the two arms
def rec_ticks_light(coin: str, t0: datetime, t1: datetime, as_of: datetime, root: Path | None = None) -> pl.DataFrame:
    """forward.rec_ticks with deribit_rec.read_trades' rule (event_ts in [t0, t1), max(event_ts, recv_ts) <= as_of, trade_id
    deduplicated keeping the first-known copy, block / combo prints dropped) read from the event-hour files that can hold
    the window only (DuckDB's whole-day scan does not fit the 300 MB cap). The premise checks it equals rec_ticks exactly."""
    base = Path(root) if root is not None else C.REC
    files, h = [], (t0 - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    while h <= t1:
        f = base / "trades" / f"{h:%Y-%m-%d}" / f"{coin.upper()}_{h:%H}.parquet"
        if f.exists():
            files.append(f)
        h += timedelta(hours=1)
    if not files:
        return pl.DataFrame()
    end = min(t1, as_of + timedelta(milliseconds=1))
    df = (pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed")
          .filter((pl.col("event_ts") >= t0) & (pl.col("event_ts") < end) & (pl.max_horizontal("event_ts", "recv_ts") <= as_of))
          .sort("event_ts").collect().to_pandas())
    if df.empty:
        return pl.DataFrame()
    df = df.sort_values(["recv_ts", "event_ts"]).drop_duplicates("trade_id", keep="first").sort_values("event_ts").reset_index(drop=True)
    df = df[df["block_trade_id"].isna() & df["combo_id"].isna()]
    rows = []
    for r in df.itertuples(index=False):
        p = parse_instrument(r.instrument, coin)
        if p is None:
            continue
        rows.append((int(r.event_ts.value // 1_000_000), r.instrument, p[0], p[1], p[2], float(r.price), float(r.mark_price), float(r.iv),
                     float(r.index_price), 1 if r.direction == "buy" else -1, float(r.amount)))
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, schema=["ts", "instrument", "exp_ms", "K", "cp", "price", "mark", "iv", "index", "side", "amount"], orient="row").sort("ts")


def _raw_print(coin: str, d: date, root: Path | None = None, light: bool = True) -> pl.DataFrame:
    a8 = C.utc(d, 8)
    fn = rec_ticks_light if light else F.rec_ticks
    x = fn(coin, C.utc(d, 7), a8, a8 + timedelta(seconds=5), root)
    if x.height == 0:
        return pl.DataFrame()
    return SG.hour_rows(x, d, 7)


def _score(u: pl.DataFrame, coin: str, d: date, warm: dict) -> pl.DataFrame:
    """forward.decide's steps after the usable filter: per-expiry fit, iv_svi, h0, r, z, q (identical code path)."""
    smd = {}
    for (e,), ge in u.group_by(["expiry"]):
        f = SF.fit_expiry(ge, warm.get(e))
        if f is not None:
            smd[e] = f
    u = u.with_columns(pl.Series("iv_svi", FV.model_iv_svi(smd, u)))
    u = u.filter(pl.col("iv_svi").is_finite() & pl.col("iv_mark").is_finite() & (pl.col("vega") > 0))
    if u.height == 0:
        return u
    S = u["last_index"].to_numpy().astype(float)
    h0 = F.half_vec(coin, d, (u["last_mark"] * u["F"]).to_numpy(), float(np.median(S)), u["strike"].to_numpy(), u["F"].to_numpy(),
                    u["tau"].to_numpy() * 365, u["iv_mark"].to_numpy())
    u = u.with_columns(pl.Series("h0", h0), (pl.col("iv_mark") - pl.col("iv_svi")).alias("r"))
    return u.with_columns((pl.col("r").abs() * pl.col("vega") / (2 * pl.col("h0"))).alias("z"), (-pl.col("r").sign()).cast(pl.Int8).alias("q"))


def print_cells(coin: str, d: date, fits: Path | None = None, root: Path | None = None) -> pl.DataFrame:
    """svix_fwd's cells of day d (warm start from svix_fwd's own fits directory, read-only)."""
    raw = _raw_print(coin, d, root)
    if raw.height < 4:
        return pl.DataFrame()
    s = SF.snapshot(raw)
    u = s.filter(pl.col("usable") & (pl.col("tau") * 365 >= 1.0))
    warm = F.warm_fits(coin, d, fits if fits is not None else C.SVIXF / "fits")
    out = _score(u, coin, d, warm)
    if out.height == 0:
        return out
    return out.with_columns((pl.col("z") >= 1.0).alias("fire"), pl.lit(coin).alias("coin"), pl.lit(d).alias("day"))


def _rec_window(dataset: str, coin: str, t0: datetime, t1: datetime, instruments: list[str] | None = None, root: Path | None = None):
    """Rows of a deribit_rec tob / fwd dataset with t0 <= snap_ts <= t1, read from the hour files that can hold them only.
    Same point-in-time rule as deribit_rec.read_tob / read_fwd (a row is known at snap_ts), without DuckDB's whole-day scan,
    so the read fits the 300 MB governor cap."""
    base = Path(root) if root is not None else C.REC
    files, h = [], t0.replace(minute=0, second=0, microsecond=0)
    while h <= t1:
        f = base / dataset / f"{h:%Y-%m-%d}" / f"{coin.upper()}_{h:%H}.parquet"
        if f.exists():
            files.append(f)
        h += timedelta(hours=1)
    if not files:
        return None
    lf = pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed").filter((pl.col("snap_ts") >= t0) & (pl.col("snap_ts") <= t1))
    if instruments is not None:
        lf = lf.filter(pl.col("instrument").is_in(instruments))
    df = lf.sort("snap_ts").collect().to_pandas()
    return df


def quote_rows(coin: str, d: date, instruments: list[str], root: Path | None = None, rule: str = "latest_two_sided"):
    """Per instrument, the tob row used as its decision-time quote, from the 07:59:00 and 08:00:00 snapshots (both known by
    D 08:00:05): rule 'latest_two_sided' (registered) takes the latest two-sided row, else the latest row; rule '0800' takes the
    08:00:00 row (07:59:00 if missing), the premise's first availability count."""
    a = C.utc(d, 8, 0, 5)
    tob = _rec_window("tob", coin, C.utc(d, *QUOTE_FALLBACK), a, instruments, root)
    if tob is None or len(tob) == 0:
        return {}
    out = {}
    for inst, g in tob.groupby("instrument"):
        g = g.sort_values("snap_ts", ascending=False)
        pick = g.iloc[0]
        if rule == "latest_two_sided":
            for _, r in g.iterrows():
                if two_sided(r):
                    pick = r
                    break
        out[inst] = pick
    return out


def two_sided(row) -> bool:
    if row is None:
        return False
    b, a = float(row["bid_price"]), float(row["ask_price"])
    return bool(np.isfinite(b) and np.isfinite(a) and b > 0 and a > 0 and a >= b)


def quote_cells(coin: str, d: date, pc: pl.DataFrame, fits: Path | None = None, root: Path | None = None) -> pl.DataFrame:
    """The quote arm on the cells of pc: same instruments in the raw hour (for the parity forward), mids at 08:00."""
    raw = _raw_print(coin, d, root)
    if raw.height == 0 or pc.height == 0:
        return pl.DataFrame()
    qr = quote_rows(coin, d, raw["instrument"].to_list(), root)
    a8_ms = int(C.utc(d, 8).timestamp() * 1000)
    mids, idx, ts, ok = [], [], [], []
    for inst in raw["instrument"].to_list():
        r = qr.get(inst)
        if two_sided(r):
            mids.append(0.5 * (float(r["bid_price"]) + float(r["ask_price"])))
            idx.append(float(r["index_price"]))
            ts.append(int(r["snap_ts"].timestamp() * 1000))
            ok.append(True)
        else:
            mids.append(None)
            idx.append(None)
            ts.append(a8_ms)
            ok.append(False)
    qraw = raw.with_columns(pl.Series("last_mark", mids, dtype=pl.Float64), pl.Series("last_index", idx, dtype=pl.Float64),
                            pl.Series("last_ts", ts, dtype=raw["last_ts"].dtype), pl.lit(None, dtype=pl.Float64).alias("last_price"),
                            pl.lit(None, dtype=pl.Float64).alias("vwap"), pl.lit(None, dtype=pl.Float64).alias("last_iv"))
    qraw = qraw.filter(pl.Series(ok))
    if qraw.height == 0:
        return pl.DataFrame({"instrument": pc["instrument"], "quoted": [False] * pc.height})
    s = SF.snapshot(qraw)
    cells = set(pc["instrument"].to_list())
    u = s.filter(pl.col("instrument").is_in(list(cells)) & pl.col("usable") & (pl.col("tau") * 365 >= 1.0))
    warm = F.warm_fits(coin, d, fits if fits is not None else C.SVIXF / "fits")
    sc = _score(u, coin, d, warm) if u.height else u
    qmap = {inst: two_sided(qr.get(inst)) for inst in pc["instrument"].to_list()}
    base = pl.DataFrame({"instrument": list(qmap), "quoted": list(qmap.values())})
    if sc.height == 0:
        return base
    sc = sc.select("instrument", pl.col("F").alias("F_q"), pl.col("iv_mark").alias("iv_q"), pl.col("iv_svi").alias("iv_svi_q"),
                   pl.col("z").alias("z_q"), pl.col("q").alias("q_q"), (pl.col("z") >= 1.0).alias("fire_q"))
    return base.join(sc, on="instrument", how="left")


def recorder_forward(coin: str, d: date, root: Path | None = None) -> dict:
    """VAR arm: the recorder's per-expiry forward (fwd median underlying_price) at the 08:00:00 snapshot."""
    a = C.utc(d, 8, 0, 5)
    f = _rec_window("fwd", coin, C.utc(d, *QUOTE_FALLBACK), a, None, root)
    if f is None or len(f) == 0:
        return {}
    f = f.sort_values("snap_ts").groupby("expiry_ts").tail(1)
    return {r.expiry_ts.date(): float(r.underlying_price) for r in f.itertuples(index=False)}


Q_COLS = {"F_q": pl.Float64, "iv_q": pl.Float64, "iv_svi_q": pl.Float64, "z_q": pl.Float64, "q_q": pl.Int8, "fire_q": pl.Boolean}


def day_cells(coin: str, d: date, fits: Path | None = None, root: Path | None = None) -> pl.DataFrame:
    pc = print_cells(coin, d, fits, root)
    if pc.height == 0:
        return pl.DataFrame()
    qc = quote_cells(coin, d, pc, fits, root)
    if qc.height == 0:
        qc = pl.DataFrame({"instrument": pc["instrument"], "quoted": [False] * pc.height})
    for col, dt in Q_COLS.items():
        if col not in qc.columns:
            qc = qc.with_columns(pl.lit(None, dtype=dt).alias(col))
    rf = recorder_forward(coin, d, root)
    out = pc.select("coin", "day", "instrument", "expiry", "strike", "cp", "tau", "F", "iv_mark", "iv_svi", "z", "q", "fire").join(
        qc, on="instrument", how="left")
    out = out.with_columns(pl.col("quoted").fill_null(False), pl.col("fire_q").fill_null(False),
                           pl.col("expiry").replace_strict(rf, default=None, return_dtype=pl.Float64).alias("F_rec"))
    return out


# ============================================================================ the registered statistic (pure)
def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Bin(n, p)."""
    from scipy.stats import binom

    return float(binom.sf(k - 1, n, p)) if n > 0 else float("nan")


def _cp(k: int, n: int) -> tuple[float, float]:
    """One-sided 95 % Clopper-Pearson bounds (lower, upper)."""
    from scipy.stats import beta

    lo = float(beta.ppf(0.05, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def design_effect(k_by_day: list[int], n_by_day: list[int]) -> float:
    """Day-cluster design effect of a proportion: CR1 variance / binomial variance, floored at 1."""
    k, n = np.asarray(k_by_day, float), np.asarray(n_by_day, float)
    N, G = n.sum(), len(n)
    if N <= 0 or G < 2:
        return 1.0
    p = k.sum() / N
    vb = p * (1 - p) / N
    if vb <= 0:
        return 1.0
    vcr = (G / (G - 1)) * np.sum((k - p * n) ** 2) / N**2
    return float(max(1.0, vcr / vb))


def statistic(cells: pl.DataFrame, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """P = share of print-fired, quoted cells that also fire on the quote arm with the same side q."""
    out: dict = {"cells": cells.height}
    if cells.height == 0:
        return out | {"n": 0, "gate": False}
    fired = cells.filter(pl.col("fire"))
    fq = fired.filter(pl.col("quoted"))
    agree = fq.with_columns((pl.col("fire_q") & (pl.col("q_q") == pl.col("q"))).fill_null(False).alias("agree"))
    n, k = agree.height, int(agree["agree"].sum()) if agree.height else 0
    days = agree["day"].n_unique() if n else 0
    out.update({"print_fired": fired.height, "print_fired_unquoted": fired.height - n, "n": n, "k": k, "days": days,
                "P": k / n if n else None, "gate": bool(n >= MIN_FIRED and days >= MIN_DAYS)})
    if n == 0:
        return out
    g = agree.group_by("day").agg(pl.col("agree").sum().alias("k"), pl.len().alias("n")).sort("day")
    deff = design_effect(g["k"].to_list(), g["n"].to_list())
    n_eff = max(1, int(math.floor(n / deff)))
    k_eff = int(round(k / n * n_eff))
    lo, hi = _cp(k_eff, n_eff)
    out.update({"deff": deff, "n_eff": n_eff, "k_eff": k_eff, "cp_lb95": lo, "cp_ub95": hi, "p_exact": _binom_sf(k_eff, n_eff, H0_P),
                "p_exact_naive": _binom_sf(k, n, H0_P)})
    rng = np.random.default_rng(seed)
    dk, dn = g["k"].to_numpy(), g["n"].to_numpy()
    bs = []
    for _ in range(n_boot):
        i = rng.integers(len(dk), size=len(dk))
        bs.append(dk[i].sum() / dn[i].sum())
    out["boot_lb95"] = float(np.quantile(bs, 0.05))
    out["boot_ub95"] = float(np.quantile(bs, 0.95))
    passed = out["gate"] and lo > H0_P and out["P"] >= POINT_P and out["p_exact"] < 0.05
    contra = out["gate"] and hi < H0_P
    out["verdict"] = "supports" if passed else ("contradicts" if contra else "inconclusive")
    return out


def agreement_floor(pa: float, pb: float) -> float:
    """The lowest all-cells agreement two labelings with fire rates pa, pb can have (every fire on a different cell)."""
    return 1.0 - min(pa + pb, 2.0 - pa - pb)


def descriptive(cells: pl.DataFrame) -> dict:
    """Reported beside the verdict: all-cells agreement and its base-rate floor, kappa, recall, the VAR forward arm."""
    if cells.height == 0:
        return {}
    c = cells.filter(pl.col("quoted"))
    a, b = c["fire"].to_numpy().astype(bool), c["fire_q"].to_numpy().astype(bool)
    n = len(a)
    po = float(np.mean(a == b)) if n else None
    pa, pb = (float(a.mean()), float(b.mean())) if n else (None, None)
    pe = pa * pb + (1 - pa) * (1 - pb) if n else None
    kappa = (po - pe) / (1 - pe) if n and pe is not None and pe < 1 else None
    recall = float(np.mean(a[b])) if n and b.any() else None
    fwd = c.filter(pl.col("F_q").is_not_null() & pl.col("F_rec").is_not_null())
    dq = (1e4 * (fwd["F_q"] / fwd["F_rec"]).log().abs()).to_list() if fwd.height else []
    fp = cells.filter(pl.col("F_rec").is_not_null())
    dp = (1e4 * (fp["F"] / fp["F_rec"]).log().abs()).to_list() if fp.height else []
    return {"quoted_cells": n, "quoted_share": n / cells.height, "all_cell_agreement": po, "floor_from_marginals": agreement_floor(pa, pb) if n else None,
            "fire_rate_print": pa, "fire_rate_quote": pb, "kappa": kappa, "recall_of_quote_fires": recall,
            "var_parity_fwd_quote_vs_recorder_bp": C.q(dq), "var_parity_fwd_print_vs_recorder_bp": C.q(dp),
            "z_spearman": _spearman(c)}


def _spearman(c: pl.DataFrame) -> float | None:
    x = c.filter(pl.col("z_q").is_not_null())
    if x.height < 5:
        return None
    s1 = (x["z"] * x["q"].cast(pl.Float64)).rank().to_numpy()
    s2 = (x["z_q"] * x["q_q"].cast(pl.Float64)).rank().to_numpy()
    return float(np.corrcoef(s1, s2)[0, 1])


# ============================================================================ the read (RB-1, refuses before its date)
def premise_ok() -> bool:
    if not C.exists("premise_D-OPTREC-P.json"):
        return False
    p = C.load("premise_D-OPTREC-P.json")
    return bool(p.get("all_passed"))


def ledger_match(coin: str, d: date, cells: pl.DataFrame) -> bool:
    """The print arm's fired (instrument, q) set equals svix_fwd's ledger for the coin-day (checked at the read, as at the premise)."""
    f = C.SVIXF / "decisions" / f"{coin}_{d}.parquet"
    led = pl.read_parquet(f) if f.exists() else pl.DataFrame()
    a = {(r["instrument"], int(r["q"])) for r in led.iter_rows(named=True)} if led.height and "q" in led.columns else set()
    fired = cells.filter(pl.col("fire")) if cells.height else cells
    b = {(r["instrument"], int(r["q"])) for r in fired.iter_rows(named=True)} if fired.height else set()
    return a == b


def collect(first: date, last: date, now: datetime | None = None) -> tuple[pl.DataFrame, list[str]]:
    """All cells of the decision days in [first, last] (a coin-day counts iff svix_fwd wrote its decision file); the coin-days
    whose print arm does not reproduce svix_fwd's ledger are returned and dropped (reported)."""
    now = now or datetime.now(UTC)
    rows, bad, d = [], [], first
    while d <= last and C.utc(d, 9, 30) <= now:
        for coin in F.COINS:
            if not (C.SVIXF / "decisions" / f"{coin}_{d}.parquet").exists():
                continue                                 # svix_fwd had no hour-07 data: not a decision day
            x = day_cells(coin, d)
            if not ledger_match(coin, d, x):
                bad.append(f"{coin} {d}")
                continue
            if x.height:
                rows.append(x)
        d += timedelta(days=1)
    return (pl.concat(rows, how="diagonal_relaxed") if rows else pl.DataFrame()), bad


def read(today: datetime | None = None, later: bool = False) -> dict:
    today = today or datetime.now(UTC)
    first, last, at, last_run = (LATER_FIRST, LATER_LAST, LATER_READ_AT, LATER_LAST_RUN) if later else \
        (START, START + timedelta(days=FIRST_DAYS - 1), READ_AT, LAST_RUN)
    if today < at:
        raise RuntimeError(f"AUD-SVIX-INPUT{'-L' if later else ''} read refused before {at.isoformat()}")
    if not premise_ok():
        raise RuntimeError("RB-1: premise D-OPTREC-P missing or not passed")
    cells, bad = collect(first, last, today)
    dd = cells.select("coin", "day").unique().height if cells.height else 0
    ddays = cells["day"].n_unique() if cells.height else 0
    st = statistic(cells)
    if ddays < MIN_DECISION_DAYS:
        st["verdict"] = "inconclusive"
        st["gate_decision_days"] = False
    res = {"window": [str(first), str(last)], "ledger_mismatch_coin_days": bad, "decision_days": ddays, "decision_coin_days": dd, "late_run": today.date() > last_run, **st,
           "descriptive": descriptive(cells)}
    if cells.height:
        cells.write_parquet(C.guard(C.OUT / f"svixin_cells{'_L' if later else ''}.parquet"))
    C.save(f"svixin_read{'_L' if later else ''}.json", res)
    return res
