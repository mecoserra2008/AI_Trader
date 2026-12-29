"""H-FWDREG-OFI5: 1-minute order-flow imbalance partly reverses over the next 5 minutes, on 181 Bybit crypto perps that did
not produce the lead (forward read of the H-F1 predictive-sign lead, block FWDREG).

Definitions are UNTESTED-1's H-F1 run (untested1.flow.f1_symbol), reproduced here: flow_1m linear on a complete 1-minute
grid per symbol; ofi_n(m) = ofi(m) / Dbar(m), Dbar = mean over m-60 .. m-1 of (depth_bid_25 + depth_ask_25) / (2 mid)
(>= 45 valid, > 0); ema = EMA of ofi_n (span 5, ignore nulls); y5 = 1e4 (ln mid(m + 5) - ln mid(m)).

Pooled statistic (new; the lead was per symbol): for each symbol and UTC day, the Pearson correlation of ema(m) and
y5(m) over that day's minutes with both finite (eligible: >= 720 such minutes); the daily mean over eligible symbols of
UNIVERSE (valid day: >= 30 eligible symbols); over the FIRST 60 valid days from 2026-12-30, mean with a Newey-West SE
(lag 2) and Student t(T - 1). Registered direction: mean < 0. The grid starts 2026-12-29 00:00 UTC (EMA and depth warm-up
only; no day before 2026-12-30 enters the statistic). read() refuses until 60 valid days are complete.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fwdreg.ofi5 status
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.fwdreg import common as C

HID = "H-FWDREG-OFI5"
# The 20 perps that produced the lead (untested1.flow.PERPS); reported as information only.
LEAD = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "1000PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
        "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPFUNUSDT"]
# Frozen universe: Bybit linear USDT perps with instruments symbol_type '' (crypto; PAXG / XAUT excluded) that are present
# in flow_1m on 2026-12-27 (all 200 such perps had 1,440 minutes), minus LEAD. 181 symbols. Never re-derived.
UNIVERSE = """
1000BONKUSDT 1000FLOKIUSDT 1000RATSUSDT 1INCHUSDT ACEUSDT ACTUSDT ADAUSDT AEROUSDT AKEUSDT ALGOUSDT ALTUSDT APEUSDT APTUSDT
ARBUSDT ARUSDT ASTERUSDT ATHUSDT ATOMUSDT AVAXUSDT AXSUSDT BARDUSDT BCHUSDT BERAUSDT BIGTIMEUSDT BIOUSDT BLURUSDT BRETTUSDT
BREVUSDT BTWUSDT CAKEUSDT CARVUSDT CCUSDT CFGUSDT CFXUSDT CHIPUSDT CHZUSDT CKBUSDT COMPUSDT CROUSDT CRVUSDT CTUSDT CVXUSDT
DASHUSDT DATAUSDT DEEPUSDT DOTUSDT DRIFTUSDT DYDXUSDT EDUUSDT EGLDUSDT EIGENUSDT ENSUSDT ERAUSDT ETCUSDT ETHFIUSDT EULUSDT
FARTCOINUSDT FFUSDT FILUSDT FOGOUSDT GALAUSDT GASUSDT GMTUSDT GRAMUSDT GRASSUSDT GRIFFAINUSDT GRTUSDT HBARUSDT HNTUSDT HUSDT
HYPERUSDT ICNTUSDT ICPUSDT IMXUSDT INITUSDT INJUSDT INXUSDT JASMYUSDT JTOUSDT JUPUSDT KAIAUSDT KAITOUSDT KASUSDT LDOUSDT
LSKUSDT LTCUSDT LYNUSDT MANAUSDT MAVIAUSDT MEGAUSDT MELANIAUSDT MEMEUSDT METUSDT MEWUSDT MMTUSDT MNTUSDT MONUSDT MOODENGUSDT
MORPHOUSDT MOVEUSDT MOVRUSDT MUSDT NIGHTUSDT NILUSDT NOTUSDT NXPCUSDT ONDOUSDT OPUSDT ORCAUSDT ORDERUSDT ORDIUSDT PARTIUSDT
PENDLEUSDT PENGUUSDT PIEVERSEUSDT PIPPINUSDT PLUMEUSDT PNUTUSDT POLUSDT PONSUSDT POPCATUSDT PORTALUSDT PYTHUSDT QNTUSDT
QTUMUSDT QUSDT RAREUSDT RAYDIUMUSDT RENDERUSDT RESOLVUSDT RIVERUSDT RLCUSDT ROSEUSDT RUNEUSDT SAHARAUSDT SANDUSDT SEIUSDT
SENTUSDT SHIB1000USDT SKYUSDT SOMIUSDT SOONUSDT SPKUSDT SPXUSDT SSVUSDT STABLEUSDT STRKUSDT STXUSDT SUSDT SYRUPUSDT TAIKOUSDT
TAOUSDT THETAUSDT TIAUSDT TRBUSDT TRXUSDT TWTUSDT UAIUSDT USELESSUSDT USUALUSDT VANAUSDT VELOUSDT VETUSDT VIRTUALUSDT VVVUSDT
WIFUSDT WLFIUSDT WUSDT XANUSDT XDCUSDT XLMUSDT XMRUSDT XPLUSDT XVGUSDT ZAMAUSDT ZECUSDT ZENUSDT ZEREBROUSDT ZETAUSDT ZKUSDT
ZROUSDT
""".split()
COLS = ["symbol", "event_ts", "mid", "ofi", "depth_bid_25", "depth_ask_25", "known_ts"]
MIN_PAIRS, MIN_SYMBOLS, NW_LAG = 720, 30, 2
BATCH = 30
WARMUP = timedelta(days=1)

# Published H-F1 predictive t (y5 on ema, NW lag 5) per lead perp, Part A then Part B (flow_results.json, UNTESTED-1).
REPRO_START, REPRO_PART_B, REPRO_END = datetime(2026, 11, 7, tzinfo=UTC), datetime(2026, 12, 3, tzinfo=UTC), datetime(2026, 12, 28, tzinfo=UTC)
PUBLISHED_T = {
    "BTCUSDT": (1.3533339862344897, -1.769427725503716), "ETHUSDT": (-1.502382032163684, -0.8934761312629673),
    "SOLUSDT": (-1.455852498583181, -1.6468140533106137), "XRPUSDT": (-1.9698079009490326, 1.172389448109099),
    "HYPEUSDT": (1.554624597038819, -0.4661124518148664), "NEARUSDT": (0.7514649764217886, -3.014858493889957),
    "1000PEPEUSDT": (-2.2058241455019716, -0.11719011936239872), "ENAUSDT": (-1.41635399146795, -2.015071008234501),
    "DOGEUSDT": (-0.25627765605109665, 0.46882271192105274), "SUIUSDT": (0.00987864148910041, -1.198028643519341),
    "TRUMPUSDT": (-1.2929058738224246, -1.8739221162506277), "WLDUSDT": (-2.4939036590084847, -0.9928247555245164),
    "UNIUSDT": (-2.2822000082609692, -1.422212058473592), "LINKUSDT": (-1.984190679238718, 0.3964293897376692),
    "BNBUSDT": (1.413988807831253, 0.9712363101175967), "AAVEUSDT": (-1.650321436396902, 1.6718785523004143),
    "LITUSDT": (-1.88063910856485, -2.296173312321075), "XAUTUSDT": (-0.2332520267011843, -0.7339010343068295),
    "BEAMUSDT": (1.367256544499724, 0.18478184040090362), "PUMPFUNUSDT": (-1.4167552984067553, -1.3708221680251864),
}
REPRO_TOL = 1e-6


def f1_features(g: pl.DataFrame) -> pl.DataFrame:
    """Verbatim untested1.flow.f1_symbol without the Part column."""
    g = g.sort("event_ts").with_columns(((pl.col("depth_bid_25") + pl.col("depth_ask_25")) / (2 * pl.col("mid"))).alias("dep"))
    g = g.with_columns(pl.col("dep").shift(1).rolling_mean(60, min_samples=45).alias("Dbar"))
    g = g.with_columns(pl.when(pl.col("Dbar") > 0).then(pl.col("ofi") / pl.col("Dbar")).otherwise(None).alias("ofi_n"))
    lm = pl.col("mid").log()
    return g.with_columns(
        (1e4 * (lm - lm.shift(1))).alias("r"),
        (1e4 * (lm.shift(-5) - lm)).alias("y5"),
        (1e4 * (lm.shift(-1) - lm)).alias("y1"),
        pl.col("ofi_n").ewm_mean(alpha=2 / 6, adjust=False, ignore_nulls=True).alias("ema"),
    )


def symbol_day_ic(f: pl.DataFrame) -> pl.DataFrame:
    """Per UTC day: valid (ema, y5) pairs, Pearson and (information) Spearman correlation."""
    q = f.select("event_ts", "ema", "y5").drop_nulls().filter(pl.col("ema").is_finite() & pl.col("y5").is_finite())
    q = q.with_columns(pl.col("event_ts").dt.date().alias("day"))
    rows = []
    for (d,), g in q.group_by(["day"], maintain_order=True):
        n = g.height
        x, y = g["ema"].to_numpy(), g["y5"].to_numpy()
        ok = n >= 3 and x.std() > 0 and y.std() > 0
        rows.append({"day": d, "n": n, "ic": float(np.corrcoef(x, y)[0, 1]) if ok else float("nan"),
                     "ic_s": float(stats.spearmanr(x, y).statistic) if ok else float("nan")})
    return pl.DataFrame(rows, schema={"day": pl.Date, "n": pl.Int64, "ic": pl.Float64, "ic_s": pl.Float64})


def panel(symbols: list[str], first_day: date, last_day: date, as_of: datetime) -> pl.DataFrame:
    """symbol x day table (n, ic, ic_s) for days in [first_day, last_day]; grid from first_day - 1 day to last_day + 1 day."""
    start = datetime(first_day.year, first_day.month, first_day.day, tzinfo=UTC) - WARMUP
    end = datetime(last_day.year, last_day.month, last_day.day, tzinfo=UTC) + timedelta(days=1) + timedelta(minutes=10)
    out = []
    for k in range(0, len(symbols), BATCH):
        ss = symbols[k:k + BATCH]
        g = C.grid(C.read_flow("linear", ss, start, end, as_of, COLS), ss, start, end)
        for s in ss:
            t = symbol_day_ic(f1_features(g.filter(pl.col("symbol") == s)))
            if t.height:
                out.append(t.with_columns(pl.lit(s).alias("symbol")))
        del g
    if not out:
        return pl.DataFrame(schema={"day": pl.Date, "n": pl.Int64, "ic": pl.Float64, "ic_s": pl.Float64, "symbol": pl.Utf8})
    p = pl.concat(out)
    return p.filter((pl.col("day") >= first_day) & (pl.col("day") <= last_day))


def daily(p: pl.DataFrame) -> pl.DataFrame:
    e = p.filter((pl.col("n") >= MIN_PAIRS) & pl.col("ic").is_finite())
    return e.group_by("day").agg(pl.len().alias("k"), pl.col("ic").mean(), pl.col("ic_s").mean(),
                                 (pl.col("ic") < 0).mean().alias("share_neg")).sort("day")


def last_complete_day(as_of: datetime) -> date | None:
    """Latest day d whose partition d + 1 also exists (y5 at 23:55 needs the next day's first minutes)."""
    d = as_of.date() - timedelta(days=1)
    while d >= C.OFI_FROM:
        if C.partition_exists(d, "linear") and C.partition_exists(d + timedelta(days=1), "linear"):
            return d
        d -= timedelta(days=1)
    return None


def status(as_of: datetime | None = None) -> dict:
    """Due check from presence only (>= 30 UNIVERSE symbols with >= 1,080 minutes): an upper bound on valid days."""
    as_of = as_of or datetime.now(UTC)
    last = last_complete_day(as_of)
    n, d = 0, C.OFI_FROM
    while last is not None and d <= last:
        m = C.minutes_present(d, "linear", UNIVERSE, as_of)
        n += sum(v >= 1080 for v in m.values()) >= MIN_SYMBOLS
        d += timedelta(days=1)
    return {"id": HID, "as_of": as_of, "presence_days": n, "need": C.N_OFI_DAYS, "last_complete_day": last}


def reproduce(as_of: datetime = C.REPRO_AS_OF) -> dict:
    """H-F1 predictive t per lead perp, Parts A and B, through this module's reader and features (pre-registration data;
    a reproduction, not a result)."""
    got = {}
    for k in range(0, len(LEAD), 10):
        ss = LEAD[k:k + 10]
        g = C.grid(C.read_flow("linear", ss, REPRO_START, REPRO_END, as_of, COLS), ss, REPRO_START, REPRO_END)
        for s in ss:
            f = f1_features(g.filter(pl.col("symbol") == s))
            for part, q in (("A", f.filter(pl.col("event_ts") < REPRO_PART_B)), ("B", f.filter(pl.col("event_ts") >= REPRO_PART_B))):
                pr = q.select("y5", "ema").drop_nulls().drop_nans()
                r = C.ols_hac(pr["y5"].to_numpy(), np.column_stack([np.ones(pr.height), pr["ema"].to_numpy()]), 5)
                got[f"{s}_{part}"] = float(r["beta"][1] / np.sqrt(r["cov"][1, 1]))
        del g
    want = {f"{s}_{part}": v[i] for s, v in PUBLISHED_T.items() for i, part in enumerate(("A", "B"))}
    neg_a = sum(got[f"{s}_A"] < 0 for s in LEAD)
    return {"got": got, "want": want, "max_abs_diff": max(abs(got[k] - want[k]) for k in want), "n_negative_A": neg_a,
            "median_t_A": float(np.median([got[f"{s}_A"] for s in LEAD]))}


def read(as_of: datetime | None = None, today: date | None = None) -> dict:
    today = C.today_utc(today)
    as_of = as_of or datetime.now(UTC)
    last = last_complete_day(as_of)
    if last is None:
        C.refuse(HID, "no complete day yet")
    p = panel(UNIVERSE, C.OFI_FROM, last, as_of)
    dd = daily(p)
    valid = dd.filter(pl.col("k") >= MIN_SYMBOLS)
    n = C.count_gate(HID, valid.height, C.N_OFI_DAYS, today)
    rep = reproduce()
    C.check_repro(HID, rep["got"], rep["want"], REPRO_TOL)
    used = valid.head(n)
    r = C.nw_t(used["ic"].to_numpy(), NW_LAG)
    info_s = C.nw_t(used["ic_s"].to_numpy(), NW_LAG)
    lead = daily(panel(LEAD, C.OFI_FROM, used["day"].max(), as_of)).filter(pl.col("day").is_in(used["day"].implode()))
    return {"id": HID, "segment": "clean_holdout", "verdict": C.seg_verdict(r["mean"], r["p_lt"], r["p_gt"], sign=-1),
            "ic": r, "days": [used["day"].min(), used["day"].max()], "valid_days": n, "median_symbols": float(used["k"].median()),
            "mean_share_negative": float(used["share_neg"].mean()), "backstop_read": n < C.N_OFI_DAYS,
            "info_spearman": info_s, "info_lead_perps_same_days": C.nw_t(lead["ic"].to_numpy(), NW_LAG) if lead.height else None,
            "reproduction_max_abs_diff": rep["max_abs_diff"], "as_of": as_of}


if __name__ == "__main__":
    import json

    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    out = {"status": status, "read": read, "reproduce": reproduce}[cmd]()
    print(json.dumps(C.jsonable(out), indent=1, default=str))
