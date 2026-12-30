"""SWEEP data: EXECCOST's stored peg rows with the sweep flag and pre-posting counts (frame.parquet, built in the premise),
LIQCOST's cluster minutes and prints, XVBASIS's replayed D3 states and COSTAUD's taker rows, joined per decision-side.

Every function reads stored tables only (no flow pass). Decision-side = one peg row (symbol, decision candle i, side).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.sweep import common as C

FRAME = "frame.parquet"


def peg_symbols() -> list[str]:
    return sorted(pl.scan_parquet(C.EX / "peg_flags.parquet").select("symbol").unique().collect()["symbol"].to_list())


def events_by_symbol(symbols: list[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """EXECCOST's AS1 events of the peg symbols: per symbol (sorted grid index g from START, sign)."""
    q = pl.scan_parquet(C.EX / "events_peg_symbols.parquet")
    if symbols is not None:
        q = q.filter(pl.col("symbol").is_in(symbols))
    E = q.with_columns(pl.col("symbol").cast(pl.Categorical)).collect()
    out = {}
    for (s,), g in E.group_by(["symbol"]):
        g = g.sort("g")
        out[str(s)] = (g["g"].to_numpy().astype(np.int64), g["sign"].to_numpy().astype(np.int8))
    return out


def build_frame() -> tuple[pl.DataFrame, dict]:
    """Per stored peg row: the rebuilt EXECCOST flags (equality check), the SWEEP FLAG sw, adverse / supportive AS1 event counts
    in candles i - 100 .. i - 1 (k_adv, k_sup), adverse events in i - 9 .. i (k30) and the placebo k_adv 24 h earlier
    (k_adv_pl, pilots only)."""
    from ai_trader.research.execcost import common as EC

    PF = pl.read_parquet(C.EX / "peg_flags.parquet", columns=["symbol", "i", "side", "f", "dec_adv", "dec_sup", "fill_adv", "fill_sup", "fill_adv_strict"])
    EV = events_by_symbol()
    rows, neq = [], {}
    for (sym,), g in PF.group_by(["symbol"], maintain_order=True):
        eg, es = EV.get(str(sym), (np.zeros(0, np.int64), np.zeros(0, np.int8)))
        i, side, f = g["i"].to_numpy(), g["side"].to_numpy(), g["f"].to_numpy()
        A = EC.annotate(eg, es, i, side, f)
        bad = {k: int(np.sum(A[k] != g[k].to_numpy())) for k in A}
        if any(bad.values()):
            neq[str(sym)] = bad
        rows.append(pl.DataFrame({"symbol": str(sym), "i": i, "side": side,
                                  "sw": C.sweep_flag(eg, es, side, f),
                                  "k_adv": C.count_side(eg, es, side, i, C.PRE_LO, C.PRE_HI, True).astype(np.int16),
                                  "k_sup": C.count_side(eg, es, side, i, C.PRE_LO, C.PRE_HI, False).astype(np.int16),
                                  "k30": C.count_side(eg, es, side, i, C.LAST30 - 1, 0, True).astype(np.int16),
                                  "k_adv_pl": C.count_side(eg, es, side, i - 28_800, C.PRE_LO, C.PRE_HI, True).astype(np.int16)}))
    return pl.concat(rows), {"symbols": int(PF["symbol"].n_unique()), "rows": PF.height, "flag_mismatch_symbols": neq}


def base_frame() -> pl.DataFrame:
    """peg_flags x pegx x frame: every stored peg row with tier, class, part, day, cost, markouts, sw and the counts."""
    fl = pl.read_parquet(C.EX / "peg_flags.parquet")
    X = pl.read_parquet(C.EX / "pegx.parquet", columns=["symbol", "i", "side", "cost", "mark30", "mark60", "mark300"])
    Fr = pl.read_parquet(C.OUT / FRAME)
    F = fl.join(X, on=["symbol", "i", "side"], how="inner").join(Fr, on=["symbol", "i", "side"], how="inner")
    return F.with_columns((pl.col("symbol") + "|" + pl.col("day").cast(pl.Utf8)).alias("sd"),
                          pl.Series("fmin", C.fill_minute(F["f"].to_numpy())),
                          (pl.col("t") // C.MIN - 1).alias("post_min"))


def crypto(F: pl.DataFrame) -> pl.DataFrame:
    return F.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))


def tradfi_se(F: pl.DataFrame) -> pl.DataFrame:
    return F.filter((pl.col("cls") == "tradfi") & pl.col("stype").is_in(["stock", "ETF"]))


# ============================================================================ LIQCOST
def clusters() -> pl.DataFrame:
    return pl.read_parquet(C.LQ / "clusters.parquet")


def cluster_sets(cl: pl.DataFrame) -> dict[str, np.ndarray]:
    return {str(s): np.sort(g["minute"].to_numpy().astype(np.int64)) for (s,), g in cl.group_by(["symbol"])}


def liq_labels(F: pl.DataFrame, cl: pl.DataFrame, shift_min: int = 0) -> pl.DataFrame:
    """Per filled row inside LIQCOST's window: liq = the fill minute is a cluster minute of the symbol; liq_side = 'adverse'
    (the minute's dominant liquidation side forces flow against the peg: long liquidations sell into a buy peg, short ones
    buy into a sell peg), 'same' or None; after60 = a cluster minute ended within the 60 minutes before the fill minute (not
    itself a cluster minute). shift_min moves every cluster minute (placebo pilots only)."""
    t0, t1 = C.ms(C.LIQ_START) // C.MIN, C.ms(C.LIQ_END) // C.MIN
    G = F.filter(pl.col("filled") & (pl.col("fmin") >= t0) & (pl.col("fmin") < t1))
    cs = cluster_sets(cl.with_columns(pl.col("minute") + shift_min))
    dom = {str(s): dict(zip(g["minute"].to_list(), (g["usd_long"].fill_null(0) >= g["usd_short"].fill_null(0)).to_list(), strict=True))
           for (s,), g in cl.with_columns(pl.col("minute") + shift_min).group_by(["symbol"])}
    parts = []
    for (sym,), g in G.group_by(["symbol"], maintain_order=True):
        s = cs.get(str(sym), np.zeros(0, np.int64))
        fm = g["fmin"].to_numpy().astype(np.int64)
        liq = C.in_sorted(fm, s)
        aft = C.after_window(fm, s, C.LIQ_AFTER) & ~liq
        d = dom.get(str(sym), {})
        side = g["side"].to_numpy()
        lab = np.array([None] * len(fm), dtype=object)
        for j in np.flatnonzero(liq):
            long_dom = d.get(int(fm[j]))
            lab[j] = "adverse" if (long_dom and side[j] > 0) or ((long_dom is False) and side[j] < 0) else "same"
        parts.append(g.select("symbol", "i", "side").with_columns(pl.Series("liq", liq), pl.Series("after60", aft), pl.Series("liq_side", lab.tolist(), dtype=pl.Utf8)))
    return pl.concat(parts) if parts else pl.DataFrame(schema={"symbol": pl.Utf8, "i": pl.Int64, "side": pl.Int8, "liq": pl.Boolean, "after60": pl.Boolean, "liq_side": pl.Utf8})


def print_in_candle(F: pl.DataFrame) -> pl.DataFrame:
    """Per filled row inside LIQCOST's window: a liquidation print of the symbol with ts inside the fill candle [t_f, t_f + 3 s)."""
    t0, t1 = C.ms(C.LIQ_START) // C.MIN, C.ms(C.LIQ_END) // C.MIN
    G = F.filter(pl.col("filled") & (pl.col("fmin") >= t0) & (pl.col("fmin") < t1))
    L = pl.read_parquet(C.LQ / "liq_prints.parquet", columns=["symbol", "ts"])
    lt = {str(s): np.sort(g["ts"].to_numpy().astype(np.int64)) for (s,), g in L.group_by(["symbol"])}
    parts = []
    for (sym,), g in G.group_by(["symbol"], maintain_order=True):
        ts = lt.get(str(sym), np.zeros(0, np.int64))
        a = C.DAY0_MS + C.S3 * g["f"].to_numpy().astype(np.int64)
        n = np.searchsorted(ts, a + C.S3, "left") - np.searchsorted(ts, a, "left") if len(ts) else np.zeros(len(a), np.int64)
        parts.append(g.select("symbol", "i", "side").with_columns(pl.Series("print_in", n > 0)))
    return pl.concat(parts)


# ============================================================================ D3 states (XVBASIS replay) on the live path
def d3_labels(F: pl.DataFrame, at: str = "post_min", shift_min: int = 0) -> tuple[pl.DataFrame, dict]:
    """Per crypto decision-side in XVBASIS's window: the live-path D3 state at minute `at` (post_min = the last complete minute
    before posting; fmin = the fill minute). The 11 xvenue coins take their own stored row (pool coins: own entry; fallback
    coins: proxy or BTC, as replayed); other non-pool symbols take BTC's row unless a proxy entry would be live (a >= 3-print
    minute of the symbol in the last 420 minutes, LIQCOST's prints), which is not stored: those rows and pool symbols outside
    the 11 are excluded. Rows need state_ok. shift_min moves the state series (placebo pilots only)."""
    from ai_trader.live import gates as G
    from ai_trader.research.microrep.common import COINS

    st = pl.read_parquet(XVB_STATES).with_columns(pl.col("minute") + shift_min)
    lo, hi = C.ms(C.D3_START) // C.MIN, C.ms(C.D3_END) // C.MIN
    H = F.filter((pl.col(at) >= lo) & (pl.col(at) < hi) & (pl.col(at) >= 0))
    own = {f"{c}USDT" if c != "PEPE" else "1000PEPEUSDT": c for c in COINS}
    pool = set(G.POOL)
    L = pl.read_parquet(C.LQ / "liq_prints.parquet", columns=["symbol", "ts"]).with_columns((pl.col("ts") // C.MIN).alias("m"))
    cap = {str(s): np.sort(g.group_by("m").len().filter(pl.col("len") >= 3)["m"].to_numpy().astype(np.int64))
           for (s,), g in L.group_by(["symbol"])}
    btc = st.filter(pl.col("coin") == "BTC").select("minute", pl.col("elevated").alias("el_btc"), pl.col("state_ok").alias("ok_btc"))
    parts, cnt = [], {"own_coin_rows": 0, "fallback_rows": 0, "proxy_excluded": 0, "pool_excluded": 0}
    for (sym,), g in H.group_by(["symbol"], maintain_order=True):
        sym = str(sym)
        m = g[at].to_numpy().astype(np.int64)
        if sym in own:
            s = st.filter(pl.col("coin") == own[sym]).select("minute", "elevated", "state_ok")
            d = pl.DataFrame({"minute": m}).join(s, on="minute", how="left")
            el, ok = d["elevated"].fill_null(False).to_numpy(), d["state_ok"].fill_null(False).to_numpy()
            src = "own"
            cnt["own_coin_rows"] += len(m)
        elif sym in pool:
            cnt["pool_excluded"] += len(m)
            continue
        else:
            d = pl.DataFrame({"minute": m}).join(btc, on="minute", how="left")
            el, ok = d["el_btc"].fill_null(False).to_numpy(), d["ok_btc"].fill_null(False).to_numpy()
            px = C.recent_capable(cap.get(sym, np.zeros(0, np.int64)), m)
            cnt["proxy_excluded"] += int((px & ok).sum())
            ok = ok & ~px
            src = "fallback"
            cnt["fallback_rows"] += len(m)
        parts.append(g.select("symbol", "i", "side").with_columns(pl.Series("el", el.astype(bool)), pl.Series("d3_ok", ok.astype(bool)), pl.lit(src).alias("d3_src")))
    return (pl.concat(parts) if parts else pl.DataFrame()), cnt


XVB_STATES = C.XVB / "d3_states.parquet"


def d3_part(G: pl.DataFrame) -> pl.DataFrame:
    """MEC-SWEEP-D3's parts: A = decisions before 2026-12-15, B = from 2026-12-15 (replaces H-AS1's part column)."""
    return G.with_columns(pl.when(pl.col("t") < C.ms(C.D3_SPLIT)).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))


# ============================================================================ COSTAUD taker rows
def taker_rows(symbols: list[str]) -> pl.DataFrame:
    """COSTAUD's taker measurement rows (symbol, i, slip_buy, slip_sell, ok_fill) of the given symbols."""
    fs = [C.TAKER / f"{s}.parquet" for s in symbols if (C.TAKER / f"{s}.parquet").is_file()]
    return pl.concat([pl.read_parquet(f, columns=["symbol", "i", "slip_buy", "slip_sell", "ok_fill"]) for f in fs], how="vertical_relaxed")


def take_frame(F: pl.DataFrame) -> pl.DataFrame:
    """Peg rows joined to the taker row of the same decision: taker = side slip (+1 slip_buy, -1 slip_sell) + taker-maker fee
    gap of the class; saving = peg cost - taker (positive = taking is cheaper). Rows need ok_fill and a finite peg cost."""
    from ai_trader.research.costaud import common as CC

    T = taker_rows(sorted(F["symbol"].unique().to_list()))
    J = F.join(T, on=["symbol", "i"], how="inner").filter(pl.col("ok_fill") & pl.col("cost").is_finite())
    gap = pl.when(pl.col("cls") == "tradfi").then(pl.lit(CC.TAKER_BPS["tradfi"] - CC.MAKER_BPS["tradfi"])).otherwise(pl.lit(CC.TAKER_BPS["crypto"] - CC.MAKER_BPS["crypto"]))
    J = J.with_columns((pl.when(pl.col("side") > 0).then(pl.col("slip_buy")).otherwise(pl.col("slip_sell")) + gap).alias("taker"))
    return J.filter(pl.col("taker").is_finite()).with_columns((pl.col("cost") - pl.col("taker")).alias("saving"))


def take_rule(J: pl.DataFrame, part: str = "A", min_dec: int = C.MIN_RULE_DEC) -> pl.DataFrame:
    """MON-SWEEP-TAKE's rule fixed on one part: per symbol with >= min_dec decision-sides there, switch iff the mean peg cost
    (fill slip or chase + fee gap, + maker fee) exceeds the mean taker cost (slip + taker fee), i.e. mean saving > 0."""
    return (J.filter(pl.col("part") == part).group_by("symbol").agg(pl.len().alias("n"), pl.col("saving").mean().alias("mean_saving"),
                                                                   pl.col("cost").mean().alias("mean_peg"), pl.col("taker").mean().alias("mean_taker"))
            .filter(pl.col("n") >= min_dec).with_columns((pl.col("mean_saving") > 0).alias("switch")).sort("symbol"))
