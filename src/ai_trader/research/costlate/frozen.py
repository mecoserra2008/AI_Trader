"""COSTLATE frozen data access and statistics (frozen with the COSTLATE registration, before any 2027 data exists).

THE JANUARY PASS (later.read; also run on December windows by the premise to reproduce the parents row for row)
  turnover   per (symbol, UTC day) from flow_3s linear read through Lake.read_asof at AS_OF_READ (a day that has left the
             lake is read from its copy in data/archive with the same reader): n = candles, turnover = (buy + sell notional)
             x 28,800 / n, covered iff n >= 14,400, ordinal rank of turnover among covered perps (costaud.measure.turnover's
             definition); days 2026-12-31 .. 2027-01-31 (a decision's tier uses the previous UTC day).
  arrays     per symbol: flow_3s linear 2026-12-31 00:00 .. 2027-02-01 01:00 compacted with costaud.build.compact onto the
             full 3 s grid, plus ofi (execcost.later.pass_peg's construction); costaud.measure.arrays.
  decisions  every 15 minutes on the UTC clock in January (costaud.measure.grid_idx, usable decision candle); tier =
             costaud.common.tier_for(previous-day rank, turnover, decision spread) (costaud.measure.tier_inputs);
             innovation / unknown types untiered; TradFi at USD 100; tick / symbol_type from the lake instruments snapshot
             known at the read time (Lake.read_asof keeps the latest revision per symbol, so it is applied to every candle as
             a static attribute, as in execcost.later; costaud.measure.sym_meta).
  taker      costaud.measure.taker_rows: two-sided slip beyond the decision mid at the next 3 s candle plus the walk.
  peg        execcost.common.peg_sim (= costaud.measure.peg_rows, with the fill candle f): REPEG at the touch, queue-safe
             fills, 15-minute window, taker chase plus the fee gap; cost per side from the decision mid.
  sweep      sweep.common.sweep_flag: a filled peg whose fill candle is itself an H-AS1 extreme-OFI candle against the side
             (execcost.common.events on the symbol's whole array, so 2026-12-31 is the warm-up).
  ER units   AUD-ER-MEAS-L's units are measured on the same arrays at their decision candle: the last usable candle closing
             at or before the unit's time, within 30 s (peg cost for pegged entries, one-sided taker slip for market entries).

STATISTICS (the parents' estimators, pinned by sha256 in later.PINS)
  AUD-SLIPT-P-L      per tier, crypto tiered peg rows (decision-sides): costaud.common.t_test(cluster2_mean(cost, day, symbol),
                     1.3) (COSTAUD H-AUD-SLIPT-P's two-way day x symbol clustered mean, t(df = min(G) - 1)); common.slipt_rule.
  OSA-TAKSLIP-L      units = symbol|tier with >= 200 tiered crypto taker decisions in the December base and in January;
                     costtrt.common.mae_arm(x_December, x_January, December tier mean) (unit bootstrap 10,000); common.mae_rule.
  OSA-PEGCOST-L      the same on decisions with both peg sides costed (cost = side mean; costtrt.build's peg table).
  TRT-SWEEP-SHARE-L  units = crypto symbols with >= 30 tiered filled peg rows in December and in January; sweep.common.trait_test
                     (December share -> January share | December mean peg cost, December modal tier; unit and day bootstraps);
                     common.sweep_rule.
  AUD-ER-MEAS-L      delta R = common.delta_r per unit; pktaud.common.tost(delta, decision day, 0.02) per cell; common.er_rule.
"""

from __future__ import annotations

import gc
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C

UNIVERSE_L = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
              "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT",
              "HYPEUSDT")                       # trend_sleeves.UNIVERSE_L at registration (the premise checks equality)
TURN_COLS = ["symbol", "event_ts", "buy_notional", "sell_notional", "known_ts"]
TURN_BATCH = 32
SYM_BATCH = 4


# ============================================================================================ data access
def lakes() -> list:
    """The lake (450 MB, 1 thread) and, if present, the archive root read through the same Lake class."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '450MB'")
    lk.con.execute("SET threads = 1")
    out = [lk]
    arch = C.ROOT / "data" / "archive"
    if (arch / "flow_3s").is_dir():
        la = Lake(root=arch)
        la.con.execute("SET memory_limit = '450MB'")
        la.con.execute("SET threads = 1")
        out.append(la)
    return out


def lake_for(lks: list, day: datetime, table: str = "flow_3s"):
    """The first root (lake, then archive) holding a non-empty linear partition of `day`."""
    for lk in lks:
        d = lk.root / table / "venue=bybit" / "category=linear" / f"date={day.date().isoformat()}"
        if d.is_dir() and any(d.glob("*.parquet")):
            return lk
    return None


def day_list(lo: datetime, hi: datetime) -> list[datetime]:
    out, d = [], lo
    while d < hi:
        out.append(d)
        d += timedelta(days=1)
    return out


def day_symbols(part, as_of: datetime) -> list[str]:
    q = f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) WHERE known_ts <= ? ORDER BY symbol"
    return [r[0] for r in part.con.execute(q, [as_of]).fetchall()]


def instruments(as_of: datetime) -> pl.DataFrame:
    """Linear instrument snapshot known at as_of, one row per symbol (Lake.read_asof's latest revision): symbol, symbol_type
    (null -> ''), tick_size, k_ms. costaud.measure.sym_meta then applies it to every candle (a static attribute)."""
    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("instruments", as_of, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "symbol_type", "tick_size", "known_ts"])
    return (d.with_columns(pl.col("symbol_type").fill_null(""), pl.col("known_ts").dt.epoch("ms").alias("k_ms"))
            .unique(["symbol", "k_ms"], keep="last").sort("k_ms"))


def day_turnover(lk, day: datetime, as_of: datetime) -> pl.DataFrame:
    """Per symbol of one UTC day: candles n and notional (point in time, latest revision per key via Lake.read_asof)."""
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lk, day, "linear")
    syms = day_symbols(part, as_of)
    rows = []
    for i in range(0, len(syms), TURN_BATCH):
        df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + TURN_BATCH], start=day, end=day + timedelta(days=1),
                            filters={"venue": "bybit", "category": "linear"}, columns=TURN_COLS)
        if df.height == 0:
            continue
        if df["known_ts"].max() > as_of:
            raise RuntimeError("look-ahead: known_ts > as_of")
        g = df.group_by("symbol").agg(pl.len().alias("n"), (pl.col("buy_notional").cast(pl.Float64) + pl.col("sell_notional").cast(pl.Float64)).sum().alias("notional"))
        rows.append(g)
        del df
    if not rows:
        return pl.DataFrame({"symbol": [], "n": [], "notional": []}, schema={"symbol": pl.Utf8, "n": pl.UInt32, "notional": pl.Float64})
    return pl.concat(rows)


def turnover_table(as_of: datetime, days: list[datetime], lks: list | None = None) -> pl.DataFrame:
    """costaud.measure.turnover on the listed days: symbol, day (ISO), n, notional, turnover, cov_ok, turnover_ok, rank, src."""
    lks = lks or lakes()
    out = []
    for day in days:
        lk = lake_for(lks, day)
        if lk is None:
            continue
        g = day_turnover(lk, day, as_of)
        out.append(g.with_columns(pl.lit(day.date().isoformat()).alias("day"), pl.lit("lake" if lk is lks[0] else "archive").alias("src")))
        C.log("turnover", day.date(), g.height)
    t = pl.concat(out)
    t = t.with_columns((pl.col("notional") * 28_800 / pl.col("n")).alias("turnover"), (pl.col("n") >= 14_400).alias("cov_ok"))
    t = t.with_columns(pl.when(pl.col("cov_ok")).then(pl.col("turnover")).otherwise(None).alias("turnover_ok"))
    return t.with_columns(pl.col("turnover_ok").rank("ordinal", descending=True).over("day").alias("rank"))


def coverage(turn: pl.DataFrame, days: list[datetime]) -> dict:
    """Per January day: covered iff the median universe-L symbol (missing = 0) has >= 25,920 candles; common.coverage_rule."""
    per = {}
    for day in days:
        k = day.date().isoformat()
        g = turn.filter((pl.col("day") == k) & pl.col("symbol").is_in(list(UNIVERSE_L)))
        n = dict(zip(g["symbol"].to_list(), g["n"].to_list(), strict=True))
        med = float(np.median([n.get(s, 0) for s in UNIVERSE_L]))
        per[k] = {"median_candles_universe_L": med, "covered": bool(med >= C.COVER_DAY_MIN)}
    return {"per_day": per, **C.coverage_rule(sum(v["covered"] for v in per.values()), len(days))}


def symbol_frames(lks: list, syms: list[str], as_of: datetime, lo: datetime, hi: datetime) -> dict[str, pl.DataFrame]:
    """Per symbol: the compacted 3 s candles of [lo, hi) on the full grid (missing = nulls), with ofi (latest revision)."""
    from ai_trader.research.costaud.build import COLS, compact
    from ai_trader.research.untested2.flow3s import DayPart

    frames = []
    for day in day_list(datetime(lo.year, lo.month, lo.day, tzinfo=UTC), hi):
        lk = lake_for(lks, day)
        if lk is None:
            continue
        end = min(day + timedelta(days=1), hi)
        start = max(day, lo)
        df = DayPart(lk, day, "linear").read_asof("flow_3s", as_of, symbols=syms, start=start, end=end,
                                                 filters={"venue": "bybit", "category": "linear"}, columns=COLS + ["ofi"])
        if df.height:
            if df["known_ts"].max() > as_of:
                raise RuntimeError("look-ahead: known_ts > as_of")
            c = compact(df).unique(["symbol", "ms"], keep="last")
            o = (df.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("ofi").cast(pl.Float64), "known_ts")
                 .sort("symbol", "ms", "known_ts").unique(["symbol", "ms"], keep="last"))
            frames.append(c.join(o.drop("known_ts"), on=["symbol", "ms"], how="left"))
        del df
    out = {}
    if not frames:
        return out
    A = pl.concat(frames, how="vertical_relaxed")
    del frames
    grid = pl.DataFrame({"ms": np.arange(C.ms(lo), C.ms(hi), C.S3, dtype=np.int64)})
    for sym in syms:
        g = A.filter(pl.col("symbol") == sym)
        if g.height:
            out[sym] = grid.join(g.drop("symbol").sort("ms").unique("ms", keep="last", maintain_order=True), on="ms", how="left").sort("ms")
    del A
    return out


# ============================================================================================ per-symbol pass
def symbol_pass(sym: str, d: pl.DataFrame, inst: pl.DataFrame, turn: pl.DataFrame, dec_lo: datetime, dec_hi: datetime,
                units: list[dict] | None = None) -> dict:
    """Decisions (taker), peg rows (with the sweep flag) and AUD-ER-MEAS-L unit measurements of one symbol. `turn` has
    columns symbol, day (ISO), rank, turnover_ok. Decisions are the 15-minute grid candles whose close t is in [dec_lo, dec_hi)."""
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.execcost import common as EC
    from ai_trader.research.sweep import common as SW

    a = M.arrays(d)
    ofi = d["ofi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    lm, of = EC.as1_inputs(a["mid"], ofi, a["book_cov"])
    ok, sg = EC.events(lm, of)
    ev = np.flatnonzero(ok).astype(np.int64)
    es = sg[ev].astype(np.int8)
    stype, tick = M.sym_meta(inst, sym, a["ms"])
    stp = stype[-1] if len(stype) else None
    cls = "crypto" if stp in ("", "innovation") else ("tradfi" if stp is not None else None)
    is_tf = cls == "tradfi"
    caps = np.array([x["cap"] for x in CC.TIERS] + [np.nan])
    res = {"symbol": sym, "stype": stp, "cls": cls, "events": int(len(ev))}
    dec = M.grid_idx(a["ms"], CC.GRID_C)
    t_all = a["ms"][dec] + C.S3
    dec = dec[(t_all >= C.ms(dec_lo)) & (t_all < C.ms(dec_hi))]
    dec = dec[a["usable"][dec]]
    D = P = None
    if len(dec):
        t_dec = a["ms"][dec] + C.S3
        rk, tv = M.tier_inputs(sym, t_dec, turn)
        tier = CC.tier_for(rk, tv, a["spread_bps"][dec])
        if stp != "" and not is_tf:
            tier = np.full(len(dec), -1, np.int8)
        q = np.where(tier >= 0, caps[tier], np.nan) if not is_tf else np.full(len(dec), CC.TF_NOTIONAL)
        q_cap = np.where(np.isfinite(q), q, 50.0)
        tk = M.taker_rows(a, dec, q_cap, False)
        D = pl.DataFrame({"symbol": sym, "t": t_dec, "i": dec, "tier": tier, "cls": cls, "stype": stp, "slip": tk["slip"],
                          "slip_buy": tk["slip_buy"], "slip_sell": tk["slip_sell"]})
        sel = (tier >= 0) | is_tf
        if sel.any():
            fg = CC.TAKER_BPS[cls or "crypto"] - CC.MAKER_BPS[cls or "crypto"]
            pg = EC.peg_sim(a, dec[sel], tick[dec][sel], q_cap[sel], fg)
            tmap = dict(zip(dec[sel].tolist(), tier[sel].tolist(), strict=True))
            t_of = a["ms"][pg["i"]] + C.S3
            P = pl.DataFrame({"symbol": sym, "t": t_of, "i": pg["i"], "day": t_of // C.DAY, "tier": np.array([tmap[int(i)] for i in pg["i"]], np.int8),
                              "cls": cls, "stype": stp, "side": pg["side"], "filled": pg["filled"], "f": pg["f"], "cost": pg["cost"],
                              "sw": SW.sweep_flag(ev, es, pg["side"], pg["f"])})
    res["decisions"] = 0 if D is None else D.height
    res["peg_rows"] = 0 if P is None else P.height
    U = None
    if units:
        U = unit_measure(sym, a, tick, cls, units)
    return {"info": res, "D": D, "P": P, "U": U}


def unit_measure(sym: str, a: dict, tick: np.ndarray, cls: str | None, units: list[dict]) -> pl.DataFrame:
    """Each unit {uid, t (ms), side, entry_type}: decision candle j = the last usable candle whose close ms + 3 s <= t, within
    DEC_BACK_C candles; peg cost of the side (execcost.common.peg_sim at j, q USD 50) and one-sided taker slip of the side
    (costaud.measure.taker_rows at j). Unmeasured units keep NaN and a reason."""
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.execcost import common as EC

    close = a["ms"] + C.S3
    fg = CC.TAKER_BPS[cls or "crypto"] - CC.MAKER_BPS[cls or "crypto"]
    rows = []
    for u in units:
        j0 = int(np.searchsorted(close, int(u["t"]), "right")) - 1
        j = -1
        for k in range(C.DEC_BACK_C + 1):
            jj = j0 - k
            if 0 <= jj < len(close) and a["usable"][jj]:
                j = jj
                break
        r = {"uid": u["uid"], "symbol": sym, "j": j, "peg": np.nan, "taker": np.nan, "why": ""}
        if j < 0:
            r["why"] = "no usable decision candle within 30 s"
            rows.append(r)
            continue
        dj = np.array([j], np.int64)
        pg = EC.peg_sim(a, dj, tick[dj], np.array([50.0]), fg)
        m = pg["side"] == int(u["side"])
        if m.any() and np.isfinite(pg["cost"][m][0]):
            r["peg"] = float(pg["cost"][m][0])
        else:
            r["why"] = "peg window not measurable (coverage < 80 %, tick or data end)"
        tk = M.taker_rows(a, dj, np.array([50.0]), False)
        s = tk["slip_buy"][0] if int(u["side"]) > 0 else tk["slip_sell"][0]
        r["taker"] = float(s) if np.isfinite(s) else np.nan
        rows.append(r)
    return pl.DataFrame(rows, schema={"uid": pl.Utf8, "symbol": pl.Utf8, "j": pl.Int64, "peg": pl.Float64, "taker": pl.Float64, "why": pl.Utf8})


def run_pass(as_of: datetime, warm: datetime, dec_lo: datetime, dec_hi: datetime, tail: datetime, symbols: list[str], turn: pl.DataFrame,
             units_by_sym: dict[str, list[dict]] | None = None, lks: list | None = None, inst: pl.DataFrame | None = None) -> dict:
    """symbol_pass over `symbols` in batches of SYM_BATCH (arrays over [warm, tail)); concatenated tables."""
    lks = lks or lakes()
    inst = inst if inst is not None else instruments(as_of)
    tn = turn.select("symbol", "day", "rank", "turnover_ok")
    Ds, Ps, Us, info = [], [], [], []
    units_by_sym = units_by_sym or {}
    for b in range(0, len(symbols), SYM_BATCH):
        syms = symbols[b:b + SYM_BATCH]
        fr = symbol_frames(lks, syms, as_of, warm, tail)
        for sym in syms:
            if sym not in fr:
                info.append({"symbol": sym, "rows": 0})
                continue
            r = symbol_pass(sym, fr.pop(sym), inst, tn, dec_lo, dec_hi, units_by_sym.get(sym))
            info.append(r["info"])
            for lst, k in ((Ds, "D"), (Ps, "P"), (Us, "U")):
                if r[k] is not None and r[k].height:
                    lst.append(r[k])
            del r
        del fr
        gc.collect()
        C.log("pass batch", b // SYM_BATCH + 1, "of", (len(symbols) + SYM_BATCH - 1) // SYM_BATCH)
    cat = lambda x: pl.concat(x, how="diagonal_relaxed") if x else pl.DataFrame()  # noqa: E731
    return {"D": cat(Ds), "P": cat(Ps), "U": cat(Us), "info": info}


def pass_symbols(turn: pl.DataFrame, inst: pl.DataFrame, extra: list[str]) -> list[str]:
    """Symbols that can carry a tiered decision (turnover_ok >= the lowest tier's 3e6 on some day) or are TradFi, plus extra."""
    from ai_trader.research.costaud import common as CC

    lo_tv = min(t["min_turnover"] for t in CC.TIERS)
    cand = set(turn.filter(pl.col("turnover_ok") >= lo_tv)["symbol"].to_list())
    st = inst.group_by("symbol").agg(pl.col("symbol_type").last())
    tf = set(st.filter(~pl.col("symbol_type").is_in(["", "innovation"]))["symbol"].to_list()) & set(turn["symbol"].to_list())
    return sorted(cand | tf | (set(extra) & set(turn["symbol"].to_list())))


# ============================================================================================ AUD-ER-MEAS-L units
def trend_units(as_of: datetime, lo: datetime, hi: datetime) -> list[dict]:
    """WS16 spec A and B unconstrained stream trades on universe L walked by trend_sleeves.walk on the lake at as_of (closed
    and open), entries at 4h closes in [lo, hi). Decision time = entry_ms (the 4h close)."""
    from ai_trader.agent import trend_sleeves as TS

    out = []
    for sym in UNIVERSE_L:
        sg = TS.symbol_signals(sym, as_of)
        if not sg.warm:
            continue
        p = TS._path_from_bars(TS._lake().bars(sym, "1h", as_of))
        for name, spec in TS.SLEEVES.items():
            w = TS.walk(sg.close_ms, sg.close, sg.s[spec.signal], sg.sigma4, p, start_ms=None, peg=None)
            trs = [dict(t, state="closed") for t in w["trades"]] + ([dict(w["open"], state="open")] if w.get("open") else [])
            for tr in trs:
                e = int(tr["entry_ms"])
                if C.ms(lo) <= e < C.ms(hi):
                    out.append({"uid": f"T|{sym}|{spec.spec}|{e}", "cell": "trend", "symbol": sym, "spec": spec.spec, "side": int(tr["side"]), "t": e,
                                "entry": float(tr["entry"]), "stop": float(tr["stop"]), "entry_type": "pegged_limit", "state": tr["state"]})
        TS._SIG.clear()
        TS._PATH.clear()
    return out


def candidate_units(lo: datetime, hi: datetime, sessions_dir: Path | None = None) -> list[dict]:
    """Gated candidates: data/sessions/S*/candidates.json rows of sessions with as_of in [lo, hi), gate.decision 'pass',
    crypto, entry_type pegged_limit or market, finite entry and stop, side long / short. Decision time = the session as_of."""
    sd = sessions_dir or (C.ROOT / "data" / "sessions")
    out = []
    for d in sorted(sd.glob("S*")):
        sj, cj = d / "session.json", d / "candidates.json"
        if not (sj.is_file() and cj.is_file()):
            continue
        try:
            s = json.loads(sj.read_text(encoding="utf-8"))
            cs = json.loads(cj.read_text(encoding="utf-8"))
            t = C.ms(datetime.fromisoformat(str(s["as_of"]).replace("Z", "+00:00")))
        except (ValueError, KeyError, TypeError, OSError):
            continue
        if not (C.ms(lo) <= t < C.ms(hi)):
            continue
        for k, c in enumerate(cs):
            g = c.get("gate") or {}
            et = c.get("entry_type")
            side = {"long": 1, "short": -1}.get(str(c.get("side")))
            e, st = c.get("entry"), c.get("stop")
            if g.get("decision") != "pass" or (c.get("asset_class") or g.get("asset_class")) != "crypto" or et not in ("pegged_limit", "market") or side is None:
                continue
            if e is None or st is None or not np.isfinite(float(e)) or not np.isfinite(float(st)) or float(e) <= 0:
                continue
            out.append({"uid": f"C|{d.name}|{k}|{c.get('symbol')}", "cell": "candidates", "symbol": c.get("symbol"), "spec": c.get("sleeve"), "side": side,
                        "t": t, "entry": float(e), "stop": float(st), "entry_type": et, "state": "session"})
    return out


def engine_legs(entry_type: str) -> tuple[float, float]:
    """(entry leg, exit leg) in bp as the engine prices them (pktaud.checks._entry_bps with no tier; exit taker + slippage)."""
    from ai_trader.research.pktaud.checks import _entry_bps

    return float(_entry_bps(entry_type, None)), C.ENGINE["taker"] + C.ENGINE["slip"]


def er_table(units: list[dict], U: pl.DataFrame, sym_slip: dict[str, float]) -> pl.DataFrame:
    """Per unit: engine legs, measured legs (entry: maker + peg cost or taker + one-sided taker slip at the decision candle;
    exit: taker + the symbol's January mean two-sided taker slip), delta R (common.delta_r) and the decision day."""
    m = {r["uid"]: r for r in (U.to_dicts() if U is not None and U.height else [])}
    rows = []
    for u in units:
        ie, oe = engine_legs(u["entry_type"])
        mu = m.get(u["uid"], {})
        if u["entry_type"] == "pegged_limit":
            x = mu.get("peg", np.nan)
            im = C.ENGINE["maker"] + x
        else:
            x = mu.get("taker", np.nan)
            im = C.ENGINE["taker"] + x
        ss = sym_slip.get(u["symbol"], np.nan)
        om = C.ENGINE["taker"] + ss
        dr = C.delta_r(u["entry"], u["stop"], ie, oe, im, om) if (np.isfinite(im) and np.isfinite(om)) else np.nan
        rows.append({**{k: u[k] for k in ("uid", "cell", "symbol", "spec", "side", "t", "entry", "stop", "entry_type", "state")},
                     "in_eng": ie, "out_eng": oe, "in_meas": im, "out_meas": om, "delta": dr, "day": int(u["t"]) // C.DAY,
                     "why": mu.get("why", "no measurement row") if not np.isfinite(dr) else ""})
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def symbol_slip_means(D: pl.DataFrame) -> dict[str, float]:
    """Per crypto symbol: mean two-sided taker slip over its tiered decisions in the pass (all decisions if none tiered)."""
    out = {}
    g = D.filter(pl.col("slip").is_not_nan() & pl.col("slip").is_not_null())
    for (sym,), x in g.group_by(["symbol"]):
        t = x.filter(pl.col("tier") >= 0)
        out[str(sym)] = float((t if t.height else x)["slip"].mean())
    return out


# ============================================================================================ statistics
def slipt_stat(P: pl.DataFrame) -> dict:
    from ai_trader.research.costaud import common as CC

    cr = P.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0) & pl.col("cost").is_not_nan() & pl.col("cost").is_not_null())
    tiers, desc = {}, {}
    for code, name in enumerate(C.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        if g.height == 0:
            tiers[name] = {"n": 0}
            continue
        tiers[name] = CC.t_test(CC.cluster2_mean(g["cost"].to_numpy(), g["day"].to_numpy(), g["symbol"].to_numpy()), C.ENGINE["peg_slip"])
        desc[name] = {"n": g.height, "symbols": g["symbol"].n_unique(), "fill_15m": float(g["filled"].mean()), "mean": float(g["cost"].mean()),
                      "median": float(g["cost"].median()), "p90": float(g["cost"].quantile(0.9))}
    return {"tiers": tiers, "desc": desc, "rule": C.slipt_rule(tiers)}


def taker_units(D: pl.DataFrame) -> pl.DataFrame:
    """Tiered crypto taker decisions -> per symbol|tier: n, mean slip."""
    g = D.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0) & pl.col("slip").is_not_nan() & pl.col("slip").is_not_null())
    return g.with_columns((pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit")).group_by("unit").agg(pl.len().alias("n"), pl.col("slip").mean().alias("x"),
                                                                                                                  pl.col("tier").first())


def peg_decisions(P: pl.DataFrame) -> pl.DataFrame:
    """costtrt.build's peg table: tiered crypto decisions with both sides costed, cost = side mean."""
    g = P.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
    d = (g.group_by("symbol", "i", "t", "tier").agg(pl.col("cost").filter(pl.col("cost").is_not_nan()).mean().alias("cost"),
                                                     pl.col("cost").filter(pl.col("cost").is_not_nan()).len().alias("n_sides"))
         .filter(pl.col("n_sides") == 2).drop("n_sides"))
    return d.with_columns((pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit"))


def peg_units(P: pl.DataFrame) -> pl.DataFrame:
    return peg_decisions(P).group_by("unit").agg(pl.len().alias("n"), pl.col("cost").mean().alias("x"), pl.col("tier").first())


def mae_stat(jan_units: pl.DataFrame, base_kind: dict, seed: int) -> dict:
    """OSA-*-L: units with >= MIN_UNIT observations in the base and in January; costtrt.common.mae_arm."""
    from ai_trader.research.costtrt import common as CT

    bu = {u: v for u, v in base_kind["units"].items() if v["n"] >= C.MIN_UNIT}
    j = {r["unit"]: r for r in jan_units.to_dicts() if r["n"] >= C.MIN_UNIT}
    units = sorted(set(bu) & set(j))
    xa = np.array([bu[u]["x"] for u in units], float)
    xb = np.array([j[u]["x"] for u in units], float)
    ref = np.array([base_kind["tier_ref"][str(int(u.split("|")[1]))] for u in units], float)
    m = CT.mae_arm(xa, xb, ref, seed=seed)
    rho = CT.rank_rho(xa, xb) if len(units) >= 3 else None
    return {"units": units, "n_base_eligible": len(bu), "n_jan_eligible": len(j), "mae": m, "rule": C.mae_rule(m), "rho_reported": rho,
            "by_tier": {str(k): int(sum(1 for u in units if u.endswith(f"|{k}"))) for k in (0, 1, 2)},
            "level_shift_median": float(np.median(xb - xa)) if len(units) else None}


def tf_arm(D: pl.DataFrame, base_tf: dict, seed: int) -> dict:
    """OSA-TAKSLIP-L TradFi arm (reported): per symbol December vs January mean slip (>= MIN_UNIT each); Spearman with the unit
    bootstrap and the MAE ratio against the pooled December TradFi mean."""
    from ai_trader.research.costtrt import common as CT

    g = D.filter((pl.col("cls") == "tradfi") & pl.col("slip").is_not_nan() & pl.col("slip").is_not_null()).group_by("symbol").agg(pl.len().alias("n"), pl.col("slip").mean().alias("x"))
    j = {r["symbol"]: r for r in g.to_dicts() if r["n"] >= C.MIN_UNIT}
    bu = {s: v for s, v in base_tf["symbols"].items() if v["n"] >= C.MIN_UNIT}
    syms = sorted(set(j) & set(bu))
    xa = np.array([bu[s]["x"] for s in syms])
    xb = np.array([j[s]["x"] for s in syms])
    if len(syms) < 3:
        return {"n": len(syms)}
    return {"n": len(syms), "rho": CT.rank_rho(xa, xb), "unit_boot": CT.boot_summary(CT.unit_boot(xa, xb, reps=2000, seed=seed)),
            "mae_vs_pooled": CT.mae_arm(xa, xb, np.full(len(syms), base_tf["pooled"]), reps=2000, seed=seed + 1)}


def sweep_tables(P: pl.DataFrame) -> dict:
    """January per-symbol fills / sweeps and per symbol-day matrices from tiered crypto peg rows."""
    cr = P.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
    fl = cr.filter(pl.col("filled"))
    per = fl.group_by("symbol").agg(pl.len().alias("n"), pl.col("sw").cast(pl.Int64).sum().alias("s"))
    days = sorted(fl["day"].unique().to_list())
    sd = fl.group_by("symbol", "day").agg(pl.col("sw").cast(pl.Float64).sum().alias("s"), pl.len().alias("n"))
    return {"per": {r["symbol"]: {"n": int(r["n"]), "s": int(r["s"])} for r in per.to_dicts()}, "days": [int(x) for x in days],
            "sd": {(r["symbol"], int(r["day"])): (float(r["s"]), float(r["n"])) for r in sd.to_dicts()}}


def sweep_stat(J: dict, base_sw: dict, seed: int) -> dict:
    """TRT-SWEEP-SHARE-L: sweep.common.trait_test(December -> January | December cost level, December modal tier)."""
    from ai_trader.research.sweep import common as SW

    units = sorted(s for s, v in base_sw["symbols"].items() if v["fills"] >= C.MIN_FILLS and J["per"].get(s, {}).get("n", 0) >= C.MIN_FILLS)
    if len(units) < C.MIN_UNITS:
        return {"n": len(units), "units": units, "rule": {"verdict": "inconclusive", "enough": False}}
    bd = base_sw["days"]
    SA = np.array([[base_sw["S"][s][k] for k in range(len(bd))] for s in units], float)
    NA = np.array([[base_sw["N"][s][k] for k in range(len(bd))] for s in units], float)
    CsA = np.array([[base_sw["Cs"][s][k] for k in range(len(bd))] for s in units], float)
    CnA = np.array([[base_sw["Cn"][s][k] for k in range(len(bd))] for s in units], float)
    jd = J["days"]
    SB = np.array([[J["sd"].get((s, d), (0.0, 0.0))[0] for d in jd] for s in units], float)
    NB = np.array([[J["sd"].get((s, d), (0.0, 0.0))[1] for d in jd] for s in units], float)
    shA = SA.sum(1) / NA.sum(1)
    shB = SB.sum(1) / NB.sum(1)
    costA = np.array([base_sw["symbols"][s]["cost"] for s in units], float)
    tierA = np.array([base_sw["symbols"][s]["tier"] for s in units], np.int64)
    t = SW.trait_test(shA, shB, costA, tierA, SA, NA, SB, NB, CsA, CnA, seed=seed)
    return {"n": len(units), "units": units, "trait": t, "rule": C.sweep_rule(t), "share_quartiles": {"dec": np.percentile(shA, [25, 50, 75]).tolist(),
                                                                                                         "jan": np.percentile(shB, [25, 50, 75]).tolist()}}


def er_stat(E: pl.DataFrame, seed: int) -> dict:
    from ai_trader.research.pktaud import common as PK

    cells = {}
    for k, name in enumerate(("trend", "candidates")):
        g = E.filter((pl.col("cell") == name) & pl.col("delta").is_not_nan() & pl.col("delta").is_not_null()) if E.height else E
        allc = E.filter(pl.col("cell") == name).height if E.height else 0
        if g.height == 0:
            cells[name] = {"n": 0, "units_total": allc}
            continue
        t = PK.tost(g["delta"].to_numpy(), g["day"].to_numpy(), C.ER_MARGIN, seed=seed + k)
        t.update(units_total=allc, unmeasured=allc - g.height, by_entry_type={et: int(x.height) for (et,), x in g.group_by(["entry_type"])},
                 mean_in_meas=float(g["in_meas"].mean()), mean_out_meas=float(g["out_meas"].mean()))
        cells[name] = t
    return {"cells": cells, "rule": C.er_rule(cells)}
