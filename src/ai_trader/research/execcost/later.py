"""IP-1 later reads of EXECCOST on January 2027 data (frozen with the EXECCOST registration): MEC-AS1-PEGFILL-L,
MEC-AS1-DECAY-L, MEC-AS1-1M-L, MON-AS1-DELAY-L. Each is one part ('J'), read once on or after READ_FROM, regardless of the
parent's verdict.

Refuses before READ_FROM, unless the premise gate passed (RB-1) and unless the sources of the registered functions hash to
the values pinned here (pins()).

Data, read through Lake.read_asof at the read time, one UTC day partition at a time (if a day has left the lake, its copy in
data/archive is read through the same reader pointed at the archive root):
  flow_3s linear 2026-12-24 .. 2027-02-01: turnover / rank / median spread per symbol-day (COSTAUD's measure.turnover
    definition: turnover = (buy + sell notional) x 28,800 / candles, covered iff >= 14,400 candles, ordinal rank of turnover
    among covered perps) for the tiers of each decision (live_small.tiers on the previous UTC day, COSTAUD's tier_inputs rule,
    and the decision candle's spread); EXStream (H-AS1's rule, horizons 3 .. 1,800 s) on every linear symbol from 2026-12-31
    (warm-up) with events scored 2027-01-01 00:00 .. 2027-02-01 00:00;
  flow_1m linear 2026-12-31 .. 2027-02-01: Stream1m (MEC-AS1-1M's 1-minute measure);
  peg rows: per batch of 4 symbols, flow_3s 2026-12-31 .. 2027-02-01 01:00 compacted with costaud.build.compact onto the 3 s
    grid; decisions every 15 minutes in January on live-tier crypto symbols (TradFi descriptive) as costaud.measure.run_symbol;
    peg_sim base (with the 60 s markout) and delayed (skip 10, same deadline); AS1 flags from H-AS1's rule on the same grid;
    tick and symbol_type from the lake instruments snapshots known at each candle (the premise used MICRO's PIT copy, which
    ends 2026-12-29).
Statistics: the parents' registered estimators and part rules on the single part J (symbol-day clusters).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.execcost.later [PEGFILL,DECAY,1M,DELAY]
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.execcost import common as C

READ_FROM = date(2027, 2, 3)
L_FIRST = datetime(2026, 12, 24, tzinfo=UTC)
L_WARM = datetime(2026, 12, 31, tzinfo=UTC)
L_START = datetime(2027, 1, 1, tzinfo=UTC)
L_END = datetime(2027, 2, 1, tzinfo=UTC)
PINS: dict = {
    "EXStream": "df07e208ad03910ec3c542405b2ca10442659fa7956d77596ad228667f0bbafa",
    "events": "2715fa9afe1a1f30d4a7aa93a2d071a48491dd67fbba554e95235ee1c8764df7",
    "annotate": "0c38018d1807e211cd7a008bd27c0755f3998fa25e7895e3b7acc103cb05a75d",
    "peg_sim": "886f531b45b16c31ec213c04c3be4a04a8db41902e36d49edb5fa40fdbcff406",
    "within_parts": "ba21f3785ca023d7648c7e81c83212824d899cc8f18d22a9c76cc29e305ba0af",
    "test_lower": "0f07988f4dcd79f3a97c508357952c54b4246b6a75f2bae9e4abd9a969442966",
    "test_upper": "26ca5ea5c202b108a89a3219d4a663916bb55bf4ffffead268f3df982b387d48",
    "decay_test": "0cbc9d74e7aa8343b29235fee5917928a7ecc0dfd85b207b862a4d6e1b5d4c2a",
    "onem_test": "228cbc9707e62f009dcdefb0c05b69153ee0462483eedc329b55d26f12ea2029",
    "Stream1m": "1045ecbc23e9b12030537ac3494672c2d5c44b9384bfe05f6cef94adaed4e34a",
    "tier_for": "85a6688e07ba75dfc99fe84917512e4f5e82a246fbd795daf3e42b52349d1a16",
    "fill_state": "e00d4ab7f13c513a62ba012608b10fb45cfdfb5cce3ee7f0868548f90295e862",
    "taker_slip": "34189458863cdb175299cb85b7657e3189a7b7c5d859f3925069aff7a7ddf2a5",
    "touch_arrays": "76399c7e42874a03d5bb4a635fe992093cc1d390dc5457fa3bfba3a3c5deaa2d",
}   # sha256 of the sources at the premise commit (pins())
IDS = {"PEGFILL": "MEC-AS1-PEGFILL-L", "DECAY": "MEC-AS1-DECAY-L", "1M": "MEC-AS1-1M-L", "DELAY": "MON-AS1-DELAY-L"}


def _src(f) -> str:
    return hashlib.sha256(inspect.getsource(f).encode()).hexdigest()


def pins() -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.execcost import premise as P

    return {"EXStream": _src(C.EXStream), "events": _src(C.events), "annotate": _src(C.annotate), "peg_sim": _src(C.peg_sim),
            "within_parts": _src(C.within_parts), "test_lower": _src(C.test_lower), "test_upper": _src(C.test_upper),
            "decay_test": _src(C.decay_test), "onem_test": _src(C.onem_test), "Stream1m": _src(P.Stream1m),
            "tier_for": _src(CC.tier_for), "fill_state": _src(M.fill_state), "taker_slip": _src(CC.taker_slip), "touch_arrays": _src(CC.touch_arrays)}


def _check(today: date) -> None:
    if today < READ_FROM:
        raise SystemExit(f"EXECCOST later reads are read on or after {READ_FROM}; today is {today}")
    C.gate()
    got = pins()
    for k, v in PINS.items():
        if got.get(k) != v:
            raise SystemExit(f"EXECCOST later read: {k} changed since registration ({got.get(k)} != {v})")


def _days(a, b):
    out, d = [], a
    while d < b:
        out.append(d)
        d += timedelta(days=1)
    return out


def _lakes():
    from ai_trader.research.microrep import flow as F
    from ai_trader.storage.lake import Lake

    lakes = [F.lake()]
    arch = C.ROOT / "data" / "archive"
    if arch.is_dir():
        la = Lake(root=arch)
        la.con.execute("SET memory_limit = '450MB'")
        la.con.execute("SET threads = 1")
        lakes.append(la)
    return lakes


def _lake_for(lakes, day, table="flow_3s"):
    for lk in lakes:
        d = lk.root / table / "venue=bybit" / "category=linear" / f"date={day.date().isoformat()}"
        if d.is_dir() and any(d.glob("*.parquet")):
            return lk
    return None


def instruments(as_of) -> pl.DataFrame:
    from ai_trader.research.microrep import flow as F

    d = F.lake().read_asof("instruments", as_of, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "symbol_type", "tick_size", "known_ts"])
    return d.with_columns(pl.col("symbol_type").fill_null(""), pl.col("known_ts").dt.epoch("ms").alias("k_ms")).sort("k_ms")


def pass_flow3s(as_of) -> tuple[pl.DataFrame, pl.DataFrame]:
    from ai_trader.research.microrep import flow as F
    from ai_trader.research.untested2.flow3s import DayPart

    lakes = _lakes()
    st = C.EXStream(C.AS_H, C.DECAY_H, C.H_MAX_RUN)
    turn, tracked = [], set()
    cols = ["symbol", "event_ts", "mid", "ofi", "book_cov", "spread_bps", "buy_notional", "sell_notional", "known_ts"]
    for day in _days(L_FIRST, L_END + timedelta(days=1)):
        lk = _lake_for(lakes, day)
        seen = set()
        if lk is not None:
            part = DayPart(lk, day, "linear")
            syms = F.day_symbols(lk, day, "linear", as_of)
            for i in range(0, len(syms), 16):
                df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + 16], start=day, end=day + timedelta(days=1),
                                    filters={"venue": "bybit", "category": "linear"}, columns=cols)
                if df.height == 0:
                    continue
                df = df.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort(["symbol", "ms"])
                for (sym,), g in df.group_by(["symbol"], maintain_order=True):
                    g = g.unique("ms", keep="last", maintain_order=True)
                    f = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
                    from ai_trader.research.microrep.common import day_grid

                    a, _ = day_grid(C.ms(day), g["ms"].to_numpy(), {"mid": f("mid"), "ofi": f("ofi"), "cov": f("book_cov"), "spread": f("spread_bps")})
                    if day < L_END:
                        turn.append({"symbol": sym, "day": day.date().isoformat(), "n": g.height,
                                     "turnover": float(np.nansum(f("buy_notional")) + np.nansum(f("sell_notional"))) * 28_800 / max(g.height, 1)})
                    if day >= L_WARM:
                        lm, of = C.as1_inputs(a["mid"], a["ofi"], a["cov"])
                        st.step(sym, C.ms(day), lm, of)
                        seen.add(sym)
                del df
        if day >= L_WARM:
            for sym in tracked - seen:
                st.step(sym, C.ms(day), None, None)
            tracked |= seen
        C.log("later flow_3s", day.date(), len(seen))
    for sym in sorted(tracked):
        st.flush(sym, C.ms(L_END + timedelta(days=1)))
    H = st.table().filter((pl.col("hour") * C.H1 >= C.ms(L_START)) & (pl.col("hour") * C.H1 < C.ms(L_END)))
    T = pl.DataFrame(turn).with_columns((pl.col("n") >= 14_400).alias("cov_ok"))
    T = T.with_columns(pl.when(pl.col("cov_ok")).then(pl.col("turnover")).otherwise(None).alias("turnover_ok"))
    T = T.with_columns(pl.col("turnover_ok").rank("ordinal", descending=True).over("day").alias("rank"))
    return H, T


def pass_flow1m() -> pl.DataFrame:
    from ai_trader.research.execcost import premise as P

    lakes = _lakes()
    st = P.Stream1m(marks=True)
    for day in _days(L_WARM, L_END + timedelta(days=1)):
        lk = _lake_for(lakes, day, "flow_1m")
        one = P._day1m(lk, day, "linear") if lk is not None else {}
        for sym, a in one.items():
            st.step(sym, day, a)
        for sym in st.tracked - set(one):
            st.step(sym, day, None)
        st.tracked |= set(one)
    st.flush_all(L_END + timedelta(days=1))
    T = st.counts_table()
    return T.filter((pl.col("day") * C.DAY >= C.ms(L_START)) & (pl.col("day") * C.DAY < C.ms(L_END)))


def pass_peg(as_of, T: pl.DataFrame, batch: int = 4) -> pl.DataFrame:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costaud.build import COLS, compact
    from ai_trader.research.untested2.flow3s import DayPart

    lakes = _lakes()
    inst = instruments(as_of)
    turn = T.select("symbol", "day", "rank", "turnover_ok")
    jan = T.filter(pl.col("day") >= L_START.date().isoformat())["symbol"].unique().sort().to_list()
    g0, g1 = C.ms(L_WARM), C.ms(L_END) + 3_600_000
    out = []
    for b in range(0, len(jan), batch):
        syms = jan[b:b + batch]
        frames = []
        for day in _days(L_WARM, L_END + timedelta(days=1)):
            lk = _lake_for(lakes, day)
            if lk is None:
                continue
            end = min(day + timedelta(days=1), L_END + timedelta(hours=1))
            df = DayPart(lk, day, "linear").read_asof("flow_3s", as_of, symbols=syms, start=day, end=end,
                                                     filters={"venue": "bybit", "category": "linear"}, columns=COLS + ["ofi"])
            if df.height:
                c = compact(df).unique(["symbol", "ms"], keep="last")
                o = df.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("ofi").cast(pl.Float64), "known_ts").sort("symbol", "ms", "known_ts").unique(["symbol", "ms"], keep="last")
                frames.append(c.join(o.drop("known_ts"), on=["symbol", "ms"], how="left"))
            del df
        if not frames:
            continue
        A = pl.concat(frames, how="vertical_relaxed")
        del frames
        for sym in syms:
            g = A.filter(pl.col("symbol") == sym)
            if g.height == 0:
                continue
            d = pl.DataFrame({"ms": np.arange(g0, g1, C.S3, dtype=np.int64)}).join(g.drop("symbol"), on="ms", how="left").sort("ms")
            a = M.arrays(d)
            ofi = d["ofi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            del d
            lm, of = C.as1_inputs(a["mid"], ofi, a["book_cov"])
            ok, sg = C.events(lm, of)
            ev = np.flatnonzero(ok)
            stype, tick = M.sym_meta(inst, sym, a["ms"])
            stp = stype[-1] if len(stype) else None
            cls = "crypto" if stp in ("", "innovation") else ("tradfi" if stp is not None else None)
            dec = M.grid_idx(a["ms"], CC.GRID_C)
            dec = dec[(a["ms"][dec] >= C.ms(L_START)) & (a["ms"][dec] < C.ms(L_END))]
            dec = dec[a["usable"][dec]]
            if len(dec) == 0:
                continue
            t_dec = a["ms"][dec] + C.S3
            rk, tv = M.tier_inputs(sym, t_dec, turn)
            tier = CC.tier_for(rk, tv, a["spread_bps"][dec])
            is_tf = cls == "tradfi"
            if stp != "" and not is_tf:
                tier = np.full(len(dec), -1, np.int8)
            sel = (tier >= 0) | is_tf
            if not sel.any():
                continue
            caps = np.array([x["cap"] for x in CC.TIERS] + [np.nan])
            q = np.where(tier >= 0, caps[tier], np.nan) if not is_tf else np.full(len(dec), CC.TF_NOTIONAL)
            qc = np.where(np.isfinite(q), q, 50.0)[sel]
            fg = CC.TAKER_BPS[cls or "crypto"] - CC.MAKER_BPS[cls or "crypto"]
            base = C.peg_sim(a, dec[sel], tick[dec][sel], qc, fg, marks={60: 20})
            dl = C.peg_sim(a, dec[sel], tick[dec][sel], qc, fg, skip=C.DELAY_C)
            ann = C.annotate(ev.astype(np.int64), sg[ev].astype(np.int8), base["i"], base["side"], base["f"])
            tmap = dict(zip(dec[sel].tolist(), tier[sel].tolist(), strict=True))
            t_of = a["ms"][base["i"]] + C.S3
            out.append(pl.DataFrame({"symbol": sym, "t": t_of, "side": base["side"], "day": t_of // C.DAY, "tier": np.array([tmap[i] for i in base["i"]], np.int8), "cls": cls,
                                     "stype": stp, "filled": base["filled"], "mark60": base["mark60"], "cost": base["cost"], "cost_d": dl["cost"], **ann}))
            del a
        del A
        C.log("later peg batch", b // batch + 1, "of", (len(jan) + batch - 1) // batch)
    return pl.concat(out, how="vertical_relaxed")


def run(which=("PEGFILL", "DECAY", "1M", "DELAY"), today: date | None = None) -> dict:
    from ai_trader.research.execcost import run as R
    from ai_trader.research.untested2 import flow3s as U

    today = today or datetime.now(UTC).date()
    _check(today)
    as_of = datetime.now(UTC)
    types = R.P.symbol_types()
    res = {"as_of": as_of.isoformat(), "window": [L_START.isoformat(), L_END.isoformat()]}
    H, T = pass_flow3s(as_of)
    if "DECAY" in which:
        b = R._decay_book(H.filter(pl.col("symbol").is_in(U.PERPS)), C.SEED + 501)
        J = b["parts"]["B"]                                     # every January day is after PART_B: part 'B' carries J
        v = "supports" if J["pass"] else "contradicts" if J["contra"] else "inconclusive"
        res[IDS["DECAY"]] = {"verdict": v, "J": J}
    if "1M" in which:
        crypto = [s for s, t in types.items() if t == ""]
        O = pass_flow1m().filter(pl.col("symbol").is_in(crypto))
        S3 = H.filter(pl.col("symbol").is_in(crypto)).with_columns((pl.col("hour") * C.H1 // C.DAY).alias("day")).group_by(["symbol", "day"]).agg(pl.col("nv30").sum(), pl.col("s30").sum())
        Jd = S3.join(O, on=["symbol", "day"], how="inner").filter((pl.col("nv30") >= C.MIN_EV3) & (pl.col("n1") >= C.MIN_EV1))
        r = C.onem_test(Jd["day"].to_numpy(), (Jd["s30"] / Jd["nv30"]).to_numpy(), (Jd["s1"] / Jd["n1"]).to_numpy(), Jd["s30"].to_numpy(), Jd["nv30"].to_numpy(),
                        Jd["s1"].to_numpy(), Jd["n1"].to_numpy(), seed=C.SEED + 503)
        res[IDS["1M"]] = {"verdict": "supports" if r["pass"] else "contradicts" if r["contra"] else "inconclusive", "J": r}
    if "PEGFILL" in which or "DELAY" in which:
        Pg = pass_peg(as_of, T).with_columns((pl.col("symbol") + "|" + pl.col("day").cast(pl.Utf8)).alias("sd"))
        cr = Pg.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
        if "PEGFILL" in which:
            f = cr.filter(pl.col("filled"))
            s, h, na, no = C.within_parts(f["mark60"].to_numpy(), f["fill_adv"].to_numpy(), f["sd"].to_numpy())
            r = C.test_lower(s, h, C.H0_PEG, C.MAT_PEG, seed=C.SEED + 505)
            r.update(symbol_days=len(h), n_flag=int(na.sum()), n_other=int(no.sum()))
            res[IDS["PEGFILL"]] = {"verdict": "supports" if r["pass"] else "contradicts" if r["contra"] else "inconclusive", "J": r}
        if "DELAY" in which:
            g = cr.filter(pl.col("dec_adv")).with_columns((pl.col("cost") - pl.col("cost_d")).alias("sav")).filter(pl.col("sav").is_finite())
            sd = g.group_by("sd").agg(pl.col("sav").sum().alias("s"), pl.len().alias("n"))
            r = C.test_upper(sd["s"].to_numpy(), sd["n"].to_numpy(), 0.0, C.MAT_DELAY, seed=C.SEED + 507)
            alld = float(g["sav"].sum() / max(cr.filter(pl.col("cost").is_finite()).height, 1))
            r.update(decisions=g.height, all_decision_mean_saving_bp=alld)
            ok = r["pass"] and alld >= 0
            res[IDS["DELAY"]] = {"verdict": "supports" if ok else "contradicts" if r["contra"] else "inconclusive", "J": r}
    C.save("later.json", res)
    return res


if __name__ == "__main__":
    w = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("PEGFILL", "DECAY", "1M", "DELAY")
    print(json.dumps(C.jsonable(run(w)), indent=1)[:6000])
