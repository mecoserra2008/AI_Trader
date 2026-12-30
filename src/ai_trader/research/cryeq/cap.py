"""D-CRYEQ-CAP (exact check, descriptive): what would including stock / ETF perps in the crypto stress cluster block?

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryeq.cap [desk walk replay | all]

desk    The desk's 2026 candidates (data/sessions/*/candidates.json, 200 sessions): candidates by asset class and symbol; TradFi
        (stock / ETF perp) candidates; of those, how many came in a BTC stress hour (H-AUD-CORR's 1h clock: the previous closed 1h
        bar is a stress hour) and how many would meet a full crypto cluster. Counts only; no decision is scored (principle 1).
walk    WS16-on-TradFi: the WS16 trade layer (agent.trend_sleeves.walk, both specs, unchanged) on the lake's stock / ETF perps
        (stock or ETF symbol type; SPY, GDX and IBIT out), 1h bars = eq/klines 1h (to 2026-12-01) then the lake's Bybit LAST 1h
        (as of common.AS_OF), 4h bars aggregated on 00/04/.. UTC, market_frame through a read-only stand-in (no lake call), signals
        from the first warm close (trend_zoo lookback), net R by trend_sleeves.net_r. No weekend block (the tested base spec).
replay  Per spec: the WS16 crypto entries (v1ccost/er_fund.parquet, COSTOPX's input) merged with the TradFi entries, replayed in entry
        order. Weights in the stress cluster (entry in a stress hour): btc_beta crypto 1, other crypto 0.9 (KILLFUT / COSTOPX's 'about
        0.9': with cap 3 any weight 0.76-1.0 blocks the same), TradFi w_tf in (0 = outside, today's scope; 0.3; 0.9; 1.0). The live
        btc_beta cap (3 same-direction btc_beta positions) applies in every variant; a TradFi perp's live class is the live rule's
        (720 h corr to BTC > 0.7, or unknown with < 300 aligned lake returns -> btc_beta, fail closed), and an arm uses the
        correlation on the merged eq/klines + lake bars. Reported from 2026-05-01: TradFi entries, entries blocked vs w_tf = 0
        (TradFi and crypto), positions affected, by session (US cash 09:30-16:00 ET on NYSE days / weekday off-hours / weekend),
        mean R of blocked entries.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

TF_TYPES = ("stock", "ETF")
FROM = datetime(2026, 5, 1, tzinfo=UTC)
REPORT_FROM = int(FROM.timestamp() * 1000)
END_MS = int(datetime(2026, 12, 28, tzinfo=UTC).timestamp() * 1000)


def tf_universe() -> list[str]:
    import duckdb

    q = ("select symbol, any_value(symbol_type) st from read_parquet('" + str(C.ROOT / "data/lake/instruments/**/*.parquet").replace("\\", "/")
         + "', union_by_name=true) group by symbol")
    t = dict(duckdb.sql(q).fetchall())
    syms = [r[0] for r in duckdb.sql("select distinct symbol from read_parquet('" + str(C.ROOT / "data/lake/bars/venue=bybit/price_type=last/freq=1h/year=2026/*.parquet").replace("\\", "/") + "')").fetchall()]
    return sorted(s for s in syms if t.get(s) in TF_TYPES and s not in C.EXCLUDED and s not in C.NOT_STOCK)


def bars_1h(sym: str) -> pl.DataFrame:
    """event_ts (ms), o, h, l, c, v, turnover: eq/klines 1h, then the lake's bars after the klines end (lake rows win on overlap)."""
    parts = []
    p = C.EQK / f"{sym}.parquet"
    if p.is_file():
        k = pl.read_parquet(C.check_read(p)).select(pl.col("t").cast(pl.Int64).alias("ts"), *(pl.col(c).cast(pl.Float64) for c in ("o", "h", "l", "c", "v", "turnover")))
        parts.append(k.with_columns(pl.lit(0).alias("src")))
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", C.AS_OF, symbols=[sym], start=FROM, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "open", "high", "low", "close", "volume", "turnover"])
    if b.height:
        parts.append(b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), *(pl.col(a).cast(pl.Float64).alias(z) for a, z in
                                                                                (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("volume", "v"), ("turnover", "turnover")))).with_columns(pl.lit(1).alias("src")))
    if not parts:
        return pl.DataFrame()
    x = pl.concat(parts).sort("ts", "src").unique("ts", keep="last").sort("ts")
    return x.filter((pl.col("ts") % C.H1 == 0) & (pl.col("c") > 0) & (pl.col("ts") < int(C.AS_OF.timestamp() * 1000)))


class _Stand:
    """Read-only Lake.bars stand-in serving the merged 1h bars and their 4h aggregation (market_frame / sigma read only bars)."""

    def __init__(self, b1: pl.DataFrame):
        tz = pl.Datetime("ms", "UTC")
        one = b1.select(pl.col("ts").cast(tz).alias("event_ts"), (pl.col("ts") + C.H1).cast(tz).alias("close_ts"), (pl.col("ts") + C.H1).cast(tz).alias("known_ts"),
                        pl.col("o").alias("open"), pl.col("h").alias("high"), pl.col("l").alias("low"), pl.col("c").alias("close"), pl.col("v").alias("volume"), "turnover")
        g = b1.with_columns((pl.col("ts") // (4 * C.H1) * (4 * C.H1)).alias("b")).sort("ts").group_by("b", maintain_order=True).agg(
            pl.col("o").first(), pl.col("h").max(), pl.col("l").min(), pl.col("c").last(), pl.col("v").sum(), pl.col("turnover").sum(), pl.len().alias("n"))
        g = g.filter(pl.col("n") == 4)          # complete 4h bars only
        four = g.select(pl.col("b").cast(tz).alias("event_ts"), (pl.col("b") + 4 * C.H1).cast(tz).alias("close_ts"), (pl.col("b") + 4 * C.H1).cast(tz).alias("known_ts"),
                        pl.col("o").alias("open"), pl.col("h").alias("high"), pl.col("l").alias("low"), pl.col("c").alias("close"), pl.col("v").alias("volume"), "turnover")
        self.f = {"1h": one, "4h": four}

    def bars(self, symbol, freq, as_of, *, price_type="last", start=None, venue="bybit"):
        x = self.f.get(freq, self.f["4h"].clear())
        x = x.filter(pl.col("known_ts") <= as_of)
        return x.filter(pl.col("event_ts") >= start) if start is not None else x


def walk_tf(sym: str) -> list[dict]:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame

    b1 = bars_1h(sym)
    if b1.height < 24 * 80:
        return []
    st = _Stand(b1)
    f4 = market_frame(sym, "4h", C.AS_OF, funding=False, oi=False, lake=st)
    sg = TS.signals_from_frame(sym, f4, C.AS_OF)
    lb = TS.lookback_bars()
    if len(sg) <= lb:
        return []
    path = {"ts": b1["ts"].to_numpy().astype(np.int64), "o": b1["o"].to_numpy(), "h": b1["h"].to_numpy(), "l": b1["l"].to_numpy(), "c": b1["c"].to_numpy()}
    costs = TS._costs()
    out = []
    for spec in TS.SLEEVES.values():
        w = TS.walk(sg.close_ms[lb:], sg.close[lb:], sg.s[spec.signal][lb:], sg.sigma4[lb:], path, start_ms=None, peg=None)
        for tr in w["trades"]:
            out.append({"symbol": sym, "spec": spec.spec, "side": "long" if tr["side"] > 0 else "short", "entry_ms": int(tr["entry_ms"]), "exit_ms": int(tr["exit_ms"]),
                        "R": TS.net_r(tr["side"], tr["entry"], tr["stop"], tr["exit"], "peg", costs), "why": tr["why"], "open_at_end": False})
        if w["open"]:
            op = w["open"]
            out.append({"symbol": sym, "spec": spec.spec, "side": "long" if op["side"] > 0 else "short", "entry_ms": int(op["entry_ms"]), "exit_ms": END_MS + 10 * C.DAY,
                        "R": TS.net_r(op["side"], op["entry"], op["stop"], op["mark"], "peg", costs), "why": "open", "open_at_end": True})
    return out


def session_of(t_ms: int) -> str:
    from ai_trader.research.tflong import common as TC

    ds, h, wd = C.et_parts(int(t_ms))
    m = datetime.fromtimestamp(int(t_ms) / 1000, UTC).astimezone(C.NY).minute
    if wd >= 6:
        return "weekend"
    if TC.nyse_day(ds) and ((h == 9 and m >= 30) or 10 <= h < 16):
        return "cash"
    return "off_hours"


# ============================================================================ desk
def desk() -> dict:
    tfu = set(tf_universe())
    from ai_trader.research.costopx import data as XD

    ts, stf = XD.btc_stress_hours()
    rows = []
    for d in sorted(C.SESSIONS.iterdir()):
        f = d / "candidates.json"
        if not f.is_file():
            continue
        x = json.loads(f.read_text(encoding="utf-8"))
        x = x.get("candidates", []) if isinstance(x, dict) else x
        sess = d.name
        try:
            t = int(datetime.strptime(sess[1:], "%Y%m%d-%H%M").replace(tzinfo=UTC).timestamp() * 1000)
        except ValueError:
            continue
        i = int(np.searchsorted(ts, t - C.H1, "right")) - 1          # the last 1h bar that closed by the session time
        stress = bool(stf[i]) if 0 <= i < len(stf) else False
        for c in x:
            sym = c.get("symbol")
            rows.append({"session": sess, "symbol": sym, "asset_class": c.get("asset_class") or (c.get("gate") or {}).get("asset_class"), "tradfi": sym in tfu,
                         "stress_hour": stress, "blocked": bool(c.get("blocked")), "sleeve": c.get("sleeve"), "side": c.get("side")})
    df = pl.DataFrame(rows)
    intents = 0
    tf_intents = 0
    for d in sorted(C.SESSIONS.iterdir()):
        f = d / "intents.jsonl"
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    intents += 1
                    try:
                        tf_intents += int(json.loads(line).get("symbol") in tfu)
                    except ValueError:
                        pass
    out = {"sessions": int(df["session"].n_unique()), "candidates": df.height, "by_asset_class": {str(k): int(v) for k, v in df.group_by("asset_class").len().iter_rows()},
           "symbols": {str(k): int(v) for k, v in df.group_by("symbol").len().sort("len", descending=True).iter_rows()},
           "tradfi_candidates": int(df["tradfi"].sum()), "tradfi_candidates_in_stress_hour": int((df["tradfi"] & df["stress_hour"]).sum()),
           "sessions_in_stress_hour": int(df.filter(pl.col("stress_hour"))["session"].n_unique()), "intents": intents, "tradfi_intents": tf_intents,
           "tradfi_universe": sorted(tfu), "first_session": df["session"].min(), "last_session": df["session"].max()}
    out["blocked_by_inclusion"] = 0 if out["tradfi_candidates"] == 0 else None
    C.save("cap_desk.json", out)
    C.log("desk", {k: v for k, v in out.items() if k not in ("symbols", "tradfi_universe")})
    return out


# ============================================================================ walk
def walk_all() -> dict:
    syms = tf_universe()
    rows, info = [], {}
    for s in syms:
        try:
            t = walk_tf(s)
            info[s] = {"trades": len(t)}
            rows += t
        except Exception as e:  # noqa: BLE001 - one symbol must not stop the check
            info[s] = {"error": str(e)[:200]}
        C.log(s, info[s])
    df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"symbol": pl.Utf8})
    df.write_parquet(C.guard(C.OUT / "cap_tf_entries.parquet"))
    out = {"universe": syms, "per_symbol": info, "entries": df.height}
    C.save("cap_walk.json", out)
    return out


# ============================================================================ replay
def live_class_tf(tf: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(live, merged) btc_beta class of each TradFi entry: live = gateaud.corr.corr_at on the lake (unknown -> btc_beta);
    merged = the same arithmetic on eq/klines + lake bars."""
    from ai_trader.research.gateaud.corr import corr_at

    live = np.ones(tf.height, bool)
    merged = np.ones(tf.height, bool)
    btc = D.lake_1h([C.BTC], datetime(2026, 3, 1, tzinfo=UTC))
    bmap = dict(zip(btc["ts"].to_list(), btc["close"].to_list(), strict=True))
    cache: dict = {}
    for i, (s, e) in enumerate(zip(tf["symbol"].to_list(), tf["entry_ms"].to_list(), strict=True)):
        r, _n = corr_at(s, int(e))
        live[i] = (r is None) or (r > 0.7)
        if s not in cache:
            b = bars_1h(s)
            cache[s] = dict(zip(b["ts"].to_list(), b["c"].to_list(), strict=True))
        pm = cache[s]
        t = [x for x in range(int(e) - 720 * C.H1, int(e), C.H1) if x in pm and x in bmap]
        if len(t) >= 2:
            a = np.array([pm[x] for x in t])
            b2 = np.array([bmap[x] for x in t])
            ra, rb = np.diff(np.log(a)), np.diff(np.log(b2))
            merged[i] = (len(ra) < 300) or (np.corrcoef(ra, rb)[0, 1] > 0.7)
    return live, merged


def replay_w(en, ex, sd, beta, tfm, stress, w_tf: float, w_non: float = 0.9, cap: int = C.CAP_MAX) -> np.ndarray:
    o = np.argsort(en, kind="stable")
    kept = np.zeros(len(en), bool)
    open_: list[int] = []

    def w(j):
        return w_tf if tfm[j] else (1.0 if beta[j] else w_non)

    for i in o:
        open_ = [j for j in open_ if ex[j] > en[i]]
        same = [j for j in open_ if sd[j] == sd[i]]
        ok = not (beta[i] and sum(1 for j in same if beta[j]) >= cap)
        if ok and stress[i] and w(i) > 0 and sum(w(j) for j in same) + w(i) > cap + 1e-12:
            ok = False
        if ok:
            kept[i] = True
            open_.append(i)
    return kept


def replay() -> dict:
    from ai_trader.research.costopx import data as XD
    from ai_trader.research.costopx import run as XR

    tf = pl.read_parquet(C.OUT / "cap_tf_entries.parquet")
    er = XD.er_fund().sort("entry_ms")
    ts, st = XD.btc_stress_hours()
    beta_c = XR.class_at_entry(er)
    s_c = XR.stress_at_entry(er, ts, st, 1)
    live_tf, merged_tf = live_class_tf(tf)
    tfx = tf.with_columns(pl.Series("beta_live", live_tf), pl.Series("beta_merged", merged_tf))
    s_tf = XR.stress_at_entry(tf, ts, st, 1)
    out = {"tf_entries": tf.height, "tf_btc_beta_live_share": float(live_tf.mean()) if tf.height else None,
           "tf_btc_beta_merged_share": float(merged_tf.mean()) if tf.height else None, "tf_stress_share": float(s_tf.mean()) if tf.height else None, "specs": {}}
    for spec in ("A", "B"):
        c = er.filter(pl.col("spec") == spec)
        mc = (er["spec"] == spec).to_numpy()
        t = tfx.filter(pl.col("spec") == spec)
        mt = (tf["spec"] == spec).to_numpy()
        en = np.r_[c["entry_ms"].to_numpy(), t["entry_ms"].to_numpy()].astype(np.int64)
        ex = np.r_[c["exit_ms"].to_numpy(), t["exit_ms"].to_numpy()].astype(np.int64)
        sd = np.r_[c["side"].to_numpy(), t["side"].to_numpy()]
        R = np.r_[c["R"].to_numpy(), t["R"].to_numpy()].astype(float)
        sym = np.r_[c["symbol"].to_numpy(), t["symbol"].to_numpy()]
        tfm = np.r_[np.zeros(c.height, bool), np.ones(t.height, bool)]
        stv = np.r_[s_c[mc], s_tf[mt]]
        ses = np.array([session_of(int(x)) for x in en])
        rep = (en >= REPORT_FROM) & (en < END_MS)
        res = {}
        for cls in ("live", "merged"):
            beta = np.r_[beta_c[mc], t[f"beta_{cls}"].to_numpy()]
            base = replay_w(en, ex, sd, beta, tfm, stv, 0.0)
            res[cls] = {"w0": {"kept_tf": int((base & tfm & rep).sum()), "kept_crypto": int((base & ~tfm & rep).sum()),
                               "tf_entries": int((tfm & rep).sum()), "tf_blocked_by_live_btc_beta_cap": int((~base & tfm & rep).sum())}}
            for w in C.CAP_TF_WEIGHTS[1:]:
                k = replay_w(en, ex, sd, beta, tfm, stv, w)
                blk = base & ~k & rep
                add = k & ~base & rep
                res[cls][f"w{w}"] = {"blocked_tf": int((blk & tfm).sum()), "blocked_crypto": int((blk & ~tfm).sum()), "newly_kept": int(add.sum()),
                                     "blocked_by_session": {s: int((blk & (ses == s)).sum()) for s in ("cash", "off_hours", "weekend")},
                                     "blocked_tf_mean_R": float(R[blk & tfm].mean()) if (blk & tfm).any() else None,
                                     "blocked_crypto_mean_R": float(R[blk & ~tfm].mean()) if (blk & ~tfm).any() else None,
                                     "blocked_symbols": sorted({str(x) for x in sym[blk]})}
        res["tf_by_session"] = {s: int((tfm & rep & (ses == s)).sum()) for s in ("cash", "off_hours", "weekend")}
        res["tf_in_stress"] = int((tfm & rep & stv).sum())
        res["tf_mean_R"] = float(R[tfm & rep].mean()) if (tfm & rep).any() else None
        out["specs"][spec] = res
    out["result"] = "descriptive"
    C.save("cap_replay.json", out)
    C.log("replay", json.dumps(C.jsonable(out))[:2000])
    return out


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = ["desk", "walk", "replay"]
    for s in steps:
        {"desk": desk, "walk": walk_all, "replay": replay}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
