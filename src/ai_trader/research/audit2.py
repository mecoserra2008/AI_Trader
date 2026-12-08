"""AUDIT2: forensic reruns of the BACKTEST_TREND_FOLLOWING folder beyond the TF retest (H-AUD2-1/2), research only.

Registered before any rerun: research/hypotheses.yaml block VOLS + AUD2 (pending copy research/hypotheses_pending/VOLS.yaml),
diary 2026-12-08 "AUDIT2/VOLS design registered before results". Report: research/reports/audit2_vols_2026-12-08.md.

The folder is read-only. Its code and data are copied by an explicit allowlist into data/research/audit2/src_copy (the TF
retest's copy plus run_portfolio / run_deployable* / run_execution_mc / run_margin_stress / run_options_overlay /
run_greeks_scalping / cost_audit / synth_data, options/*.py and data/options/*.csv). No .env, keys, *.pem or
results/live_snapshot.json is ever opened or copied. `requests` is stubbed (no network).

    uv run python -m ai_trader.research.audit2 repro        folder sleeves + deployable sizing (3.15 / 1.76)
    uv run python -m ai_trader.research.audit2 swaps        H-AUD2-1 decomposition on clean inputs
    uv run python -m ai_trader.research.audit2 universe     H-AUD2-2 spec A on L coins vs the folder's other top-50 coins
    uv run python -m ai_trader.research.audit2 record
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
A2 = ROOT / "data" / "research" / "audit2"
COPY = A2 / "src_copy"
SHIM = ROOT / "data" / "research" / "tf" / "shim"
OUT = A2 / "out"
CUT = pd.Timestamp("2026-07-01")
BPY = 365
FORBIDDEN = (".env", "keys", "keys.pub", "live_snapshot.json")


def _guard_copy() -> None:
    for p in COPY.rglob("*"):
        n = p.name.lower()
        if n in FORBIDDEN or n.endswith(".pem"):
            raise RuntimeError(f"forbidden file in the copy: {p}")


def _enter_copy() -> None:
    _guard_copy()
    sys.dont_write_bytecode = True
    for p in (str(SHIM), str(COPY)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(COPY)
    import matplotlib

    matplotlib.use("Agg")


def _naive(s: pd.Series) -> pd.Series:
    s = s.copy()
    idx = pd.DatetimeIndex(s.index)
    s.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return s.groupby(level=0).sum()


def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(BPY)) if sd > 0 else float("nan")


def stationary_boot_sharpe(x: np.ndarray, block: int = 20, n: int = 4000, seed: int = 20261208) -> np.ndarray:
    x = np.asarray(x, float)
    T = len(x)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    p = 1.0 / block
    for b in range(n):
        idx = np.empty(T, dtype=int)
        i = rng.integers(T)
        for t in range(T):
            if t == 0 or rng.random() < p:
                i = rng.integers(T)
            else:
                i = (i + 1) % T
            idx[t] = i
        y = x[idx]
        sd = y.std(ddof=1)
        out[b] = y.mean() / sd * math.sqrt(BPY) if sd > 0 else np.nan
    return out


# ====================================================================== folder sizing (run_deployable / run_deployable_mc arithmetic)
def scale_to_vol(s: pd.Series, target: float) -> tuple[pd.Series, float]:
    v = s.std(ddof=1) * math.sqrt(BPY)
    f = target / v if v > 0 else 0.0
    return s * f, f


def risk_parity_2(D: np.ndarray) -> np.ndarray:
    """Folder RiskParity on equal-vol columns (inverse-vol ERC); with equal vols and two assets the ERC weights are 0.5/0.5."""
    _enter_copy()
    from portfolio import RiskParity

    return RiskParity().weights(D)


def size_book(xs: pd.Series, tr: pd.Series, inc: pd.Series, target: float = 0.15, inc_lev: float = 10.0,
              exante: bool = False) -> tuple[pd.Series, dict]:
    """The folder's size_deployable (full-sample vols) or its ex-ante analogue (trailing 365-day vols, >= 60 obs, lagged
    one day; the combination scalar solved on the trailing window as well)."""
    S = pd.DataFrame({"XS": xs, "TR": tr, "INC": inc}).dropna(how="all")
    S = S.loc[S.dropna().index[0]:].fillna(0.0)
    if not exante:
        inc_nv = S["INC"].std(ddof=1) * math.sqrt(BPY)
        income = S["INC"] * (min(inc_lev * inc_nv, target) / inc_nv)
        xs_s, fx = scale_to_vol(S["XS"], target)
        tr_s, ft = scale_to_vol(S["TR"], target)
        D = pd.DataFrame({"XS": xs_s, "TR": tr_s})
        wd = risk_parity_2(D.to_numpy())
        dirser = pd.Series(D.to_numpy() @ wd, index=S.index)
        vd, vi = dirser.var(ddof=1), income.var(ddof=1)
        cov = np.cov(dirser, income, ddof=1)[0, 1]
        tv = (target / math.sqrt(BPY)) ** 2
        a, b, cc = vd, 2 * cov, vi - tv
        c = (-b + math.sqrt(max(b * b - 4 * a * cc, 0))) / (2 * a) if a > 0 else 1.0
        return c * dirser + income, {"f_xs": fx, "f_tr": ft, "wd": list(map(float, wd)), "c": float(c), "inc_scale": float(min(inc_lev * inc_nv, target) / inc_nv)}
    # ex-ante: every scale uses only data before day t
    def tvol(s: pd.Series) -> pd.Series:
        return s.rolling(365, min_periods=60).std(ddof=1).shift(1) * math.sqrt(BPY)
    v_inc, v_xs, v_tr = tvol(S["INC"]), tvol(S["XS"]), tvol(S["TR"])
    income = S["INC"] * (np.minimum(inc_lev * v_inc, target) / v_inc)
    D = pd.DataFrame({"XS": S["XS"] * target / v_xs, "TR": S["TR"] * target / v_tr})
    dirser = D.mean(axis=1)   # equal vol, two sleeves: risk parity = 0.5 / 0.5
    comb = dirser + income
    c = target / (comb.rolling(365, min_periods=60).std(ddof=1).shift(1) * math.sqrt(BPY))
    out = (c.clip(upper=10.0) * dirser + income).dropna()
    return out, {"exante": True}


# ====================================================================== repro
def cmd_repro() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    _enter_copy()
    try:
        import run_deployable_mc as DMC
        import run_portfolio as RP

        syms = json.load(open(os.path.join("data", "universe.json")))
        s = {
            "xs_75": DMC.xs_daily(syms, 7.5),
            "xs_real": DMC.xs_daily(syms, DMC.ALT_COST_BPS),
            "xs_maker_adv": DMC.xs_daily(syms, 18.0),     # maker fee 1 bp + adverse selection ~ the taker's measured 17 bp slip
            "xs_liq": DMC.xs_daily(DMC.LIQUID, DMC.LIQ_COST_BPS),
            "tr": _naive(RP.sleeve_trend()[0]),
            "inc_cur_raw": DMC.income_daily(stress=False),
            "inc_real_raw": DMC.income_daily(stress=True),
        }
        # the folder's surface calibration used the wall-clock time (options/surface.py:124): pinned in the copy to the
        # results time 2026-09-26 13:24 UTC; the same code run "today" picks another snapshot expiry and smile
        os.environ["AUDIT2_NOW"] = "2026-12-08T00:00:00+00:00"
        s["inc_cur_raw_today"] = DMC.income_daily(stress=False)
        os.environ["AUDIT2_NOW"] = "2026-09-26T13:24:00+00:00"
        s["inc_cur"] = DMC.tail_augment(s["inc_cur_raw"])
        s["inc_real"] = DMC.tail_augment(s["inc_real_raw"])
        # DVOL -> real ATM30 (lake deribit_svi iv_atm_30, the folder's own svi_v2 method): rebuild the income sleeve
        s["inc_atm30_raw"] = income_atm30(DMC)
        s["inc_atm30"] = DMC.tail_augment(s["inc_atm30_raw"])
    finally:
        os.chdir(cwd)
    df = pd.DataFrame({k: _naive(v) for k, v in s.items()})
    df.index.name = "date"
    df.to_parquet(OUT / "folder_sleeves.parquet")
    res = folder_books(df)
    (OUT / "repro.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def income_atm30(DMC) -> pd.Series:
    """The folder's calm income sleeve with the DVOL level replaced by the lake's iv_atm_30 (svi_v2 fit to Deribit trades
    before 08:00, the folder's own later method), date by date; days without an atm30 keep DVOL."""
    import polars as pl

    import run_greeks_scalping as GS
    import run_options_overlay as ROO
    from options import overlay as OV

    from ai_trader.storage.lake import Lake

    surf = ROO.build_surface(ROO.loader)
    lk = Lake()
    a = lk.read_asof("alt_series", datetime(2026, 12, 8, tzinfo=UTC), filters={"source": "deribit_svi"})
    a = a.filter(pl.col("series_id") == "iv_atm_30").select("entity", "event_ts", "value").to_pandas()
    for c in GS.DATA_COINS:
        x = a[a.entity == c]
        ser = pd.Series(x["value"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(x["event_ts"], utc=True)).tz_localize(None).normalize())
        ser = ser.groupby(level=0).last()
        cs = surf.coins[c]
        old = cs.atm_iv.copy()
        new = ser.reindex(old.index).fillna(old)
        cs.atm_iv = new
    cfg = OV.OverlayConfig()
    condor = GS.run_structured_income(surf, GS.DATA_COINS, cfg,
                                      lambda: OV.iron_condor_legs(GS.SHORT_DELTA, GS.WING_WIDTH, wing_iv_cap=GS.WING_IV_CAP))
    return _naive(ROO.agg_ret({k: condor[k] for k in GS.DATA_COINS}, GS.INCOME_FRAC))


def folder_books(df: pd.DataFrame) -> dict:
    res: dict = {"standalone": {k: sharpe(df[k].dropna()) for k in df.columns}}
    fr, sc_f = size_book(df["xs_75"], df["tr"], df["inc_cur"])
    rl, sc_r = size_book(df["xs_real"], df["tr"], df["inc_real"])
    res["frictionless_3.15"] = {"sharpe": sharpe(fr), "start": str(fr.index[0].date()), "end": str(fr.index[-1].date()), "n": len(fr), "sizing": sc_f}
    res["realistic_1.76"] = {"sharpe": sharpe(rl), "sizing": sc_r}
    # windowed (the sleeves' shared window)
    res["window"] = {"start": str(fr.index[0].date()), "end": str(fr.index[-1].date())}
    return res


# ====================================================================== swaps (H-AUD2-1)
def clean_streams() -> pd.DataFrame:
    import polars as pl

    B = pd.read_parquet(ROOT / "data" / "research" / "tf" / "out" / "books.parquet")
    B.index = pd.DatetimeIndex(pd.to_datetime(B.index, utc=True)).tz_localize(None).normalize()
    vols = ROOT / "data" / "research" / "vols"
    c = pl.read_parquet(vols / "vols2_cycles.parquet").filter(pl.col("status") == "ok").to_pandas()
    e = pl.read_parquet(vols / "vols2_eth.parquet").to_pandas()
    inc = pd.Series(0.0, index=pd.date_range("2020-01-01", "2026-12-07", freq="D"))
    frac = 0.04   # the folder's INCOME_FRAC per coin
    for _, r in c.iterrows():
        d = pd.Timestamp(r["expiry"])
        inc.loc[d] = inc.get(d, 0.0) + frac * r["net_pct"] / 100
    for _, r in e.iterrows():
        d = pd.Timestamp(r["entry"]) + pd.Timedelta(days=7)
        inc.loc[d] = inc.get(d, 0.0) + frac * r["net_pct"] / 100
    first = min(pd.Timestamp(c["expiry"].min()), pd.Timestamp(e["entry"].min()) + pd.Timedelta(days=7))
    inc = inc[inc.index >= first]
    return pd.DataFrame({"tr_clean": B["champ"], "xs_clean": B["xs"], "inc_clean": inc})


def cmd_swaps() -> dict:
    df = pd.read_parquet(OUT / "folder_sleeves.parquet")
    cl = clean_streams()
    J = df.join(cl, how="outer")
    folder_end = pd.Timestamp("2026-09-26")
    start = df[["xs_75", "tr", "inc_cur"]].dropna().index[0]
    res: dict = {"window_start": str(start.date())}

    def book(xs, tr, inc, exante=False, end=None):
        X = J.loc[start: end or J.index.max()]
        b, _ = size_book(X[xs], X[tr], X[inc], exante=exante)
        return b

    def segs(b: pd.Series) -> dict:
        return {"is": sharpe(b[b.index < CUT]), "ho": sharpe(b[b.index >= CUT]), "all": sharpe(b),
                "n_is": int((b.index < CUT).sum()), "n_ho": int((b.index >= CUT).sum())}

    steps = [
        ("0 folder (xs 7.5bp, champion, calm condor), full-sample sizing", ("xs_75", "tr", "inc_cur", False, folder_end)),
        ("1 + ex-ante sizing", ("xs_75", "tr", "inc_cur", True, folder_end)),
        ("2 + TREND -> clean champion", ("xs_75", "tr_clean", "inc_cur", True, folder_end)),
        ("3 + XS -> clean PIT XS (funding)", ("xs_clean", "tr_clean", "inc_cur", True, folder_end)),
        ("4 + INCOME -> real-print short straddles", ("xs_clean", "tr_clean", "inc_clean", True, folder_end)),
    ]
    out = {}
    for name, (a, b_, c_, ea, end) in steps:
        out[name] = segs(book(a, b_, c_, ea, end))
    res["sequence_folder_window"] = out
    # single swaps from the folder book (full-sample sizing) and reverse order
    singles = {
        "sizing only": ("xs_75", "tr", "inc_cur", True),
        "TREND only": ("xs_75", "tr_clean", "inc_cur", False),
        "XS only": ("xs_clean", "tr", "inc_cur", False),
        "INCOME only (real prints)": ("xs_75", "tr", "inc_clean", False),
        "INCOME DVOL->ATM30 only": ("xs_75", "tr", "inc_atm30", False),
        "INCOME stressed (folder 2x spread, 12.5% fee)": ("xs_75", "tr", "inc_real", False),
        "XS realistic 22bp (folder)": ("xs_real", "tr", "inc_cur", False),
        "XS maker w/ adverse selection 18bp": ("xs_maker_adv", "tr", "inc_cur", False),
    }
    res["single_swaps"] = {k: segs(book(a, b_, c_, ea, folder_end)) for k, (a, b_, c_, ea) in singles.items()}
    # the registered clean book through the clean holdout (clean streams run to 2026-12-03)
    clean = book("xs_clean", "tr_clean", "inc_clean", True, pd.Timestamp("2026-12-03"))
    res["clean_book_to_2026-12-03"] = segs(clean)
    is_b = clean[clean.index < CUT].to_numpy()
    ho_b = clean[clean.index >= CUT].to_numpy()
    bs_is = stationary_boot_sharpe(is_b, 20, 2000)
    bs_ho = stationary_boot_sharpe(ho_b, 20, 2000)
    res["H-AUD2-1"] = {"is_sharpe": sharpe(is_b), "is_p_gt1": float(np.mean(bs_is <= 1.0)), "is_ci90": [float(np.nanpercentile(bs_is, 5)), float(np.nanpercentile(bs_is, 95))],
                       "ho_sharpe": sharpe(ho_b), "ho_p_gt0": float(np.mean(bs_ho <= 0.0)), "n_is": len(is_b), "n_ho": len(ho_b)}
    res["standalone_clean"] = {k: {"is": sharpe(J[k][(J.index >= start) & (J.index < CUT)].dropna()), "ho": sharpe(J[k][J.index >= CUT].dropna())}
                               for k in ("tr_clean", "xs_clean", "inc_clean", "tr", "xs_75", "inc_cur", "inc_atm30", "inc_real")}
    res["corr_folder_sleeves"] = J.loc[start:folder_end, ["xs_75", "tr", "inc_cur"]].corr().round(3).to_dict()
    (OUT / "swaps.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# ====================================================================== universe (H-AUD2-2)
L_SET = set("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
            "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT".split())


def csv_frame(sym: str):
    import polars as pl

    from ai_trader.research.frame import add_robust_vol, enrich_bars

    p = COPY / "data" / f"{sym}_4h.csv"
    d = pl.read_csv(p).with_columns(pl.from_epoch("start_ms", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"))
    d = d.with_columns((pl.col("event_ts") + pl.duration(hours=4)).alias("close_ts")).with_columns(pl.col("close_ts").alias("known_ts"))
    d = d.filter((pl.col("open") > 0) & (pl.col("low") > 0)).sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    # listing burn-in as the lake frames (first 30 days dropped for listings after 2024-09-26)
    if d["event_ts"].min() > datetime(2024, 9, 27, tzinfo=UTC):
        d = d.filter(pl.col("event_ts") >= d["event_ts"].min() + pd.Timedelta(days=30))
    d = d.select("event_ts", "close_ts", "known_ts", "open", "high", "low", "close", "volume", "turnover")
    f = enrich_bars(d)
    return add_robust_vol(f)


def cmd_universe() -> dict:
    import polars as pl

    from ai_trader.research import stress as S
    from ai_trader.strategies.trend_zoo import ensemble

    syms = json.load(open(COPY / "data" / "universe.json"))
    rows = []
    for sym in syms:
        if sym == "SPYUSDT":
            continue
        try:
            f = csv_frame(sym)
        except FileNotFoundError:
            continue
        if f.height < 900:
            continue
        sig = ensemble(f, 6).to_numpy()
        path = S.Path.from_frame(f, bar_min=240.0)
        tr = S.walk_signal(sig, f["close_ts"].dt.epoch("ms").to_numpy(), f["close"].to_numpy().astype(float),
                           f["sigma_risk_next"].to_numpy().astype(float), path, theta=S.THETA_IN, stop_k=S.STOP_K)
        for t in tr:
            if t["why"] == "end":
                continue
            rows.append({**t, "sym": sym, "group": "L" if sym in L_SET else "nonL", "kind": "peg", "tier": "liquid"})
    t = pl.DataFrame(rows)
    t = t.with_columns(pl.Series("R", S.r_net(t, S.Costs.live(), funding=False)))
    t = t.with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.date().alias("ed"))
    t.write_parquet(OUT / "universe_trades.parquet")
    pdf = t.to_pandas()
    pdf["ed"] = pd.to_datetime(pdf["ed"])
    res: dict = {}
    for seg, m in (("llm_in_sample", pdf["ed"] < CUT), ("clean_holdout", pdf["ed"] >= CUT)):
        q = pdf[m]
        g = {k: {"n": int((q.group == k).sum()), "mean_R": float(q[q.group == k].R.mean()), "median_R": float(q[q.group == k].R.median()),
                 "n_syms": int(q[q.group == k].sym.nunique()), "top5_share": float(q[q.group == k].R.nlargest(5).sum() / q[q.group == k].R.sum()) if q[q.group == k].R.sum() else float("nan")}
             for k in ("L", "nonL")}
        diff = g["L"]["mean_R"] - g["nonL"]["mean_R"]
        # block bootstrap over entry weeks
        wk = q["ed"].dt.to_period("W").astype(str)
        weeks = wk.unique()
        rng = np.random.default_rng(7)
        bs = []
        grp = {w: q[wk == w] for w in weeks}
        for _ in range(2000):
            pick = rng.choice(weeks, size=len(weeks), replace=True)
            qq = pd.concat([grp[w] for w in pick])
            a, b_ = qq[qq.group == "L"].R, qq[qq.group == "nonL"].R
            if len(a) and len(b_):
                bs.append(a.mean() - b_.mean())
        bs = np.asarray(bs)
        res[seg] = {"groups": g, "diff": diff, "p_gt0": float(np.mean(bs <= 0)), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]}
    res["per_symbol"] = pdf[pdf["ed"] < CUT].groupby(["group", "sym"]).R.agg(["count", "mean"]).round(3).reset_index().to_dict("records")
    res["note"] = "stops walked on 4h bars, live costs (peg entry 2 + 1.3 bp, taker exit 5.5 + 2 bp), no funding; trades still open at the end dropped"
    (OUT / "universe.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def cmd_record() -> None:
    from ai_trader.research.hypotheses import record

    note = "AUDIT2 2026-12-08; rules in research/hypotheses.yaml block AUD2; report research/reports/audit2_vols_2026-12-08.md"
    sw = json.loads((OUT / "swaps.json").read_text(encoding="utf-8"))["H-AUD2-1"]
    is_v = "contradicts" if sw["is_sharpe"] < 1.0 else ("supports" if sw["is_p_gt1"] < 0.05 else "inconclusive")
    ho_v = "contradicts" if is_v == "contradicts" else ("supports" if sw["ho_p_gt0"] < 0.05 and sw["ho_sharpe"] > 0 else "inconclusive")
    record("H-AUD2-1", "llm_in_sample", is_v, {k: sw[k] for k in ("is_sharpe", "is_p_gt1", "n_is")}, note=note, data="data/research/audit2/out/swaps.json")
    record("H-AUD2-1", "clean_holdout", ho_v, {k: sw[k] for k in ("ho_sharpe", "ho_p_gt0", "n_ho")}, note=note, data="data/research/audit2/out/swaps.json")
    u = json.loads((OUT / "universe.json").read_text(encoding="utf-8"))
    ui = u["llm_in_sample"]
    v = "contradicts" if ui["diff"] <= 0 else ("supports" if ui["p_gt0"] < 0.05 else "inconclusive")
    record("H-AUD2-2", "llm_in_sample", v, {"diff": ui["diff"], "p_gt0": ui["p_gt0"], "mean_R_L": ui["groups"]["L"]["mean_R"],
                                            "mean_R_nonL": ui["groups"]["nonL"]["mean_R"], "n_L": ui["groups"]["L"]["n"], "n_nonL": ui["groups"]["nonL"]["n"]},
           note=note + "; the holdout (2026-07-01 .. 09-26) is descriptive by registration", data="data/research/audit2/out/universe.json")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "repro"
    fn = {"repro": cmd_repro, "swaps": cmd_swaps, "universe": cmd_universe, "record": cmd_record}[cmd]
    r = fn()
    if r is not None:
        print(json.dumps(r, indent=1, default=float)[:6000])
