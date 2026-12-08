"""SENT-LLM forward scorer (H-SENTLLM-1..3, research/hypotheses.yaml block SENTLLM; the block header is the spec).

    uv run python -m ai_trader.research.sent.llm_forward run [--as-of ISO]     # interim status (bias-ledger format)
    uv run python -m ai_trader.research.sent.llm_forward final [--record]      # once n >= need: tests + econ-gate cards

Forward only. The record starts at forward_from (data/research/sent_llm/forward_from.json: 00:00 UTC of the day after the
first non-dry-run extraction) and uses only tuples of the pinned extractor (model + prompt version + prompt sha256 in that
file). Since amendment A1, tuples enter a feature by availability = max(knowledge_ts, extracted_ts) (see below).

Target days and windows (UTC)
  stocks  (H-SENTLLM-1, -3): target day D = a weekday; window W(D) = [previous weekday 00:00, D 00:00) (Monday: Fri-Sun);
          log RV_D = log sum of the 24 squared 1h log returns of the Bybit perp (last price) over [D, D+1); r_D = their sum.
  crypto  (H-SENTLLM-2): every calendar day D; window [D-1, D); same RV definition; universe L (23 tokens).
Features (w = magnitude x certainty x novelty of each tuple)
  lneg_i(D) = log1p(sum over tuples with target == issuer i of w x max(-polarity, 0))             H-SENTLLM-1
  lhi_i(D)  = log1p(sum over tuples with event_class in {regulatory, enforcement_legal, hack_exploit}, magnitude >= 0.6
              and (scope == crypto_wide or perp i in assets or target == coin i) of w)              H-SENTLLM-2
  net_i(D)  = sum over tuples with target == issuer i of w x polarity                              H-SENTLLM-3
Baselines
  H-SENTLLM-1: log-HAR (own log RV at lags 1, mean 1-5, mean 1-22 target days) + GDELT att_z (sent.gdelt features_issuer,
               max over GDELT days [previous weekday, D-1], known d+1 00:00). Interim status runs without att_z when the
               GDELT features do not cover the window (flagged); the final read rebuilds them first.
  H-SENTLLM-2: log-HAR (lags 1, mean 1-7, mean 1-30 calendar days) + weekend dummy.
  Walk-forward: pooled OLS refit every target day on all rows dated before it, after a 20-day warm-up; forecast
  exp(yhat + s2/2); QLIKE; Diebold-Mariano on the per-day mean loss difference (x - base), NW lag 5, one-sided (< 0).
H-SENTLLM-3: AR_i(D) = r_i(D) - beta_i r_QQQ(D), beta from the trailing 60 target days (min 20) before D; pooled OLS slope
  of AR on net over rows with net != 0, Driscoll-Kraay (NW lag 5) t, one-sided (> 0).
Status entries follow the bias ledger's forward-test format (src/ai_trader/research/biases.py STREAMS).

Amendment A1 (2026-12-08, before any extraction): the extractor is the in-session coordinator (sent.session, prompt
sent-session-v1). A tuple enters a window by its AVAILABILITY time max(knowledge_ts, extracted_ts), i.e. only from when
it was extracted (the laptop sleeps and extraction pauses). A feature window with no extraction batch is a coverage gap:
the feature is NaN (row dropped), never imputed as zero; gaps are counted in the status (uncovered_days).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.research.sent import llm as L
from ai_trader.research.sent.headlines import ROOT
from ai_trader.research.sent.llm_run import load_tuples, store_dir

SCHEMA = "sent_llm.forward.v1"
REGISTERED = "2026-12-08"
NEED = 60
WARM = 20
DM_LAG = 5
GDELT_TICKERS = ["TSLA", "NVDA", "MSTR", "COIN", "CRWV", "MU", "GOOGL", "AAPL", "INTC", "IREN", "CORZ", "HOOD", "MARA", "CRCL", "AMD",
                 "AVGO", "META", "MSFT", "ORCL"]  # the SENT stage-0 universe with a Bybit perp (SNDK has none; TSM has no GDELT US link)
STOCKS = {sym: tk for sym, tk in L.STOCK_PERPS.items() if tk in GDELT_TICKERS}
MARKET = "QQQUSDT"
CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
          "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT",
          "HYPEUSDT"]
HI_CLASSES = ("regulatory", "enforcement_legal", "hack_exploit")
HI_MAG = 0.6
CRIT = {
    "H-SENTLLM-1": "per-day mean QLIKE(HAR + att_z + lneg) - QLIKE(HAR + att_z) < 0 (DM, NW lag 5, one-sided; 60 scored weekdays)",
    "H-SENTLLM-2": "per-day mean QLIKE(HAR + weekend + lhi) - QLIKE(HAR + weekend) < 0 (DM, NW lag 5, one-sided; 60 scored days)",
    "H-SENTLLM-3": "pooled slope of AR on net directed polarity > 0 (Driscoll-Kraay NW lag 5, one-sided; 60 target weekdays)",
}
MECH = {
    "H-SENTLLM-1": "Information arrival: market makers and option sellers in the TradFi perps quote off trailing realised vol; a "
                   "fresh negative event aimed at the issuer (lawsuit, probe, sanction, deal collapse) carries unresolved information "
                   "that GDELT attention counts do not separate from benign coverage, so they under-price the next day's variance and pay it.",
    "H-SENTLLM-2": "Crypto-wide regulatory or hack shocks force leveraged holders and market makers to reprice and de-lever; HAR, "
                   "fitted on trailing vol, under-predicts the next day; liquidity providers quoting off trailing vol pay.",
    "H-SENTLLM-3": "Limited attention: holders who read news late (or only through price) trade after the headline; early readers of "
                   "the event's direction are paid by them. Low prior: liquid US names usually price headlines within minutes.",
}


def out_dir(store: Path | None = None) -> Path:
    return (store or store_dir(False)) / "forward"


def forward_from(store: Path | None = None) -> dict[str, Any] | None:
    p = (store or store_dir(False)) / "forward_from.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ====================================================================== calendars and features

def weekdays(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return [d for d in pd.date_range(start, end, freq="D", tz="UTC") if d.day_of_week < 5]


def prev_weekday(d: pd.Timestamp) -> pd.Timestamp:
    p = d - pd.Timedelta(days=1)
    while p.day_of_week >= 5:
        p -= pd.Timedelta(days=1)
    return p


def _w(t: pd.DataFrame) -> np.ndarray:
    return (t["magnitude"] * t["certainty"] * t["novelty"]).to_numpy(float)


def avail(tup: pd.DataFrame) -> pd.Series:
    """Availability time of each tuple: max(knowledge_ts, extracted_ts) (amendment A1: usable only once extracted)."""
    if not len(tup):
        return pd.Series([], dtype="datetime64[us, UTC]")
    kt = pd.to_datetime(tup["knowledge_ts"], utc=True)
    if "extracted_ts" in tup:
        et = pd.to_datetime(tup["extracted_ts"], utc=True)
        return kt.where(kt >= et, et)
    return kt


def covered(ingests: np.ndarray | None, lo: pd.Timestamp, hi: pd.Timestamp) -> bool:
    """True if at least one extraction batch ran in [lo, hi). ingests=None: coverage not tracked (tests / synthetic)."""
    if ingests is None:
        return True
    return bool(np.any((ingests >= lo.to_datetime64()) & (ingests < hi.to_datetime64())))


def stock_features(tup: pd.DataFrame, days: list[pd.Timestamp], ingests: np.ndarray | None = None) -> pd.DataFrame:
    """Rows (symbol, date D) with lneg and net from tuples AVAILABLE in W(D) = [prev weekday, D). A window with no
    extraction batch (laptop asleep) is a coverage gap: features NaN, never imputed as zero."""
    rows = []
    kt = avail(tup)
    for D in days:
        lo = prev_weekday(D)
        cov = covered(ingests, lo, D)
        win = tup[(kt >= lo) & (kt < D)] if len(tup) else tup
        for sym, tk in STOCKS.items():
            t = win[win["target"] == tk] if len(win) else win
            w = _w(t) if len(t) else np.zeros(0)
            pol = t["polarity"].to_numpy(float) if len(t) else np.zeros(0)
            rows.append({"symbol": sym, "ticker": tk, "date": D,
                         "lneg": float(np.log1p(np.sum(w * np.maximum(-pol, 0.0)))) if cov else np.nan,
                         "net": float(np.sum(w * pol)) if cov else np.nan, "n_tup": int(len(t)), "covered": cov})
    return pd.DataFrame(rows)


def crypto_features(tup: pd.DataFrame, days: list[pd.Timestamp], ingests: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    hi = tup[tup["event_class"].isin(HI_CLASSES) & (tup["magnitude"] >= HI_MAG)] if len(tup) else tup
    kt = avail(hi)
    for D in days:
        cov = covered(ingests, D - pd.Timedelta(days=1), D)
        win = hi[(kt >= D - pd.Timedelta(days=1)) & (kt < D)] if len(hi) else hi
        for sym in CRYPTO:
            coin = sym.removesuffix("USDT")
            if len(win):
                m = (win["scope"] == "crypto_wide") | win["assets"].map(lambda a, s=sym: s in list(a)) | (win["target"] == coin)
                t = win[m]
            else:
                t = win
            val = (float(np.log1p(np.sum(_w(t)))) if len(t) else 0.0) if cov else np.nan
            rows.append({"symbol": sym, "date": D, "lhi": val, "n_tup": int(len(t)), "covered": cov})
    return pd.DataFrame(rows)


def ingest_times(store: Path, extractor: str, as_of: datetime) -> np.ndarray:
    """Distinct extraction-batch times (done ledger) of the pinned extractor, <= as_of, as UTC datetime64."""
    ts = set()
    d = store / "done"
    if d.is_dir():
        for p in sorted(d.glob("*.jsonl")):
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("extractor") == extractor:
                        ts.add(r["extracted_ts"])
    t = pd.to_datetime(sorted(ts), utc=True) if ts else pd.DatetimeIndex([], tz="UTC")
    t = t[t <= pd.Timestamp(as_of)]
    return t.tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]") if len(t) else np.array([], dtype="datetime64[ns]")


def daily_bars(symbols: list[str], start: datetime, as_of: datetime, lake=None) -> pd.DataFrame:
    """(symbol, date) -> rv, r, n_bars from lake 1h last-price bars (point in time; complete days only)."""
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    out = []
    for s in symbols:
        try:
            b = lake.bars(s, "1h", as_of, start=start - timedelta(hours=1)).select("event_ts", "close").to_pandas()
        except Exception:  # noqa: BLE001
            continue
        if b.empty:
            continue
        b = b.sort_values("event_ts").drop_duplicates("event_ts")
        b["r"] = np.log(b["close"]).diff()
        b["date"] = pd.to_datetime(b["event_ts"], utc=True).dt.floor("D")
        g = b.dropna(subset=["r"]).groupby("date").agg(rv=("r", lambda x: float((x ** 2).sum())), r=("r", "sum"), n=("r", "count")).reset_index()
        g = g[(g["n"] == 24) & (g["date"] + pd.Timedelta(days=1) <= pd.Timestamp(as_of))]
        g["symbol"] = s
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "rv", "r", "n", "symbol"])


def add_har(d: pd.DataFrame, lags: tuple[int, int]) -> pd.DataFrame:
    d = d.sort_values(["symbol", "date"]).copy()
    d["log_rv"] = np.log(np.maximum(d["rv"], 1e-10))
    g = d.groupby("symbol")["log_rv"]
    d["har1"] = g.shift(1)
    d["har_m"] = g.transform(lambda s: s.shift(1).rolling(lags[0], min_periods=lags[0]).mean())
    d["har_l"] = g.transform(lambda s: s.shift(1).rolling(lags[1], min_periods=min(lags[1], 10)).mean())
    return d


def gdelt_att(days: list[pd.Timestamp]) -> pd.DataFrame:
    """att_z per (ticker, D) = max over GDELT days [prev weekday, D-1] (known d+1 00:00), from sent.gdelt features."""
    p = ROOT / "data" / "research" / "sent" / "features_issuer.parquet"
    if not p.is_file():
        return pd.DataFrame(columns=["ticker", "date", "att_z"])
    f = pd.read_parquet(p, columns=["ticker", "date", "att_z"])
    f["date"] = pd.to_datetime(f["date"], utc=True)
    last = f["date"].max()
    rows = []
    for D in days:
        lo, hi = prev_weekday(D), D - pd.Timedelta(days=1)
        if hi > last:
            continue
        w = f[(f["date"] >= lo) & (f["date"] <= hi)]
        for tk, s in w.groupby("ticker")["att_z"]:
            rows.append({"ticker": tk, "date": D, "att_z": float(s.max()) if s.notna().any() else np.nan})
    return pd.DataFrame(rows)


# ====================================================================== statistics

def nw_t(x: np.ndarray, lag: int = DM_LAG) -> dict[str, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "n": n}
    m = float(x.mean())
    e = x - m
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0.0) / n)
    return {"mean": m, "se": se, "t": m / se if se > 0 else float("nan"), "n": n}


def walk_forward(p: pd.DataFrame, base: list[str], extra: list[str], warm: int = WARM) -> pd.DataFrame:
    """Expanding pooled OLS on log RV refit every target day on rows dated strictly before it; per-row QLIKE."""
    q = p.dropna(subset=["log_rv", *base, *extra]).sort_values("date").reset_index(drop=True)
    dates = sorted(q["date"].unique())
    res = []
    for k, d in enumerate(dates):
        if k < warm:
            continue
        h = q[q["date"] < d]
        Xb = np.column_stack([np.ones(len(h)), h[base].to_numpy(float)])
        Xx = np.column_stack([Xb, h[extra].to_numpy(float)])
        y = h["log_rv"].to_numpy(float)
        bb, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        bx, *_ = np.linalg.lstsq(Xx, y, rcond=None)
        sb, sx = float(np.var(y - Xb @ bb)), float(np.var(y - Xx @ bx))
        r = q[q["date"] == d]
        Rb = np.column_stack([np.ones(len(r)), r[base].to_numpy(float)])
        Rx = np.column_stack([Rb, r[extra].to_numpy(float)])
        rv = np.exp(r["log_rv"].to_numpy(float))
        Fb, Fx = np.exp(Rb @ bb + sb / 2), np.exp(Rx @ bx + sx / 2)

        def ql(F):
            return rv / F - np.log(rv / F) - 1

        res.append(pd.DataFrame({"date": d, "symbol": r["symbol"].to_numpy(), "q_base": ql(Fb), "q_x": ql(Fx)}))
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame(columns=["date", "symbol", "q_base", "q_x"])


def dm(wf: pd.DataFrame) -> dict[str, Any]:
    if wf.empty:
        return {"n": 0, "est": None, "t": None, "se": None, "rel": None}
    dd = (wf["q_x"] - wf["q_base"]).groupby(wf["date"]).mean()
    st = nw_t(dd.to_numpy())
    return {"n": int(len(dd)), "n_obs": int(len(wf)), "est": st["mean"], "t": st["t"], "se": st["se"],
            "rel": float(dd.mean() / wf["q_base"].mean()) if len(wf) and wf["q_base"].mean() else None}


def dk_slope(y: np.ndarray, x: np.ndarray, t_ids: np.ndarray, lag: int = DM_LAG) -> dict[str, Any]:
    """OLS y = a + b x; Driscoll-Kraay SE (scores summed per period, Bartlett lag)."""
    ok = np.isfinite(y) & np.isfinite(x)
    y, x, t_ids = y[ok], x[ok], t_ids[ok]
    if len(y) < 5 or np.var(x) == 0:
        return {"est": None, "t": None, "se": None, "n_obs": int(len(y))}
    X = np.column_stack([np.ones(len(y)), x])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    periods = np.unique(t_ids)
    S = np.array([(X[t_ids == p] * e[t_ids == p, None]).sum(axis=0) for p in periods])
    V = S.T @ S
    for k in range(1, min(lag, len(periods) - 1) + 1):
        G = S[k:].T @ S[:-k]
        V += (1 - k / (lag + 1)) * (G + G.T)
    cov = XtXi @ V @ XtXi
    se = math.sqrt(max(cov[1, 1], 0.0))
    return {"est": float(b[1]), "se": se, "t": float(b[1] / se) if se > 0 else None, "n_obs": int(len(y))}


def _p(t: float | None, sign: int) -> float | None:
    if t is None or not math.isfinite(t):
        return None
    from scipy.stats import norm

    return float(norm.cdf(t)) if sign < 0 else float(norm.sf(t))


# ====================================================================== panels

def panels(as_of: datetime, ff: dict[str, Any], store: Path | None = None, lake=None) -> dict[str, pd.DataFrame]:
    start = pd.Timestamp(ff["forward_from"])
    hist = start - pd.Timedelta(days=70)
    last_day = pd.Timestamp(as_of).floor("D") - pd.Timedelta(days=1)  # newest complete UTC day
    tup = load_tuples(store or store_dir(False), (start - pd.Timedelta(days=4)).to_pydatetime(), as_of, ff["extractor"], ff["prompt_sha256"])
    if len(tup):
        tup["knowledge_ts"] = pd.to_datetime(tup["knowledge_ts"], utc=True)
        tup = tup[pd.to_datetime(tup["extracted_ts"], utc=True) <= pd.Timestamp(as_of)]  # point in time: extracted by as_of
    ing = ingest_times(store or store_dir(False), ff["extractor"], as_of)
    s_days = weekdays(start, last_day)
    c_days = list(pd.date_range(start, last_day, freq="D", tz="UTC")) if last_day >= start else []
    bars = daily_bars([*STOCKS, MARKET, *CRYPTO], hist.to_pydatetime(), as_of, lake)
    bars["date"] = pd.to_datetime(bars["date"], utc=True)
    sb = bars[bars["symbol"].isin(list(STOCKS))]
    sb = add_har(sb[sb["date"].dt.day_of_week < 5], (5, 22))
    sp = stock_features(tup, s_days, ing).merge(sb, on=["symbol", "date"], how="left") if s_days else pd.DataFrame()
    if len(sp):
        att = gdelt_att(s_days)
        sp = sp.merge(att, on=["ticker", "date"], how="left") if len(att) else sp.assign(att_z=np.nan)
        m = bars[(bars["symbol"] == MARKET) & (bars["date"].dt.day_of_week < 5)][["date", "r"]].rename(columns={"r": "r_m"})
        sbr = sb.merge(m, on="date", how="left").sort_values(["symbol", "date"])
        betas = []
        for sym, g in sbr.groupby("symbol"):
            r, rm = g["r"].to_numpy(float), g["r_m"].to_numpy(float)
            for k in range(len(g)):
                lo = max(0, k - 60)
                a, b = r[lo:k], rm[lo:k]
                ok = np.isfinite(a) & np.isfinite(b)
                beta = float(np.cov(a[ok], b[ok])[0, 1] / np.var(b[ok], ddof=1)) if ok.sum() >= 20 and np.var(b[ok]) > 0 else np.nan
                betas.append({"symbol": sym, "date": g["date"].iloc[k], "beta": beta, "r_m": rm[k]})
        sp = sp.merge(pd.DataFrame(betas), on=["symbol", "date"], how="left") if betas else sp
        sp["ar"] = sp["r"] - sp["beta"] * sp["r_m"]
    cb = add_har(bars[bars["symbol"].isin(CRYPTO)], (7, 30))
    cp = crypto_features(tup, c_days, ing).merge(cb, on=["symbol", "date"], how="left") if c_days else pd.DataFrame()
    if len(cp):
        cp["weekend"] = (cp["date"].dt.day_of_week >= 5).astype(float)
    return {"stocks": sp, "crypto": cp, "tuples": tup}


# ====================================================================== status

def _entry(h: str, ff: dict | None, as_of: datetime, n: int, st: dict[str, Any], sign: int, status: str, **extra) -> dict[str, Any]:
    t = st.get("t")
    t = None if t is None or (isinstance(t, float) and not math.isfinite(t)) else t
    return {"hypothesis": h, "registered": REGISTERED, "forward_from": (ff or {}).get("forward_from"), "need": NEED,
            "unit": "scored target days", "criterion": CRIT[h], "n": n, "n_obs": st.get("n_obs"), "est": st.get("est"),
            "t": t, "se": st.get("se"), "p_one_sided": _p(t, sign), "interim_sign": (("+" if t > 0 else "-") if t is not None else None),
            "z_claim": (sign * t if t is not None else None), "verdict": "pending", "status": status, "as_of": as_of.isoformat(),
            "source": "src/ai_trader/research/sent/llm_forward.py", "extractor": (ff or {}).get("extractor", L.EXTRACTOR_VERSION), **extra}


def _gaps(p: pd.DataFrame) -> dict[str, Any]:
    """Coverage gaps (target days whose feature window had no extraction batch): recorded, never imputed."""
    if not len(p) or "covered" not in p:
        return {"uncovered_days": 0}
    g = p.groupby("date")["covered"].first()
    miss = [d.date().isoformat() for d, c in g.items() if not c]
    return {"uncovered_days": len(miss), "covered_share": float(g.mean()), "uncovered_recent": miss[-10:]}


def tests_at(as_of: datetime, store: Path | None = None, lake=None, note: str = "") -> list[dict[str, Any]]:
    ff = forward_from(store)
    if ff is None or pd.Timestamp(ff["forward_from"]) > pd.Timestamp(as_of) - pd.Timedelta(days=1):
        why = note or ("forward record not started (no live extraction yet)" if ff is None else "first forward day not complete")
        return [_entry(h, ff, as_of, 0, {}, s, "waiting_for_key" if ff is None else "collecting", note=why)
                for h, s in (("H-SENTLLM-1", -1), ("H-SENTLLM-2", -1), ("H-SENTLLM-3", 1))]
    P = panels(as_of, ff, store, lake)
    sp, cp = P["stocks"], P["crypto"]
    out = []
    # H-SENTLLM-1
    have_att = len(sp) and sp["att_z"].notna().any()
    base1 = ["har1", "har_m", "har_l"] + (["att_z"] if have_att else [])
    wf1 = walk_forward(sp, base1, ["lneg"]) if len(sp) else pd.DataFrame()
    d1 = dm(wf1)
    n1 = int(sp.dropna(subset=["log_rv"])["date"].nunique()) if len(sp) else 0
    out.append(_entry("H-SENTLLM-1", ff, as_of, d1["n"], d1, -1, "ready" if d1["n"] >= NEED else "collecting",
                      target_days=n1, gdelt_control=bool(have_att), share_issuer_days_with_tuples=(float((sp["n_tup"] > 0).mean()) if len(sp) else None),
                      rel_qlike=d1.get("rel"), **_gaps(sp)))
    # H-SENTLLM-2
    wf2 = walk_forward(cp, ["har1", "har_m", "har_l", "weekend"], ["lhi"]) if len(cp) else pd.DataFrame()
    d2 = dm(wf2)
    out.append(_entry("H-SENTLLM-2", ff, as_of, d2["n"], d2, -1, "ready" if d2["n"] >= NEED else "collecting",
                      target_days=int(cp.dropna(subset=["log_rv"])["date"].nunique()) if len(cp) else 0,
                      share_days_with_events=(float((cp.groupby("date")["lhi"].max() > 0).mean()) if len(cp) else None), rel_qlike=d2.get("rel"),
                      **_gaps(cp)))
    # H-SENTLLM-3
    if len(sp):
        q = sp.dropna(subset=["ar"])
        n3 = int(q["date"].nunique())
        e = q[q["net"].notna() & (q["net"] != 0)]
        st3 = dk_slope(e["ar"].to_numpy(float), e["net"].to_numpy(float), pd.factorize(e["date"], sort=True)[0]) if len(e) else {}
    else:
        n3, st3 = 0, {}
    out.append(_entry("H-SENTLLM-3", ff, as_of, n3, st3, 1, "ready" if n3 >= NEED else "collecting",
                      event_rows=int(st3.get("n_obs") or 0), **(_gaps(sp) if len(sp) else {})))
    return out


def write_status(as_of: datetime, store: Path | None = None, lake=None, note: str = "") -> dict[str, Any]:
    st = {"as_of": as_of.astimezone(UTC).isoformat(), "version": SCHEMA, "source": "sent_llm.forward",
          "tests": tests_at(as_of, store, lake, note)}
    d = out_dir(store)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str), encoding="utf-8", newline="\n")
    tmp.replace(p)
    with (d / "status_history.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(st, default=str) + "\n")
    return st


def run(as_of: datetime | None = None, store: Path | None = None) -> dict[str, Any]:
    as_of = (as_of or datetime.now(UTC)).astimezone(UTC)
    lake = None
    if forward_from(store) is not None:
        from ai_trader.storage.lake import Lake

        lake = Lake()
        try:
            lake.con.execute("SET memory_limit = '350MB'")
        except Exception:  # noqa: BLE001
            pass
    return write_status(as_of, store, lake)


# ====================================================================== final read (n >= need): econ-gate cards + verdict proposal

def final(as_of: datetime | None = None, record: bool = False, store: Path | None = None) -> dict[str, Any]:
    from ai_trader.research import econ_gate as G
    from ai_trader.research.sent import gdelt as S
    from ai_trader.storage.lake import Lake

    as_of = (as_of or datetime.now(UTC)).astimezone(UTC)
    ff = forward_from(store)
    if ff is None:
        return {"error": "forward record not started"}
    S.build()  # GDELT control through the final day (registered procedure)
    lake = Lake()
    P = panels(as_of, ff, store, lake)
    sp, cp = P["stocks"], P["crypto"]
    res: dict[str, Any] = {}
    specs = {
        "H-SENTLLM-1": (sp, "log_rv", ["lneg"], ["har1", "har_m", "har_l", "att_z"], 1, "vol"),
        "H-SENTLLM-2": (cp, "log_rv", ["lhi"], ["har1", "har_m", "har_l", "weekend"], 1, "vol"),
        "H-SENTLLM-3": (sp[sp["net"].notna() & (sp["net"] != 0)] if len(sp) else sp, "ar", ["net"], [], 1, "return"),
    }
    for h, (p, y, f, c, sgn, kind) in specs.items():
        q = p.dropna(subset=[y, *f, *c])
        st = next(t for t in tests_at(as_of, store, lake) if t["hypothesis"] == h)
        if st["n"] < NEED or q.empty:
            res[h] = {"status": "collecting", "n": st["n"]}
            continue
        spec = G.GateSpec(name=f"{h}:forward", horizon=1, step=1, expected_sign=sgn, target_kind=kind, family="SENTLLM",
                          hypothesis=h, mechanism=MECH[h], n_trials=3, n_boot=499, n_placebo=299, seed=20261208)
        card = G.predictive_gate(q[y].to_numpy(float), q[f].to_numpy(float), spec, feature_names=f,
                                 controls=q[c].to_numpy(float) if c else None, control_names=c or None, dates=list(q["date"].dt.date),
                                 time_ids=pd.factorize(q["date"], sort=True)[0], group_ids=q["symbol"].to_numpy())
        res[h] = {"forward": st, "card": card}
    cards = {h: r["card"] for h, r in res.items() if "card" in r}
    if cards:
        G.finalize_family(cards)
    for h, r in res.items():
        if "card" not in r:
            continue
        st, card = r["forward"], r["card"]
        p = st["p_one_sided"]
        gate_ok = card.get("verdict") != "fail"
        right = st["t"] is not None and st["z_claim"] is not None and st["z_claim"] > 0
        r["verdict"] = ("supports" if (right and p is not None and p < 0.05 and gate_ok) else
                        "contradicts" if (st["t"] is not None and not right) else "inconclusive")
        G.write_card(card, out_dir(store) / "cards" / f"{h}.json")
        if record:
            from ai_trader.research.hypotheses import record as rec

            rec(h, "clean_holdout", r["verdict"], {"forward": st, "gate": card.get("verdict"), "holm": card.get("multiple_testing")},
                note="SENT-LLM forward read (llm_forward.final)", data=str(out_dir(store)))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sent.llm_forward")
    ap.add_argument("cmd", choices=["run", "final", "status"])
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    as_of = datetime.fromisoformat(a.as_of).astimezone(UTC) if a.as_of else None
    if a.cmd == "run":
        print(json.dumps(run(as_of), indent=1, default=str))
    elif a.cmd == "final":
        r = final(as_of, a.record)
        print(json.dumps({h: {k: v for k, v in x.items() if k != "card"} for h, x in r.items()} if isinstance(r, dict) else r, indent=1, default=str))
    else:
        p = out_dir() / "status.json"
        print(p.read_text(encoding="utf-8") if p.is_file() else "{}")


if __name__ == "__main__":
    main()
