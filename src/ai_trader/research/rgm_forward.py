"""RGM forward tests H-RGM-F1..F3 (forward-only, registered 2026-12-17 before the first origin 2026-12-18).

    uv run python -m ai_trader.research.rgm_forward score            # fetch Bybit daily bars + funding, score, print
    uv run python -m ai_trader.research.rgm_forward score --record   # records once n reaches the registered size

Research only: public Bybit GET endpoints (kline, funding history), no keys, no orders. Never SPY / SPYUSDT.

Weekly clock: signal at the close of Friday's UTC daily bar F (known Sat 00:00 UTC); entry at the close of the Monday bar
F + 3 days (one full day of implementation lag, like the study); exit at the next entry. Weekly P&L per leg =
w * ln(P_exit / P_entry) - cost * |w_new - w_old| - sign(w) * |w| * (sum of funding rates settled in (entry, exit]).
Costs one way: TradFi perps 4.75 bp (taker 2.75 + 2 slippage, config/fees.yaml), BTCUSDT 7.5 bp (5.5 + 2).
Vol: EWMA com 60 on daily log returns of the Bybit bars up to F (7-day calendar; scale x sqrt(252) is a convention, it
changes the size, not the Sharpe); 10% ex-ante vol target as rgm_core.vol_target.
  F1: S2 on XAUUSDT / CLUSDT: s = trend(ln XAU/CL) (EMA pairs 8/24, 16/48, 32/96 days); w_XAU = s/sig, w_CL = -s/sig.
      Paired baseline (reported): static s = +1.
  F2: the user's 12-17 view basket: +1/sig on QQQUSDT, XAUUSDT, XAGUSDT, BTCUSDT and -1/sig on CLUSDT.
  F3: BTCUSDT long 1/sig gated by RGM regime D (ETF tier, yfinance, rgm_study.Tier) at the US close of the Friday F;
      statistic = mean weekly vol-standardised BTC return (ln(P_exit/P_entry) / (sig_F sqrt(7))) on D-ON weeks minus
      D-OFF weeks.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research import rgm_core as C
from ai_trader.research import rgm_data as D

OUT = D.BASE / "forward"
BYBIT = "https://api.bybit.com"
ALLOWED = frozenset({"/v5/market/kline", "/v5/market/funding/history"})
SYMS = ("XAUUSDT", "XAGUSDT", "CLUSDT", "QQQUSDT", "BTCUSDT")
COST = {"XAUUSDT": 4.75, "XAGUSDT": 4.75, "CLUSDT": 4.75, "QQQUSDT": 4.75, "BTCUSDT": 7.5}
FIRST_F = pd.Timestamp("2026-12-18")
NEED = {"H-RGM-F1": 26, "H-RGM-F2": 13, "H-RGM-F3": 52}


def _get(path: str, params: dict) -> dict:
    import requests

    if path not in ALLOWED or params.get("symbol") not in SYMS:
        raise RuntimeError("outside RGM forward scope")
    for k in range(5):
        time.sleep(0.25)
        try:
            js = requests.get(f"{BYBIT}{path}", params=params, timeout=25, headers={"User-Agent": "AI_Trader desk"}).json()
            if js.get("retCode") == 0:
                return js["result"]
        except (OSError, ValueError):
            pass
        time.sleep(1 + 2 * k)
    raise RuntimeError(f"failed {path} {params}")


def daily(sym: str, start: pd.Timestamp) -> pd.Series:
    rows, end = [], pd.Timestamp.now(tz="UTC").floor("D")
    cur = start.tz_localize("UTC") if start.tzinfo is None else start
    while cur < end:
        res = _get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": "D",
                                         "start": int(cur.timestamp() * 1000), "limit": 1000})
        lst = res.get("list", [])
        if not lst:
            break
        rows += lst
        last = max(int(r[0]) for r in lst)
        cur = pd.to_datetime(last + 86_400_000, unit="ms", utc=True)
    if not rows:
        return pd.Series(dtype=float, name=sym)
    d = pd.DataFrame([r[:5] for r in rows], columns=["t", "o", "h", "l", "c"]).drop_duplicates("t")
    d["date"] = pd.to_datetime(d.t.astype("int64"), unit="ms")
    s = d.set_index("date")["c"].astype(float).sort_index()
    return s[s.index + pd.Timedelta(days=1) <= end.tz_localize(None)].rename(sym)   # closed bars only


def funding(sym: str, start: pd.Timestamp) -> pd.Series:
    rows, hi = [], pd.Timestamp.now(tz="UTC")
    s0 = start.tz_localize("UTC")
    for _ in range(100):
        res = _get("/v5/market/funding/history", {"category": "linear", "symbol": sym, "startTime": int(s0.timestamp() * 1000),
                                                  "endTime": int(hi.timestamp() * 1000), "limit": 200})
        lst = res.get("list", [])
        rows += lst
        if len(lst) < 200:
            break
        hi = pd.to_datetime(int(lst[-1]["fundingRateTimestamp"]) - 1, unit="ms", utc=True)
    if not rows:
        return pd.Series(dtype=float)
    f = pd.DataFrame(rows)
    return pd.Series(f.fundingRate.astype(float).to_numpy(),
                     index=pd.to_datetime(f.fundingRateTimestamp.astype("int64"), unit="ms")).sort_index()


def weekly_book(px: pd.DataFrame, fund: dict[str, pd.Series], raw: dict[pd.Timestamp, pd.Series]) -> pd.DataFrame:
    """raw: Friday -> raw weights (pre vol target). Returns one row per completed week."""
    r = np.log(px).diff()
    rows, prev = [], pd.Series(0.0, index=px.columns)
    for F, x in sorted(raw.items()):
        entry, exit_ = F + pd.Timedelta(days=3), F + pd.Timedelta(days=10)
        if exit_ not in px.index or entry not in px.index:
            continue
        W = pd.DataFrame([x.reindex(px.columns).fillna(0.0).to_numpy()], index=pd.DatetimeIndex([F]), columns=px.columns)
        w = C.vol_target(W, r.loc[:F], pd.DatetimeIndex([F])).iloc[0]
        lr = np.log(px.loc[exit_] / px.loc[entry])
        fnd = pd.Series({c: float(fund.get(c, pd.Series(dtype=float)).loc[entry + pd.Timedelta(seconds=1): exit_].sum())
                         for c in px.columns})
        cost = (w - prev).abs() * pd.Series(COST) / 1e4
        net = float((w * lr).sum() - cost.reindex(w.index).fillna(0).sum() - (w * fnd).sum())
        rows.append({"F": F, "gross": float((w * lr).sum()), "net": net, **{f"w_{c}": float(w[c]) for c in w.index}})
        prev = w
    return pd.DataFrame(rows)


def score(record: bool = False) -> dict:
    start = pd.Timestamp("2026-01-01")
    px = pd.concat([daily(s, start) for s in SYMS], axis=1).dropna(how="all")
    fund = {s: funding(s, FIRST_F) for s in SYMS}
    r = np.log(px).diff()
    sig = C.ewma_sigma(r)
    fridays = [d for d in px.index if d.weekday() == 4 and d >= FIRST_F]
    lp = np.log(px)
    s2 = C.trend(lp["XAUUSDT"] - lp["CLUSDT"])
    raw1, raw1b, raw2 = {}, {}, {}
    for F in fridays:
        inv = 1.0 / sig.loc[F]
        raw1[F] = pd.Series({"XAUUSDT": s2[F] * inv["XAUUSDT"], "CLUSDT": -s2[F] * inv["CLUSDT"]})
        raw1b[F] = pd.Series({"XAUUSDT": inv["XAUUSDT"], "CLUSDT": -inv["CLUSDT"]})
        raw2[F] = pd.Series({"QQQUSDT": inv["QQQUSDT"], "XAUUSDT": inv["XAUUSDT"], "XAGUSDT": inv["XAGUSDT"],
                             "BTCUSDT": inv["BTCUSDT"], "CLUSDT": -inv["CLUSDT"]})
    b1, b1b, b2 = (weekly_book(px, fund, x) for x in (raw1, raw1b, raw2))
    # F3: regime D at the Friday US close
    from ai_trader.research import rgm_study as S

    D.RAW = OUT / "raw_yf"                                      # keep the study's frozen raw files untouched
    D.fetch()
    S.LAST = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)       # drop today's incomplete US bar
    etf = S.Tier(D.panel("etf"), S.ETF_BLOCS)
    regD = etf.regimes()["D"].dropna()
    rows3 = []
    for F in fridays:
        entry, exit_ = F + pd.Timedelta(days=3), F + pd.Timedelta(days=10)
        lab = regD.loc[:F]                                 # last US close at or before Friday F (holiday Fridays)
        if exit_ not in px.index or entry not in px.index or lab.empty or (F - lab.index[-1]).days > 4:
            continue
        y = np.log(px.loc[exit_, "BTCUSDT"] / px.loc[entry, "BTCUSDT"]) / (sig.loc[F, "BTCUSDT"] * np.sqrt(7))
        rows3.append({"F": F, "on": float(lab.iloc[-1]), "y": float(y)})
    b3 = pd.DataFrame(rows3, columns=["F", "on", "y"])

    out = {"asof": str(pd.Timestamp.now(tz="UTC")), "weeks": {"F1": len(b1), "F2": len(b2), "F3": len(b3)}}
    out["H-RGM-F1"] = {"n": len(b1), "need": NEED["H-RGM-F1"], **C.nw_mean(b1.net if len(b1) else [], lags=2),
                       "baseline_static_mean": float(b1b.net.mean()) if len(b1b) else None}
    out["H-RGM-F2"] = {"n": len(b2), "need": NEED["H-RGM-F2"], **C.nw_mean(b2.net if len(b2) else [], lags=2),
                       "cum_net": float(b2.net.sum()) if len(b2) else None}
    d3 = C.nw_diff(b3.y, b3.on, lags=2) if len(b3) else {"b": np.nan, "t": np.nan}
    out["H-RGM-F3"] = {"n": len(b3), "need": NEED["H-RGM-F3"], "diff": d3.get("b"), "t": d3.get("t"),
                       "n_on": int(b3.on.sum()) if len(b3) else 0}
    if out["H-RGM-F3"]["n_on"] < 4 or len(b3) - out["H-RGM-F3"]["n_on"] < 4:
        out["H-RGM-F3"]["t"] = float("nan")                      # registered: >= 4 ON (and OFF) weeks, else inconclusive
    for h in NEED:
        o = out[h]
        if o["n"] < o["need"]:
            o["verdict"] = "pending"
            continue
        t = o["t"]
        if h == "H-RGM-F2":
            ok = (o["cum_net"] or 0) > 0 and np.isfinite(t) and t > 1.645
        else:
            ok = np.isfinite(t) and t > 1.645
        o["verdict"] = "supports" if ok else ("contradicts" if (np.isfinite(t) and t < 0) else "inconclusive")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, b in (("F1", b1), ("F1_static", b1b), ("F2", b2), ("F3", b3)):
        b.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "score.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec, results

        done = {x["id"] for x in results() if x["id"].startswith("H-RGM-F")}
        for h in NEED:
            if out[h]["verdict"] != "pending" and h not in done:
                rec(h, "clean_holdout", out[h]["verdict"], out[h], note="RGM forward test (rgm_forward.py)",
                    data="data/research/rgm/forward/score.json")
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "score":
        print(json.dumps(score(record="--record" in argv), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
