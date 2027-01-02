"""WKDGAP run (after registration): MEC-IEV-SUNGAP, MEC-IEV-FRIGAP and MEC-IEV-WKLEARN as registered; arms carry no verdict weight.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkdgap.run   -> data/research/wkdgap/res.json

Refuses unless premise.json all_pass (common.gate). Lines are computed on the real rows by the registered procedure (the most
conservative over the families), seeds fixed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats as SS

from . import common as C
from . import stats as S


def gap_block(kind: str, b: dict, rng, tue_ev: list[dict] | None, segs=C.GAP_SEGS, start: date = date(2020, 1, 4),
              anchors_override=None) -> dict:
    allsegs = tuple(segs) + ("HO",)
    ev = S.WS.lev(anchors_override, b["ratio"], b["hol"], b["near"]) if anchors_override is not None else S.gap_rows(kind, b, start=start)
    cm = S.cells(ev, allsegs)
    tm = S.cells(tue_ev, allsegs) if tue_ev is not None else None
    n = {s: len(cm[s]["dates"]) for s in allsegs}
    lines, means, p_lo, p_hi = {}, {}, {}, {}
    for s in allsegs:
        if n[s] < C.MIN_CELL:
            continue
        x = cm[s]["x"]
        tu = tm[s]["x"] if tm is not None and tm[s]["x"] is not None and len(tm[s]["x"]) >= C.MIN_CELL else None
        lines[s] = S.ho_lines(x, rng, tu) if s == "HO" else S.cell_lines(x, rng, tu)
        means[s] = float(x.mean())
        p_lo[s] = max(S.p_low(lines[s]["_draws"][k], means[s]) for k in lines[s]["_draws"])
        p_hi[s] = max(S.p_high(lines[s]["_draws"][k], means[s]) for k in lines[s]["_draws"])
    ok = [s for s in segs if s in lines]
    out = {"n": n, "means": means, "p_low": p_lo, "p_high": p_hi, "lines": {s: S.strip(v) for s, v in lines.items()},
           "per_day": {s: [(str(d), round(float(x), 5)) for d, x in zip(cm[s]["dates"], cm[s]["x"], strict=True)] for s in lines}}
    if len(ok) == len(segs):
        pooled = S.pooled_lines({s: lines[s] for s in ok}, {s: n[s] for s in ok})
        N = sum(n[s] for s in ok)
        pm = float(sum(n[s] * means[s] for s in ok) / N)
        fams = set.intersection(*[set(lines[s]["_draws"]) for s in ok])
        dr = {f: sum(n[s] / N * lines[s]["_draws"][f] for s in ok) for f in fams}
        nb = sum(max(2, int(np.ceil(n[s] / C.BLOCK_LEVEL))) for s in ok)
        pS_lo = float(SS.t.cdf(pm / pooled["se"], nb - 1))
        out["pooled_mean"] = pm
        out["pooled"] = pooled
        out["pooled_p_low"] = max([S.p_low(v, pm) for v in dr.values()] + [pS_lo])
        out["pooled_p_high"] = max([S.p_high(v, pm) for v in dr.values()] + [1 - pS_lo])
        out["rule"] = S.gap_rule(means, n, lines, pm, pooled, segs)
    if "HO" in lines:
        out["ho_rule"] = S.ho_rule(means["HO"], lines["HO"])
    return out


def decomposition(kind: str, b: dict, segs=C.GAP_SEGS + ("HO",)) -> dict:
    """Implied lev and realised log ratio on the same anchors as the gap (g = realised lr - implied lev on common rows)."""
    out = {}
    for key, lab in (("w1", "implied_lev"), ("rv", "realised_lr")):
        ev = S.WS.lev(S.anchors(kind, b), b[key], b["hol"], b["near"])
        gd = {e["date"] for e in S.gap_rows(kind, b)}
        out[lab] = {s: float(np.mean([e["x"] for e in ev if e["seg"] == s and e["date"] in gd])) for s in segs
                    if any(e["seg"] == s and e["date"] in gd for e in ev)}
    return out


def half_year(ev: list[dict]) -> dict:
    h: dict = {}
    for e in ev:
        k = f"{e['date'].year}H{1 if e['date'].month <= 6 else 2}"
        h.setdefault(k, []).append(e["x"])
    return {k: [round(float(np.mean(v)), 4), len(v)] for k, v in sorted(h.items())}


def cme_split(b: dict) -> dict:
    """Sunday realised log ratio before / after the CME Globex reopen (17:00 Chicago) vs matched days' same clock windows."""
    from ai_trader.research.deskxr import data as DXD

    f, _ = DXD.bn_bars_frame("BTCUSDT")
    ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    ret = dict(zip(ts.tolist(), f["ret"].to_numpy().astype(float).tolist(), strict=True))
    H = 3_600_000

    def rv(d: date, h0: int, h1: int) -> float | None:
        t0 = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
        xs = [ret.get(t0 + h * H) for h in range(h0 + 1, h1 + 1)]
        if any(x is None or not np.isfinite(x) for x in xs):
            return None
        v = float(np.sum(np.square(xs)))
        return v if v > 0 else None

    out: dict = {}
    ch = ZoneInfo("America/Chicago")
    vals = {}
    for R in (22, 23):
        vals[R] = {}
        for part, (h0, h1) in {"pre": (8, R), "post": (R, 32)}.items():
            dd = {}
            d = date(2021, 1, 1)
            while d <= C.LAST:
                if d.weekday() in (1, 2, 3, 6):
                    v = rv(d, h0, h1)
                    if v is not None:
                        dd[d] = v
                d += timedelta(days=1)
            vals[R][part] = dd
    for part in ("pre", "post"):
        ev = []
        for a, s in S.anchors("sun", b, start=date(2021, 1, 1)):
            R = datetime(a.year, a.month, a.day, 17, 0, tzinfo=ch).astimezone(UTC).hour
            R = R if R in (22, 23) else 22
            e = S.WS.lev([(a, s)], vals[R][part], b["hol"], b["near"])
            ev += e
        out[part] = {s: [round(float(np.mean([e["x"] for e in ev if e["seg"] == s])), 4), sum(1 for e in ev if e["seg"] == s)]
                     for s in C.GAP_SEGS + ("HO",) if any(e["seg"] == s for e in ev)}
    return out


def learn_block(b: dict, rng) -> dict:
    wk = S.weekly(b)
    y, r, ho = wk["y"], wk["r"], wk["ho"]
    out = {}
    for part, rows in (("IS", ~ho), ("HO", ho)):
        st = S.learn_stat(y, r, ho, rows)
        ln = S.learn_null(y, r, ho, rows, C.N_SURR, rng)
        d = ln["_draws"]
        rr = S.learn_rule(st, ln)
        if part == "HO":
            rr = {"pass": bool(st["n"] >= C.MIN_WEEKS_HO and st["D"] > 0 and st["D"] > ln["hi"] and st["b_back"] > 0),
                  "fail": bool(st["n"] >= C.MIN_WEEKS_HO and st["D"] < ln["lo"])}
        out[part] = {"stat": st, "lines": S.strip(ln), "rule": rr,
                     "p_high": max(S.p_high(v[np.isfinite(v)], st["D"]) for v in d.values()),
                     "p_low": max(S.p_low(v[np.isfinite(v)], st["D"]) for v in d.values())}
    # arms (no verdict weight): univariate slopes, lead-lag correlations, break dates, the Saturday gap by half-year
    xb, xf = S.windows(r[None, :], ho)
    m = ~ho & np.isfinite(y) & np.isfinite(xb[0]) & np.isfinite(xf[0])
    out["arms"] = {
        "corr_y_xb": float(np.corrcoef(y[m], xb[0][m])[0, 1]), "corr_y_xf": float(np.corrcoef(y[m], xf[0][m])[0, 1]),
        "lead_lag_corr_y_r": {k: _lagcorr(y, r, k, ~ho) for k in (-26, -13, -8, -4, -2, -1, 0, 1, 2, 4, 8, 13, 26)},
        "break_y": _brk(S.one_break(np.where(~ho, y, np.nan)), wk["dates"]),
        "break_r": _brk(S.one_break(np.where(~ho, r, np.nan)), wk["dates"]),
        "break_gap": _brk(S.one_break(np.where(~ho, r - y, np.nan)), wk["dates"]),
        "diff_13w": _diff_reg(y, xb[0], xf[0], ~ho)}
    return out


def _lagcorr(y, r, k, rows) -> float | None:
    """corr(y(w), r(w + k)) on IS rows: k < 0 realised leads implied (trailing), k > 0 implied leads realised."""
    n = len(y)
    a, c = [], []
    for w in range(n):
        j = w + k
        if 0 <= j < n and rows[w] and rows[j] and np.isfinite(y[w]) and np.isfinite(r[j]):
            a.append(y[w])
            c.append(r[j])
    return float(np.corrcoef(a, c)[0, 1]) if len(a) > 10 else None


def _brk(bk: dict, dates) -> dict:
    return {**bk, "date": str(dates[bk["index"]]) if bk.get("index") is not None else None}


def _diff_reg(y, xb, xf, rows) -> dict:
    """13-week changes: dy = y(w) - y(w-13) on dxb, dxf (descriptive)."""
    k = 13
    dy, db, df = y[k:] - y[:-k], xb[k:] - xb[:-k], xf[k:] - xf[:-k]
    m = rows[k:] & rows[:-k] & np.isfinite(dy) & np.isfinite(db) & np.isfinite(df)
    X = np.column_stack([np.ones(m.sum()), db[m], df[m]])
    c = np.linalg.lstsq(X, dy[m], rcond=None)[0]
    return {"n": int(m.sum()), "b_back": float(c[1]), "b_fwd": float(c[2])}


def main() -> dict:
    pr = C.gate()
    b = C.base()
    rng = np.random.default_rng(C.SEED + 1)
    res: dict = {"version": C.VERSION, "premise_all_pass": pr["all_pass"]}
    tue_ev = S.gap_rows("tue", b)
    # ---------------------------------------------------------------- MEC-IEV-SUNGAP / FRIGAP
    for hid, kind in (("MEC-IEV-SUNGAP", "sun"), ("MEC-IEV-FRIGAP", "fri")):
        g = gap_block(kind, b, rng, tue_ev)
        va, vb = S.two_part(g["rule"]["pass"], g["rule"]["contra"], g["ho_rule"]["pass"], g["ho_rule"]["fail"])
        res[hid] = {"gap": g, "verdict": {"llm_in_sample": va, "clean_holdout": vb}, "decisive_p_IS": g["pooled_p_low"],
                    "decomposition": decomposition(kind, b)}
        C.log(hid, va, vb, g["means"], g["pooled_mean"], g["pooled"]["lo"], g["pooled"]["hi"])
    # ---------------------------------------------------------------- MEC-IEV-WKLEARN
    L = learn_block(b, np.random.default_rng(C.SEED + 2))
    va, vb = S.two_part(L["IS"]["rule"]["pass"], L["IS"]["rule"]["contra"], L["HO"]["rule"]["pass"], L["HO"]["rule"]["fail"])
    res["MEC-IEV-WKLEARN"] = {**L, "verdict": {"llm_in_sample": va, "clean_holdout": vb}, "decisive_p_IS": L["IS"]["p_high"]}
    C.log("WKLEARN", va, vb, L["IS"]["stat"], L["IS"]["lines"]["lo"], L["IS"]["lines"]["hi"])
    res["holm_IS"] = C.holm({h: res[h]["decisive_p_IS"] for h in ("MEC-IEV-SUNGAP", "MEC-IEV-FRIGAP", "MEC-IEV-WKLEARN")})
    # ---------------------------------------------------------------- arms (no verdict weight)
    A: dict = {}
    slim = lambda g: {k: v for k, v in g.items() if k != "per_day"}  # noqa: E731
    A["monday_gap"] = slim(gap_block("mon", b, np.random.default_rng(C.SEED + 11), tue_ev))
    A["monday_decomposition"] = decomposition("mon", b)
    fr_nohol = [(d, s) for d, s in S.anchors("fri", b) if d not in b["hol"]]
    A["friday_gap_no_holiday_fridays"] = slim(gap_block("fri", b, np.random.default_rng(C.SEED + 12), tue_ev, anchors_override=fr_nohol))
    be = C.base(C.ROWS_ETH, "ETHUSDT")
    for kind in ("sun", "fri"):
        ev = S.gap_rows(kind, be, start=C.ETH_START)
        A[f"ETH_{kind}_gap"] = {s: [round(float(np.mean([e["x"] for e in ev if e["seg"] == s])), 4), sum(1 for e in ev if e["seg"] == s)]
                                for s in ("E3", "HO") if any(e["seg"] == s for e in ev)}
    A["sunday_cme_split_realised_lr"] = cme_split(b)
    A["saturday_gap_by_half_year"] = half_year(S.gap_rows("sat", b))
    A["sunday_gap_by_half_year"] = half_year(S.gap_rows("sun", b))
    A["friday_gap_by_half_year"] = half_year(S.gap_rows("fri", b))
    res["arms"] = A
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    main()
