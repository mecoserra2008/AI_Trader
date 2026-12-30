"""TFSESSX tests (block TFSESSX in research/hypotheses.yaml): REP-TFSESS-ES (primary), REP-TFOPEN-ETF, REP-TF4H-ES,
OSA-TFSESS-XFER, MEC-TFOPEN-SPAN. RB-1: refuses to start unless premise.json exists with every check passed and every input
file unchanged (sha256).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tfsessx -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfsessx.run [tfsess tf4h tfopen xfer span]

xfer reads res_tfsess.json (the futures IS factors), so tfsess runs first.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import polars as pl

from . import build as BU
from . import common as C
from . import data as DA
from . import stats as ST


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "boot"}


# ====================================================================================================== REP-TFSESS-ES
def tfsess() -> dict:
    fp = {s: DA.futures_panel(s) for s in C.FUTURES}
    raw_p = {s: DA.futures_panel(s, adjusted=False) for s in C.FUTURES}
    out = {"segments": {}, "fut_factors_IS": {}}
    for seg in C.SEGMENTS:
        res = {}
        _, A, B, n = BU.fut_totals(list(fp.values()), seg, ("us_cash",))
        r = ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 1, iid_arm=True, return_boot=(seg == "IS"))
        res["cash_pooled"] = _slim(r) | {"bars": n}
        if seg == "IS":
            out["fut_factors_IS"]["us_cash"] = {"L": r["L"], "boot": r["boot"]}
        for b, s0 in (("extended", 2), ("closed_weekday", 3)):
            _, A, B, n = BU.fut_totals(list(fp.values()), seg, (b,))
            rb = ST.ratio_test(A, B, 0.0, "down", seed=C.SEED + s0, return_boot=(seg == "IS"))
            res[b] = _slim(rb) | {"bars": n}
            if seg == "IS":
                out["fut_factors_IS"][b] = {"L": rb["L"], "boot": rb["boot"]}
        for s in C.FUTURES:
            _, A, B, n = BU.fut_totals([fp[s]], seg, ("us_cash",))
            res[f"cash_{s}"] = _slim(ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 4)) | {"bars": n}
        _, A, B, n = BU.fut_totals(list(raw_p.values()), seg, ("us_cash",))
        res["cash_raw_series"] = _slim(ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 5)) | {"bars": n}
        _, A, B, n = BU.fut_totals(list(fp.values()), seg, C.WEEKDAY_BUCKETS)
        res["all_weekday_hours"] = {"L": math.log(A.sum() / B.sum()), "ratio": float(A.sum() / B.sum()), "bars": n}
        prof = {}
        for h in range(24):
            q = pl.concat([p.filter(pl.col("scored") & (pl.col("seg") == seg) & (pl.col("et_hour") == h)
                                    & pl.Series([C.nyse_day(x) for x in p["ds"].to_list()])) for p in fp.values()])
            if q.height:
                prof[str(h)] = {"ratio": float(np.sum(q["r"].to_numpy() ** 2) / np.sum(q["sig"].to_numpy() ** 2)), "bars": q.height}
        res["by_et_hour_nyse_days"] = prof
        out["segments"][seg] = res
    C.save("res_tfsess.json", out)
    C.log("tfsess", {s: (out["segments"][s]["cash_pooled"]["ratio"], out["segments"][s]["cash_pooled"]["p"]) for s in C.SEGMENTS})
    return out


# ======================================================================================================== REP-TF4H-ES
def tf4h() -> dict:
    f4 = {s: DA.futures_4h(s) for s in C.FUTURES}
    f4c = {s: DA.futures_4h(s, "quartets") for s in C.FUTURES}
    f4p = {s: DA.futures_4h(s, "partial") for s in C.FUTURES}
    out = {"segments": {}}
    for seg in C.SEGMENTS:
        res = {}
        _, A, B, n = BU.fut4h_totals(list(f4.values()), seg, "cash2h")
        res["cash2h"] = _slim(ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 11, iid_arm=True)) | {"bars": n}
        _, A, B, n = BU.fut4h_totals(list(f4.values()), seg, "none")
        res["none"] = _slim(ST.ratio_test(A, B, math.log(1 / 1.1), "down", seed=C.SEED + 12)) | {"bars": n}
        for kind in ("partial", "all"):
            _, A, B, n = BU.fut4h_totals(list(f4.values()), seg, kind)
            res[kind] = {"ratio": float(A.sum() / B.sum()) if n else None, "bars": n}
        _, A, B, n = BU.fut4h_totals(list(f4c.values()), seg, "cash2h")
        res["cash2h_quartets_unlinked"] = _slim(ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 14)) | {"bars": n}
        _, A, B, n = BU.fut4h_totals(list(f4p.values()), seg, "cash2h")
        res["cash2h_partial_candles"] = _slim(ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 15)) | {"bars": n}
        for s in C.FUTURES:
            _, A, B, n = BU.fut4h_totals([f4[s]], seg, "cash2h")
            res[f"cash2h_{s}"] = _slim(ST.ratio_test(A, B, C.H0_R, "up", seed=C.SEED + 13)) | {"bars": n}
        out["segments"][seg] = res
    C.save("res_tf4h.json", out)
    C.log("tf4h", {s: (out["segments"][s]["cash2h"]["ratio"], out["segments"][s]["cash2h"]["p"]) for s in C.SEGMENTS})
    return out


# ===================================================================================================== REP-TFOPEN-ETF
def tfopen() -> dict:
    ed = {s: DA.etf_days(DA.etf_panel(s)) for s in C.ETFS}
    fp = {s: DA.futures_panel(s) for s in C.FUTURES}
    out = {"segments": {}, "symbols": list(C.ETFS)}
    for seg in C.SEGMENTS:
        res = {}
        _, A, B = BU.g_arrays(ed, seg)
        res["primary"] = ST.g_test(A, B, seed=C.SEED + 21)
        for nm, col in (("gap_alone", "gap"), ("intraday_first_hour", "intra")):
            _, A, B = BU.g_arrays(ed, seg, open_col=col)
            res[nm] = ST.g_test(A, B, seed=C.SEED + 22)
        for nm in ("mon", "post_holiday", "other"):
            _, A, B = BU.g_arrays(ed, seg, days_filter=nm)
            res[f"days_{nm}"] = ST.g_test(A, B, seed=C.SEED + 23) if A.shape[0] >= 5 else {"days": int(A.shape[0])}
        for nm, syms in (("index_etfs", ("IVV", "QQQ")), ("nvda_tqqq", ("NVDA", "TQQQ"))):
            _, A, B = BU.g_arrays({s: ed[s] for s in syms}, seg)
            res[nm] = ST.g_test(A, B, seed=C.SEED + 24)
        _, A, B = BU.fut_g_arrays(fp, seg)
        res["futures_0900_no_gap"] = ST.g_test(A, B, seed=C.SEED + 25)
        out["segments"][seg] = res
    C.save("res_tfopen.json", out)
    C.log("tfopen", {s: (out["segments"][s]["primary"]["G"], out["segments"][s]["primary"]["p"]) for s in C.SEGMENTS})
    return out


# ==================================================================================================== OSA-TFSESS-XFER
def xfer() -> dict:
    ts = C.load("res_tfsess.json")
    ff = ts["fut_factors_IS"]
    Lfut = {b: ff[b]["L"] for b in C.WEEKDAY_BUCKETS}
    fboot = {b: np.asarray([x if x is not None else np.nan for x in ff[b]["boot"]], float) for b in C.WEEKDAY_BUCKETS}
    pp = DA.perp_panel()
    pw = pp.filter(pl.col("ses").is_in(list(C.WEEKDAY_BUCKETS)))
    r = ST.xfer_test(pw["ses"].to_numpy().astype(str), pw["cl"].to_numpy().astype(str), pw["r2"].to_numpy(), pw["s2"].to_numpy(), Lfut,
                     seed=C.SEED + 31, fut_boot=fboot)
    # arm: JANREP's frozen perp factors (TFRISK HO on the lake 30) in place of the futures factors (reported, not the verdict)
    jan = C.ROOT / "src" / "ai_trader" / "research" / "janrep" / "session_factors.json"
    import json

    jf = json.loads(jan.read_text(encoding="utf-8"))["stock_etf"]
    rj = ST.xfer_test(pw["ses"].to_numpy().astype(str), pw["cl"].to_numpy().astype(str), pw["r2"].to_numpy(), pw["s2"].to_numpy(),
                      {b: jf[b]["L"] for b in C.WEEKDAY_BUCKETS}, n_boot=500, seed=C.SEED + 32)
    out = {"primary": r, "fut_factors_IS": {b: {"L": Lfut[b], "m": math.exp(Lfut[b])} for b in C.WEEKDAY_BUCKETS},
           "arm_janrep_perp_factors": {k: v for k, v in rj.items() if k != "arm_fut_uncertainty"}, "bars": pw.height,
           "symbols": int(pw["sym"].n_unique()), "weekend_bars_excluded": pp.height - pw.height}
    C.save("res_xfer.json", out)
    C.log("xfer", {b: (r["buckets"][b]["ratio_xfer"], r["buckets"][b]["inside"]) for b in C.WEEKDAY_BUCKETS}, r["gain"], r["p"])
    return out


# ==================================================================================================== MEC-TFOPEN-SPAN
def span() -> dict:
    fp = {s: DA.futures_panel(s) for s in C.FUTURES}
    ep = {s: DA.etf_panel(s) for s in C.ETFS}
    frow = {s: BU.fut_span_rows(fp[s]) for s in C.FUTURES}
    erow = {s: BU.etf_span_rows(DA.etf_slots(ep[s])) for s in C.ETFS}
    out = {"segments": {}}
    for seg in C.SEGMENTS:
        res = {"futures": ST.span_test(BU.span_totals(list(frow.values()), seg), seed=C.SEED + 41),
               "etf": ST.span_test(BU.span_totals([erow[s] for s in C.SPAN_ETFS], seg), seed=C.SEED + 42),
               "etf_nvda_tqqq": ST.span_test(BU.span_totals([erow["NVDA"], erow["TQQQ"]], seg), seed=C.SEED + 43)}
        for s in C.FUTURES:
            res[f"futures_{s}"] = ST.span_test(BU.span_totals([frow[s]], seg), n_boot=500, seed=C.SEED + 44)
        # descriptive: hit rate by origin ET hour (futures, NYSE trade dates) and by ETF slot
        hh = {}
        for s in C.FUTURES:
            p = fp[s]
            ok, y = ST.span_origins(p["hour"].to_numpy().astype(np.int64), p["open"].to_numpy(), p["high"].to_numpy(), p["low"].to_numpy(), p["sig"].to_numpy())
            ok &= ~p["after_gap"].to_numpy() & (p["seg"].to_numpy() == seg)
            for h, yy in zip(p["et_hour"].to_numpy()[ok], y[ok], strict=True):
                a = hh.setdefault(str(int(h)), [0.0, 0])
                a[0] += float(yy)
                a[1] += 1
        res["fut_hit_by_et_hour"] = {h: {"rate": v[0] / v[1], "n": v[1]} for h, v in sorted(hh.items(), key=lambda x: int(x[0]))}
        q = pl.concat([erow[s] for s in C.SPAN_ETFS]).filter(pl.col("seg") == seg)
        out["segments"][seg] = res
        out["segments"][seg]["etf_rows"] = q.height
    C.save("res_span.json", out)
    C.log("span", {s: (out["segments"][s]["futures"].get("ratio"), out["segments"][s]["etf"].get("ratio")) for s in C.SEGMENTS})
    return out


RUN = {"tfsess": tfsess, "tf4h": tf4h, "tfopen": tfopen, "xfer": xfer, "span": span}

if __name__ == "__main__":
    C.gate()
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        RUN[name]()
        C.log(name, "done", f"{time.time() - t0:.0f}s")
