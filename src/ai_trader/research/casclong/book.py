"""CASCLONG H-CASCLONG-B (section 3a, fourth cluster of Book v1c, walk-forward gated), D-CASCLONG-H (hedge / bad weeks)
and D-CASCLONG-DSR.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name ccl_b -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.casclong.book       # after money -> data/research/casclong/book.json

Every book goes through the frozen bookv1.spec.compose (metals.book.compose_book, imported); the base v1c is reconciled
to data/research/bookv1/book_daily_v1c.parquet first (as METALS / INTAKE3).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.casclong import data as D
from ai_trader.research.casclong import money as MO

OUT = D.OUT
IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-19")
END_MS = int(pd.Timestamp("2026-12-19", tz="UTC").timestamp() * 1000)


def streams() -> dict[str, pd.Series]:
    out = {}
    t1 = pl.read_parquet(OUT / "trades_S1.parquet")
    out["S1"] = MO.daily_stream(t1, "M1", end_ms=END_MS)
    out["S1_flush"] = MO.daily_stream(t1, "M1", -1, end_ms=END_MS)
    out["S1_squeeze"] = MO.daily_stream(t1, "M1", 1, end_ms=END_MS)
    if (OUT / "trades_S0.parquet").exists():
        t0 = pl.read_parquet(OUT / "trades_S0.parquet")
        out["S0"] = MO.daily_stream(t0, "M1", end_ms=END_MS)
        out["S0_squeeze"] = MO.daily_stream(t0, "M1", 1, end_ms=END_MS)
    return out


def bad_weeks(base: pd.DataFrame, v1c: pd.Series, st: dict[str, pd.Series]) -> dict:
    from ai_trader.research.metals import book as MB

    d = pd.DataFrame({"v1c": v1c, "crypto": base["contrib_CRYPTO"]})
    d["btc"] = np.log(MB.btc_daily()).diff().reindex(d.index)
    for k, s in st.items():
        d[k] = s.reindex(d.index)
    out = {}
    thr = {}
    for sname, (lo, hi) in (("IS", (IS0, CUT - pd.Timedelta(days=1))), ("HO", (CUT, END))):
        x = d.loc[lo:hi]
        w = x.resample("W-SUN").sum(min_count=5).dropna(subset=["v1c"])
        if sname == "IS":
            thr = {"bad": float(w["v1c"].quantile(0.10)), "rally": float(w["btc"].quantile(0.90))}
        sets = {"all": w, "bad_v1c": w[w["v1c"] <= thr["bad"]], "btc_rally": w[w["btc"] >= thr["rally"]],
                "squeeze": w[(w["btc"] >= thr["rally"]) & (w["crypto"] < 0)]}
        o = {"weeks": int(len(w)), "thr": thr}
        for k in st:
            xs = x[[k, "v1c", "crypto"]].dropna()
            ws = w[[k, "v1c", "crypto"]].dropna()
            o[k] = {"corr_daily_crypto": float(xs[k].corr(xs["crypto"])) if len(xs) > 30 else None,
                    "corr_daily_v1c": float(xs[k].corr(xs["v1c"])) if len(xs) > 30 else None,
                    "corr_weekly_crypto": float(ws[k].corr(ws["crypto"])) if len(ws) > 10 else None,
                    "corr_weekly_v1c": float(ws[k].corr(ws["v1c"])) if len(ws) > 10 else None}
            for nm, s in sets.items():
                m = s[k].dropna()
                o[k][nm] = {"n": int(len(m)), "mean_R_week": float(m.mean()) if len(m) else None,
                            "t": float(m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))) if len(m) > 2 and m.std() > 0 else None,
                            "v1c_mean": float(s["v1c"].mean()) if len(s) else None, "crypto_mean": float(s["crypto"].mean()) if len(s) else None}
        out[sname] = o
    last = d.loc[END - pd.Timedelta(weeks=13):END]
    lw = last.resample("W-SUN").sum(min_count=3)
    out["last13w"] = {k: {"sum_R": float(last[k].sum()), "corr_weekly_crypto": float(lw[k].corr(lw["crypto"])) if lw[k].std() > 0 else None}
                      for k in st} | {"v1c_sum": float(last["v1c"].sum()), "crypto_sum": float(last["crypto"].sum())}
    return out


def run() -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.intake1.common import dsr
    from ai_trader.research.ledger import n_trials
    from ai_trader.research.metals import book as MB
    from ai_trader.research.metals import common as MC
    from ai_trader.research.volmon import sizing as Z

    W, V, meta, B, _ = MB.load_streams()
    idx = V.index
    ref = pd.read_parquet(D.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    base_cl = SP.clusters("v1")
    comp = MB.compose_book(V, W, base_cl)
    base = comp["v1c"]
    rc = float((base.reindex(ref.index) - ref["v1c"]).abs().max())
    if not rc < 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    st = streams()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "reconcile_base": rc, "streams": {}, "gates": {}}
    books = {"BASE": base}
    for name in ("S1", "S1_flush", "S1_squeeze", "S0"):
        if name not in st:
            continue
        s = st[name]
        g = MC.gate(s, range(2021, 2027), min_rows=180)
        mask = MC.gate_mask(idx, g)
        raw = MC.to_calendar(s, end=idx.max()).reindex(idx)
        v = B.vol_scale(raw.to_frame("x"), pd.Series("daily", index=["x"]))["x"]
        res["gates"][name] = {str(k): bool(x) for k, x in g.items()}
        res["streams"][name] = {"first": str(s.index.min().date()), "days": int(len(s)), "active_days": int((s != 0).sum()),
                                "IS_mean_R_day": float(s.loc[:CUT - pd.Timedelta(days=1)].mean()), "HO_mean_R_day": float(s.loc[CUT:].mean())}
        for tag, m in (("WF", mask), ("ST", pd.Series(1.0, index=idx))):
            V2, W2 = V.copy(), W.copy()
            V2["CL"], W2["CL"] = v * m, raw * m
            books[f"{name}|{tag}"] = MB.compose_book(V2, W2, {**base_cl, "CL": {"CL": 1.0}})["v1c"]
    segs = {"llm_in_sample": (IS0, CUT - pd.Timedelta(days=1)), "clean_holdout": (CUT, END)}
    pairs = [(k, "BASE") for k in books if k != "BASE"]
    cmp_ = MB.compare(books, pairs, segs)
    for sv in cmp_.values():
        for d in sv.values():
            if abs(d["diff"]["diff"]) < 1e-9:
                d["diff"].update(diff=0.0, p_le0=1.0, p_ge0=1.0, noise_zeroed=True)
    res["compare"] = {s: {p: {"alt_sharpe": d["alt"]["sharpe"], "base_sharpe": d["base"]["sharpe"], "diff": d["diff"]["diff"],
                              "p_le0": d["diff"]["p_le0"], "p_ge0": d["diff"]["p_ge0"], "ci90": d["diff"].get("ci90"), "corr": d["corr"],
                              "es5_diff": d["es5_diff"]["diff"]} for p, d in v.items()} for s, v in cmp_.items()}
    a, b = cmp_["llm_in_sample"]["S1|WF|BASE"]["diff"], cmp_["clean_holdout"]["S1|WF|BASE"]["diff"]
    res["verdict_B"] = Z.verdict_3a(a, b) | {"p_IS": a["p_le0"], "diff_IS": a["diff"], "diff_HO": b["diff"]}
    res["hedge"] = bad_weeks(comp, base, st)
    n_fam = n_trials("TREND_OVERLAY", "2026-12-27")
    s1 = st["S1"]
    s1 = s1.loc[s1.ne(0).idxmax():]
    res["dsr"] = {"N": n_fam + 24, "n_trend_overlay": n_fam, "full": dsr(s1, n_fam + 24, 365), "IS": dsr(s1.loc[:CUT - pd.Timedelta(days=1)], n_fam + 24, 365),
                  "program_N": dsr(s1, 13185 + 24, 365)}
    (OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"verdict_B": r["verdict_B"], "gates": r["gates"]}, indent=1, default=float))
