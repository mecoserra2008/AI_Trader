"""DESKAUD-2 test runs (after registration). Each refuses to start unless D-DESKAUD2-0 passed (RB-1).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name deskaud2_<id> -- \\
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskaud2.run <sect|fld|tier|decay>
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import common as C
from .d0 import require


def sect() -> dict:
    from . import sect as S

    P = S.load_panel()
    out = {"panel_symbols": len(P["symbols"])}
    for name, (lo, hi) in {"IS": S.IS, "HO": S.HO}.items():
        bl = S.blocks(P, lo, hi)
        out[name] = S.segment(bl)
        print(name, json.dumps(C.jsonable(out[name]["pooled"])), json.dumps(C.jsonable(out[name]["rule"])), flush=True)
    return out


def fld() -> dict:
    from . import fld as F

    lines = F.printed_lines()
    fr = F.frame(datetime.fromisoformat(lines[-1]["as_of"]) + timedelta(minutes=1))
    bars = F.btc_bars(datetime.fromisoformat(lines[-1]["as_of"]) + timedelta(hours=1))
    bars = bars.filter(pl.col("ts") < C.DATA_END)          # truth bars inside the registered read (data end 2026-12-29 00:00)
    live = F.load_field()
    out = {}
    frames = {}
    for name, (lo, hi) in {"IS": F.IS, "HO": F.HO}.items():
        df = F.run_origins(live, fr, bars, F.origins_4h(lo, hi), name)
        frames[name] = df
        out[name] = F.horizon_stats(df)
        print(name, {k: (round(v["bias"], 4), round(v["se"], 4), v["fires"]) for k, v in out[name].items()}, flush=True)
    out["verdicts"] = F.segment_verdicts(out["IS"], out["HO"])
    # arms (recorded, no verdict)
    ho = frames["HO"]
    out["arm_out_of_fit"] = F.horizon_stats(ho.filter(pl.col("T") >= F.OUT_OF_FIT))
    out["arm_in_fit_HO"] = F.horizon_stats(ho.filter(pl.col("T") < F.OUT_OF_FIT))
    cut = F.load_field(F.CUTOFF_FIELD)
    dfc = F.run_origins(cut, fr, bars, F.origins_4h(*F.HO), "HO_cutoff_field")
    out["arm_cutoff_field_HO"] = F.horizon_stats(dfc)
    # printed lines (hourly, every line; equal to the replay by D-DESKAUD2-0)
    rows = []
    for x in lines:
        f = x["field"]
        T = int(datetime.fromisoformat(x["last_bar_close"]).timestamp() * 1000)   # the card's bar close (catch-up lines included)
        y = F.truth(bars, T, f["close"])
        for h in F.HORIZONS:
            yy = y[f"{h}h"]
            for k in F.LEVELS:
                rows.append({"T": T, "h": h, "level": k, "p": f["horizons"][f"{h}h"]["p_touch"][k], "y": None if yy is None else yy[k],
                             "sigma_1h": None, "close": f["close"], "tag": "printed"})
    pr = pl.DataFrame(rows, schema=ho.schema)
    pr_stats = {}
    for h in F.HORIZONS:    # hourly lines: NW lag scaled to hourly origins (24 h windows overlap 24 lines)
        g = pr.filter((pl.col("h") == h) & pl.col("y").is_not_null()).with_columns((pl.col("y") - pl.col("p")).alias("e"))
        po = g.group_by("T").agg(pl.col("e").mean()).sort("T")
        st = C.nw_mean(po["e"].to_numpy(), max(6, 2 * h))
        pr_stats[f"{h}h"] = {"bias": st["mean"], "se": st["se"], "lines": st["n"], "mean_p": float(g["p"].mean()), "mean_y": float(g["y"].mean()),
                             "per_level_bias": {k: float(g.filter(pl.col("level") == k)["e"].mean()) for k in F.LEVELS}}
    out["arm_printed_lines"] = pr_stats
    C.guard(C.OUT / "fld_rows.parquet")
    pl.concat([frames["IS"], ho, dfc, pr]).write_parquet(C.OUT / "fld_rows.parquet")
    return out


def tier() -> dict:
    from . import tier as T

    syms = T.crypto_symbols()
    prev = T.prev_day_table()
    parts = []
    d = T.DAY0
    while d < T.END:
        r = T.day_rows(d, syms, prev)
        if r.height:
            parts.append(r)
        d += timedelta(days=1)
    df = T.population(T.classify(pl.concat(parts)))
    C.guard(C.OUT / "tier_rows.parquet")
    df.write_parquet(C.OUT / "tier_rows.parquet")
    out = {"A": T.part_summary(df.filter(pl.col("part") == "A")), "B": T.part_summary(df.filter(pl.col("part") == "B"))}
    # 3 s arm: COSTAUD's decision-candle spread (3 s TWA ending at t) in place of the minute spread
    tk = []
    for f in sorted((T.COSTAUD / "meas" / "full" / "taker").glob("*.parquet")):
        if f.stem in set(syms):
            tk.append(pl.read_parquet(f, columns=["symbol", "t", "spread_dec"]))
    tk = pl.concat(tk).with_columns(pl.col("t").cast(pl.Int64))
    j = df.join(tk, on=["symbol", "t"], how="inner").filter(pl.col("spread_dec").is_not_null() & pl.col("spread_dec").is_not_nan())
    j = T.classify(j.drop("tier_rt", "tier_now", "tier_med", "part", "day"), now_col="spread_dec")
    out["arm_3s"] = {p: T.part_summary(j.filter(pl.col("part") == p)) for p in ("A", "B")}
    out["arm_3s"]["coverage_of_rows"] = j.height / max(1, df.height)
    v = [out["A"]["flip"]["verdict"], out["B"]["flip"]["verdict"]]
    out["verdict"] = C.overall(*v)
    out["p_decisive"] = max(out["A"]["flip"]["p"], out["B"]["flip"]["p"])
    out["p_decisive_normal"] = max(out["A"]["flip"]["p_normal"], out["B"]["flip"]["p_normal"])
    return out


def decay() -> dict:
    from . import decay as D

    rows = [D.build(s) for s in D.symbols()]
    df = pl.concat([r for r in rows if r.height], how="vertical_relaxed")
    df = df.with_columns(pl.Series("seg", D.segment_of(df["t"].to_numpy()))).filter(pl.col("seg") != "")
    el = D.eligible(df)
    C.guard(C.OUT / "decay_rows.parquet")
    el.write_parquet(C.OUT / "decay_rows.parquet")
    out = {}
    for sg in ("IS", "HO"):
        g = el.filter(pl.col("seg") == sg)
        y, w, dropped = D.values(g)
        out[sg] = D.test(y, w)
        out[sg]["expected_nonpositive_dropped"] = dropped
        out[sg]["eligible"] = g.height
        out[sg]["symbols"] = int(g["symbol"].n_unique())
        for nm, sub in {"top": g.filter(pl.col("pct") >= 0.90), "bottom": g.filter(pl.col("pct") <= 0.10)}.items():
            yy, ww, _ = D.values(sub)
            out[sg][f"decile_{nm}"] = {"n": int(len(yy)), "median": float(np.median(yy)) if len(yy) else None,
                                      "ratio_median": float(math.exp(np.median(yy))) if len(yy) and np.isfinite(np.median(yy)) else None}
        for iv in (4.0, 8.0):
            yy, ww, _ = D.values(g.filter(pl.col("interval_h") == iv))
            out[sg][f"interval_{int(iv)}h"] = {"n": int(len(yy)), "median": float(np.median(yy)) if len(yy) else None}
        # descriptive: the last-print run-rate on the same origins (READAUD H-AUD-FREAD-24H's quantity) for scale
        s = np.sign(g["last"].to_numpy())
        imp = np.abs(g["last"].to_numpy()) * 24 / g["interval_h"].to_numpy()
        real = s * g["real24"].to_numpy()
        yl = np.where(real > 0, np.log(np.where(real > 0, real, 1) / imp), -np.inf)
        out[sg]["runrate_last_median_ratio"] = float(math.exp(np.median(yl))) if np.isfinite(np.median(yl)) else 0.0
        print(sg, json.dumps(C.jsonable({k: v for k, v in out[sg].items() if not isinstance(v, dict)})), flush=True)
    out["verdict"] = C.overall(out["IS"]["verdict"], out["HO"]["verdict"])
    return out


def main(argv: list[str] | None = None) -> None:
    a = (argv or sys.argv[1:]) or ["sect"]
    require()
    fn = {"sect": sect, "fld": fld, "tier": tier, "decay": decay}[a[0]]
    res = fn()
    res["run_at"] = datetime.now(C.UTC).isoformat()
    p = C.save(f"run_{a[0]}.json", res)
    print("saved", p)


if __name__ == "__main__":
    main()
