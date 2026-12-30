"""AUDIT3 tests (block AUDIT3 in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
every data/research/audit3/premise_<step>.json exists with all its checks passed (pins_recorded_in_later included).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.audit3.run [xsv4 tfstop]
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import polars as pl

from . import common as C
from . import stats as ST
from . import tfstop as TF
from . import xsv4 as XV

PREMISE = ("comparator", "comparator_tf", "counts", "sanity", "power", "pins")
MIN_TOKEN_WINDOWS = 50


def rb1() -> None:
    bad = []
    for p in PREMISE:
        if not C.exists(f"premise_{p}.json"):
            bad.append(f"{p}: missing")
            continue
        bad += [f"{p}.{k}" for k, v in C.load(f"premise_{p}.json").get("checks", {}).items() if not v]
    if bad:
        raise SystemExit(f"RB-1: premise checks not all passed: {bad}")


# ======================================================================================================= AUD-XSV4-Q90
def _seqs(df: pl.DataFrame, col: str) -> list[np.ndarray]:
    seqs = []
    for (_s,), g in df.sort("S").group_by("sym", maintain_order=True):
        S, y = g["S"].to_numpy(), g[col].to_numpy()
        cut = np.where(np.diff(S) != C.H1)[0] + 1
        seqs += [s.astype(np.int64) for s in np.split(y, cut) if len(s) >= 2]
    return seqs


def _arm(g: pl.DataFrame, col: str, nominal: float, seed: int, day: str = "day") -> dict:
    x = g.filter(pl.col(col).is_not_null())
    return ST.share_arm(x[col].to_numpy(), x[day].to_numpy(), nominal, seed=seed)


def _rule(g: pl.DataFrame, col: str, seed: int, day: str = "day") -> dict:
    x = g.filter(pl.col(col).is_not_null())
    return ST.xs_rule(x[col].to_numpy(), x[day].to_numpy(), seed=seed)


def xsv4() -> dict:
    rb1()
    lines = XV.first_lines()
    toks = XV.tokens_of(lines)
    cc = XV.cache_closes(toks, C.XS_A[0], C.XS_END)
    T = XV.panel(lines, cc)
    T = T.with_columns(pl.Series("part", XV.part_of(T["S"].to_numpy())))
    lk = XV.lake_closes(toks, C.XS_A[0], C.XS_END, as_of_ms=C.XS_END + C.H1)
    L = XV.realised(T.select("id", "sym", "S", "pinned", "vol1h_q90", "part", "day").filter(pl.col("sym").is_in(sorted(lk))), lk, suffix="_lake")
    L = L.with_columns(pl.when(pl.col("r1_lake").is_nan()).then(None).otherwise((pl.col("r1_lake") > pl.col("vol1h_q90")).cast(pl.Float64)).alias("y1_lake"))
    T.write_parquet(C.guard(C.OUT / "xs_token_lines.parquet"))
    out = {"parts": {}}
    for k, part in enumerate(("A", "B")):
        s0 = C.SEED + 100 * k
        g = T.filter(pl.col("part") == part)
        P = g.filter(pl.col("pinned"))
        r = {"primary_1h_q90": _rule(P, "y1", s0),
             "har_1h_q90": _rule(P, "h1", s0 + 1),
             "v4_1h_q50_exceed": _arm(P, "y1_q50", 0.5, s0 + 2),
             "v4_4h_q90": _rule(P, "y4", s0 + 3),
             "har_4h_q90": _rule(P, "h4", s0 + 4),
             "rel24_q10_q90_miss_origins": _arm(P.filter(pl.col("origin24")), "rel24_miss", 0.20, s0 + 5),
             "unpinned_lines_1h_q90": _arm(g.filter(~pl.col("pinned")), "y1", 0.10, s0 + 6),
             "all_lines_1h_q90": _arm(g, "y1", 0.10, s0 + 7),
             "lake_tokens_1h_q90": _arm(L.filter((pl.col("part") == part) & pl.col("pinned")), "y1_lake", 0.10, s0 + 8)}
        both = P.filter(pl.col("y1").is_not_null() & pl.col("h1").is_not_null())
        r["paired_v4_minus_har_1h"] = float((both["y1"] - both["h1"]).mean()) if both.height else None
        r["q90_ratio_v4_over_har_median"] = float((P["vol1h_q90"] / P["har1h_q90"]).median())
        r["christoffersen_1h"] = ST.christoffersen(_seqs(P.filter(pl.col("y1").is_not_null()), "y1"))
        pt = P.filter(pl.col("y1").is_not_null()).group_by("sym").agg(pl.len().alias("n"), pl.col("y1").mean().alias("e")).filter(pl.col("n") >= MIN_TOKEN_WINDOWS)
        r["per_token_1h"] = {s: {"n": int(n), "e": float(e)} for s, n, e in pt.sort("sym").iter_rows()}
        r["per_token_share_e_le_0.07"] = float((pt["e"] <= 0.07).mean()) if pt.height else None
        r["lines_pinned"] = int(P["id"].n_unique())
        out["parts"][part] = r
    del L, lk
    gc.collect()
    # the as-printed reading: the latest pinned line at H + 5 min against hour H's move, fresh vs stale (> 120 min)
    st = XV.stale_rows(lines, cc, C.XS_A[0], C.XS_END - C.H1 + 1)
    st = st.with_columns(pl.Series("part", XV.part_of(st["H"].to_numpy())))
    st.write_parquet(C.guard(C.OUT / "xs_printed_hours.parquet"))
    out["printed"] = {}
    for k, part in enumerate(("A", "B", "all")):
        g = st if part == "all" else st.filter(pl.col("part") == part)
        out["printed"][part] = {"fresh": _arm(g.filter(~pl.col("stale")), "y1", 0.10, C.SEED + 300 + 10 * k),
                                "stale": _arm(g.filter(pl.col("stale")), "y1", 0.10, C.SEED + 301 + 10 * k)}
    C.save("res_xsv4.json", out)
    return out


# ================================================================================================ MEC-TFSTOPSLIP-SESS
def _ratio(g: pl.DataFrame, seed: int, q: float = 0.9, off=TF.TF_OFF) -> dict:
    t = TF.perp_table(g, q=q, off=off)
    r = ST.ratio_rule(t["lr"].to_numpy(), seed=seed)
    r["per_perp"] = {s: {"n_cash": int(a), "n_off": int(b), "q_cash": float(x), "q_off": float(y), "ratio": float(np.exp(z))}
                     for s, a, x, b, y, z in t.select("symbol", "n", "Q", "n_off", "Q_off", "lr").iter_rows()}
    return r


def tfstop() -> dict:
    rb1()
    S = TF.stop_rows()
    out = {"parts": {}}
    for k, part in enumerate(("A", "B", "all")):
        s0 = C.SEED + 1000 + 100 * k
        g = S if part == "all" else S.filter(pl.col("part") == part)
        r = {"primary_p90": _ratio(g, s0), "p99": _ratio(g, s0 + 1, q=0.99), "closed_only_off": _ratio(g, s0 + 2, off=TF.TF_CLOSED),
             "stock_etf": _ratio(g.filter(pl.col("stype").is_in(["stock", "ETF"])), s0 + 3),
             "commodity_forex": _ratio(g.filter(pl.col("stype").is_in(["commodity", "forex"])), s0 + 4),
             "dedup_trigger": _ratio(TF.dedup(g), s0 + 5)}
        db = TF.day_boot_median(g, reps=1000, seed=s0 + 6)
        db = db[np.isfinite(db)]
        r["day_block_bootstrap"] = {"draws": int(len(db)), "lb95": float(np.exp(np.quantile(db, 0.05))) if len(db) else None,
                                    "ub95": float(np.exp(np.quantile(db, 0.95))) if len(db) else None}
        co = g.with_columns(TF.cash_off(pl.col("sess4")).alias("co"))
        r["pooled"] = {s: {"n": int(x.height), "p90": float(x["slip"].quantile(0.9)), "p99": float(x["slip"].quantile(0.99))}
                       for s in ("cash", "off") for x in [co.filter(pl.col("co") == s)] if x.height}
        out["parts"][part] = r
        gc.collect()
    C.save("res_tfstop.json", out)
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["xsv4", "tfstop"]):
        r = {"xsv4": xsv4, "tfstop": tfstop}[step]()
        C.log(step, "done")
