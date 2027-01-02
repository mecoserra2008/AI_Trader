"""LATERBK premise D-LATERBK-P (descriptive): RB-1 reproductions, feeds and IP-1 powers for the nine D-BOOKCAND-CENSUS rows.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name laterbk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.laterbk.premise {bookx|voltf|cotx|carryx|fix|assemble}

bookx   the frozen-book streams of rows 1-4 and the seven XVB streams rebuilt from the parents' persisted outputs through
        bookx.streams' frozen loaders (in memory; build_xvb with its OUT redirected here), compared with BOOKX's stored
        streams and screen.json (IS Sharpe, IS NW t), plus each stream's 2027 H1 power at the 3a bar (181 days, lag 10, p < 0.15).
voltf   the VOLTF grid re-run by compare_build.build_voltf (frozen) from the persisted 4 h bars into data/research/laterbk/
        (CACHE redirected), compared byte for byte with the stored grid and with BOOKX's stream.
cotx    COTX CHANGE-fade-h5 energy trades rebuilt from the persisted panel by cotx_books' frozen definition and trades_R,
        compared with the stored trades file and BOOKX's stream.
carryx  H-CARRYX-1's primary book (W, q 0.20, W 7) re-run by carryx.xs' frozen functions on the cached W panel; IS / HO
        funding-minus-cost statistics compared with the stored result rows; power at NW lag 7, p < 0.05.
fix     H-FIX-4's registered gate (H-FIX-1 IS median y > ln 2 with >= 100 events) recomputed from the stored events.
Nothing is downloaded; no lake write; outputs data/research/laterbk/.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd

from . import common as C

R = C.ROOT / "data" / "research"
ROWS_1 = ["COTX|CHANGE-fade-h5|cls|energy", "VOLTF|ew4h|pooled", "TRB|erc|4h", "TRB|hrp|4h", "RVX|book_W", "RVX|book_trx",
          "FUNDX|lo_net", "FUNDX|iv_net", "CARRY|grid1_P_AR1_half", "CARRY|grid1_P_HAR_half", "CARRY|grid1_P_AR1_zero",
          "OPTX|P4_ETH_1d", "OPTX|P4_ETH_4h", "OPTX|P4_BTC_1d", "OPTX|P4_BTC_4h", "OPTX|T4_ETH_1d", "OPTX|T4_BTC_1d",
          "OPTX|T4_BTC_4h", "OPTX|T4_ETH_4h"]
XVB = ["XVB|N1|default", "XVB|N1|core_x0.5_seod", "XVB|N1|zab", "XVB|Q1|core_x0.5_seod", "XVB|Q1|zab", "XVB|S1|default", "XVB|S1|zab"]
WIN_DAYS = 181                                  # 2027-01-01 .. 2027-06-30, calendar grid (BOOKX streams are daily, zero-filled)


def _wide(p) -> pd.DataFrame:
    d = pd.read_parquet(p)
    return d.pivot(index="date", columns="sid", values="r").sort_index()


def _screen_stats(x: pd.Series) -> dict:
    from ai_trader.research.bookx import book as B

    a = x.loc[:B.CUT - pd.Timedelta(days=1)].dropna()
    t = B.nw_t(a.to_numpy()) if (a != 0).sum() >= 20 else float("nan")
    return {"is_sharpe": B.sharpe(a.to_numpy()), "is_t": t, "is_p": B.p_one(t, len(a)), "is_days": int(len(a))}


def bookx() -> dict:
    from ai_trader.research.bookx import streams as ST

    fz = json.loads((R / "bookx" / "forward" / "frozen_book.json").read_text(encoding="utf-8"))
    missing = [s for s in ROWS_1 if s not in fz["weights"]]
    prod = json.loads((R / "bookx" / "forward" / "producible.json").read_text(encoding="utf-8"))
    scr = json.loads((R / "bookx" / "res" / "screen.json").read_text(encoding="utf-8"))["cells"]
    stored = _wide(R / "bookx" / "streams.parquet")
    stored_x = _wide(R / "bookx" / "streams_xvb.parquet")
    ST._META.clear(); ST._SER.clear(); ST._FILES.clear()
    errs = {}
    for fn in (ST.trb, ST.rvx, ST.optx, ST.carry, ST.fundx, ST.cotx, ST.specs):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            errs[fn.__name__] = repr(e)[-300:]
    rebuilt = dict(ST._SER)
    old_out = ST.OUT
    ST.OUT = C.guard(C.OUT / "bookx_xvb" / "x").parent           # build_xvb writes its two files here, not into BOOKX
    try:
        ST.build_xvb()
        rebuilt.update(ST._SER)
    except Exception as e:  # noqa: BLE001
        errs["build_xvb"] = repr(e)[-300:]
    finally:
        ST.OUT = old_out
    rows = {}
    for sid in ROWS_1 + XVB:
        st = (stored_x if sid.startswith("XVB") else stored).get(sid)
        rb = rebuilt.get(sid)
        row = {"in_frozen_book": sid in fz["weights"], "weight": fz["weights"].get(sid),
               "producible": bool(prod.get("streams", {}).get(sid, {}).get("producible", False)) if isinstance(prod.get("streams"), dict) else sid in prod.get("producible", [])}
        if rb is None or st is None:
            row["rb1"] = {"ok": False, "why": "stream not rebuilt" if rb is None else "no stored stream"}
            rows[sid] = row
            continue
        st = st.dropna()
        j = pd.concat([st.rename("s"), rb.rename("r")], axis=1)
        diff = float((j.s.fillna(0) - j.r.fillna(0)).abs().max())
        mine = _screen_stats(rb)
        ref = scr.get(sid, {})
        d_sr = abs(mine["is_sharpe"] - float(ref.get("is_sharpe", np.nan)))
        d_t = abs(mine["is_t"] - float(ref.get("is_t", np.nan)))
        row["rb1"] = {"ok": bool(diff == 0.0 and d_sr < 5e-7 and d_t < 5e-7), "max_abs_stream_diff": diff, "stored_is_sharpe": ref.get("is_sharpe"),
                      "rebuilt_is_sharpe": mine["is_sharpe"], "stored_is_t": ref.get("is_t"), "rebuilt_is_t": mine["is_t"],
                      "is_p": mine["is_p"], "cell": ref.get("cell"), "span": [str(rb.index[0].date()), str(rb.index[-1].date())]}
        a = rb.loc[:pd.Timestamp("2026-06-30")].dropna().to_numpy()
        row["power"] = C.power(a, WIN_DAYS, lag=10, alpha=0.15, reps=1000)
        rows[sid] = row
    out = {"missing_from_frozen_book": missing, "loader_errors": errs, "rows": rows,
           "n_rb1_ok": int(sum(bool(r.get("rb1", {}).get("ok")) for r in rows.values()))}
    C.save("bookx.json", out)
    print(json.dumps({k: (v.get("rb1", {}).get("ok"), v.get("rb1", {}).get("max_abs_stream_diff"), (v.get("power") or {}).get("power_raw"))
                      for k, v in rows.items()}, indent=1), flush=True)
    print("errors", errs, flush=True)
    return out


def _sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def voltf() -> dict:
    from ai_trader.research import compare_build as CB

    ref_stem = CB.CACHE / "voltf_grid_L_4h_exit"
    ref = {"bin": _sha(ref_stem.with_suffix(".bin")), "json": json.loads(ref_stem.with_suffix(".json").read_text(encoding="utf-8"))}
    ref_r = CB.load_voltf()["r"]
    old = CB.CACHE
    CB.CACHE = C.guard(C.OUT / "voltf_cache" / "x").parent
    try:
        CB.build_voltf()
        new_stem = CB.CACHE / "voltf_grid_L_4h_exit"
        mine_r = CB.load_voltf()["r"]
        new = {"bin": _sha(new_stem.with_suffix(".bin")), "json": json.loads(new_stem.with_suffix(".json").read_text(encoding="utf-8"))}
    finally:
        CB.CACHE = old
    j = pd.concat([ref_r.rename("a"), mine_r.rename("b")], axis=1).dropna()
    diff = float((j.a - j.b).abs().max())
    st = _screen_stats(mine_r.dropna())
    out = {"stored_bin_sha256": ref["bin"], "rebuilt_bin_sha256": new["bin"], "bin_equal": ref["bin"] == new["bin"],
           "hdr_equal": {k: ref["json"].get(k) == new["json"].get(k) for k in ("n_groups", "n_cfg", "n_modes", "n_days", "n_stats", "day0_ms")},
           "max_abs_stream_diff": diff, "rebuilt_screen": st, "n_rules": int(new["json"].get("n_cfg", 0))}
    out["ok"] = bool(out["bin_equal"] or diff == 0.0)
    C.save("voltf.json", out)
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


def cotx_trades(p: pd.DataFrame) -> pd.DataFrame:
    """CHANGE-fade-h5 exactly as cotx_books.run_books defines it (|D1| > 1.5, side -sign(D1), crypto excluded), costed by trades_R."""
    from ai_trader.research import cotx_books as CX

    pp = p[p.cls != "crypto"]
    d = pp.dropna(subset=["L", "sigma_e", "price_e"])
    t = d[d.D1.abs() > 1.5].assign(side=lambda x: -np.sign(x.D1))
    return CX.trades_R(t, 5)


def cotx_stream(t: pd.DataFrame, as_of: pd.Timestamp, cls: str = "energy") -> pd.Series:
    """bookx.streams.cotx's class stream: R summed at exit = entry + 5 business days, exits after as_of dropped."""
    t = t.copy()
    t["entry"] = pd.to_datetime(t["entry"])
    t["exit"] = t["entry"] + pd.offsets.BDay(5)
    t = t[(t["exit"] <= as_of) & (t["cls"] == cls)]
    s = t.groupby("exit")["R"].sum()
    s.index = pd.to_datetime(s.index).normalize()
    s = s.groupby(level=0).sum().sort_index()
    return s.reindex(pd.date_range(s.index[0], s.index[-1], freq="D")).fillna(0.0)


def cotx() -> dict:
    from ai_trader.research import cotx_books as CX

    p = pd.read_parquet(R / "cotx" / "panel.parquet")
    t = cotx_trades(p)
    ref = pd.read_csv(C.ROOT / "research" / "reports" / "cotx_2026-12-22" / "trades_CHANGE-fade-h5.csv", parse_dates=["entry"])
    cols = ["ticker", "cls", "entry", "side", "R"]
    a = t[cols].copy()
    a["entry"] = pd.to_datetime(a["entry"])
    a = a.sort_values(["entry", "ticker", "side", "R"], na_position="last").reset_index(drop=True)
    b = ref[cols].sort_values(["entry", "ticker", "side", "R"], na_position="last").reset_index(drop=True)
    same_n = len(a) == len(b)
    same_nan = same_n and bool((a.R.isna().to_numpy() == b.R.isna().to_numpy()).all())
    rdiff = float(np.nanmax(np.abs(a.R.to_numpy() - b.R.to_numpy()))) if same_nan else None
    s = cotx_stream(t, pd.Timestamp("2026-12-22"))
    stored = _wide(R / "bookx" / "streams.parquet")["COTX|CHANGE-fade-h5|cls|energy"].dropna()
    j = pd.concat([stored.rename("s"), s.rename("r")], axis=1).fillna(0.0)
    sdiff = float((j.s - j.r).abs().max())
    e = t[t.cls == "energy"].copy()
    e["entry"] = pd.to_datetime(e["entry"])
    per_half = e[(e.entry >= "2009-01-01") & (e.entry < "2026-07-01")].groupby(e.entry.dt.year).size()
    out = {"n_trades": int(len(a)), "n_ref": int(len(b)), "same_n": same_n, "max_abs_R_diff": rdiff, "max_abs_stream_diff": sdiff,
           "energy_trades_per_year_median": float(per_half.median()) if len(per_half) else None,
           "energy_tickers": sorted(e.ticker.unique().tolist()), "screen": _screen_stats(s), "cost_model": "cotx_books.cost_frac (frozen)",
           "h": 5, "book0": str(getattr(CX, "BOOK0", ""))}
    out["ok"] = bool(same_n and rdiff is not None and rdiff < 1e-12 and sdiff < 1e-12)
    C.save("cotx.json", out)
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


def carryx() -> dict:
    from ai_trader.research.carryx import xs as X

    dl = X.panel("W")
    M30 = X.med30(dl.turn)
    Bt = X.betas(dl)
    q, w = X.PRIMARY
    S = X.signal(dl, w)
    E = X.eligibility(dl, S, "W", M30)
    b = X.run_book(dl, S, E, Bt, M30, q)
    sm = X.summarize(b, "W", ("IS", "HO"))
    rows = {}
    for line in open(C.ROOT / "research" / "hypotheses_results.jsonl", encoding="utf-8"):
        if '"H-CARRYX-1"' in line:
            r = json.loads(line)
            if r["id"] == "H-CARRYX-1":
                rows[r["segment"]] = r["metrics"]
    chk = {}
    for sg, key in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        mine = sm[sg]["funding_minus_cost"]
        ref = rows.get(key, {})
        chk[sg] = {"stored_sharpe": ref.get("sharpe"), "rebuilt_sharpe": mine.get("sharpe"), "stored_nw_t": ref.get("nw_t"),
                   "rebuilt_nw_t": mine.get("nw_t"), "days": mine.get("days"),
                   "abs_diff_sharpe": abs(float(mine.get("sharpe")) - float(ref.get("sharpe", np.nan)))}
    m = X.seg_masks(b.days, "W")
    x_is = (b.funding - b.cost)[m["IS"]]
    pw = C.power(x_is, WIN_DAYS, lag=X.NW_LAG, alpha=0.05, reps=1000)
    fc = b.funding - b.cost
    out = {"checks": chk, "ok": bool(all(v["abs_diff_sharpe"] < 1e-9 for v in chk.values())), "power": pw,
           "is_mean_daily": float(x_is.mean()), "ho_mean_daily": float(fc[m["HO"]].mean()),
           "is_share_days_negative": float((x_is < 0).mean()), "panel_last_day": X.LAST_DAY["W"].isoformat(),
           "names": int(len(dl.syms))}
    C.save("carryx.json", out)
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


def fix() -> dict:
    import polars as pl

    from ai_trader.research.fix import common as FC

    st = json.loads((R / "fix" / "study.json").read_text(encoding="utf-8"))
    ev = pl.read_parquet(R / "fix" / "events.parquet")
    g = st.get("H-FIX-4", {}).get("gate", {})
    out = {"stored_gate": g, "stored_gate_open": st.get("H-FIX-4", {}).get("gate_open"), "events_columns": ev.columns[:40],
           "events_rows": ev.height, "h_fix1_is": {k: v for k, v in st.get("H-FIX-1", {}).get("IS", {}).items() if not isinstance(v, (list, dict))},
           "ln2": math.log(2.0), "h_fix4_ran": "gate_open" in st.get("H-FIX-4", {}) and bool(st["H-FIX-4"].get("gate_open")),
           "segment_fn": "fix.common.segment", "n_stand": getattr(FC, "N_STAND", None)}
    out["ok"] = bool(g.get("is_events") == 210 and abs(float(g.get("is_median_y", 0)) - 0.338263653926786) < 1e-12)
    C.save("fix.json", out)
    print(json.dumps(out, indent=1, default=str), flush=True)
    return out


if __name__ == "__main__":
    fn = {"bookx": bookx, "voltf": voltf, "cotx": cotx, "carryx": carryx, "fix": fix}.get(sys.argv[1], lambda: None)
    fn()


FEEDS = {
    "R1": ("OPTX P4 / T4: Deribit option chains and fits (refresh = user; optx_forward marks only H-OPTX-1); TRB / RVX books: bn1h "
           "refresh (user); FUNDX portfolio: no walk-forward producer (fundx_feed snapshots from 2026-12-31 only); three CARRY grid "
           "cells: the CARRY-F runner logs only grid1_P_HAR_zero", "no producer / not refreshing"),
    "R2": ("N1 / S1: BlackBull m1 cache (cTrader FIX quote; last file 2026-12-20, data to 2025-09 / 10; no recorder); Q1: QQQ 1h "
           "yfinance ext file (re-downloadable, 730-day window; refresh = user)", "not refreshing"),
    "R3": ("lake flow_3s (Bybit linear, the order-flow collector; refreshing) -> voltf_data 5 m / 4 h frames -> atx-voltf grid",
           "refreshing (passive)"),
    "R4": ("CFTC COT weekly reports + yfinance energy futures (BZ=F, CL=F, NG=F) rebuilt by cotx_data (refresh = user)",
           "data-failed unless refreshed (user)"),
    "R5": ("N1 NAS100 m1 (the same BlackBull / dcxt source as XVB N1; data end 2025-09-26; no recorder)", "not refreshing"),
    "R6": ("ALTWK raw: Bybit 15 m klines + funding for every USDT perp incl. delisted (altwk/raw; last file 2026-12-18; refresh "
           "= user)", "data-failed unless refreshed (user)"),
    "R7": ("trendsr.forward cache (refreshing) + CFTC COT (refresh = user); the capped engine (futtail.stage1.Ctx) is bound to the "
           "frozen TRENDSR panel", "no forward construction"),
    "R8": ("data/research/deribit_ticks (irreplaceable, read-only; refresh = user download) + OPTX surface fits (gap 7); the "
           "optms f6 recorder keeps only 7d-ATM quotes", "not refreshing"),
    "R9": ("altwk/raw/funding + casclong/by1h (refresh = user), gated by H-FIX-1's median y > ln 2", "data-failed unless refreshed (user)"),
}


def assemble() -> dict:
    bx, vo, cx, ca, fx = (C.load(f) for f in ("bookx.json", "voltf.json", "cotx.json", "carryx.json", "fix.json"))
    for sid, r in bx["rows"].items():
        rb = r["rb1"]
        rb["ok"] = bool(rb.get("max_abs_stream_diff") == 0.0 and abs(rb["rebuilt_is_sharpe"] - rb["stored_is_sharpe"]) < 5e-7
                        and abs(rb["rebuilt_is_t"] - rb["stored_is_t"]) < 5e-7)
    stored = _wide(R / "bookx" / "streams.parquet")
    full = {}
    for sid in ("VOLTF|ew4h|pooled", "COTX|CHANGE-fade-h5|cls|energy"):
        a = stored[sid].dropna().loc[:pd.Timestamp("2026-06-30")].to_numpy()
        full[sid] = {"H1": bx["rows"][sid]["power"], "FY": C.power(a, 365, lag=10, alpha=0.15, reps=1000)}
    checks = {
        "R1_streams_rb1_from_persisted": all(bx["rows"][s]["rb1"]["ok"] for s in ROWS_1),
        "R2_xvb_streams_rb1_from_persisted": all(bx["rows"][s]["rb1"]["ok"] for s in XVB),
        "R3_voltf_grid_bytes_equal": bool(vo["bin_equal"]),
        "R3_voltf_stream_equal": vo["max_abs_stream_diff"] == 0.0,
        "R4_cotx_trades_equal": bool(cx["same_n"] and cx["max_abs_R_diff"] is not None and cx["max_abs_R_diff"] < 1e-12),
        "R4_cotx_stream_equal": cx["max_abs_stream_diff"] == 0.0,
        "R6_carryx_is_ho_equal": bool(ca["ok"]),
        "R9_fix_gate_equal": bool(fx["ok"]),
    }
    out = {"version": "laterbk.v1", "checks": checks, "all_pass": all(checks.values()), "feeds": FEEDS, "power_windows": full,
           "carryx_power": ca["power"], "cotx_energy_trades_per_year": cx["energy_trades_per_year_median"]}
    C.save("premise.json", out)
    C.save("bookx.json", bx)
    print(json.dumps({"checks": checks, "power": {k: {w: (v[w]["power_raw"], v[w]["power_haircut"], v[w]["false_pass"]) for w in v}
                                                   for k, v in full.items()}}, indent=1), flush=True)
    return out


if __name__ == "__main__" and sys.argv[1] == "assemble":
    assemble()
