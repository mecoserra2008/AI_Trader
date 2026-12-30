"""D-OPTFIT-SRC (DCHK20 exact check, descriptive): where OPTREL's BTC smile fits after 2026-11-13 come from, and whether
2026-12-04 (MEC-IEV-NFP's holdout NFP day) is a fit artefact.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk20.optfit
      -> data/research/dchk20/d_optfit_src.json

Source of a row's D+1 smile (fit_day, fit_hh) under O6F's estimator (optw3.common.Ctx3 + o6fomc.build.fix_ext):
  - fit_day <= 2026-11-13 (optw2.surface.BTC_HOURLY_END): OPTW2 panel fitted on the option history's hourly rows;
  - 2026-11-14 .. 2026-12-04 (optw2.surface.LAST): OPTW2 panel fitted on the OPX every-print files opx/raw/opt/<day>.parquet;
  - after 2026-12-04: SVIX's tick-built ext smiles (svix.signals.build_extension on deribit_ticks).
Every label is checked against the panels themselves (the (day, hh, expiry) key must exist in the panel named). Trade counts
come from the derived snapshot rows (OPTW2 rows_<month>.parquet / svix ext_BTC_rows.parquet) and, for days with both, the raw
hour-07 prints of the OPX file and the deribit_ticks file side by side. The option history is not opened.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

R = C.ROOT / "data" / "research"
HIST_END = date(2026, 11, 13)
OPTW2_LAST = date(2026, 12, 4)
OPX = R / "opx" / "raw" / "opt"
TICKS = R / "deribit_ticks" / "btc"
H_MS = 3_600_000


def _src(fd: date) -> str:
    if fd <= HIST_END:
        return "optw2_panel<-options_history"
    if fd <= OPTW2_LAST:
        return "optw2_panel<-opx_raw"
    return "svix_ext<-deribit_ticks"


def _raw_h7(path, d: date, e1: date, kind: str) -> dict | None:
    """Hour-07 non-block, non-combo prints of a raw day file; all expiries and expiry D+1 only."""
    if not path.exists():
        return None
    x = pl.read_parquet(path)
    cols = x.columns
    ts = "ts"
    a = int(datetime(d.year, d.month, d.day, 7, tzinfo=UTC).timestamp() * 1000)
    out = {"file": str(path.relative_to(C.ROOT)).replace("\\", "/"), "sha256": C.sha256_file(path), "rows": x.height,
           "ts_min": None, "ts_max": None, "done_marker": (path.with_suffix(".done")).exists() if kind == "opx" else None}
    if x.height:
        out["ts_min"] = datetime.fromtimestamp(int(x[ts].min()) / 1000, UTC).isoformat()
        out["ts_max"] = datetime.fromtimestamp(int(x[ts].max()) / 1000, UTC).isoformat()
    f = x
    for c in ("block", "combo"):
        if c in cols:
            f = f.filter(~pl.col(c))
    h = f.filter((pl.col(ts) >= a) & (pl.col(ts) < a + H_MS))
    out["h07_prints"] = h.height
    if "exp_ms" in cols:
        em = int(datetime(e1.year, e1.month, e1.day, 8, tzinfo=UTC).timestamp() * 1000)
        g = h.filter(pl.col("exp_ms") == em)
        out["h07_prints_e1"] = g.height
        out["h07_instruments_e1"] = g["instrument"].n_unique() if g.height else 0
    return out


def run() -> dict:
    from ai_trader.research.optrel import common as OC

    rows_path = OC.OUT / f"days_{OC.COIN}.parquet"
    days = pl.read_parquet(rows_path)
    o6 = pl.read_parquet(OC.O6F_DAYS)
    sm2 = pl.read_parquet(str(R / "optw2" / "surface" / "BTC" / "smiles_*.parquet")).select("day", "hh", "expiry", "kind", "rmse", "n_strikes")
    ext = pl.read_parquet(R / "svix" / "ext_BTC_smiles.parquet").select("day", "hh", "expiry", "kind", "rmse", "n_strikes")
    k2 = {(r[0], int(r[1]), r[2]): (r[3], r[4], r[5]) for r in sm2.iter_rows()}
    ke = {(r[0], int(r[1]), r[2]): (r[3], r[4], r[5]) for r in ext.iter_rows()}
    rw2 = pl.read_parquet(str(R / "optw2" / "surface" / "BTC" / "rows_*.parquet"), columns=["day", "hh", "expiry", "n", "usable"])
    rwe = pl.read_parquet(R / "svix" / "ext_BTC_rows.parquet", columns=["day", "hh", "expiry", "n"])
    t2 = {(r[0], int(r[1]), r[2]): (r[3], r[4]) for r in rw2.filter(pl.col("usable")).group_by("day", "hh", "expiry").agg(pl.col("n").sum(), pl.len()).iter_rows()}
    te = {(r[0], int(r[1]), r[2]): (r[3], r[4]) for r in rwe.group_by("day", "hh", "expiry").agg(pl.col("n").sum(), pl.len()).iter_rows()}

    def trace(D: date, r: dict) -> dict:
        e1 = D + timedelta(days=1)
        fd, fh = r.get("fit_day"), r.get("fit_hh")
        out = {"day": str(D), "ok": r.get("ok"), "w1": r.get("w1"), "sig1": r.get("sig1"), "n_strikes": r.get("n_strikes"),
               "rmse": r.get("rmse"), "fit_day": str(fd) if fd else None, "fit_hh": fh}
        if fd is None:
            out["source"] = "no D+1 fit"
            return out
        key = (fd, int(fh), e1)
        lab = _src(fd)
        out["source"] = lab
        out["in_optw2"] = key in k2
        out["in_ext"] = key in ke
        out["source_confirmed"] = (key in k2) if lab.startswith("optw2") else (key in ke)
        fit = k2.get(key) if key in k2 else ke.get(key)
        if fit:
            out["fit_kind"], out["fit_rmse_panel"], out["fit_n_strikes_panel"] = fit
        tr = t2.get(key) if key in k2 else te.get(key)
        if tr:
            out["snap_trades_e1"], out["snap_rows_e1"] = int(tr[0]), int(tr[1])
        return out

    # O6F vs OPTREL rows: identical after 11-13?
    post = days.filter(pl.col("day") > HIST_END).sort("day")
    o6p = o6.filter(pl.col("day") > HIST_END).sort("day")
    j = post.select("day", "w1", "fit_day").join(o6p.select("day", pl.col("w1").alias("w1_o6"), pl.col("fit_day").alias("fd_o6")), on="day", how="full", coalesce=True)
    same = j.filter((pl.col("w1") - pl.col("w1_o6")).abs() < 1e-12).height
    o6f_cmp = {"optrel_rows_post": post.height, "o6f_rows_post": o6p.height, "o6f_last_day": str(o6["day"].max()),
               "equal_w1": same, "only_optrel": j.filter(pl.col("w1_o6").is_null() & pl.col("w1").is_not_null()).height}

    rows_all = {r["day"]: r for r in days.iter_rows(named=True)}
    traced = [trace(r["day"], r) for r in post.iter_rows(named=True)]
    by_src: dict = {}
    for t in traced:
        by_src[t["source"]] = by_src.get(t["source"], 0) + 1

    # OPTREL events and matched days, HO rows and their sources
    okr = OC.ok_rows(rows_path)
    cal = OC.calendar()
    ho: dict = {}
    for hid, kind in OC.KINDS.items():
        ev = OC.events(kind, okr, cal)["events"]
        lst = []
        for e in ev:
            if e["seg"] != "HO":
                continue
            ds = [e["event"], *e["matched"]]
            lst.append({"event": str(e["event"]), "lev": e["lev"], "matched": [str(m) for m in e["matched"]],
                        "sources": {str(d): (_src(rows_all[d]["fit_day"]) if rows_all[d].get("fit_day") else "none") for d in ds}})
        ho[hid] = lst

    # 2026-12-04 against its matched days and the other HO days
    D = date(2026, 12, 4)
    nfp_ev = [x for x in ho["MEC-IEV-NFP"] if x["event"] == str(D)]
    focus = {"in_nfp_ho": bool(nfp_ev)}
    if nfp_ev:
        md = [date.fromisoformat(m) for m in nfp_ev[0]["matched"]]
        focus["row"] = trace(D, rows_all[D])
        focus["matched"] = [trace(m, rows_all[m]) for m in md]
        focus["lev"] = nfp_ev[0]["lev"]
    ho_days = sorted({date.fromisoformat(d) for v in ho.values() for x in v for d in x["sources"]})
    ho_tr = [trace(d, rows_all[d]) for d in ho_days]

    def rng(lst, k):
        v = [x.get(k) for x in lst if x.get(k) is not None and np.isfinite(x.get(k))]
        return [float(min(v)), float(max(v)), float(np.median(v)), len(v)] if v else None

    hist_built = [t for t in ho_tr if t.get("source") == "optw2_panel<-options_history" and t["day"] != str(D)]
    other = [t for t in ho_tr if t["day"] != str(D)]
    comp = {}
    for k in ("n_strikes", "rmse", "snap_trades_e1", "snap_rows_e1", "sig1"):
        comp[k] = {"dec04": (focus.get("row") or {}).get(k), "matched": rng(focus.get("matched", []), k),
                   "ho_hist_built": rng(hist_built, k), "ho_all_other": rng(other, k)}
        lo_hi = [r for r in (comp[k]["matched"], comp[k]["ho_hist_built"]) if r]
        v = comp[k]["dec04"]
        comp[k]["outside_both"] = bool(v is not None and lo_hi and all(not (r[0] <= v <= r[1]) for r in lo_hi))
    focus["compare"] = comp
    focus["artefact_candidate"] = any(comp[k]["outside_both"] for k in ("n_strikes", "rmse", "snap_trades_e1"))

    # raw hour-07 prints for every post-11-13 HO day: OPX file and deribit_ticks side by side
    raw = {}
    for d in [x for x in ho_days if x > HIST_END] + ([D] if D not in ho_days else []):
        raw[str(d)] = {"opx": _raw_h7(OPX / f"{d:%Y-%m-%d}.parquet", d, d + timedelta(days=1), "opx"),
                       "ticks": _raw_h7(TICKS / f"{d:%Y-%m-%d}.parquet", d, d + timedelta(days=1), "ticks"),
                       "deribit_rec": (R / "deribit_rec" / "trades" / f"{d:%Y-%m-%d}").exists()}
    rec_days = sorted(p.name for p in (R / "deribit_rec" / "trades").iterdir() if p.is_dir())
    inputs = {}
    for p in [R / "svix" / "ext_BTC_smiles.parquet", R / "svix" / "ext_BTC_rows.parquet", rows_path, OC.O6F_DAYS,
              R / "optw2" / "surface" / "BTC" / "smiles_2026-11.parquet", R / "optw2" / "surface" / "BTC" / "smiles_2026-12.parquet",
              R / "optw2" / "surface" / "BTC" / "rows_2026-11.parquet", R / "optw2" / "surface" / "BTC" / "rows_2026-12.parquet"]:
        inputs[str(p.relative_to(C.ROOT)).replace("\\", "/")] = C.sha256_file(p)
    opx_days = sorted(p.stem for p in OPX.glob("*.parquet"))
    opx_post = [d for d in opx_days if d > str(HIST_END)]
    res = {"post_rows": len(traced), "by_source": by_src, "unconfirmed": [t for t in traced if t.get("source_confirmed") is False],
           "traced": traced, "o6f_vs_optrel": o6f_cmp, "ho_events": ho, "ho_days": [str(d) for d in ho_days], "ho_traced": ho_tr,
           "dec04": focus, "raw_h07": raw, "deribit_rec_first_day": rec_days[0] if rec_days else None, "inputs_sha256": inputs,
           "opx_post_days": {"n": len(opx_post), "first": opx_post[0] if opx_post else None, "last": opx_post[-1] if opx_post else None,
                             "without_done": [d for d in opx_post if not (OPX / f"{d}.done").exists()]}}
    C.save("d_optfit_src.json", res)
    C.log("post rows", len(traced), by_src, "dec04 artefact candidate", focus.get("artefact_candidate"))
    return res




def arms() -> dict:
    """Cross-checks on 2026-12-04 (no estimator change): realised companion rv1 (perp 08:00 -> 08:00, from the optrel rows),
    the SVIX ext fit of the same snapshot evaluated at k = 0, and the snapshot's model-free near-ATM mark IVs (|ln K/F| <= 0.03,
    expiry D+1, OPTW2 rows and SVIX ext rows) for 12-04 and its matched days. Appended to d_optfit_src.json."""
    from ai_trader.research.optw2 import surface as SF
    from ai_trader.research.optrel import common as OC

    res = C.load("d_optfit_src.json")
    days = {r["day"]: r for r in pl.read_parquet(OC.OUT / f"days_{OC.COIN}.parquet").iter_rows(named=True)}
    D = date(2026, 12, 4)
    md = [date.fromisoformat(x["day"]) for x in res["dec04"]["matched"]]
    ext = pl.read_parquet(R / "svix" / "ext_BTC_smiles.parquet")
    rw2 = pl.read_parquet(str(R / "optw2" / "surface" / "BTC" / "rows_*.parquet"), columns=["day", "hh", "expiry", "strike", "F", "iv_mark", "n", "usable"])
    rwe = pl.read_parquet(R / "svix" / "ext_BTC_rows.parquet", columns=["day", "hh", "expiry", "strike", "F", "iv_mark", "n"])
    out = {}
    for d in [D, *md]:
        e1 = d + timedelta(days=1)
        r = days[d]
        o = {"sig1_used": r.get("sig1"), "rv1": r.get("rv1"),
             "rv1_ann_vol": float(np.sqrt(r["rv1"] * 365)) if r.get("rv1") and np.isfinite(r["rv1"]) else None}
        ex = ext.filter((pl.col("day") == d) & (pl.col("hh") == 7) & (pl.col("expiry") == e1))
        if ex.height:
            sr = ex.row(0, named=True)
            o["ext_fit_sig_k0"] = float(np.asarray(SF.smile_iv(sr, 0.0)))
            o["ext_fit_rmse"], o["ext_fit_n_strikes"], o["ext_fit_kind"] = sr["rmse"], sr["n_strikes"], sr["kind"]
            tau = r.get("tau1")
            if tau:
                o["ext_w1"] = o["ext_fit_sig_k0"] ** 2 * tau
        for lab, rw in (("optw2_rows", rw2.filter(pl.col("usable"))), ("ext_rows", rwe)):
            g = rw.filter((pl.col("day") == d) & (pl.col("hh") == 7) & (pl.col("expiry") == e1))
            g = g.filter((pl.col("strike") / pl.col("F")).log().abs() <= 0.03)
            o[f"{lab}_atm_iv_median"] = float(g["iv_mark"].median()) if g.height else None
            o[f"{lab}_atm_n"] = g.height
        out[str(d)] = o
    wm = [days[m]["w1"] for m in md]
    if out[str(D)].get("ext_w1"):
        out["lev_with_ext_fit"] = float(np.log(out[str(D)]["ext_w1"]) - np.mean(np.log(wm)))
    out["lev_used"] = float(np.log(days[D]["w1"]) - np.mean(np.log(wm)))
    out["rv_lev"] = float(np.log(days[D]["rv1"]) - np.mean([np.log(days[m]["rv1"]) for m in md]))
    res["dec04_arms"] = out
    C.save("d_optfit_src.json", res)
    C.log("arms", json_short(out))
    return out


def json_short(o) -> str:
    import json

    return json.dumps(C.jsonable(o))[:1500]


if __name__ == "__main__":
    import sys

    if "arms" not in sys.argv[1:]:
        run()
    arms()
