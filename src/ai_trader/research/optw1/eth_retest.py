"""OPTW1-R: the ETH re-test on real Deribit ETH prints (block OPTW1-R, research/hypotheses_pending/OPTW1_R.yaml, 865e771).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.eth_retest build   -> data/research/optw1/o12_eth.parquet
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.eth_retest run     -> data/research/optw1/eth_retest.json

Re-pricing: the registered BTC print rule applied to ETH (data/research/options_eth/eth_YYYY-MM.parquet, options_download
--currency ETH): the E7 straddle = the strike nearest the index with both legs printed in the entry 08:00 hour (else 09:00),
|ln K/S| <= 3 %, mid = Deribit mark at the hour's last print, half = max(median |print - mark|, half tick); E7s = the listed
25-delta strikes at prints when both legs printed in that hour; else the SVI price (flagged). Everything else is the OPTW1
code path (build.o12_entry, run.*). Scored on the PRINT WINDOW (Friday entries >= 2024-11-29); the SVI-priced same weeks
are reported next to each test. Research / paper only.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.options_download import out_dir
from ai_trader.research.optw1 import run as RN
from ai_trader.research.optw1.build import CAP, CUT, OUT

ETH_DIR = out_dir("ETH")
WIN0 = date(2024, 11, 29)
N_DSR = 443
H_MS = 3_600_000


def eth_rows(entry: date, expiry: date) -> pl.DataFrame:
    f = ETH_DIR / f"eth_{entry:%Y-%m}.parquet"
    if not f.exists():
        return pl.DataFrame()
    h0 = datetime(entry.year, entry.month, entry.day, 8, tzinfo=UTC)
    return (pl.scan_parquet(f).filter((pl.col("expiry") == expiry) & (pl.col("hour") >= h0) & (pl.col("hour") < h0 + timedelta(hours=2)))
            .collect())


def _leg(r: dict) -> dict:
    idx = r["last_index"]
    mark = r["last_mark"] * idx
    tick = 0.0005 if r["last_mark"] >= 0.005 else 0.0001
    return {"mid": mark, "half": max((r["mad_mark"] or 0.0) * idx, 0.5 * tick * idx), "iv": (r["last_iv"] or float("nan")) / 100.0, "S0": idx}


def eth_straddle(entry: date, expiry: date) -> dict | None:
    o = eth_rows(entry, expiry)
    if o.height == 0:
        return None
    o = o.with_columns(pl.col("hour").dt.hour().alias("hh"))
    S0 = float(o.filter(pl.col("hh") == 8)["last_index"].median() or o["last_index"].median())
    for hh in (8, 9):
        oh = o.filter(pl.col("hh") == hh)
        both = oh.group_by("strike").agg(pl.col("cp").n_unique().alias("k")).filter(pl.col("k") == 2)["strike"].to_numpy()
        if len(both) == 0:
            continue
        K = float(both[np.argmin(np.abs(both - S0))])
        if abs(math.log(K / S0)) > 0.03:
            continue
        legs = []
        for cp in ("C", "P"):
            lg = _leg(oh.filter((pl.col("strike") == K) & (pl.col("cp") == cp)).row(0, named=True))
            legs.append({"cp": cp, "K": K, **{k: lg[k] for k in ("mid", "half", "iv")}})
        iv = float(np.nanmean([lg["iv"] for lg in legs]))
        if not (np.isfinite(iv) and iv > 0):
            return None
        for lg in legs:                                     # the registered print rule uses the mean leg IV
            lg["iv"] = iv
        return {"src": "prints", "S0": S0, "legs": legs}
    return None


def eth_strike_prints(entry: date, expiry: date, strikes: dict[str, float]) -> dict | None:
    o = eth_rows(entry, expiry)
    if o.height == 0:
        return None
    o = o.with_columns(pl.col("hour").dt.hour().alias("hh"))
    for hh in (8, 9):
        oh = o.filter(pl.col("hh") == hh)
        legs = {}
        for cp, K in strikes.items():
            r = oh.filter((pl.col("strike") == K) & (pl.col("cp") == cp))
            if r.height == 0:
                break
            legs[cp] = _leg(r.row(0, named=True))
        if len(legs) == len(strikes) and all(np.isfinite(x["iv"]) and x["iv"] > 0 for x in legs.values()):
            return legs
    return None


def patch_optx_build() -> None:
    """Route ETH entries in the print window through the print rule (optx_build is looked up at call time by build.o12_entry)."""
    from ai_trader.research import optx_build as OB

    orig_st, orig_sg = OB.straddle_entry, OB.strangle_entry

    def straddle_entry(ctx, E, S0p):
        if ctx.coin == "ETH" and E >= WIN0:
            st = eth_straddle(E, E + timedelta(days=7))
            if st is not None:
                return st
        return orig_st(ctx, E, S0p)

    def strangle_entry(ctx, E, S0p):
        if ctx.coin == "ETH" and E >= WIN0:
            f = ctx.fit(int(datetime(E.year, E.month, E.day, 8, tzinfo=UTC).timestamp() * 1000))
            if f is not None:
                Ks = {"C": C.listed_strike("ETH", S0p, OB.delta_strike(f, S0p, 7, 0.25, "C")),
                      "P": C.listed_strike("ETH", S0p, OB.delta_strike(f, S0p, 7, -0.25, "P"))}
                pr = eth_strike_prints(E, E + timedelta(days=7), Ks)
                if pr is not None:
                    return {"src": "prints", "S0": float(np.mean([pr[c]["S0"] for c in "CP"])),
                            "legs": [{"cp": cp, "K": Ks[cp], "iv": pr[cp]["iv"], "mid": pr[cp]["mid"], "half": pr[cp]["half"]} for cp in "CP"]}
        return orig_sg(ctx, E, S0p)

    OB.straddle_entry, OB.strangle_entry = straddle_entry, strangle_entry


def build() -> pl.DataFrame:
    from ai_trader.research import optx_data as D
    from ai_trader.research.optw1 import build as B
    from ai_trader.research.optx_build import half_beta

    patch_optx_build()
    c = B.Coin("ETH", D.lake(), half_beta())
    fc = B.forecasts("ETH")
    rows = []
    for cell in ("E7", "E7s"):
        for E in D.fridays(WIN0, B.LAST_FRI):
            r = B.o12_entry(c, cell, E, fc)
            if r is None:
                continue
            fp = c.fit(D.ms_of(E) - 86_400_000)
            f0 = c.fit(D.ms_of(E))
            r["lniv2tau_svi"] = math.log(C.smile_points(fp, 8)[1] ** 2 * 7 / 365) if fp else float("nan")
            r["svi_atm7_entry"] = f0["atm_7"] if f0 is not None and f0["day"] == E else float("nan")
            rows.append(r)
    d = pl.DataFrame(rows, infer_schema_length=None)
    d.write_parquet(OUT / "o12_eth.parquet")
    print(d.group_by("cell", "src").len(), flush=True)
    return d


# ====================================================================== statistics on the print window
def win(x: np.ndarray, weeks: list[date]) -> tuple[np.ndarray, list[date]]:
    m = np.array([w >= WIN0 for w in weeks])
    return np.asarray(x)[m], [w for w, k in zip(weeks, m, strict=True) if k]


def wstats(x, weeks) -> dict:
    xx, ww = win(x, weeks)
    return RN.stats(xx, ww)


def merged(o12: pl.DataFrame, eth: pl.DataFrame) -> pl.DataFrame:
    """o12 with the print-window E7 / E7s rows replaced by the re-priced rows (pre-window rows unchanged)."""
    keep = o12.filter(~(pl.col("cell").is_in(["E7", "E7s"]) & (pl.col("entry") >= WIN0)))
    cols = o12.columns
    e = eth.select([c for c in cols if c in eth.columns])
    for c in cols:
        if c not in e.columns:
            e = e.with_columns(pl.lit(None).cast(o12.schema[c]).alias(c))
    return pl.concat([keep, e.select(cols).cast(o12.schema)], how="vertical").sort("cell", "entry")


def run() -> dict:
    o12 = pl.read_parquet(OUT / "o12.parquet")
    eth = pl.read_parquet(OUT / "o12_eth.parquet")
    o12p = merged(o12, eth)
    R: dict = {"window_start": str(WIN0), "N_dsr": N_DSR}
    # coverage
    R["coverage"] = {c: {r[0]: int(r[1]) for r in eth.filter(pl.col("cell") == c)["src"].value_counts().iter_rows()} for c in ("E7", "E7s")}
    res = {}
    for tag, frame in (("prints", o12p), ("svi", o12)):
        sig = RN.o1_signals(frame)
        o1 = RN.run_o1({k: sig[k] for k in ("E7", "E7s")})
        o2 = RN.run_o2(frame, sig)
        res[tag] = {"sig": sig, "o1": o1, "o2": o2}
    # secondary signal (forward logger's): previous-day SVI fit for every print-window entry
    o12s = o12p.join(eth.select("cell", "entry", "lniv2tau_svi"), on=["cell", "entry"], how="left")
    o12s = o12s.with_columns(pl.when(pl.col("lniv2tau_svi").is_not_null()).then(pl.col("lniv2tau_svi")).otherwise(pl.col("lniv2tau")).alias("lniv2tau")).drop("lniv2tau_svi")
    sig_s = RN.o1_signals(o12s)
    o2_s = RN.run_o2(o12s, sig_s)
    H: dict = {}
    # 1R
    h1 = {}
    for cell in ("E7", "E7s"):
        k = f"O1_{cell}_M2_dm_c0.25_short"
        xp, wp = res["prints"]["o1"]["streams"][k]
        xs, ws = res["svi"]["o1"]["streams"][k]
        stp, sts = wstats(xp, wp), wstats(xs, ws)
        # x15 at prints
        dd = res["prints"]["sig"][cell]
        weeks = RN.cell_weeks(dd)
        x15, _ = RN.o1_variant(dd, weeks, "M2", "dm", 0.25, "short", "x")
        h1[cell] = {"prints": stp, "svi_same_weeks": sts, "prints_x15": wstats(x15, weeks), "tier": RN.tier3a(stp),
                    "n_on_window": int(np.sum((dd["entry"].to_numpy() >= np.datetime64(WIN0)) & (dd["s_dm_M2"].to_numpy() > 0.25)))}
    hol = RN.holm({c: h1[c]["prints"]["IS"]["p"] for c in h1})
    for c in h1:
        h1[c]["holm_is"] = hol[c]
    H["H-OPTW1-1R"] = h1
    # 6R
    k = "O2_AO_E7_D24_MCHASE"
    stp = wstats(*res["prints"]["o2"]["streams"][k])
    H["H-OPTW1-6R"] = {"prints": stp, "svi_same_weeks": wstats(*res["svi"]["o2"]["streams"][k]), "tier": RN.tier3a(stp),
                       "taker_prints": wstats(*res["prints"]["o2"]["streams"]["O2_AO_E7_D24_TAKER"]),
                       "x15_prints": None}
    xx15 = RN.weekly(res["prints"]["sig"]["E7"], "short_D24_MCHASE_x", np.ones(res["prints"]["sig"]["E7"].height, bool), RN.cell_weeks(res["prints"]["sig"]["E7"]))
    H["H-OPTW1-6R"]["x15_prints"] = wstats(xx15, RN.cell_weeks(res["prints"]["sig"]["E7"]))
    xa, wa = res["prints"]["o2"]["streams"][k]
    H["H-OPTW1-6R"]["tails_prints"] = RN.tails(*win(xa, wa))
    # 8Rp
    k = "O2_G_E7_BAND10_MSKIP"
    xp, wp = res["prints"]["o2"]["streams"][k]
    stp = wstats(xp, wp)
    H["H-OPTW1-8Rp"] = {"prints": stp, "svi_same_weeks": wstats(*res["svi"]["o2"]["streams"][k]), "tier": RN.tier3a(stp),
                        "forward_signal_info": wstats(*o2_s["streams"][k]), "tails_prints": RN.tails(*win(xp, wp)),
                        "per_year_prints": RN.per_year(*win(xp, wp))}
    # 1.5x for the pick: rebuild the gated print-window entries at cm 1.5
    H["H-OPTW1-8Rp"]["prints_x15"] = pick_x15(res["prints"]["sig"]["E7"])
    # 8R: walk-forward over the 90 O2 books with E7 re-priced; scored on print-window weeks
    names = list(res["prints"]["o2"]["variants"])
    fb = RN.family_block(res["prints"]["o2"]["streams"], names)
    x, w = fb["wf_stream"]
    st8 = wstats(x, w)
    xw, ww = win(x, w)
    ism = np.array([v < CUT for v in ww]) & np.isfinite(xw)
    from ai_trader.research.vols_study import deflated_sharpe

    srs = [res["prints"]["o2"]["variants"][n]["stats"]["IS"].get("sr_w", np.nan) for n in names]
    var_sr = float(np.nanvar(srs, ddof=1))
    # PBO on print-window IS weeks
    allw = sorted({q for n in names for q in res["prints"]["o2"]["streams"][n][1]})
    M = []
    for n in names:
        xs_, ws_ = res["prints"]["o2"]["streams"][n]
        idx = {q: i for i, q in enumerate(ws_)}
        M.append([xs_[idx[q]] if q in idx else np.nan for q in allw])
    M = np.array(M).T
    mw = np.array([(q >= WIN0) and (q < CUT) for q in allw]) & np.all(np.isfinite(M), axis=1)
    picks_win = [p for p in fb["wf"]["picks"]]
    H["H-OPTW1-8R"] = {"prints": st8, "tier": RN.tier3a(st8), "ho_pick": fb["wf"]["ho_pick"], "last_picks": picks_win,
                       "pbo_window": RN.cscv_pbo(M[mw], blocks=8), "dsr": deflated_sharpe(xw[ism], N_DSR, var_sr, 52).get("dsr"),
                       "svi_registered_same_weeks": wstats(*registered_wf_stream(res["svi"]["o2"]))}
    # D1 descriptive
    d1 = {}
    e7 = eth.filter((pl.col("cell") == "E7") & (pl.col("src") == "prints"))
    g = e7.with_columns(((pl.col("svi_atm7_entry") - pl.col("iv_C")) * 100).alias("gap"), pl.col("entry").dt.year().alias("y"))
    d1["eth_svi_minus_print_vol_pts"] = {"n": g.height, "mean": float(g["gap"].mean()), "sd": float(g["gap"].std()),
                                         "per_year": {int(r[0]): float(r[1]) for r in g.group_by("y").agg(pl.col("gap").mean()).sort("y").iter_rows()}}
    b7 = o12.filter((pl.col("cell") == "B7") & (pl.col("src") == "prints") & (pl.col("entry") >= WIN0))
    from ai_trader.research import optx_data as D

    kms, fits = D.svi_fits("BTC")
    fd = {f["day"]: f for f in fits}
    bg = [(fd[e]["atm_7"] - iv) * 100 for e, iv in zip(b7["entry"].to_list(), b7["iv_C"].to_list(), strict=True) if e in fd]
    d1["btc_svi_minus_print_vol_pts_same_weeks"] = {"n": len(bg), "mean": float(np.mean(bg)), "sd": float(np.std(bg, ddof=1))}
    j = e7.select("entry", pl.col("short_D24_TAKER_b").alias("p")).join(
        o12.filter(pl.col("cell") == "E7").select("entry", pl.col("short_D24_TAKER_b").alias("s")), on="entry")
    d1["eth_short_net_svi_minus_prints_pct_per_trade"] = {"n": j.height, "mean": float(((j["s"] - j["p"]) / CAP * 100).mean()),
                                                          "sd": float(((j["s"] - j["p"]) / CAP * 100).std())}
    hs = e7.select(((pl.col("half_usd") / pl.col("mid_usd")) * 100).alias("h"))
    hm = o12.filter((pl.col("cell") == "E7") & (pl.col("entry") >= WIN0)).select(((pl.col("half_usd") / pl.col("mid_usd")) * 100).alias("h"))
    d1["eth_half_spread_pct_of_mid"] = {"prints_measured": float(hs["h"].mean()), "btc_fitted_model": float(hm["h"].mean())}
    H["H-OPTW1-D1"] = d1
    R["hypotheses"] = H
    (OUT / "eth_retest.json").write_text(json.dumps(R, indent=1, default=str))
    rows = []
    for nm, (x_, w_) in (("8Rp_prints", (xp, wp)), ("8R_wf_prints", (x, w)), ("6R_prints", (xa, wa))):
        xx, ww_ = win(x_, w_)
        rows += [{"stream": nm, "week": q, "pct": float(v)} for q, v in zip(ww_, xx, strict=True)]
    pl.DataFrame(rows).write_parquet(OUT / "eth_retest_streams.parquet")
    return R


def registered_wf_stream(o2: dict) -> tuple[np.ndarray, list[date]]:
    fb = RN.family_block(o2["streams"], list(o2["variants"]))
    return fb["wf_stream"]


def pick_x15(dd: pl.DataFrame) -> dict:
    from ai_trader.research import optx_data as D
    from ai_trader.research.optw1 import build as B
    from ai_trader.research.optx_build import half_beta

    patch_optx_build()
    from ai_trader.research import optx_build as OB

    c = B.Coin("ETH", D.lake(), half_beta())
    s = dd["s_dm_M2"].to_numpy().astype(float)
    rows = []
    for r, sv in zip(dd.iter_rows(named=True), s, strict=True):
        if not (np.isfinite(sv) and sv > 0.25) or r["entry"] < WIN0:
            continue
        E = r["entry"]
        t0 = D.ms_of(E)
        S = c.path(t0, 7)
        st = OB.straddle_entry(B.LightCtx(c), E, float(S[0]))
        legs = B.legs_from_entry(st, r["q"], -1, 168)
        rows.append({"week": r["week"], "v": B.run_legs(c, legs, S, t0, 168, r["q"], r["iv_sig"], "BAND10", "MSKIP", 1.5)["net"]})
    weeks = RN.fridays(WIN0, dd["week"].max())
    if not rows:
        return {}
    d = pl.DataFrame(rows)
    x = RN.weekly(d, "v", np.ones(d.height, bool), weeks)
    return RN.stats(x, weeks)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "build":
        build()
    else:
        R = run()
        print(json.dumps(R, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
