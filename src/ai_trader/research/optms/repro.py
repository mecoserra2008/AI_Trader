"""D-OPTMS-0: reproductions and point-in-time checks before reuse (META2 rule 5).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optms.repro   -> data/research/optms/repro.json,
                                                                                            data/research/optms/b7_decomp.parquet
(a) PAYSCAN VRP-7D-ATM-BTC gross / cost / proxy / quoted from payscan.options.rows(), and its per-trade decomposition.
(b) TCAL calibrated half-spread betas refitted from data/research/tcal/panel.parquet (read-only) with TCAL's design.
(c) PIT spot checks on random tick rows. (d) Tardis first-of-month mark-vs-quote checks. (e) Recorder overlap days.
Nothing here writes outside data/research/optms/.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.optms import common as C
from ai_trader.research.optms import prints as P

PAYSCAN_PUBLISHED = {"gross": 0.397, "cost": 0.464, "proxy": 0.372, "quoted": 0.556}   # % of notional, IS (payscan report)
TARDIS_DAYS = [date(2024, 12, 1)] + [date(2025, m, 1) for m in range(1, 10)] + [date(2025, 11, 1), date(2026, 1, 1), date(2026, 10, 1)]
REC_DAYS = [date(2026, 12, 25), date(2026, 12, 26), date(2026, 12, 27), date(2026, 12, 28)]


# ---------------------------------------------------------------- (a)
def b7_decomp() -> pl.DataFrame:
    """Per PAYSCAN B7 trade: gross, proxy cost, C_ns, H_volx, H_cal, quoted (PAYSCAN's), all as fractions of notional."""
    o12 = pl.read_parquet(C.ROOT / "data" / "research" / "optw1" / "o12.parquet").filter(pl.col("cell") == "B7").sort("entry")
    cal = (pl.read_parquet(C.TCAL / "b7_cal.parquet").filter(pl.col("cell") == "B7")
           .select("entry", pl.col("half_usd").alias("half_cal"), pl.col("short_D24_TAKER_b").alias("net_cal")).unique("entry", keep="first"))
    d = o12.join(cal, on="entry", how="left")
    n = d["q"] * d["S0"]
    gross = (d["dec_prem"] + d["half_usd"] + d["dec_pay"] + d["dec_hedge_pnl"]) / n
    proxy = gross - d["short_D24_TAKER_b"] / n
    return pl.DataFrame({"entry": d["entry"], "notional": n, "gross": gross, "proxy": proxy, "H_volx": d["half_usd"] / n,
                         "C_ns": proxy - d["half_usd"] / n, "H_cal": d["half_cal"] / n, "quoted": gross - d["net_cal"] / n,
                         "im_entry": d["im_entry"], "fee": d["dec_fee"] / n, "deliv": d["dec_deliv"] / n, "hedge_cost": d["dec_hedge_cost"] / n,
                         "funding": d["dec_funding"] / n})


def payscan_repro() -> dict:
    from ai_trader.research.payscan import options as PO

    row = next(r for r in PO.rows() if r.id == "VRP-7D-ATM-BTC")
    o = row.obs
    from ai_trader.research.payscan.common import CUT_D

    s = o.filter(pl.col("day") < CUT_D)
    got = {"gross": float(s["gross"].mean() * 100), "cost": float(s["cost"].mean() * 100), "proxy": float(s["proxy"].mean() * 100),
           "quoted": float(s["quoted"].mean() * 100), "n_is": s.height, "n_ho": o.height - s.height}
    diff = {k: got[k] - PAYSCAN_PUBLISHED[k] for k in PAYSCAN_PUBLISHED}
    dec = b7_decomp()
    dec.write_parquet(C.OUT / "b7_decomp.parquet")
    di = dec.filter((pl.col("entry") < C.CUT) & pl.col("H_cal").is_not_null())
    m = {k: float(di[k].mean() * 100) for k in ("gross", "proxy", "C_ns", "H_volx", "H_cal", "quoted", "fee", "deliv", "hedge_cost", "funding")}
    r_star = (m["gross"] - m["C_ns"]) / m["H_cal"]
    dh = dec.filter((pl.col("entry") >= C.CUT) & pl.col("H_cal").is_not_null())
    return {"published": PAYSCAN_PUBLISHED, "reproduced": got, "diff_pp": diff, "ok": bool(max(abs(v) for v in diff.values()) < 1e-3),
            "decomp_is_pct": m, "n_decomp_is": di.height, "r_star": r_star,
            "decomp_ho_pct": {k: float(dh[k].mean() * 100) for k in ("gross", "C_ns", "H_cal", "H_volx")} if dh.height else None,
            "residual_quoted_minus_Cns_Hcal_pp": float(((di["quoted"] - di["C_ns"] - di["H_cal"]).mean()) * 100)}


# ---------------------------------------------------------------- (b)
def tcal_refit() -> dict:
    keep = ["coin", "day", "dte", "strike", "S", "iv", "mid", "half_q", "tenor", "dbucket"]
    Pn = pl.read_parquet(C.TCAL / "panel.parquet", columns=keep)
    Pn = Pn.filter(pl.col("iv").is_not_nan() & pl.col("tenor").is_not_null() & pl.col("dbucket").is_not_null())
    Pn = Pn.with_columns((pl.col("half_q") / pl.col("mid")).alias("rel_half"))
    pub = C.tcal_models()
    out = {}
    for coin in C.COINS:
        d = Pn.filter((pl.col("coin") == coin) & (pl.col("dte") >= 0.25))
        mny = np.minimum(np.abs(np.log(d["strike"].to_numpy() / d["S"].to_numpy())), 0.5)
        X = np.column_stack([np.ones(d.height), mny, np.log(np.clip(d["dte"].to_numpy(), 0.25, 120)), np.log(np.clip(d["iv"].to_numpy(), 0.1, 3.0))])
        y = np.log(d["rel_half"].to_numpy())
        isd = np.array([x < C.CUT for x in d["day"].to_list()])
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        b = np.linalg.lstsq(X[ok & isd], y[ok & isd], rcond=None)[0]
        out[coin] = {"beta": b.tolist(), "published": pub[coin]["beta"], "max_abs_diff": float(np.max(np.abs(b - np.array(pub[coin]["beta"])))),
                     "n_is": int((ok & isd).sum()), "n_is_published": pub[coin]["n_is"]}
    out["ok"] = all(out[c]["max_abs_diff"] < 1e-8 for c in C.COINS)
    return out


# ---------------------------------------------------------------- (c)
def pit_checks(n_rows: int = 12, seed: int = 20261229) -> dict:
    rng = random.Random(seed)
    models, vb = C.tcal_models(), C.volx_beta()
    from ai_trader.research.tcal.analyse import cal_half

    days = sorted({C.FIRST_DAY.fromordinal(C.FIRST_DAY.toordinal() + rng.randrange((C.LAST_DAY - C.FIRST_DAY).days + 1)) for _ in range(6)})
    checks = []
    for d in days:
        for coin in C.COINS:
            raw = P.load(coin, d)
            if raw is None:
                continue
            e = P.enrich(raw, models[coin], vb)
            cand = e.filter(pl.col("screen") & pl.col("absdelta").is_between(0.1, 0.9) & (pl.col("dte") >= 1))
            if cand.height == 0:
                continue
            for _ in range(1):
                r = cand.row(rng.randrange(cand.height), named=True)
                day0 = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
                T = r["dte"] / 365
                px = float(C.b76(np.array(r["index"]), np.array(r["K"]), np.array(r["iv"] / 100), np.array(T), np.array(r["cp"] > 0)))
                qh = cal_half(models[coin], r["mark"] * r["index"], r["index"], r["K"], r["dte"], r["iv"] / 100)
                checks.append({"coin": coin, "day": str(d), "instrument": r["instrument"], "ts_in_day": day0 <= r["ts"] < day0 + 86_400_000,
                               "expiry_after_ts": r["exp_ms"] > r["ts"], "price_usd": r["price"] * r["index"], "b76_at_trade_iv": px,
                               "b76_rel_err": abs(px - r["price"] * r["index"]) / (r["price"] * r["index"]),
                               "q_hat_loop": r["q"], "q_hat_scalar_tcal": qh, "q_match": abs(qh - r["q"]) < 1e-9 * max(1.0, qh),
                               "mark_le_index_ok": r["mark"] < 1.0, "e_usd": r["e_usd"], "side": r["side"]})
    ok = all(c["ts_in_day"] and c["expiry_after_ts"] and c["q_match"] and c["b76_rel_err"] < 0.03 for c in checks)
    return {"n": len(checks), "ok": ok, "rows": checks,
            "max_b76_rel_err": max(c["b76_rel_err"] for c in checks) if checks else None}


# ---------------------------------------------------------------- (d)
def tardis_check() -> dict:
    models, vb = C.tcal_models(), C.volx_beta()
    per = []
    for d in TARDIS_DAYS:
        q = pl.read_parquet(C.ROOT / "data" / "research" / "tardis_deribit" / "quotes" / f"{d:%Y-%m-%d}.parquet",
                            columns=["symbol", "hour", "bid_start", "ask_start", "spr_med", "n_two_min"])
        q = q.rename({"symbol": "instrument", "hour": "hr"})
        for coin in C.COINS:
            raw = P.load(coin, d)
            if raw is None:
                continue
            e = P.enrich(raw, models[coin], vb).filter(pl.col("screen"))
            j = e.join(q, on=["instrument", "hr"], how="inner")
            # (i) mark vs the book mid at the hour start, prints within 60 s after the hour start
            a = j.filter(((pl.col("ts") - pl.col("hr") * P.H_MS) <= 60_000) & (pl.col("bid_start") > 0) & (pl.col("ask_start") > pl.col("bid_start")))
            a = a.with_columns(((pl.col("bid_start") + pl.col("ask_start")) / 2).alias("mid0"), ((pl.col("ask_start") - pl.col("bid_start")) / 2).alias("h0"))
            a = a.with_columns(((pl.col("mark") - pl.col("mid0")) / pl.col("h0")).alias("dev"),
                               (pl.col("side") * (pl.col("price") - pl.col("mid0")) / pl.col("h0")).alias("r_mid0"))
            # (ii) primary cell vs the real hourly median quoted half-spread
            b = j.filter(P.primary_mask(j) & (pl.col("spr_med") > 0) & (pl.col("n_two_min") >= 30))
            b = b.with_columns((pl.col("e") / (pl.col("spr_med") / 2)).alias("r_real"), ((pl.col("spr_med") / 2) * pl.col("index") / pl.col("q")).alias("half_over_q"))
            allc = j.filter((pl.col("spr_med") > 0) & (pl.col("n_two_min") >= 30)).with_columns((pl.col("e") / (pl.col("spr_med") / 2)).alias("r_real"),
                                                                                               ((pl.col("spr_med") / 2) * pl.col("index") / pl.col("q")).alias("half_over_q"))
            per.append({"day": str(d), "coin": coin, "segment": C.segment(d), "n_dev": a.height,
                        "med_abs_dev": float(a["dev"].abs().median()) if a.height else None, "mean_dev": float(a["dev"].mean()) if a.height else None,
                        "med_r_vs_mid0": float(a["r_mid0"].median()) if a.height else None,
                        "n_cell": b.height, "cell_med_r_real": float(b["r_real"].median()) if b.height >= 5 else None,
                        "cell_med_r_model": float(b["r"].median()) if b.height >= 5 else None,
                        "cell_med_half_over_qhat": float(b["half_over_q"].median()) if b.height >= 5 else None,
                        "cell_med_half_pct": float((b["spr_med"] / 2 / b["mark"]).median() * 100) if b.height >= 5 else None,
                        "all_med_r_real": float(allc["r_real"].median()) if allc.height else None,
                        "all_med_half_over_qhat": float(allc["half_over_q"].median()) if allc.height else None})
    out = {"per_day": per}
    for coin in C.COINS:
        x = [p for p in per if p["coin"] == coin]

        def mean(k):
            v = [p[k] for p in x if p[k] is not None]
            return float(np.mean(v)) if v else None

        out[coin] = {k: mean(k) for k in ("med_abs_dev", "mean_dev", "med_r_vs_mid0", "cell_med_r_real", "cell_med_r_model", "cell_med_half_over_qhat",
                                          "cell_med_half_pct", "all_med_r_real", "all_med_half_over_qhat")}
        out[coin]["days"] = len(x)
    devs = [out[c]["med_abs_dev"] for c in C.COINS if out[c]["med_abs_dev"] is not None]
    out["flag_mark_vs_mid_gt_0p3"] = bool(devs and max(devs) > 0.3)
    return out


# ---------------------------------------------------------------- (e)
def recorder_check() -> dict:
    from ai_trader.research.optms import f6

    rows = []
    for d in REC_DAYS:
        for coin in C.COINS:
            rows.append(f6.day_stats(coin, d))
    return {"rows": rows}


def run() -> dict:
    C.OUT.mkdir(parents=True, exist_ok=True)
    R = {"a_payscan": payscan_repro(), "b_tcal": tcal_refit(), "c_pit": pit_checks(), "d_tardis": tardis_check(), "e_recorder": recorder_check()}
    (C.OUT / "repro.json").write_text(json.dumps(R, indent=1, default=str))
    return R


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) else None) for k, v in r.items()}))
    print(json.dumps(r["a_payscan"], default=str))
    print(json.dumps({c: r["b_tcal"][c]["max_abs_diff"] for c in C.COINS}))
    print(json.dumps({c: r["d_tardis"][c] for c in C.COINS}, default=str), r["d_tardis"]["flag_mark_vs_mid_gt_0p3"])
    print(json.dumps(r["e_recorder"], default=str))
