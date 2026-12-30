"""CRYEQ record step (bookkeeping; the registered statistics are run.py's and cap.py's, frozen at the premise commit 6155e74).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryeq.record [posthoc | record]

posthoc  Labelled post hoc descriptives (no verdict weight), written to data/research/cryeq/post_hoc.json:
         (1) the ETH arm REDONE: the frozen arm read data/research/bookxr/eth_spot_daily.parquet, which holds BOOKXR's ETH spot TREND
             SLEEVE daily returns (its correlation with BTC's UTC-day return is 0.14), not ETH's price returns; the frozen arm's
             numbers are void. Redone on ETH's UTC-day closes from the lake's Binance ETHUSDT 1h (close of the bar opening 23:00 UTC;
             the lake's ETH bars end 2026-08-01), same stress definition and stats.stress_cell;
         (2) leave-one-episode-out ranges of D per era (MEC-CRYEQ-STRESS);
         (3) the weekend / off-hours betas of every arm side by side (MEC-TFPERP-WKBTC).
record   Six rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each written line captured):
         D-CRYEQ-P pooled (descriptive), MEC-CRYEQ-STRESS and MEC-TFPERP-WKBTC llm_in_sample / clean_holdout, D-CRYEQ-CAP pooled
         (descriptive).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

DATA = ("data/research/cryeq/res_stress.json; data/research/cryeq/res_wkbtc.json; data/research/cryeq/verdicts.json; data/research/cryeq/cap_*.json; "
        "data/research/cryeq/premise.json; research/reports/cryeq_2026-12-30.md")
COMMITS = {"premise_commit": "6155e74", "registered_commit": "ff9f190", "ledger_commit": "a821a62"}


def eth_lake_pairs(k: float = C.K_STRESS) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", C.AS_OF, symbols=["ETHUSDT"], start=datetime(2017, 8, 1, tzinfo=UTC), filters={"venue": "binance", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "close"])
    b = b.with_columns(pl.col("event_ts").dt.convert_time_zone("UTC")).filter(pl.col("event_ts").dt.hour() == 23)
    b = b.select(pl.col("event_ts").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("close").cast(pl.Float64)).unique("ds", keep="last").sort("ds")
    e = D.crypto_frame(b["ds"].to_list(), b["close"].to_numpy(), k)
    q = D.etf_daily("QQQ")
    j = q.join(e, on="ds", how="inner").filter(pl.col("sig_q").is_finite() & pl.col("r_b").is_finite() & pl.col("sd_b").is_finite())
    j = j.with_columns((pl.col("r_q") / pl.col("sig_q")).alias("z"))
    return j.with_columns((pl.col("z") <= -1.0).alias("down"), (pl.col("z") >= 1.0).alias("up"),
                          pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era")).sort("ds")


def loo_episode(p: pl.DataFrame, era: str) -> dict:
    x = p.filter((pl.col("era") == era) & pl.col("stress"))
    ep = C.episodes(x["ds"].to_list())
    dn, up = x["down"].to_numpy(), x["up"].to_numpy()
    vals = [S.d_stat(dn[ep != k], up[ep != k]) for k in np.unique(ep)]
    return {"min": float(min(vals)), "max": float(max(vals)), "episodes": len(vals)}


def posthoc() -> dict:
    out: dict = {"label": "post hoc, labelled, no verdict weight"}
    btc = D.btc_daily()
    e = pl.read_parquet(C.ETH_DAILY)
    idx = next(c for c in e.columns if c != "r")
    j = btc.join(e.select(pl.col(idx).dt.strftime("%Y-%m-%d").alias("ds"), pl.col("r").alias("re")), on="ds").filter(pl.col("r_b").is_finite() & pl.col("re").is_finite())
    out["frozen_eth_arm_input_qa"] = {"corr_with_btc_utc_day_return": float(np.corrcoef(j["r_b"], j["re"])[0, 1]), "rows": j.height,
                                      "finding": "bookxr/eth_spot_daily.parquet holds BOOKXR's ETH spot trend-sleeve daily returns (bookxr.data.eth_spot: 'Spec A on Binance ETHUSDT spot'), not ETH price returns: the frozen ETH arm is void"}
    pe = eth_lake_pairs()
    eb = pe.join(btc.select("ds", pl.col("r_b").alias("rbb")), on="ds").filter(pl.col("rbb").is_finite())
    out["eth_lake_qa"] = {"corr_with_btc": float(np.corrcoef(eb["r_b"], eb["rbb"])[0, 1]), "first": pe["ds"].min(), "last": pe["ds"].max()}
    cells = {}
    for i, era in enumerate(("E1", "E2", "E3", "GAP", "HO")):
        x = pe.filter(pl.col("era") == era)
        if x.height and int(x["stress"].sum()):
            cells[era] = S.stress_cell(x["ds"].to_list(), x["stress"].to_numpy(), x["down"].to_numpy(), x["up"].to_numpy(), C.SEED + 950 + i)
    out["eth_arm_redone"] = cells
    prim = D.pairs("QQQ", C.K_STRESS)
    out["loo_episode_D"] = {era: loo_episode(prim, era) for era in ("E1", "E2", "E3", "GAP", "HO")}
    w = C.load("res_wkbtc.json")
    out["wk_betas"] = {a: {s: (v.get("beta_weekend"), v.get("beta_off"), v.get("delta")) for s, v in c.items()} for a, c in {"QQQUSDT": w["primary"], **w["arms"]}.items()}
    C.save("post_hoc.json", out)
    C.log("posthoc", {k: (round(v["D"], 3), round(v["lb90"], 3), v["pass"]) for k, v in cells.items()}, out["frozen_eth_arm_input_qa"]["corr_with_btc_utc_day_return"], out["eth_lake_qa"])
    return out


def _cell(v: dict) -> dict:
    keep = ("n_days", "n_stress", "episodes", "down", "up", "D", "lb90", "ub90", "null_q05", "null_q50", "null_q95", "p_shift", "p_boot", "D_nonstress", "pass", "contra",
            "beta_weekend", "beta_off", "delta", "p_boot", "weeks", "n_weekend", "n_off", "corr_weekend", "corr_off", "btc_var_ratio_wk_off")
    return {k: v[k] for k in keep if k in v}


def main() -> list[dict]:
    pr = C.load("premise.json")
    s, w, vd = C.load("res_stress.json"), C.load("res_wkbtc.json"), C.load("verdicts.json")
    ph = C.load("post_hoc.json")
    cd, cr, cw = C.load("cap_desk.json"), C.load("cap_replay.json"), C.load("cap_walk.json")
    pc, pdd = C.load("premise_c.json"), C.load("premise_d.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **COMMITS}
    rows = []
    rows.append(C.record("D-CRYEQ-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "thresholds_q95": pr["thresholds_q95"], "rb1": {"pilot_2sd": [29, 27, 25, 8], "stresscorr_hours": [456, 934, 174, 337],
                                                         "costopx_cap": {"A": [1440, 1309, 177], "B": [1792, 1667, 168]}},
        "power_stress_T0.4": {e: pc["power"][e]["T0.4_D0.2"]["pass"] for e in ("E1", "E2", "E3", "GAP", "HO")}, "power_stress_joint_IS_D0.2": pc["power"]["joint_IS"]["T0.4_D0.2"],
        "power_wk": {sg: {d: pdd[sg][d]["pass"] for d in ("delta_0.0", "delta_0.1", "delta_0.2")} for sg in ("IS", "HO")},
        "mistake": "the frozen ETH arm read bookxr/eth_spot_daily.parquet (an ETH trend sleeve's daily returns, not ETH price returns); arm void, redone post hoc on lake Binance ETHUSDT 1h"},
        note="CRYEQ premise outputs (commit 6155e74; 11 / 11 checks). RB-1 exact (ideation pilot stress-day counts, STRESSCORR stress hours, COSTOPX cap replay). "
             "Amendments before registration: calibrated rule with shift-null thresholds; WKBTC segments split at the knowledge cutoff.", data=DATA, registry=reg))
    n = {"FORECAST": vd["n_FORECAST"], "PROGRAM": vd["n_PROGRAM"]}
    P = s["primary"]
    note_s = (f"QQQ's down-minus-up tail asymmetry on BTC stress days (BTC-USD UTC day < -1.5 sd): E1 2018-20 D {P['E1']['D']:.3f} ({P['E1']['down']} down / {P['E1']['up']} up of "
              f"{P['E1']['n_stress']}; lb90 {P['E1']['lb90']:.3f}; threshold 0.112), E2 2021-22 {P['E2']['D']:.3f} ({P['E2']['down']} / {P['E2']['up']} of {P['E2']['n_stress']}; lb90 "
              f"{P['E2']['lb90']:.3f}), E3 2023-25H1 {P['E3']['D']:.3f} ({P['E3']['down']} / {P['E3']['up']} of {P['E3']['n_stress']}; lb90 {P['E3']['lb90']:.3f}); GAP {P['GAP']['D']:.3f}; "
              f"HO {P['HO']['D']:.3f} ({P['HO']['down']} / {P['HO']['up']} of {P['HO']['n_stress']}; lb90 {P['HO']['lb90']:.3f}; threshold 0.199). Non-stress days D -0.03 to -0.09. "
              "Arms: IVV fails E1 (0.089), IWM passes all; -2 sd, 16:00 ET alignment, QQQUSDT / NVDAUSDT HO pass; union arm misses E1 (lb90 0.000). The frozen ETH arm is void "
              "(wrong input; redone post hoc in post_hoc.json).")
    for seg, v, extra in (("llm_in_sample", s["verdict"]["llm_in_sample"], {"eras": {e: _cell(P[e]) for e in ("E1", "E2", "E3")}, "reported_GAP": _cell(P["GAP"])}),
                          ("clean_holdout", s["verdict"]["clean_holdout"], {"HO": _cell(P["HO"])})):
        rows.append(C.record("MEC-CRYEQ-STRESS", seg, v, {
            **base, "kind": "mechanical", "prior": C.PRIOR["MEC-CRYEQ-STRESS"], "family": "DESKAUD", "ledger_family": "FORECAST", "n_trials": n,
            "holm": vd["holm"]["MEC-CRYEQ-STRESS"], "sidak_FORECAST": vd["sidak_FORECAST"]["MEC-CRYEQ-STRESS"], "sidak_PROGRAM": vd["sidak_PROGRAM"]["MEC-CRYEQ-STRESS"],
            "segment_verdicts": s["verdict"], "premise_power_T0.4_D0.2": {e: pc["power"][e]["T0.4_D0.2"]["pass"] for e in ("E1", "E2", "E3", "HO")},
            "arms": {a: {e: _cell(c) for e, c in cells.items()} for a, cells in s["arms"].items() if a != "ETH_leg"}, "eth_arm": "void (wrong input); post hoc redo in post_hoc.json",
            "eth_arm_redone_post_hoc": {e: _cell(c) for e, c in ph["eth_arm_redone"].items()}, "loo_episode_D_post_hoc": ph["loo_episode_D"],
            "fr_companion": s["fr_companion"], "pooled_IS_descriptive": _cell(s["pooled_IS_descriptive"]), **extra}, note=note_s, data=DATA, registry=reg))
    Q = w["primary"]
    note_w = (f"QQQUSDT hourly beta to BTCUSDT, weekend [Fri 20:00, Sun 18:00) ET vs weekday off-hours [20:00, 04:00) ET: IS 2026-05-07 .. 06-30 {Q['IS']['beta_weekend']:.3f} vs "
              f"{Q['IS']['beta_off']:.3f} (Delta {Q['IS']['delta']:.3f}, week-cluster 90 % [{Q['IS']['lb90']:.3f}, {Q['IS']['ub90']:.3f}], 9 weeks); HO 07-01 .. 12-27 "
              f"{Q['HO']['beta_weekend']:.3f} vs {Q['HO']['beta_off']:.3f} (Delta {Q['HO']['delta']:.3f}, [{Q['HO']['lb90']:.3f}, {Q['HO']['ub90']:.3f}], 27 weeks): the weekend beta is "
              f"LOWER in HO. Correlations move the other way (HO {Q['HO']['corr_weekend']:.2f} vs {Q['HO']['corr_off']:.2f}: weekend perp noise is small, the Forbes-Rigobon trap the "
              "premise predicted). Arms: NVDA and MSTR (beta 1.1-1.4 in every window) also contradict in HO; AAPL, TSLA, IWM, the pooled perps inconclusive; part B contradicts. "
              "Weekend betas stay below the 0.3 break-even except MSTR's (1.1-1.4) and NVDA's in IS (0.33).")
    for seg, v, extra in (("llm_in_sample", w["verdict"]["llm_in_sample"], {"IS": _cell(Q["IS"])}), ("clean_holdout", w["verdict"]["clean_holdout"], {"HO": _cell(Q["HO"])})):
        rows.append(C.record("MEC-TFPERP-WKBTC", seg, v, {
            **base, "kind": "mechanical", "prior": C.PRIOR["MEC-TFPERP-WKBTC"], "family": "DESKAUD", "ledger_family": "FORECAST", "n_trials": n,
            "holm": vd["holm"]["MEC-TFPERP-WKBTC"], "sidak_FORECAST": vd["sidak_FORECAST"]["MEC-TFPERP-WKBTC"], "sidak_PROGRAM": vd["sidak_PROGRAM"]["MEC-TFPERP-WKBTC"],
            "segment_verdicts": w["verdict"], "one_regime": True, "arms": {a: {sg: _cell(c) for sg, c in cells.items()} for a, cells in w["arms"].items()},
            "beta_level_vs_0.3": w["beta_level_vs_0.3"], **extra}, note=note_w, data=DATA, registry=reg))
    rows.append(C.record("D-CRYEQ-CAP", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "desk": {k: v for k, v in cd.items() if k not in ("symbols",)}, "walk": cw, "replay": cr},
        note=cap_note(cd, cr, cw), data=DATA, registry=reg))
    C.log("recorded", [(r["id"], r["segment"], r["verdict"]) for r in rows])
    return rows


def cap_note(cd: dict, cr: dict, cw: dict) -> str:
    a, b = cr["specs"]["A"], cr["specs"]["B"]
    f = lambda sp, w: sp["live"][w]
    return (f"Desk: {cd['sessions']} sessions, {cd['candidates']} candidates, {cd['tradfi_candidates']} TradFi (all crypto); {cd['tradfi_intents']} TradFi intents: including stock perps "
            f"in the crypto stress cluster would have blocked nothing on the desk in 2026. WS16-on-TradFi: {cw['entries']} entries on {len(cw['universe'])} stock / ETF perps; "
            f"live class btc_beta (fail closed) {cr['tf_btc_beta_live_share']:.2f} of TradFi entries, {cr['tf_btc_beta_merged_share']:.2f} on merged bars; in a stress hour "
            f"{cr['tf_stress_share']:.2f}. Spec A from 2026-05: TradFi weight 1.0 blocks {f(a, 'w1.0')['blocked_tf']} TradFi and {f(a, 'w1.0')['blocked_crypto']} crypto entries, "
            f"0.3 blocks {f(a, 'w0.3')['blocked_tf']} / {f(a, 'w0.3')['blocked_crypto']}; spec B 1.0 {f(b, 'w1.0')['blocked_tf']} / {f(b, 'w1.0')['blocked_crypto']}, "
            f"0.3 {f(b, 'w0.3')['blocked_tf']} / {f(b, 'w0.3')['blocked_crypto']} (live classes; merged-bar classes in the metrics).")


if __name__ == "__main__":
    for st in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": main}[st]()
