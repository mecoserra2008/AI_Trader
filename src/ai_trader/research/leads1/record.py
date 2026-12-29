"""Record the LEADS1 (a) results with hypotheses.record(): D-LEADS1-0 (one pooled descriptive row), H-LEADS1-TS1 (two
rows) and H-LEADS1-VI1 (one llm_in_sample row). Holm over the two (a) ids' IS p and the Sidak p at the ledger N of each
family on the test date (computed before any LEADS1 row exists). The later reads get no row until their read.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.leads1.record
"""

from __future__ import annotations

import json

from ai_trader.research.leads1 import common as L


def _load(name: str) -> dict:
    return json.loads((L.OUT / name).read_text(encoding="utf-8"))


def multiple_testing(ts1: dict, vi1: dict, n_forecast: int) -> dict:
    p = {"H-LEADS1-TS1": ts1["H-LEADS1-TS1"]["IS"]["p_lt0_stretch"], "H-LEADS1-VI1": vi1["H-LEADS1-VI1"]["llm_in_sample"]["p_gt"]}
    return {"p_is": p, "holm": L.holm(p), "n_trials_forecast": n_forecast, "sidak_ledger": {k: L.sidak(v, n_forecast) for k, v in p.items()}}


def rows(n_forecast: int) -> list[tuple[str, str, str, dict, str, str]]:
    rx, rs, ts1, vi1, pit = _load("repro_xmac.json"), _load("repro_surf.json"), _load("ts1.json"), _load("vi1.json"), _load("pit_later.json")
    mt = multiple_testing(ts1, vi1, n_forecast)
    out = []
    checks = {"cotr2_beta": rx["cotr2"]["beta"], "cotr2_t": rx["cotr2"]["t"], "xmac4_indicator_IS": rx["xmac4_indicator"]["IS"],
              "xmac4_indicator_HO": rx["xmac4_indicator"]["HO"], "xmac1_rty_IS": rx["xmac1_rty"]["IS"],
              "surf1a_IS_mean": rs["surf1a"]["IS_mean"], "surf1a_IS_t": rs["surf1a"]["IS_t"]}
    pits = {"spec_a_vs_symbol_signals": ts1["pit"]["spec_a_pass"], "bybit_1d_4h": ts1["pit"]["bars_pass"], "binance_eth_1h": vi1["pit"]["pass"],
            **{k: v for k, v in pit["pass"].items()}}
    out.append(("D-LEADS1-0", "pooled", "inconclusive",
                {"descriptive": True, "reproductions": checks, "all_reproductions_pass": all(c["pass"] for c in checks.values()),
                 "pit_checks_pass": pits, "pit_values_per_source": {"spec_a": len(ts1["pit"]["spec_a"]), "bybit_1d_4h": len(ts1["pit"]["bars"]),
                                                                    "binance_eth_1h": len(vi1["pit"]["rows"]), **pit["n"]},
                 "frozen_objects": ["research/reports/leads1_2026-12-29/frozen_rty.json", "research/reports/leads1_2026-12-29/frozen_surf1d.json"]},
                "descriptive (placeholder verdict); every reproduction and PIT check passed", "data/research/leads1/{repro_xmac,repro_surf,ts1,vi1,pit_later}.json"))
    t = ts1["H-LEADS1-TS1"]
    base = {"tier3a": False, "claim": "stretch slope < 0 (signed next-20d skewness, 21 universe-L alts, spec A)", "overall": t["verdict"]["overall"],
            "holm_block": mt["holm"]["H-LEADS1-TS1"], "sidak_ledger": mt["sidak_ledger"]["H-LEADS1-TS1"], "n_trials_forecast": n_forecast,
            "info": {"log_returns_IS_t": ts1["info"]["log_returns"]["IS"]["t_dk_stretch"], "window28_IS_t": ts1["info"]["window_28d"]["IS"]["t_dk_stretch"],
                     "per_coin_negative_share": ts1["info"]["per_coin_negative_share"], "btc_eth_reread_IS_t": ts1["info"].get("btc_eth_reread_IS", {}).get("t_dk_stretch")}}
    out.append(("H-LEADS1-TS1", "llm_in_sample", t["verdict"]["llm_in_sample"], {**base, **t["IS"]},
                "IS stretch slope %.4f, DK t %.2f, p %.3f, n %d, 21 coins" % (t["IS"]["beta_stretch"], t["IS"]["t_dk_stretch"], t["IS"]["p_lt0_stretch"], t["IS"]["n"]),
                "Bybit linear 4h/1d last, universe L alts, Monday states 2021-05 .. 2026-06 (target end <= 2026-07-01)"))
    h = t["HO"]["stretch"]
    out.append(("H-LEADS1-TS1", "clean_holdout", t["verdict"]["clean_holdout"], {**base, "mean_slope": h["mean_slope"], "t": h["t"], "p_lt0": h["p_lt0"],
                                                                                    "p_gt0": h["p_gt0"], "T": h["T"], "states": ts1["sample"]["HO"], "age_ho": t["HO"]["lage"]},
                "HO per-Monday slope %.4f, t %.2f, T %d; overall %s" % (h["mean_slope"], h["t"], h["T"], t["verdict"]["overall"]),
                "Mondays 2026-07-06 .. 2026-12-07 (target end <= 2026-12-28)"))
    v = vi1["H-LEADS1-VI1"]["llm_in_sample"]
    out.append(("H-LEADS1-VI1", "llm_in_sample", vi1["H-LEADS1-VI1"]["verdict"]["llm_in_sample"],
                {"tier3a": False, "claim": "slope on 1{VIX9D > VIX3M} > 0 for next-7d ETH ln RV beyond own log-HAR", **v,
                 "holm_block": mt["holm"]["H-LEADS1-VI1"], "sidak_ledger": mt["sidak_ledger"]["H-LEADS1-VI1"], "n_trials_forecast": n_forecast,
                 "sample": vi1["sample"], "info": {"continuous_ts_t": vi1["info"]["continuous_ts"]["t"], "lag10_t": vi1["info"]["lag10"]["t"],
                                                    "dm_inv_vs_har_t_hln": vi1["info"]["dm_inv_vs_har"]["t_hln"], "dm_rel": vi1["info"]["dm_inv_vs_har"]["rel"]}},
                "slope %.3f, DK t %.2f, p %.3f, %d origins, %d inverted; IS-only id (clean holdout = H-LEADS1-VI1L)" % (v["slope"], v["t"], v["p_gt"], v["dates"], vi1["sample"]["inverted_dates"]),
                "Binance ETHUSDT 1h, US-close origins 2017-09-18 .. 2021-02-19; VIX family data/raw/ext"))
    return out


def main() -> None:
    from ai_trader.research import ledger
    from ai_trader.research.hypotheses import record

    n = ledger.n_trials("FORECAST")
    for hid, seg, verdict, metrics, note, data in rows(n):
        record(hid, seg, verdict, metrics, note=note, data=data)
        print(hid, seg, verdict)


if __name__ == "__main__":
    main()
