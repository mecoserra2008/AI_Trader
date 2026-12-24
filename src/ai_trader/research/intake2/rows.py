"""INTAKE2 result rows -> data/research/intake2/rows.jsonl (block INTAKE2, research/hypotheses_pending/INTAKE2.yaml).

    python -m ai_trader.research.intake2.rows
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.intake1.analyse import js
from ai_trader.research.intake2.analyse import D2, RES

DATA = ("data/research/intake2 (*.parquet, qh_grid/, res/*.json, res/streams_*.parquet); "
        "research/reports/intake2_2026-12-24.md")
NOTE = "registered in block INTAKE2 (33c0046, research/hypotheses_pending/INTAKE2.yaml); DSR N = 1,497"


def _m(d: dict) -> dict:
    return {k: d.get(k) for k in ("n", "mean", "sharpe", "nw_t", "t", "p_one", "hit", "first", "last") if k in d}


def build_rows() -> list[dict]:
    R = {g: json.loads((RES / f"{g}.json").read_text()) for g in ("ph", "vaa", "ct", "gtt", "qh", "cal", "marginal")}
    rows: list[dict] = []
    ts = datetime.now(UTC).isoformat()

    def add(hid, v, mis, mho, note=""):
        for seg, verdict, m in (("llm_in_sample", v[0], mis), ("clean_holdout", v[1], mho)):
            rows.append({"ts": ts, "id": hid, "segment": seg, "verdict": verdict, "metrics": js(m), "data": DATA,
                         "note": NOTE + ("; " + note if note else "")})

    ph = R["ph"]
    a = ph["H-IN2-01"]
    add("H-IN2-01", a["verdict"], {"events": _m(a["IS"]), "tier3a": a["tier3a"], "gspc_1970_2002": _m(a["gspc_1970_2002"]),
                                   "gspc_2003_2026H1": _m(a["gspc_2003_2026H1"]), "per_decade": a["per_decade_ivv"], "daily": _m(a["daily"]["IS"]),
                                   "dsr": a["dsr"]},
        {"events": _m(a["HO"]), "ho_events": a["ho_events"]}, "event-level t; units: episode return net 2 bp")
    b = ph["H-IN2-02"]
    add("H-IN2-02", b["verdict"], {k: b[k] for k in ("obs", "null_mean", "null_p95", "p")}, {})
    c = ph["H-IN2-03"]
    nb = c["neighbourhood"]
    add("H-IN2-03", c["verdict"], {"positive": nb["positive"], "cells": nb["cells"], "avg": _m(nb["avg"]["IS"]), "cell_means": nb["cell_means"],
                                   "btc": _m(c["btc_IS"])}, {"avg": _m(nb["avg"]["HO"]), "btc": _m(c["btc_HO"])})
    v = R["vaa"]
    a = v["H-IN2-04"]
    add("H-IN2-04", a["verdict"], {"sharpe_diff": a["sharpe_diff_IS"], "excess": _m(a["excess"]["IS"]), "b6040": _m(a["b6040_excess"]["IS"]),
                                   "max_dd": a["max_dd"], "max_dd_6040": a["max_dd_6040"], "tier3a": a["tier3a"], "dsr": a["dsr"]},
        {"sharpe_diff": a["sharpe_diff_HO"], "excess": _m(a["excess"]["HO"])})
    a = v["H-IN2-05"]
    add("H-IN2-05", a["verdict"], {k: a[k] for k in ("vaa_null_random", "vaa_null_randomall")}, {})
    a = v["H-IN2-06"]
    add("H-IN2-06", a["verdict"], {k: a[k] for k in ("cells_sharpe_IS", "b6040_sharpe_IS", "positive", "cells", "avg_vs_6040")}, {})
    ct = R["ct"]
    a = ct["H-IN2-07"]
    add("H-IN2-07", a["verdict"], {"stats": _m(a["stats"]["IS"]), "tier3a": a["tier3a"], "sharpe_tilt": a["sharpe_tilt_IS"],
                                   "sharpe_fixed": a["sharpe_fixed_IS"], "tilt_vs_fixed": a["tilt_vs_fixed_sharpe"], "dsr": a["dsr"]},
        {"stats": _m(a["stats"]["HO"])}, "units: daily return of the overlay (tilt - fixed)")
    a = ct["H-IN2-08"]
    add("H-IN2-08", a["verdict"], {k: a[k] for k in ("obs", "null_mean", "null_p95", "p")}, {}, "side-randomised tilt null")
    nb = ct["H-IN2-09"]["neighbourhood"]
    add("H-IN2-09", ct["H-IN2-09"]["verdict"], {"positive": nb["positive"], "cells": nb["cells"], "avg": _m(nb["avg"]["IS"]), "cell_means": nb["cell_means"]},
        {"avg": _m(nb["avg"]["HO"])})
    q = R["qh"]
    a = q["H-IN2-10"]
    add("H-IN2-10", a["verdict"], {"note": "no in-sample data (flow_3s starts 2026-11-07)"},
        {"slope": a["HO"], "tier3a": a["tier3a"], "placebo": a["placebo_w60_h4"], "cells": a["cells"], "events": a["events"]},
        "clean holdout only; units: slope of horizon-sd-scaled forward return on OI")
    a = q["H-IN2-11"]
    add("H-IN2-11", a["verdict"], {"note": "no in-sample data"}, {"diff": a["HO"]})
    a = q["H-IN2-12"]
    add("H-IN2-12", a["verdict"], {"note": "no in-sample data"},
        {k: a[k] for k in ("positive", "cells", "avg", "strategy_net", "strategy_gross", "null_mean", "null_p")}, "side-randomised strategy null (1,000)")
    g = R["gtt"]
    a = g["H-IN2-13"]
    add("H-IN2-13", a["verdict"], {"stats": _m(a["stats"]["IS"]), "per_decade": a["per_decade"], "ivv_2000plus": _m(a["ivv_2000plus_diff"]["IS"]),
                                   "excess_gtt": _m(a["excess_gtt"]["IS"]), "excess_sma10": _m(a["excess_sma10"]["IS"]), "excess_bh": _m(a["excess_bh"]["IS"]),
                                   "max_dd": a["max_dd"], "share_U_bad": a["share_U_bad"], "dsr": a["dsr"]},
        {"stats": _m(a["stats"]["HO"]), "ivv": _m(a["ivv_2000plus_diff"]["HO"])},
        "UNRATE / PAYEMS ALFRED vintages (lake) replace INDPRO / RRSFS (FRED-MD unreachable); ^GSPC price index")
    a = g["H-IN2-14"]
    add("H-IN2-14", a["verdict"], {k: a[k] for k in ("obs", "null_mean", "null_p95", "p")}, {}, "time-shifted macro placebo (>= 24 months)")
    a = g["H-IN2-15"]
    nb = a["neighbourhood"]
    add("H-IN2-15", a["verdict"], {"positive": nb["positive"], "cells": nb["cells"], "avg": _m(nb["avg"]["IS"]), "cell_means": nb["cell_means"],
                                   "gtt_excess": _m(a["gtt_excess"]["IS"]), "tier3a_excess": a["tier3a_excess"], "vs_bh": a["sharpe_gtt_vs_bh_IS"]},
        {"avg": _m(nb["avg"]["HO"]), "gtt_excess": _m(a["gtt_excess"]["HO"])})
    cal = R["cal"]
    add("H-IN2-16", cal["H-IN2-16"]["verdict"], {"n_bh_pass": cal["n_bh_pass"], "n_rw_pass": cal["n_rw_pass"], "discoveries": cal["discoveries"],
                                                "cells": {k: {kk: v[kk] for kk in ("mean_IS", "t_IS", "bh_q", "rw_p", "placebo_p", "coins_same_sign",
                                                                                   "bybit_mean_IS", "nb_same_sign", "gates", "discovery")}
                                                          for k, v in cal["cells"].items()}, "cost_rt": cal["cost_rt"]}, {})
    a = cal["H-IN2-17"]
    add("H-IN2-17", a["verdict"], {}, {k: a[k] for k in a if k != "verdict"})
    mg = {k: v for k, v in R["marginal"].items() if not k.startswith("_")}
    places = {k: bool(v.get("dSharpe", -1) > 0 and v.get("p_gain_le0", 1) < 0.15 and v.get("dSharpe_gated", -1) > 0) for k, v in mg.items()}
    tier = {"ph_ivv": ph["H-IN2-01"]["tier3a"], "vaa_excess": v["H-IN2-04"]["tier3a"], "ct_overlay": ct["H-IN2-07"]["tier3a"],
            "gtt_excess": g["H-IN2-15"]["tier3a_excess"], "cal_book": cal["H-IN2-17"].get("tier3a", False)}
    sup = any(places.get(k) and tier.get(k, False) for k in mg)
    add("H-IN2-18", ("supports" if sup else "inconclusive", "inconclusive"),
        {"earns_place": places, "tier3a": tier,
         "per_stream": {k: {kk: x.get(kk) for kk in ("days", "corr_book", "corr_crypto", "corr_fut", "sharpe_book", "sharpe_B1", "dSharpe",
                                                    "p_gain_le0", "dSharpe_gated", "gate_on_share", "IS_dSharpe", "floored")} for k, x in mg.items()}},
        {k: x.get("HO_dSharpe") for k, x in mg.items()})
    return rows


def main() -> None:
    rows = build_rows()
    out = D2 / "rows.jsonl"
    out.write_text("".join(json.dumps(r, default=float) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "rows ->", out)


if __name__ == "__main__":
    main()
