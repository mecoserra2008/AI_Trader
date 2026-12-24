"""COMPB marginal contribution (H-CB-M1) of the new streams + assembly of the enhancer / gate book results.

    python -m ai_trader.research.compb.analyse   -> data/research/compb/res/marginal.json
"""

from __future__ import annotations

import json

import pandas as pd

from ai_trader.research.compb import common as C


def run() -> dict:
    xvf = pd.read_parquet(C.OUT / "xvf_daily.parquet")
    prem = pd.read_parquet(C.OUT / "prem_daily.parquet")
    lst = pd.read_parquet(C.OUT / "list_daily.parquet")
    R = {g: json.loads((C.RES / f"{g}.json").read_text()) for g in ("xvf", "prem", "list", "stbl", "sax")}
    tier = {"XVF_U1": R["xvf"]["H-CB-XV1"]["tier3a"], "XVF_U2": R["xvf"]["H-CB-XV2"]["tier3a"],
            "KIMP_KF": R["prem"]["H-CB-KP1"]["BTC"]["tier3a"], "KIMP_KZ": R["prem"]["H-CB-KP2"]["BTC"]["tier3a"],
            "CBP": R["prem"]["H-CB-CB1"]["tier3a"], "LIST": R["list"]["H-CB-LS1"]["tier3a"]}
    streams = {"XVF_U1": xvf["U1"].dropna(), "XVF_U2": xvf["U2"].dropna(), "KIMP_KF": prem["KIMP_KF"], "KIMP_KZ": prem["KIMP_KZ"],
               "CBP": prem["CBP"], "LIST": lst["D1_H30_none"]}
    out = {"per_stream": {}, "tier3a": tier, "earns_place": {}}
    for k, s in streams.items():
        s = s.copy()
        s.index = pd.to_datetime(s.index)
        m = C.marginal(s, k)
        out["per_stream"][k] = m
        earn = bool(tier[k] and m.get("dSharpe", -1) > 0 and m.get("p_gain_le0", 1) < 0.15 and m.get("dSharpe_gated", -1) > 0)
        out["earns_place"][k] = earn
        print(k, {x: m.get(x) for x in ("days", "corr_book", "dSharpe", "p_gain_le0", "dSharpe_gated", "IS_dSharpe", "HO_dSharpe")},
              "floored", {x: m.get("floored", {}).get(x) for x in ("dSharpe", "p_gain_le0", "HO_dSharpe")}, flush=True)
    st1 = R["stbl"]["H-CB-ST1"]["cell"]["gain"]
    sx3 = R["sax"]["H-CB-SX3"]["E3"]
    sx6 = R["sax"]["H-CB-SX6"].get("gain")
    out["enhancers"] = {"STBL_G30": {"IS": st1["IS"], "HO": st1["HO"], "earns_place": R["stbl"]["H-CB-ST1"]["verdict"][0] == "supports"},
                        "SAX_E3": {"IS": sx3["IS"], "HO": sx3["HO"], "earns_place": R["sax"]["H-CB-SX3"]["verdict"][0] == "supports"},
                        "SAX_gates": ({"IS": sx6["IS"], "HO": sx6["HO"], "earns_place": False, "note": "IS-only discovery; HO gain negative"}
                                      if sx6 else None)}
    anyp = any(out["earns_place"].values()) or any(v and v.get("earns_place") for v in out["enhancers"].values())
    out["H-CB-M1"] = {"verdict": ["supports" if anyp else "inconclusive", "inconclusive"],
                      "HO_gains": {k: v.get("HO_dSharpe") for k, v in out["per_stream"].items()}}
    C.save("marginal", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.js({"earns": r["earns_place"], "M1": r["H-CB-M1"]})))
