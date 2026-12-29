"""IP-1 later reads MEC-COL-STALL-L and MEC-COL-STALL-LV-L (registered with block INFRAUD; frozen with the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.infraud.later

The frozen MEC-COL-STALL statistic on January 2027: minute grid 2027-01-01 00:00 .. 2027-02-01 00:00 UTC, flow_1m with
known_ts < 2027-02-02 00:00, the collector logs, the connection map of settings.yaml at origin on the read date, and the
frozen primary universe (premise_liquid.json 'primary', symbols still configured). One segment (January): passes iff
>= 2,000 eligible symbol-hours on >= 10 days, lb95 > 0.5 % and p < 0.05; fails iff ub95 < 0.5 %. Refuses before
2027-02-02. Writes res_later.json."""

from __future__ import annotations

from datetime import UTC, datetime

from . import common as C
from . import premise as P
from . import stall as ST

L_T0, L_T1 = C.ms(2027, 1, 1), C.ms(2027, 2, 1)
L_AS_OF = C.ms(2027, 2, 2)


def read() -> dict:
    if datetime.now(UTC).timestamp() * 1000 < L_AS_OF:
        raise SystemExit("MEC-COL-STALL-L reads on or after 2027-02-02")
    P.T0, P.T1, P.M, P.SPLIT = L_T0, L_T1, (L_T1 - L_T0) // C.MIN, L_T1      # one segment
    C.AS_OF = L_AS_OF
    prim0 = C.load("premise_liquid.json")["primary"]
    G = P.build()
    prim = [s for s in prim0 if s in G["cats"]["linear"]["index"]]
    G["T0"], G["split"] = L_T0, L_T1
    from . import run as R

    out = {"universe": prim, "dropped": sorted(set(prim0) - set(prim))}
    for arm, which, seed in (("MEC-COL-STALL-L", "conn", 100), ("MEC-COL-STALL-LV-L", "lv", 110)):
        u = R.units(G, "linear", prim, which)
        g = u["r"] * 1000 + u["day"]
        cell = ST.share_cell(u["y"], g, u["day"], ST.SEED + seed)
        cell["verdict"] = "supports" if cell["pass"] else ("contradicts" if cell["fail"] else "inconclusive")
        out[arm] = cell
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(C.jsonable(read()), indent=1)[:3000])
