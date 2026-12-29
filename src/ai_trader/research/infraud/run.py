"""MEC-COL-STALL registered statistics (block INFRAUD in research/hypotheses.yaml). Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name infraud --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.infraud.run

RB-1: refuses unless premise.gate() passes and every INFRAUD id is registered at origin (the registry is read from origin
in memory; research/hypotheses.yaml is not touched). Inputs: the premise's frozen masks (masks.npz, grid.json) and its
primary universe (premise_liquid.json). Writes res_primary.json, res_secondary.json, res_desc.json."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import common as C
from . import premise as P
from . import stall as ST

IDS = ("D-INFRAUD-0", "MEC-COL-STALL", "MEC-COL-STALL-LV", "MEC-COL-STALL-L", "MEC-COL-STALL-LV-L")
D8_SWITCH = C.ms(2026, 11, 28)            # descriptive only: hours before / after the D8 collector build (11-27)


def require() -> None:
    P.gate()
    reg = C.registry_patch()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def load_grid() -> dict:
    g = C.load("grid.json")
    z = np.load(C.OUT / "masks.npz")
    m = int(g["M"])

    def un(a):
        return np.unpackbits(a, axis=-1, count=m).astype(bool)

    cats = {c: {"symbols": g["symbols"][c], "index": {s: i for i, s in enumerate(g["symbols"][c])}} for c in P.CATS}
    return {"conns": g["conns"], "cats": cats, "row": {c: un(z[f"row_{c}"]) for c in P.CATS}, "act": {c: un(z[f"act_{c}"]) for c in P.CATS},
            "live": un(z["live"]), "up": {c: un(z[f"up_{c}"]) for c in P.CATS}, "T0": int(g["T0"]), "split": int(g["split"])}


def units(G: dict, cat: str, symbols: list[str], which: str, literal: bool = False) -> dict:
    """Flat symbol-hour units for the given symbols: y (event), sym, day, part ('A' / 'B'), hour; plus the silent-and-eligible
    matrix for run lengths. which = 'conn' (primary eligibility) or 'lv' (liveness and process only). literal = the spec's
    literal arm (silent = no row only)."""
    lv, cn = P.eligibility(G, cat)
    el = cn if which == "conn" else lv
    idx = [G["cats"][cat]["index"][s] for s in symbols]
    sil = ~G["row"][cat][idx] if literal else ST.silent(G["row"][cat][idx], G["act"][cat][idx])
    e = el[idx]
    ev, eh, hrs = ST.hourly(ST.stall_pairs(sil, e), e, G["T0"])
    r, h = np.nonzero(eh)
    hour = hrs[h]
    return {"y": ev[r, h].astype(float), "sym": np.array(symbols)[r], "r": r, "day": (hour - G["T0"]) // C.DAY,
            "part": np.where(hour < G["split"], "A", "B"), "hour": hour, "sil_el": sil & e}


def parts(u: dict, seed0: int) -> dict:
    out = {}
    for j, q in enumerate(("A", "B")):
        k = u["part"] == q
        g = u["r"][k] * 1000 + u["day"][k]
        cell = ST.share_cell(u["y"][k], g, u["day"][k], ST.SEED + seed0 + j)
        cell["per_symbol_events"] = dict(Counter(u["sym"][k][u["y"][k] > 0].tolist()).most_common(40))
        out[q] = cell
    return out


def shares(u: dict) -> dict:
    return {q: {"n": int((u["part"] == q).sum()), "events": int(u["y"][u["part"] == q].sum()),
                "share": float(u["y"][u["part"] == q].mean()) if (u["part"] == q).any() else None} for q in ("A", "B")}


def run_hist(sil_el: np.ndarray) -> dict:
    c = Counter()
    for row in sil_el:
        for n in ST.run_lengths(row):
            if n >= 2:
                c["2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-30" if n <= 30 else ">30"] += 1
    return dict(c)


def concurrency(u: dict, G: dict) -> dict:
    """Event hours: how many universe symbols share the hour, and the hours with the most events."""
    ev = u["hour"][u["y"] > 0]
    c = Counter(ev.tolist())
    dist = Counter(min(v, 10) for v in c.values())
    return {"event_hours": len(c), "symbols_per_event_hour": {("10+" if k == 10 else str(k)): v for k, v in sorted(dist.items())},
            "top_hours": [{"hour": C.iso(h), "symbols": n} for h, n in c.most_common(12)]}


def main() -> dict:
    require()
    G = load_grid()
    L = C.load("premise_liquid.json")
    prim = L["primary"]
    out = {}
    for arm, which, seed0 in (("primary", "conn", 0), ("secondary", "lv", 10)):
        u = units(G, "linear", prim, which)
        res = {"universe": prim, "n_symbols": len(prim), "parts": parts(u, seed0), "run_lengths_ge2": run_hist(u["sil_el"]),
               "concurrency": concurrency(u, G),
               "by_build": {k: {"n": int(m.sum()), "events": int(u["y"][m].sum()), "share": float(u["y"][m].mean()) if m.any() else None}
                            for k, m in (("before_D8", u["hour"] < D8_SWITCH), ("after_D8", u["hour"] >= D8_SWITCH))}}
        conn_l = P.conn_of(G["conns"], "linear")
        res["by_connection"] = {}
        for lab in sorted({conn_l[s]["label"] for s in prim}):
            k = np.isin(u["sym"], [s for s in prim if conn_l[s]["label"] == lab])
            res["by_connection"][lab] = {q: {"n": int((k & (u["part"] == q)).sum()), "events": int(u["y"][k & (u["part"] == q)].sum())} for q in ("A", "B")}
        C.save(f"res_{arm}.json", res)
        out[arm] = res
        C.log(arm, {q: (res["parts"][q]["share"], res["parts"][q].get("lb95"), res["parts"][q].get("ub95"), res["parts"][q]["n"]) for q in ("A", "B")})
    # descriptive arms (no tests): the spec's literal arm, other tiers, spot
    desc = {"literal_no_row_primary_conn": shares(units(G, "linear", prim, "conn", literal=True))}
    conn_l = P.conn_of(G["conns"], "linear")
    tiers: dict[str, list[str]] = {}
    for s in L["linear"]:
        tiers.setdefault(P.tier_of(conn_l[s]["stream"], "linear"), []).append(s)
    desc["tiers_activity_rule"] = {t: {"symbols": len(ss), "conn": shares(units(G, "linear", ss, "conn")), "lv": shares(units(G, "linear", ss, "lv"))}
                                   for t, ss in sorted(tiers.items())}
    if L["spot"]:
        desc["spot_liquid"] = {"symbols": len(L["spot"]), "conn": shares(units(G, "spot", L["spot"], "conn")), "lv": shares(units(G, "spot", L["spot"], "lv"))}
    C.save("res_desc.json", desc)
    out["desc"] = desc
    return out


if __name__ == "__main__":
    import json

    r = main()
    print(json.dumps(C.jsonable(r["desc"]), indent=1)[:3000])
