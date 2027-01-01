"""D-KNOWNTS-RERUN: the per-id table from the runners' outputs (pure reading of data/research/dchk19b/*.json).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.dchk19b.assemble

Per id: programme, recorded rows (origin), whether B reproduces the frozen output exactly, the code's verdict and headline
statistic under B, W, D (or the 'Da' arm where the frozen code refuses D), and flags: flip_W (W verdict != B verdict),
flip_D (D or Da verdict != B verdict), stat_changed_W / _D. Output: data/research/dchk19b/table.json.
"""

from __future__ import annotations

from . import common as C

IDS16 = ("AUD-DVOL-LABEL", "MEC-FNG-PRICE", "REP-FREAD-DBT", "REP-FCAP-DBT", "H-ED-1", "H-ED-2", "H-ED-3", "H-ED-4", "H-F1", "H-F3",
         "H-F4", "H-S3", "H-VC7", "H-PAN6", "H-AN1", "H-AN2")
SOURCE = {"H-AN1": "unt_analogs", "H-AN2": "unt_analogs", "H-S3": "unt_events", "H-VC7": "unt_events", "H-PAN6": "unt_pan6",
          "H-F1": "unt_flow", "H-F3": "unt_flow", "H-F4": "unt_flow", "AUD-DVOL-LABEL": "feedqa", "MEC-FNG-PRICE": "feedqa",
          "REP-FCAP-DBT": "dbtfund", "REP-FREAD-DBT": "dbtfund"}


def _r(x, n=4):
    return None if x is None else (round(x, n) if isinstance(x, float) else x)


def headline(hid: str, v: dict) -> tuple[object, dict] | None:
    """(verdict as the code returns it, headline statistic) of one view's output for one id."""
    if not v or "refused_by_frozen_code" in v:
        return None
    if hid == "H-AN1":
        a = v["H-AN1"]
        h = a["clean_holdout"]
        return a["verdict"], {"ho_n": h["n"], "ho_mean_d_qlike": _r(h["mean_d"]), "ho_t": _r(h["t"]), "is_t": _r(a["llm_in_sample"]["t"])}
    if hid == "H-AN2":
        a = v["H-AN2"]
        return a["verdict"], {f"ho_{arm}": {"n": a["arms"][arm]["clean_holdout"]["n"], "hit_analog": _r(a["arms"][arm]["clean_holdout"]["hit_analog"]),
                                            "hit_base": _r(a["arms"][arm]["clean_holdout"]["hit_base"]), "holm_p": _r(a["holm_ho"].get(arm))}
                              for arm in a["arms"]}
    if hid == "H-S3":
        a = v["H-S3"]
        return a["verdict"], {"low_mean": _r(a["low"]["mean"]), "low_p_lt": _r(a["low"]["p_lt"]), "low_events": a["low"]["n_events"],
                              "nh_mean": _r(a["normal_high"]["mean"]), "nh_p_lt": _r(a["normal_high"]["p_lt"]), "n_events": a["n_events"],
                              "last_bar": a["last_bar"]}
    if hid == "H-VC7":
        a = v["H-VC7"]
        return a["verdict"], {"p_against": _r(a["p_against"]), "k": a["k"], "n": a["n"], "p_gt_exact": _r(a["p_gt_exact"]), "z": _r(a["binom_z_vs_052"]),
                              "eligible_last": a["eligible_last"]}
    if hid == "H-PAN6":
        ps = v["per_sector"]
        return v["verdict"], {"n_ho_pass": v["n_ho_pass"], "n_is_pass": v["n_is_pass"],
                              "ho": {s: {"sum": _r(ps[s]["clean_holdout"]["sum"]), "t": _r(ps[s]["clean_holdout"]["t"], 3), "n": ps[s]["clean_holdout"]["n"]} for s in ps}}
    if hid == "H-F1":
        a = v["H-F1"]
        return a["verdict"], {"n_pass_A": a["n_pass_A"], "n_pass_B": a["n_pass_B"], "median_tpred_A": _r(a["median_tpred_A"]),
                              "pooled_t_pred5": {p: _r(a["pooled"][p]["t_pred5"]) for p in ("A", "B")}}
    if hid == "H-F3":
        a = v["H-F3"]
        return a["verdict"], {p: {h: {"mean": _r(a[p][h]["mean"]), "t": _r(a[p][h]["t"], 3), "n": a[p][h]["n"]} for h in ("h5", "h15", "h30", "h60") if h in a[p]}
                              | {"n_events": a[p].get("n_events")} for p in ("A", "B")}
    if hid == "H-F4":
        a = v["H-F4"]
        return a["verdict"], {p: {"D1": _r(a[p]["D1"]), "D1_p_lt": _r(a[p]["D1_p_lt"]), "D2": _r(a[p]["D2"], 3)} for p in ("A", "B")}
    if hid == "AUD-DVOL-LABEL":
        a = v["AUD-DVOL-LABEL"]
        return a["verdict"], {c: {k: _r(a["cells"][f"{c}_HO"][k]) for k in ("agreement", "lb95", "ub95", "n_either", "days")} for c in ("BTC", "ETH")} | (
            {"usable": a["usable"]} if "usable" in a else {})
    if hid == "MEC-FNG-PRICE":
        a = v["MEC-FNG-PRICE"]
        h = a["eras"]["HO"]
        return a["verdict"], {k: _r(h[k]) for k in ("n", "r2", "lb90", "ub90", "pass")}
    if hid == "REP-FCAP-DBT":
        a = v["REP-FCAP-DBT"]
        h = a["parts"]["HO"]
        return a["segment_verdicts"], {"ho_mean_gain": _r(h["mean"], 5), "ho_decisive_p": _r(h["decisive_p"]), "ho_skill": _r(h["skill"]), "ho_origins": h["origins"]}
    if hid == "REP-FREAD-DBT":
        a = v["REP-FREAD-DBT"]
        h = a["parts"]["HO"]
        return a["segment_verdicts"], {"ho_median": _r(h["median"]), "ho_p_reg": _r(h["p_reg"]), "ho_n": h["n"]}
    raise KeyError(hid)


def frozen_view(hid: str, fz: dict) -> dict:
    """The frozen output in the runners' view layout (for the B == frozen check)."""
    src = SOURCE[hid]
    if src == "feedqa":
        return fz
    if src == "dbtfund":
        return {"REP-FCAP-DBT": fz["fcap"], "REP-FREAD-DBT": fz["fread"]}
    return fz


def build() -> dict:
    rows = C.origin_rows(IDS16)
    rec = {}
    for r in rows:
        if r["ts"] >= "2026-11-15":
            rec.setdefault(r["id"], []).append({"segment": r["segment"], "verdict": r["verdict"], "ts": r["ts"][:19]})
    cache: dict = {}
    table = {}
    for hid in IDS16:
        e = {"recorded": rec.get(hid, [])}
        if hid.startswith("H-ED-"):
            e.update({"programme": "UNTESTED-1 (from ECMDTW summary.json)", "rerun": "not re-run: ECMDTW's path reads data/research/pairs raw caches, never the "
                      "lake (import graph checked in tests/test_dchk19b.py); no late row can reach it", "flip_W": False, "flip_D": False,
                      "identical_by_construction": True})
            table[hid] = e
            continue
        src = SOURCE[hid]
        if src not in cache:
            try:
                cache[src] = C.load(f"{src}.json")
            except FileNotFoundError:
                cache[src] = None
        d = cache[src]
        if d is None or "views" not in d:
            e["rerun"] = "missing"
            table[hid] = e
            continue
        e["programme"] = {"unt": "UNTESTED-1", "fee": "FEEDQA", "dbt": "DBTFUND"}[src[:3]]
        vs = d["views"]
        hb = headline(hid, vs.get("B"))
        hf = headline(hid, frozen_view(hid, d.get("frozen", {}))) if d.get("frozen") else None
        def strip(h):
            return None if h is None else (h[0], {k: x for k, x in h[1].items() if k != "usable"})

        e["B_equals_frozen"] = bool(hb is not None and hf is not None and strip(hb) == strip(hf))
        if "B0" in vs:
            h0 = headline(hid, vs["B0"])
            e["B0_equals_frozen"] = bool(h0 is not None and hf is not None and strip(h0) == strip(hf))
        e["views"] = {}
        for name in ("B", "W", "D", "Da"):
            if name not in vs:
                continue
            h = headline(hid, vs[name])
            e["views"][name] = {"refused": vs[name]["refused_by_frozen_code"]} if h is None else {"verdict": h[0], "stat": h[1]}
        if hf is not None:
            e["frozen"] = {"verdict": hf[0], "stat": hf[1]}
        b = e["views"].get("B", {})
        w = e["views"].get("W", {})
        dd = e["views"].get("D", {})
        if "verdict" not in dd and "Da" in e["views"]:
            dd = e["views"]["Da"]
            e["D_used"] = "Da (D refused by the frozen code)"
        e["flip_W"] = bool(w.get("verdict") != b.get("verdict"))
        e["flip_D"] = bool("verdict" in dd and dd.get("verdict") != b.get("verdict"))
        e["stat_changed_W"] = bool(w.get("stat") != b.get("stat"))
        e["stat_changed_D"] = bool("stat" in dd and dd.get("stat") != b.get("stat"))
        e["counts"] = d.get("counts")
        table[hid] = e
    out = {"ids": table, "n_flip_W": sum(t.get("flip_W", False) for t in table.values()),
           "n_flip_D": sum(t.get("flip_D", False) for t in table.values()),
           "n_stat_changed_W": sum(t.get("stat_changed_W", False) for t in table.values()),
           "n_stat_changed_D": sum(t.get("stat_changed_D", False) for t in table.values()),
           "missing": [h for h, t in table.items() if t.get("rerun") == "missing"]}
    C.save("table.json", out)
    return out


if __name__ == "__main__":
    import json

    o = build()
    print(json.dumps({k: v for k, v in o.items() if k != "ids"}, indent=1))
    for h, t in o["ids"].items():
        print(h, {k: t.get(k) for k in ("B_equals_frozen", "B0_equals_frozen", "flip_W", "flip_D", "stat_changed_W", "stat_changed_D", "D_used", "rerun")})
