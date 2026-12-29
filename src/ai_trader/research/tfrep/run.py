"""TFREP runs (after the registration). RB-1: every step refuses unless D-TFREP-P's outputs exist with all checks passed and
the TFREP ids are in origin's registry.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name tfrep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfrep.run as1|ws05|lqpx|slip

Each step writes data/research/tfrep/res_<step>.json (and as1 the replica table as1_table.parquet).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import polars as pl

from . import common as C

IDS = ("D-TFREP-0", "REP-AS1-TF", "REP-WS05-10-TF", "MEC-TFOPEN-SLIP", "REP-LQPX-TF")


def require() -> None:
    C.gate()
    reg = C.registry_patch()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"TFREP: not registered yet on origin: {miss}")


def _stamp() -> dict:
    return {"computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION, "read_as_of": C.iso(C.READ_AS_OF)}


# ============================================================================ REP-AS1-TF
def run_as1() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    from . import as1 as A

    require()
    read_stats: dict = {}
    r, T = A.run_frozen(C.TF_AS1, loader=A.lake_loader(C.READ_AS_OF, read_stats), read_stats=read_stats)
    T.write_parquet(C.guard(C.OUT / "as1_table.parquet"), compression="zstd")
    pb = int(U.PART_B.timestamp() * 1000)
    mine = A.parent_stat(T, pb)
    res = _stamp() | {"symbols": list(C.TF_AS1), "read_stats": read_stats, "replica_vs_frozen": A.compare_parent(r, mine),
                      "parent": {p: {k: r[p][k] for k in ("h3", "h30", "h60", "h300", "n_events", "n_perps_t_gt2_both", "n_perps_t_lt_m2_both")}
                                 for p in ("A", "B", "all")},
                      "parent_verdict_rule_as_H_AS1": r["verdict"], "parent_per_symbol": r["per_symbol"],
                      "parent_per_perp_t": {p: r[p]["per_perp"] for p in ("A", "B")}}
    res["primary"] = A.stats_by_part(T, pb, 30, None, C.SEED, 0.1)
    res["arms"] = {arm: A.stats_by_part(T, pb, 30, arm, C.SEED + 100 * (i + 1), 0.1) for i, arm in enumerate(("cash", "off"))}
    res["horizons"] = {f"h{h}": A.stats_by_part(T, pb, h, None, C.SEED + 1000 + h, 0.1) for h in (60, 300)}
    # descriptive: per symbol (corrected point per part), commodity vs stock / ETF / forex
    R = A.corrected_rows(T, 30, None).with_columns(pl.Series("part", A.part_label(A.corrected_rows(T, 30, None)["hour"].to_numpy(), pb)))
    per = {}
    for s in C.TF_AS1:
        per[s] = {p: A.corrected_point(R.filter((pl.col("symbol") == s) & (pl.col("part") == p)))[0] for p in ("A", "B")}
    res["per_symbol_corrected_h30"] = per
    cls = {"commodity": list(C.COMMODITY), "forex": list(C.FOREX), "stock_etf": [s for s in C.TF_AS1 if s not in C.COMMODITY + C.FOREX]}
    res["by_class_h30"] = {k: {p: A.corrected_point(R.filter(pl.col("symbol").is_in(v) & (pl.col("part") == p)))[0] for p in ("A", "B")}
                           for k, v in cls.items()}
    C.save("res_as1.json", res)
    C.log("as1", json.dumps(C.jsonable({p: {k: res["primary"][p].get(k) for k in ("point", "lb95", "ub95", "p", "p_an")} for p in "AB"})))
    return res


# ============================================================================ REP-WS05-10-TF
def _an_p(r: dict) -> float:
    """The delta-method companion's one-sided p of RR > 1 (None -> 1.0: no evidence)."""
    a = r.get("analytic")
    v = a.get("p_gt") if isinstance(a, dict) else None
    return 1.0 if v is None else float(v)


def run_ws05() -> dict:
    from ai_trader.research.liqgate import np_ as LN

    from . import ws05 as W

    require()
    syms = W.tf_cluster_symbols()
    ev, infos = W.frozen_events(syms, outcome=True)
    ev.write_parquet(C.guard(C.OUT / "ws05_events_frozen.parquet"))
    es = W.session_events(syms, outcome=True)
    es.write_parquet(C.guard(C.OUT / "ws05_events_session.parquet"))
    res = _stamp() | {"symbols": syms, "infos": infos}
    for p in ("A", "B"):
        qf = LN.eligible(ev, p)
        qs = LN.eligible(es, p)
        fz, ss = LN.rr_stats(qf), LN.rr_stats(qs)
        gate_ok = qf.height >= 60
        ok, bad = W.part_rule(fz, ss, gate_ok)
        d = {"frozen": fz, "session": ss, "gate_episodes": qf.height, "gate_ok": gate_ok, "pass": ok, "fail": bad,
             "p": max(fz.get("p", 1.0), ss.get("p", 1.0)),
             "p_an": max(_an_p(fz), _an_p(ss))}
        # descriptive
        d["by_symbol_frozen"] = {s: LN.rr_stats(qf.filter(pl.col("symbol") == s)).get("rr") for s in sorted(qf["symbol"].unique().to_list())}
        d["without_soxl_frozen"] = LN.rr_stats(qf.filter(pl.col("symbol") != "SOXLUSDT"))
        d["without_soxl_session"] = LN.rr_stats(qs.filter(pl.col("symbol") != "SOXLUSDT"))
        d["commodity_frozen"] = LN.rr_stats(qf.filter(pl.col("symbol").is_in(list(C.COMMODITY))))
        d["stock_etf_frozen"] = LN.rr_stats(qf.filter(~pl.col("symbol").is_in(list(C.COMMODITY + C.FOREX))))
        d["cash_windows_session"] = LN.rr_stats(qs.filter(pl.col("cash_share") > 0.5))
        d["off_windows_session"] = LN.rr_stats(qs.filter(pl.col("cash_share") <= 0.5))
        d["session_min_cell_n_median"] = float(qs["min_cell_n"].median()) if qs.height else None
        res[p] = d
        C.log("ws05", p, fz.get("rr"), ss.get("rr"))
    C.save("res_ws05.json", res)
    return res


# ============================================================================ REP-LQPX-TF
def run_lqpx() -> dict:
    from . import lqpx as Q

    require()
    r = Q.run_lqpx(list(C.TF_ALL))
    res = _stamp() | {"frozen": r, "descriptive": Q.descriptive(Q.units_tf())}
    C.save("res_lqpx.json", res)
    C.log("lqpx", json.dumps(C.jsonable({p: {sd: r["parts"][p][sd]["median"] for sd in ("long", "short")} for p in "AB"})))
    return res


# ============================================================================ MEC-TFOPEN-SLIP
def run_slip() -> dict:
    from . import slip as S

    require()
    tf, _ = S.tradfi_sample()
    d = S.stock_etf(S.label(tf))
    om = S.window_mask(d, S.OPEN, "us_cash")
    pm = S.window_mask(d, S.PRE, "extended")
    d = d.with_columns(pl.Series("w_open", om), pl.Series("w_pre", pm))
    cash = d.filter(pl.col("session") == "us_cash")
    ext = d.filter(pl.col("session") == "extended")
    res = _stamp()
    res["open"] = {"pooled": S.ratio_cell(cash["S"].to_numpy(), cash["w_open"].to_numpy(), cash["dayi"].to_numpy(), C.SEED + 500, min_in=100, min_days=10)}
    for k, wp in (("week_even", 0), ("week_odd", 1)):
        q = cash.filter(pl.col("week_parity") == wp)
        res["open"][k] = S.ratio_cell(q["S"].to_numpy(), q["w_open"].to_numpy(), q["dayi"].to_numpy(), C.SEED + 510 + wp)
    for k, mp in (("Nov", "A"), ("Dec", "B")):
        q = cash.filter(pl.col("part") == mp)
        res["open"][k] = S.ratio_cell(q["S"].to_numpy(), q["w_open"].to_numpy(), q["dayi"].to_numpy(), C.SEED + 520 + (mp == "B"))
    for t, nm in ((1, "mid"), (2, "illiquid")):
        q = cash.filter(pl.col("tier") == t)
        res["open"][f"tier_{nm}"] = S.ratio_cell(q["S"].to_numpy(), q["w_open"].to_numpy(), q["dayi"].to_numpy(), C.SEED + 530 + t)
    gd = (cash.with_columns((pl.col("t_trig") // 1000).alias("sec")).group_by("symbol", "sec")
          .agg(pl.col("S").max(), pl.col("w_open").first(), pl.col("dayi").first()))
    res["open"]["dedup_symbol_second"] = S.ratio_cell(gd["S"].to_numpy(), gd["w_open"].to_numpy(), gd["dayi"].to_numpy(), C.SEED + 540)
    oo = cash.filter(pl.col("w_open"))
    res["open"]["top_symbols"] = [list(x) for x in oo.group_by("symbol").len().sort("len", descending=True).head(10).iter_rows()]
    res["open"]["top_day_share"] = float(oo.group_by("dayi").len()["len"].max() / max(oo.height, 1)) if oo.height else None
    res["pre"] = {"pooled": S.ratio_cell(ext["S"].to_numpy(), ext["w_pre"].to_numpy(), ext["dayi"].to_numpy(), C.SEED + 600, min_in=100, min_days=10)}
    for k, wp in (("week_even", 0), ("week_odd", 1)):
        q = ext.filter(pl.col("week_parity") == wp)
        res["pre"][k] = S.ratio_cell(q["S"].to_numpy(), q["w_pre"].to_numpy(), q["dayi"].to_numpy(), C.SEED + 610 + wp)
    res["holm_windows"] = C.holm({"open": res["open"]["pooled"].get("p"), "pre": res["pre"]["pooled"].get("p")})
    res["holm_windows_analytic"] = C.holm({"open": res["open"]["pooled"].get("p_an"), "pre": res["pre"]["pooled"].get("p_an")})
    C.save("res_slip.json", res)
    C.log("slip", res["open"]["pooled"].get("ratio"), res["open"]["pooled"].get("lb95"), res["pre"]["pooled"].get("ratio"))
    return res


STEPS = {"as1": run_as1, "ws05": run_ws05, "lqpx": run_lqpx, "slip": run_slip}

if __name__ == "__main__":
    STEPS[sys.argv[1]]()
