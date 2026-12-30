"""FUNDVEN tests (block FUNDVEN in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/fundven/premise.json exists with every check passed, and stops if an input's hash differs from the premise's.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name fundven --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundven.run [tab arith feed verdicts]
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D


def _inputs_unchanged(pr: dict) -> dict:
    from ai_trader.research.funddecay import data as FDD
    from ai_trader.research.fundtot import common as FC
    from ai_trader.research.fundtot import data as FD

    now = {"allperp_manifest": FDD.manifest(), "eligible_sha256": FC.file_sha(FD.FD / "eligible.parquet"), "bn_origins_sha256": FC.file_sha(FD.BN_ORIGINS),
           "dbt_rows_sha256": FC.file_sha(FD.FD / "dbt_rows.parquet"), "er_fund_sha256": FC.file_sha(FD.ER_FUND),
           "res_total_sha256": FC.file_sha(FC.OUT / "res_total.json")}
    bad = [k for k in now if now[k] != pr["inputs"][k]]
    if bad:
        raise SystemExit(f"FUNDVEN: inputs differ from the premise's: {bad}")
    return now


def _mx(*p):
    q = [x for x in p if x is not None]
    return max(q) if q and len(q) == len(p) else None


def _ln(a: float, b: float) -> float | None:
    return math.log(a / b) if a > 0 and b > 0 else None


def comparators(df: pl.DataFrame, ml, horizon: str = "24h") -> dict:
    """L at the constants 0.85 / 0.58 / 0.40 over the rows of the test months (descriptive)."""
    lo, hi = ml[0][0], ml[-1][1]
    x = df.filter((pl.col("t") >= lo) & (pl.col("t") < hi))
    out = {}
    for phi in (C.PHI_DESK, C.PHI_T, C.PHI_MED):
        a = D.arrays(x, horizon, phi)
        out[f"L_{phi:.2f}"] = _ln(float(a["num"].sum()), float(a["cost"].sum()))
    return out


def month_table(tab: dict, ml) -> list[dict]:
    out = []
    for k, (a, _) in enumerate(ml):
        m = tab["month"] == k
        if m.any():
            out.append({"month": C.iso(a)[:7], "rows": int(m.sum()), "L": _ln(float(tab["num"][m].sum()), float(tab["den"][m].sum())),
                        "mean_table_ratio": float(np.mean(tab["ratio"][m]))})
    return out


def tab() -> dict:
    pr = C.gate()
    inputs = _inputs_unchanged(pr)
    F = {v: D.venue_rows(v) for v in ("bn", "by")}
    segs = {}
    for k, (sg, (v, ml)) in enumerate(C.SEG.items()):
        t = D.segment_table(F[v], ml)
        s = C.seg_test(t, C.SEED + 10 + 10 * k)
        s["comparators"] = comparators(F[v], ml)
        s["by_month"] = month_table(t, ml)
        s["level_share"] = {q: n / max(t["counts"]["rows"], 1) for q, n in t["counts"]["level"].items()}
        segs[sg] = s
    ip = all(segs[s]["part"]["pass"] for s in C.IS_SEGS)
    ic = any(segs[s]["part"]["contra"] for s in C.IS_SEGS)
    hp = all(segs[s]["part"]["pass"] for s in C.HO_SEGS)
    hc = any(segs[s]["part"]["contra"] for s in C.HO_SEGS)
    vi, vh, ov = C.std_verdict(ip, ic, hp, hc)
    res = {"inputs": inputs, "segments": segs, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
           "decisive_p_is": _mx(*(segs[s]["part"]["decisive_p"] for s in C.IS_SEGS)), "decisive_p_ho": _mx(*(segs[s]["part"]["decisive_p"] for s in C.HO_SEGS)),
           "decisive_p_analytic": _mx(*(segs[s]["part"]["decisive_p_analytic"] for s in C.SEG))}
    res["decisive_p"] = _mx(res["decisive_p_is"], res["decisive_p_ho"])
    C.log("OSA-FUNDTAB-ROLL", ov, {s: (round(segs[s]["part"]["L"], 3), segs[s]["month"]["ci90"], segs[s]["symbol"]["ci90"], segs[s]["part"]["pass"], segs[s]["part"]["contra"])
                                   for s in segs})
    C.save("res_tab.json", res)
    # ---------------------------------------------------------------- arms (descriptive, never the verdict)
    arms: dict = {}
    for w in (30, 180):
        arms[f"window_{w}d"] = {}
        for k, (sg, (v, ml)) in enumerate(C.SEG.items()):
            t = D.segment_table(F[v], ml, window_d=w)
            s = C.seg_test(t, C.SEED + 400 + k, B=500)
            arms[f"window_{w}d"][sg] = {"L": s["part"]["L"], "ci_month": s["month"]["ci90"], "ci_symbol": s["symbol"]["ci90"], "pass": s["part"]["pass"],
                                        "contra": s["part"]["contra"], "rows": s["rows"]}
    arms["horizon_7d"] = {}
    for k, (sg, (v, ml)) in enumerate(C.SEG.items()):
        t = D.segment_table(F[v], ml, horizon="7d")
        s = C.seg_test(t, C.SEED + 500 + k, B=500)
        arms["horizon_7d"][sg] = {"L": s["part"]["L"], "ci_month": s["month"]["ci90"], "ci_symbol": s["symbol"]["ci90"], "pass": s["part"]["pass"],
                                  "contra": s["part"]["contra"], "rows": s["rows"], "comparators": comparators(F[v], ml, "7d")}
    arms["by_interval"] = {}
    for sg, (v, ml) in C.SEG.items():
        t = D.segment_table(F[v], ml)
        a = D.arrays(F[v])
        lo, hi = ml[0][0], ml[-1][1]
        iv_scored = a["iv"][(a["t"] >= lo) & (a["t"] < hi)]
        # rows of table_rows keep the input order within each month; recover the interval of each scored row
        ivs = []
        for (m0, m1) in ml:
            mm = (a["t"] >= m0) & (a["t"] < m1)
            ivs.append(a["iv"][mm])
        ivc = np.concatenate(ivs) if ivs else np.array([])
        cell = {}
        if len(ivc) == len(t["num"]):
            for c in np.unique(ivc):
                m = ivc == c
                cell[str(c)] = {"rows": int(m.sum()), "L": _ln(float(t["num"][m].sum()), float(t["den"][m].sum()))}
        arms["by_interval"][sg] = cell | {"rows_in_months": int(len(iv_scored))}
    t = D.segment_table(F["by"], C.months(2026, 12, 2026, 12))
    arms["bybit_2026_12_partial"] = C.seg_test(t, C.SEED + 600, B=500)["part"] if len(t["num"]) >= 30 else {"rows": int(len(t["num"]))}
    try:
        from ai_trader.research.fundtot import data as FD

        DR = FD.deribit().filter(pl.col("E085") > 0)
        DR = D.with_e168(DR.select([c for c in D.COLS if c in DR.columns]).sort(["t", "symbol"]))
        ml = C.months(2020, 1, 2026, 12)
        t = D.segment_table(DR, ml)
        arms["deribit_all_months"] = {"rows": int(len(t["num"])), "L": _ln(float(t["num"].sum()), float(t["den"].sum())) if len(t["num"]) else None,
                                      "L_085": comparators(DR, ml).get("L_0.85")}
    except Exception as e:  # noqa: BLE001 - an arm never stops the run
        arms["deribit_all_months"] = {"error": repr(e)}
    res["arms"] = arms
    C.save("res_tab.json", res)
    return res


# ======================================================================================================= D-FUNDVEN-ARITH
def _rank_change_share(df: pl.DataFrame, c0: np.ndarray, c1: np.ndarray) -> dict:
    """Within each origin day, the share of rows whose rank by printed 24 h cost changes between two options, and the mean
    within-day Spearman (days with >= 5 rows)."""
    from scipy.stats import rankdata, spearmanr

    day = df["t"].to_numpy() // C.DAY
    ch, n, rhos = 0, 0, []
    for d in np.unique(day):
        m = day == d
        if m.sum() < 5:
            continue
        r0, r1 = rankdata(c0[m], method="ordinal"), rankdata(c1[m], method="ordinal")
        ch += int((r0 != r1).sum())
        n += int(m.sum())
        rhos.append(spearmanr(c0[m], c1[m])[0])
    return {"rows": n, "rank_change_share": ch / n if n else None, "mean_within_day_spearman": float(np.nanmean(rhos)) if rhos else None, "days": len(rhos)}


def arith() -> dict:
    pr = C.gate()
    _inputs_unchanged(pr)
    F = {v: D.venue_rows(v) for v in ("bn", "by")}
    out = {"options": {"a_venue_constant": "Bybit 0.58 / Binance 0.75", "b_desk_bound": 0.85, "c_trailing_table": "OSA-FUNDTAB-ROLL's table", "d_median": 0.40}}
    for v, sg in (("by", "BYHO"), ("bn", "BNHO")):
        ml = C.SEG[sg][1]
        x = F[v].filter((pl.col("t") >= ml[0][0]) & (pl.col("t") < ml[-1][1])).sort(["t", "symbol"])
        a85 = D.arrays(x, "24h")
        t = D.segment_table(F[v], ml)
        if len(t["den"]) != x.height:
            raise SystemExit("D-FUNDVEN-ARITH: table rows do not align with the segment rows")
        # table_rows walks months in order and keeps each month's rows in input order: realign to x's order (sorted by t, symbol)
        opts = {"b_desk_bound": a85["cost"], "a_venue_constant": D.arrays(x, "24h", C.PHI_T if v == "by" else C.PHI_BN)["cost"],
                "d_median": D.arrays(x, "24h", C.PHI_MED)["cost"], "c_trailing_table": t["den"]}
        num = a85["num"]
        row = {}
        for k, c in opts.items():
            row[k] = {"ln_sum_cost_vs_085": _ln(float(c.sum()), float(a85["cost"].sum())), "median_multiplier_vs_085": float(np.median(c / a85["cost"])),
                      "L_realised_vs_option": _ln(float(num.sum()), float(c.sum())), "rank": _rank_change_share(x, a85["cost"], c),
                      "ann_pct_mean_printed": float(np.mean(c) * 100 * 365)}
        out[sg] = row
        C.log(f"D-FUNDVEN-ARITH {sg}:", {k: (round(r["ln_sum_cost_vs_085"] or 0, 3), round(r["L_realised_vs_option"] or 0, 3), round(r["rank"]["rank_change_share"] or 0, 3))
                                          for k, r in row.items()})
    out["ws16_funding_term"] = ("WS16's E[R] funding term is TRENDCOST's trailing-365-day per-side mean of realised F_R (no phi): every option changes it by 0; "
                                "a printed-cost term would need the print at entry, which er_fund does not hold")
    out["d_er_gate_net_arm_c"] = "D-ER-GATE-NET's arm (c) subtracts the measured per-side F_R mean (liqall.booknet.d_er_gate_net): no phi enters, change 0"
    out["xs_flags"] = "desk.xs prints decay_24h_pct / ann_pct_decay_24h for display only (desk.snapshot); no rank, flag or gate reads them: flag change 0"
    out["result"] = "descriptive"
    C.save("res_arith.json", out)
    return out


# ======================================================================================================= D-BNFUND-FEED
def feed() -> dict:
    import os

    from ai_trader.research.repl2b import common as RC

    arch = sorted(RC.BNF.glob("*.parquet"))
    rest = sorted(D.BNF_REST.glob("*.parquet"))
    last_a = {p.stem: int(pl.read_parquet(p, columns=["ts"])["ts"].max()) for p in arch}
    last_r = {p.stem: int(pl.read_parquet(p, columns=["ts"])["ts"].max()) for p in rest}
    prints_month = []
    for p in arch:
        d = pl.read_parquet(p, columns=["ts"]).filter((pl.col("ts") >= C.ms(2026, 11, 1)) & (pl.col("ts") < C.ms(2026, 12, 1)))
        prints_month.append(d.height)
    size_a = sum(p.stat().st_size for p in arch)
    size_r = sum(p.stat().st_size for p in rest)
    n_rows = sum(pl.read_parquet(p, columns=["ts"]).height for p in arch)
    sched = []
    for root in ("scripts", os.path.join("src", "ai_trader", "desk"), os.path.join("src", "ai_trader", "live")):
        for dp, _, fs in os.walk(C.ROOT / root):
            for f in fs:
                if f.endswith((".py", ".sh", ".ps1")):
                    txt = (C.ROOT / dp / f).read_text(encoding="utf-8", errors="ignore")
                    if "bnrefresh" in txt or "relx_data" in txt:
                        sched.append(str((C.ROOT / dp / f).relative_to(C.ROOT)).replace("\\", "/"))
    vals_a = np.array(list(last_a.values()))
    vals_r = np.array(list(last_r.values())) if last_r else np.array([], np.int64)
    out = {"archive_symbols": len(arch), "rest_symbols": len(rest), "archive_last_print_mode": C.iso(int(np.bincount((vals_a // C.H1).astype(np.int64) - int(vals_a.min() // C.H1)).argmax() * C.H1 + (vals_a.min() // C.H1) * C.H1)),
           "archive_last_print_max": C.iso(int(vals_a.max())), "archive_symbols_ending_2026_11_30": int((vals_a >= C.ms(2026, 11, 30)).sum()),
           "rest_last_print_max": C.iso(int(vals_r.max())) if len(vals_r) else None, "rest_last_print_min": C.iso(int(vals_r.min())) if len(vals_r) else None,
           "archive_bytes": size_a, "rest_bytes": size_r, "archive_rows": n_rows, "bytes_per_row": size_a / max(n_rows, 1),
           "prints_2026_11": int(sum(prints_month)), "est_bytes_per_month": int(sum(prints_month) * size_a / max(n_rows, 1)),
           "est_bytes_2027H1": int(6 * sum(prints_month) * size_a / max(n_rows, 1)),
           "refresh_tools": ["ai_trader.research.relx_data funding (monthly checksummed archives)", "ai_trader.research.bnrefresh funding (REST top-up of the current month)"],
           "scheduled_callers_in_scripts_desk_live": sched,
           "osa_fphi_bn_l_without_refresh": "run false (data-failed rule): fewer than 80 % of the symbols with prints in 2026-11 reach 2027-06-30",
           "result": "descriptive"}
    C.save("res_feed.json", out)
    C.log("D-BNFUND-FEED", {k: v for k, v in out.items() if k not in ("refresh_tools",)})
    return out


# ======================================================================================================= verdicts
def verdicts() -> dict:
    from ai_trader.research import ledger

    r = C.load("res_tab.json")
    lf = ledger.family_of("DESKAUD")
    nt = {"DESKAUD": {"ledger_family": lf, "n": ledger.n_trials(lf)}, "PROGRAM": {"ledger_family": "PROGRAM", "n": ledger.n_trials("PROGRAM")}}
    hid = C.PRIMARY
    ids = {hid: {"verdicts": r["segment_verdicts"] | {"overall": r["verdict"]}, "decisive_p": r["decisive_p"], "decisive_p_analytic": r["decisive_p_analytic"],
                 "ledger_family": lf, "sidak": {"family": C.sidak(r["decisive_p"], nt["DESKAUD"]["n"]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]["n"])}}}
    out = {"ids": ids, "n_trials": nt}
    C.save("verdicts.json", out)
    C.log("verdicts", ids, nt)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:] or ["tab", "arith", "feed", "verdicts"]:
        {"tab": tab, "arith": arith, "feed": feed, "verdicts": verdicts}[p]()
