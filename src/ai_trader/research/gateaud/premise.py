"""D-GATEAUD-P: the charter-v3 premise step (PS-1), run BEFORE registration. Counts, mechanics and reproductions of the
live comparators only: no outcome statistic of any GATEAUD target is computed here.

    .venv/Scripts/python.exe -m ai_trader.research.gateaud.premise [d3|cap|corr|nu|jmp|ptp|all]

Writes data/research/gateaud/premise_<part>.json. Each part reports `checks` (name -> pass) and `counts`.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C


def _log(*a) -> None:
    print(*a, flush=True)


# ============================================================================ AUD-D3


def journal_gate_states() -> list[dict]:
    """Jump-gate states the live risk engine journaled (data/journal/live/*/risk_decision.jsonl): symbol, gates written_ms,
    ratio, baseline (mu), intensity, elevated."""
    import glob

    out, seen = [], set()

    def find(x):
        if isinstance(x, dict):
            if "jump_symbol" in x:
                return x
            for v in x.values():
                r = find(v)
                if r:
                    return r
        elif isinstance(x, list):
            for v in x:
                r = find(v)
                if r:
                    return r
        return None

    for f in sorted(glob.glob(str(C.ROOT / "data" / "journal" / "live" / "*" / "risk_decision.jsonl"))):
        for line in open(f, encoding="utf-8"):
            g = find(json.loads(line))
            if not g or not g.get("jump") or g["jump"].get("ratio") is None:
                continue
            key = (g.get("jump_symbol"), g.get("written_ms"))
            if key in seen:
                continue
            seen.add(key)
            j = g["jump"]
            out.append({"symbol": g["jump_symbol"], "written_ms": int(g["written_ms"]), "ratio": j.get("ratio"), "baseline": j.get("baseline"),
                        "intensity": j.get("intensity"), "elevated": j.get("elevated"), "source": j.get("source")})
    return out


def premise_d3() -> dict:
    from ai_trader.live import gates as G

    from . import d3

    res: dict = {"part": "AUD-D3", "checks": {}, "counts": {}, "notes": []}
    ws = pl.read_parquet(C.ROOT / "data" / "research" / "ws05" / "flow1m.parquet", columns=["minute"])
    fit_lo, fit_hi = int(ws["minute"].min()) * C.MIN, int(ws["minute"].max()) * C.MIN
    from ai_trader.research import ws05_tails as W

    res["counts"]["liq_mark_fit_panel"] = [C.iso(fit_lo), C.iso(fit_hi)]
    res["counts"]["self_excitation_fit"] = f"M4b / M5 cutoff fit on BTC lake 5m bars before {C.iso(int(W.CUTOFF_MS))} (hawkes_fits.json cutoff_fit)"
    res["checks"]["post_fit_after_liq_fit_end"] = bool(C.D3_A[0] > fit_hi)
    lj = json.loads((C.ROOT / "data" / "research" / "ws05" / "liq.json").read_text(encoding="utf-8"))
    res["checks"]["threshold_equals_liq_json_lag60"] = bool(abs(float(lj["marked_hawkes"]["excess_ratio_at_lag"]["60"]) - G.THRESHOLD) < 1e-12)
    m1 = d3.read_cache()
    res["counts"]["cache"] = {"files": len(d3.cache_files()), "rows": int(m1.height), "symbols": int(m1["symbol"].n_unique()),
                              "first": C.iso(int(m1["minute"].min()) * C.MIN), "last": C.iso(int(m1["minute"].max()) * C.MIN),
                              "minutes_n3_ge17_share": float((m1["n3"] >= 17).mean())}
    res["checks"]["cache_has_pool"] = sorted(m1["symbol"].unique().to_list()) == sorted(G.POOL)
    lo, hi = int(m1["minute"].min()) * C.MIN, (int(m1["minute"].max()) + 1) * C.MIN
    liq, linfo = d3.read_liq(lo - 31 * C.H1, hi, G.POOL)
    res["counts"]["liquidations"] = linfo
    rel = d3.releases_ms()
    _log("d3: replay ...")
    p, rp = d3.panel(m1, liq, rel, G.POOL, with_minutes=True)
    # (a) reproduce the journaled live states (mu and ratio at the decision minute; the gate's as_of is a few seconds
    # before written_ms, so the minute before is also tried)
    rep = []
    for s in journal_gate_states():
        if s["source"] not in (None, "own") or s["symbol"] not in G.POOL:
            continue
        m = s["written_ms"] // C.MIN
        best = None
        for mm in (m, m - 1):
            b = (mm * C.MIN) // G.B_MS * G.B_MS
            row = p.filter((pl.col("symbol") == s["symbol"]) & (pl.col("bin_ms") == b))
            r = rp.filter((pl.col("symbol") == s["symbol"]) & (pl.col("minute") == mm))
            if row.height and r.height:
                mu, ratio = float(row["mu"][0]), float(r["ratio"][0])
                err = abs(ratio - float(s["ratio"])) + abs(mu - float(s["baseline"])) / max(float(s["baseline"]), 1e-12)
                if best is None or err < best["err"]:
                    best = {"minute_utc": C.iso(mm * C.MIN), "ratio_replay": ratio, "mu_replay": mu, "err": err}
        rep.append({**{k: s[k] for k in ("symbol", "ratio", "baseline", "elevated")}, "written_utc": C.iso(s["written_ms"]), **(best or {})})
    ok = [r for r in rep if r.get("ratio_replay") is not None and abs(r["ratio_replay"] - r["ratio"]) <= 1e-3 * max(1.0, r["ratio"])
          and abs(r["mu_replay"] - r["baseline"]) <= 1e-3 * r["baseline"]]
    days = {r["written_utc"][:10] for r in ok}
    res["reproduce_journal"] = rep
    res["checks"]["journal_states_reproduced"] = bool(len(ok) == len(rep) and len(days) >= 3)
    res["counts"]["journal_states"] = {"n": len(rep), "reproduced": len(ok), "days": sorted(days)}
    # (c) state counts per part (no outcome)
    res["counts"]["part_A"] = d3.state_counts(p, *C.D3_A)
    res["counts"]["part_B"] = d3.state_counts(p, *C.D3_B)
    # (d) metric sanity: mu and ratio finiteness, zero-mu bins, an empty elevated set
    post = p.filter(pl.col("bin_ms") >= C.D3_A[0])
    res["counts"]["post_fit_bins_total"] = int(post.height)
    res["counts"]["post_fit_bins_invalid_share"] = float(1 - post["ok"].mean()) if post.height else None
    res["counts"]["mu_nonpositive_or_nan"] = int(post.filter(~(pl.col("mu").is_finite() & (pl.col("mu") > 0))).height)
    empty = d3.part_stats(p.head(0), *C.D3_A) if p.height else {}
    res["checks"]["empty_sample_safe"] = bool(empty.get("ratio_el") is None and empty.get("pass") is False)
    return res


# ============================================================================ AUD-CAP


def premise_cap() -> dict:
    from ai_trader.risk import stop_posterior as SP

    from . import cap

    res: dict = {"part": "AUD-CAP", "checks": {}, "counts": {}, "notes": []}
    doc = SP.read()
    w = doc["data"]["winners"]
    re_ = SP.compute(w, datetime.fromisoformat(doc["effective_from"]))
    res["counts"]["stop_cap_json"] = {"n": doc["n"], "applied": doc["applied_cap_sigma"], "recomputed": re_["applied_cap_sigma"]}
    res["checks"]["compute_reproduces_stop_cap_json"] = bool(abs(re_["applied_cap_sigma"] - doc["applied_cap_sigma"]) < 1e-9)
    p0 = SP.prior()
    res["checks"]["prior_q90_is_4"] = bool(abs(p0.quantile() - 4.0) < 1e-9)
    from ai_trader.agent import trend_sleeves as TS

    res["checks"]["stop_k_rule"] = bool(abs(TS.stop_k(3.9698878716756085) - 3.9698878716756085 * 0.99) < 1e-12 and TS.stop_k(5.0) == 4.0)
    _log("cap: stream ...")
    st = cap.load_stream()
    tr = cap.walk_constant(st, 4.0)
    tr = tr.with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.year().alias("year"))
    by = tr.group_by("year").agg(pl.len().alias("trades"), (pl.col("net_r") > 0).sum().alias("winners")).sort("year")
    res["counts"]["spec_A_stream_stop4"] = by.to_dicts()
    res["counts"]["symbols"] = st["symbols"]
    # reproduction: the constant-stop walk equals trend_sleeves.walk on every symbol
    res["checks"]["stepper_equals_trend_sleeves_walk"] = cap.check_walk_equal(st)
    return res


# ============================================================================ AUD-CORR


def premise_corr() -> dict:
    from . import corr

    res: dict = {"part": "AUD-CORR", "checks": {}, "counts": {}, "notes": []}
    cache = json.loads((C.ROOT / "data" / "live" / "corr_cache.json").read_text(encoding="utf-8"))
    tradfi = corr.tradfi_set()
    rows = []
    for sym, v in sorted(cache.items()):
        if sym in tradfi or v.get("corr") is None:
            continue
        t = int(v["ts_ms"])
        c, n = corr.corr_at(sym, t)
        rows.append({"symbol": sym, "ts": C.iso(t), "cache": v["corr"], "lake": c, "n": n, "diff": None if c is None else abs(c - v["corr"])})
    res["reproduce_corr_cache"] = rows
    good = [r for r in rows if r["diff"] is not None and r["diff"] <= 0.02]
    in_lake = [r for r in rows if r["n"] > 0]
    res["checks"]["corr_cache_reproduced"] = bool(len(good) >= 3 and len(good) == len(in_lake))
    res["counts"]["corr_cache_rows"] = {"crypto_rows": len(rows), "with_lake_1h_bars": len(in_lake), "within_0.02": len(good),
                                        "not_in_lake": [r["symbol"] for r in rows if r["n"] == 0],
                                        "max_diff": max((r["diff"] for r in rows if r["diff"] is not None), default=None)}
    _log("corr: panel ...")
    P = corr.load_panel()
    res["counts"]["universe"] = {"symbols": len(P["symbols"]), "hours": int(len(P["ts"]))}
    cls = corr.classify_all(P)
    for name, (lo, hi) in (("IS", C.CORR_IS), ("HO", C.CORR_HO)):
        q = cls.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi))
        res["counts"][name] = {"origins": int(q["origin"].n_unique()), "symbol_origins": int(q.height),
                               "non_btc_beta": int(q.filter(~pl.col("btc_beta")).height),
                               "unknown_counts_as_btc_beta": int(q.filter(pl.col("unknown")).height)}
    sec = corr.sector_overlap()
    res["counts"]["sectors"] = sec
    return res


# ============================================================================ AUD-NU


def premise_nu() -> dict:
    from ai_trader.risk import sigma as S

    from . import nu

    res: dict = {"part": "AUD-NU", "checks": {}, "counts": {}, "notes": []}
    res["counts"]["spec_in_force"] = {d: S.spec_in_force(datetime.fromisoformat(d).replace(tzinfo=UTC)) for d in ("2024-06-01", "2026-08-01", "2026-12-28")}
    res["checks"]["spec_in_force_robust_bc"] = all(v == "robust_bc" for v in res["counts"]["spec_in_force"].values())
    res["counts"]["nu_settings"] = S.settings()["nu"]
    res["checks"]["nu_matches"] = bool(abs(S.settings()["nu"]["4h"] - 3.53) < 1e-12 and abs(S.settings()["nu"]["1d"] - 3.57) < 1e-12)
    rep = nu.reproduce_points()
    res["reproduce_sigma_risk"] = rep
    res["checks"]["sigma_risk_reproduced"] = bool(len(rep) >= 6 and all(r["ok"] for r in rep))
    res["counts"]["implied_rates"] = {f"{h}_k{k}": C.t_tail(k, C.NU[h]) for h in ("4h", "1d") for k in C.NU_KS}
    res["counts"]["implied_rate_4h_k4_nu2.8"] = C.t_tail(4.0, 2.8)
    _log("nu: counts ...")
    res["counts"]["valid_bars"] = nu.counts()
    return res


# ============================================================================ TRT-JMP


def premise_jmp() -> dict:
    from . import jmp

    res: dict = {"part": "TRT-JMP", "checks": {}, "counts": {}, "notes": []}
    pr = jmp.proxy_check()
    res["proxy_check"] = pr
    res["checks"]["flow1m_close_equals_cache"] = bool(pr["close_equal_share"] >= 0.999)
    res["checks"]["flow1m_validity_proxy_agrees"] = bool(pr["best_agreement"] >= 0.99)
    res["counts"]["universe"] = jmp.universe_counts()
    return res


# ============================================================================ AUD-PTP


def premise_ptp() -> dict:
    from ai_trader.agent.session import p_first
    from ai_trader.agent.trend_sleeves import REF_P_TP
    from ai_trader.desk.contract import P_TP_TOL, p_tp_driftless

    from . import ptp

    res: dict = {"part": "AUD-PTP", "checks": {}, "counts": {}, "notes": []}
    ex = []
    for side, e, k, m in (("long", 100.0, 0.02, 1.5), ("short", 2.5, 0.05, 2.0), ("long", 50000.0, 0.01, 3.0)):
        sg = 1 if side == "long" else -1
        s, t = e * math.exp(-sg * k), e * math.exp(sg * m * k)
        ex.append({"side": side, "p_contract": p_tp_driftless(side, e, s, t), "p_session": p_first(e, s, t), "p_registered": 1.0 / (1.0 + m)})
    res["reproduce_p_tp"] = ex
    res["checks"]["p_tp_reproduced"] = all(abs(x["p_contract"] - x["p_registered"]) < 1e-12 and abs(x["p_session"] - x["p_registered"]) < 1e-12 for x in ex)
    res["checks"]["ref_p_tp_3R"] = bool(abs(REF_P_TP - 0.25) < 1e-12)
    res["counts"]["contract_tolerance"] = P_TP_TOL
    _log("ptp: coverage ...")
    res["counts"]["coverage_5m"] = {k: v for k, v in ptp.coverage("5m").items() if v}
    res["counts"]["coverage_1h"] = ptp.coverage("1h")
    res["checks"]["universe_L_has_1h"] = all(v is not None for v in res["counts"]["coverage_1h"].values())
    return res


PARTS = {"d3": premise_d3, "cap": premise_cap, "corr": premise_corr, "nu": premise_nu, "jmp": premise_jmp, "ptp": premise_ptp}


def main(argv: list[str] | None = None) -> int:
    a = (argv if argv is not None else sys.argv[1:]) or ["all"]
    names = list(PARTS) if a[0] == "all" else a
    for n in names:
        r = PARTS[n]()
        r["run_at"] = datetime.now(UTC).isoformat()
        r["all_checks_pass"] = all(bool(v) for v in r["checks"].values())
        C.save(f"premise_{n}.json", r)
        _log(n, "checks", r["checks"])
        _log(n, "counts", json.dumps(C.jsonable(r["counts"]), default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
