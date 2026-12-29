"""REPL premise step (charter v3 PS-1), run BEFORE registration: counts, mechanics, comparators and pilot SEs only.

No REPL target statistic is computed here:
- FIX5: settlement times, the rates at and just before each onset (as D-FIX-0 did), never a rate after an onset;
- TAILX: bar availability only (no sigma, no exceedance);
- FCAP: settlement times, the modal print per interval (the pin), origin availability; no regime outcome;
- RV4-XV: symbol overlap, bar counts, a one-day price-scale check and stale-print shares; no spike, no reversion;
- AS1F: the frozen function hash and flow_3s retention / coverage.
Pilot SEs come from the ORIGINAL survivors' own cached outputs (already published), scaled to the new counts.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name repl_premise -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.premise
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import math
from collections import Counter
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fix import common as FC
from ai_trader.research.repl import common as C

CAP_BN = 0.02                      # Binance default cap/floor for non-major USDT-M perps (+-2 %), FAQ 360033525031
GATE = 0.002                       # H-FIX-5's cap gate, applied verbatim
TIER_EDGES = (5e6, 5e7)


# ------------------------------------------------------------------------------------------------------------ FIX5
def detect_n(ts: np.ndarray, n_stand: int) -> list[dict]:
    """fix.common.detect with GRID unchanged (Binance spacings are 60 / 120 / 240 / 480 min, as Bybit's)."""
    return FC.detect(ts, n_stand)


def t_end_bn() -> dict:
    """The last settlement every still-trading Binance perp has (perps whose file reaches the final week)."""
    last = {s: int(C.bn_funding(s)[0][-1]) for s in C.bn_symbols()}
    mx = max(last.values())
    live = {s: v for s, v in last.items() if v >= mx - 7 * C.DAY}
    return {"max_last": mx, "t_end": min(live.values()), "n_live": len(live), "n_closed": len(last) - len(live), "last": last}


def bn_tv30(sym: str, t: int) -> float | None:
    p = C.BN1H / f"{sym}.parquet"
    if not p.exists():
        return None
    h = pl.read_parquet(p, columns=["ts", "qv"]).filter((pl.col("ts") >= t - 30 * C.DAY) & (pl.col("ts") < t))
    if h.height < 24 * 7:
        return None
    d = h.group_by(pl.col("ts") // C.DAY).agg(pl.col("qv").sum())
    return float(d["qv"].median())


def fix5_counts() -> dict:
    te = t_end_bn()
    rows, sens, ih_agree, spac = [], {}, Counter(), Counter()
    n_len = 0
    for sym in C.bn_symbols():
        f = pl.read_parquet(C.BNF / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
        ts, r, ih = f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float), f["interval_h"].to_numpy()
        s = FC.spacings(ts)
        for v in s[1:]:
            spac[float(v)] += 1
        back = s / 60.0
        ok = np.isfinite(back)
        ih_agree["eq_back"] += int(np.sum(ok & (ih == back)))
        ih_agree["ne_back"] += int(np.sum(ok & (ih != back)))
        n_len += int(np.sum((s[1:] > s[:-1]) & np.isin(s[1:], FC.GRID) & np.isin(s[:-1], FC.GRID)))
        for k in (1, 2, 6):
            sens.setdefault(k, 0)
            sens[k] += sum(1 for e in detect_n(ts, k) if e["j"] is not None)
        for e in detect_n(ts, FC.N_STAND):
            i, j = e["i"], e["j"]
            rows.append({"sym": sym, "t_on": e["t_on"], "tau": e["tau"], "m_prev": e["m_prev"], "m_new": e["m_new"], "confirmed": j is not None,
                         "r_prev": float(r[i - 1]), "r_on": float(r[i]), "ih_on": int(ih[i]) if ih[i] is not None else -1})
    E = pl.DataFrame(rows).with_columns((pl.col("t_on") // C.DAY).alias("on_day"))
    E = E.with_columns(pl.len().over(["on_day", "m_prev", "m_new"]).alias("batch_n"))
    E = E.filter(pl.col("confirmed"))
    E = E.with_columns(((pl.col("r_prev").abs() >= GATE) & (pl.col("batch_n") < 10)).alias("event"),
                       (pl.col("r_prev").abs() >= CAP_BN - 1e-4).alias("cap_hit"),
                       pl.when(pl.col("tau") < C.CUT).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"),
                       (pl.col("tau") + 24 * C.H1 <= te["t_end"]).alias("full24"),
                       pl.from_epoch("tau", time_unit="ms").dt.year().alias("yr"),
                       (pl.col("tau") >= C.BN_RULE_2025).alias("post_rule"))
    ev = E.filter("event")
    tv = [bn_tv30(s, t) for s, t in ev.select("sym", "tau").iter_rows()]
    band = [(-1 if v is None else 0 if v >= TIER_EDGES[1] else 1 if v >= TIER_EDGES[0] else 2) for v in tv]
    ev = ev.with_columns(pl.Series("band", band))
    ev.write_parquet(C.out("premise_fix5_onsets.parquet"))

    def by(d: pl.DataFrame, cols) -> dict:
        return {"|".join(str(x) for x in k): int(n) for *k, n in d.group_by(cols).len().sort(cols).iter_rows()}

    full = ev.filter("full24")
    # comparator: D = |r_tau| x 1440 / m_new equals desk.xs.annualise(|r_tau|, m_new / 60) / (100 x 365) on 5 events (rates at tau
    # are the last print known at entry; tau's rate enters D only, never P)
    from ai_trader.desk.xs import annualise

    comp = []
    for sym, tau, m_new in full.select("sym", "tau", "m_new").head(5).iter_rows():
        ts, r = C.bn_funding(sym)
        a = abs(float(r[int(np.searchsorted(ts, tau))]))
        d_fix = a * 1440 / m_new
        d_desk = annualise(a, m_new / 60) / 36500.0
        comp.append({"sym": sym, "tau": tau, "D_fix": d_fix, "D_desk": d_desk, "rel_diff": abs(d_fix - d_desk) / d_fix})
    return {"t_end": te["t_end"], "t_end_utc": str(datetime.fromtimestamp(te["t_end"] / 1000, UTC)), "n_live": te["n_live"], "n_closed": te["n_closed"],
            "spacings_min": {str(k): v for k, v in spac.most_common(6)}, "interval_h_vs_back_spacing": dict(ih_agree), "lengthenings": n_len,
            "confirmed_onsets": E.height, "n_stand_sensitivity_confirmed": {**{str(k): v for k, v in sens.items()}, "3": E.height},
            "batches_ge10": int((E["batch_n"] >= 10).sum()),
            "events_gate": by(ev, ["seg"]), "events_gate_full24": by(full, ["seg"]), "cap_hit_full24": by(full.filter("cap_hit"), ["seg"]),
            "r_prev_abs_values_events": {str(k): int(n) for k, n in ev.group_by(pl.col("r_prev").abs().round(6)).len().sort("len", descending=True).iter_rows()},
            "by_year": by(ev, ["yr"]), "by_transition": by(ev, ["m_prev", "m_new"]), "post_rule_2025_05_02": by(full, ["seg", "post_rule"]),
            "perps": {s: full.filter(pl.col("seg") == s)["sym"].n_unique() for s in ("IS", "HO")},
            "days": {s: (full.filter(pl.col("seg") == s)["tau"] // C.DAY).n_unique() for s in ("IS", "HO")},
            "band": by(full, ["seg", "band"]), "comparator": comp,
            "metric_sanity": {"P<=0 -> ln 0.01": float(np.log(0.01)), "clip": [0.01, 100.0]}}


def fix5_pilot_se(n_days: dict) -> dict:
    """SE of the median z by day-cluster bootstrap on FIX's own (published) Bybit IS events, scaled by sqrt(days)."""
    E = pl.read_parquet(FC.OUT / "events.parquet").filter((pl.col("seg") == "IS") & pl.col("z").is_not_null())
    z, g = E["z"].to_numpy(), E["day"].to_numpy()
    ug, inv = np.unique(g, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(ug))]
    rng = np.random.default_rng(C.SEED)
    st = [np.median(z[np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])]) for _ in range(2000)]
    se0 = float(np.std(st, ddof=1))
    out = {"bybit_is_events": E.height, "bybit_is_days": len(ug), "bybit_median_z": float(np.median(z)), "se_median_bybit": se0}
    for s, nd in n_days.items():
        se = se0 * math.sqrt(len(ug) / max(nd, 1))
        mde = 2.486 * se
        out[s] = {"days": nd, "se": se, "mde_ln": mde,
                  "power_at_ln_ratio": {str(x): float(_pow(abs(math.log(x)), se)) for x in (0.41, 0.5, 0.6, 0.7)}}
    return out


def _pow(effect: float, se: float) -> float:
    from scipy import stats

    return float(stats.norm.sf(1.645 - effect / se))


# ------------------------------------------------------------------------------------------------------------ TAILX
def tailx_counts() -> dict:
    from ai_trader.research.life.data import tradfi_symbols
    from ai_trader.research.tailx.common import P1

    tf = tradfi_symbols()
    lo, hi_is = C.ms(2022, 1, 3), C.ms(2024, 11, 1)
    syms, hours, o_is, o_ho, ends = [], 0, 0, 0, []
    for p in sorted(C.BN1H.glob("*.parquet")):
        s = p.stem
        if s in P1 or s in tf:
            continue
        t = pl.read_parquet(p, columns=["ts"])["ts"]
        first, last = int(t.min()), int(t.max())
        if first >= C.ms(2024, 12, 1):
            continue
        syms.append(s)
        hours += int((t < C.ms(2024, 12, 1)).sum())
        ends.append(last)
        from ai_trader.research.tailx.common import mondays

        org = mondays(first + 210 * C.DAY, last + C.H1 - 30 * C.DAY)
        o_is += int(np.sum((org >= lo) & (org <= hi_is)))
        o_ho += int(np.sum((org >= C.ms(2026, 7, 6))))
    is_origins = len(mondays_range(lo, hi_is))
    ho_origins = len(mondays_range(C.ms(2026, 7, 6), max(ends) - 30 * C.DAY))
    # pilot SE from TAILX's published P1 (SE 0.0149 at 231 origins of 23 coins): per-origin noise ~ 1 / sqrt(coins)
    se_is = 0.0571 / 3.82 * math.sqrt(231 / is_origins) * math.sqrt(23 / len(syms))
    se_ho = 0.0571 / 3.82 * math.sqrt(231 / ho_origins) * math.sqrt(23 / len(syms))
    return {"perps": len(syms), "symbols": syms, "coin_hours_before_2024_12": hours, "coin_origins_IS_avail": o_is,
            "coin_origins_HO_avail": o_ho, "origins_IS": is_origins, "origins_HO": ho_origins,
            "data_end_utc": str(datetime.fromtimestamp(max(ends) / 1000, UTC)),
            "pilot": {"se_is": se_is, "mde_is": 2.486 * se_is, "se_ho": se_ho, "mde_ho": 2.486 * se_ho,
                      "power_is_at_0.028": _pow(0.028, se_is), "power_ho_at_0.028": _pow(0.028, se_ho),
                      "power_ho_at_0.057": _pow(0.057, se_ho)}}


def mondays_range(lo: int, hi: int) -> np.ndarray:
    from ai_trader.research.tailx.common import mondays

    return mondays(lo, hi)


# ------------------------------------------------------------------------------------------------------------ FCAP
def fcap_counts(t_end: int) -> dict:
    from ai_trader.research.fundr.data import L20
    from ai_trader.research.life.data import tradfi_symbols

    tf = tradfi_symbols()
    modal: dict[int, Counter] = {}
    n_perps, o_is, o_ho, o_new = 0, 0, 0, 0
    per_origin_is: Counter = Counter()
    for sym in C.bn_symbols():
        if sym in L20 or sym in tf or not (C.BN1H / f"{sym}.parquet").exists():
            continue
        f = pl.read_parquet(C.BNF / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
        for iv, g in f.group_by("interval_h"):
            c = modal.setdefault(int(iv[0]) if iv[0] is not None else -1, Counter())
            c.update(g["rate"].round(10).to_list())
        ts = f["ts"].to_numpy().astype(np.int64)
        first, last = int(ts[0]), int(ts[-1])
        org = np.arange(-(-(first + 90 * C.DAY) // (8 * C.H1)) * 8 * C.H1, min(last, t_end) - 72 * C.H1 + 1, 8 * C.H1, dtype=np.int64)
        isn = (org >= C.ms(2022, 1, 1)) & (org < C.CUT)
        n_perps += 1
        o_is += int(isn.sum())
        o_new += int(np.sum(isn & (org < C.ms(2024, 12, 1))))
        o_ho += int(np.sum(org >= C.CUT))
        per_origin_is.update(org[isn].tolist())
    mod = {str(k): [(float(v), int(n)) for v, n in c.most_common(2)] for k, c in modal.items()}
    n_org_is = len(per_origin_is)
    mean_perps_is = o_is / max(n_org_is, 1)
    # pilot SE from FCAP-2's published IS (mean d 0.0013 at t 5.35; 1,014,241 8h perp-origins over IS + HO; IS ~ 1,086 origins)
    se_b = 0.0013 / 5.35
    fc = pl.read_parquet(__import__("ai_trader.research.fcap.common", fromlist=["out"]).out("f2_panel.parquet"), columns=["t"])
    from ai_trader.research.fcap.common import F2_IS

    tb = fc["t"].to_numpy()
    mis = (tb >= F2_IS[0]) & (tb <= F2_IS[1])
    org_b, per_b = len(np.unique(tb[mis])), mis.sum() / max(len(np.unique(tb[mis])), 1)
    se_is = se_b * math.sqrt(org_b / max(n_org_is, 1)) * math.sqrt(per_b / max(mean_perps_is, 1))
    n_org_ho = int(round((min(t_end, C.ms(2026, 11, 30)) - 72 * C.H1 - C.CUT) / (8 * C.H1)))
    mean_perps_ho = o_ho / max(n_org_ho, 1)
    se_ho = se_b * math.sqrt(org_b / max(n_org_ho, 1)) * math.sqrt(per_b / max(mean_perps_ho, 1))
    return {"perps": n_perps, "perp_origins_IS": o_is, "perp_origins_IS_before_2024_12": o_new, "perp_origins_HO": o_ho,
            "origins_IS": n_org_is, "mean_perps_per_origin_IS": mean_perps_is, "origins_HO": n_org_ho, "mean_perps_per_origin_HO": mean_perps_ho,
            "modal_print_by_interval_h": mod,
            "pilot": {"fcap2_origins_IS": int(org_b), "fcap2_perps_per_origin_IS": float(per_b), "se_is": se_is, "mde_is": 2.486 * se_is,
                      "se_ho": se_ho, "mde_ho": 2.486 * se_ho, "power_is_at_0.0013": _pow(0.0013, se_is), "power_ho_at_0.0013": _pow(0.0013, se_ho),
                      "power_ho_at_0.0007": _pow(0.0007, se_ho)}}


# ------------------------------------------------------------------------------------------------------------ RV4-XV
def rv4_counts() -> dict:
    from ai_trader.research.life.data import tradfi_symbols
    from ai_trader.research.relx_data import prices_f64

    tf = tradfi_symbols()
    by = {p.stem for p in C.DCX5.glob("*.parquet")}
    bn = {p.name for p in C.BNK.iterdir() if p.is_dir()}
    both = sorted((by & bn) - tf)
    lake5 = ["BTCUSDT"]  # lake bars price_type=last freq=5m hold BTCUSDT only (2020-04 .. 2026-09-27): the ideation's source
    day0, day1 = C.ms(2025, 3, 3), C.ms(2025, 3, 4)
    scale, stale_by, stale_bn, nbars = {}, [], [], 0
    for s in both:
        b = pl.read_parquet(C.DCX5 / f"{s}.parquet", columns=["ts", "close", "volume"])
        nbars += b.height
        bb = b.filter((pl.col("ts") >= day0) & (pl.col("ts") < day1))
        yrs = [2025]
        k = pl.read_parquet(C.BNK / s / "2025.parquet") if (C.BNK / s / "2025.parquet").exists() else None
        if k is None or bb.height == 0:
            continue
        k = prices_f64(k.filter((pl.col("ts") >= day0) & (pl.col("ts") < day1)))
        if k.height == 0:
            continue
        # 5m close = close of the bar's last minute (ts = bar open + 4 min); stale flags = no trade in that minute / in the 5m bar
        k5 = k.filter((pl.col("ts") % 300_000) == 240_000).select((pl.col("ts") - 240_000).alias("ts"), pl.col("close").alias("cbn"),
                                                                  (pl.col("volume") > 0).alias("bn_ok"))
        j = bb.join(k5, on="ts", how="inner")
        if j.height:
            scale[s] = float(np.median(np.log(j["close"].to_numpy() / j["cbn"].to_numpy())))
            stale_by.append(float((j["volume"] <= 0).mean()))
            stale_bn.append(float((~j["bn_ok"]).mean()))
        del b, k, yrs
        gc.collect()
    bad = {s: v for s, v in scale.items() if abs(v) > 0.05}
    return {"bybit_dcx5_perps": len(by), "binance_klines_perps": len(bn), "overlap_non_tradfi": len(both), "symbols": both,
            "lake_5m_symbols": lake5, "dcx5_bars_overlap": nbars, "scale_check_day": "2025-03-03", "scale_checked": len(scale),
            "scale_mismatch_gt_5pct": bad, "median_abs_level_bp": 1e4 * float(np.median(np.abs(list(scale.values())))) if scale else None,
            "stale_share_bybit_5m_median": float(np.median(stale_by)) if stale_by else None,
            "stale_share_binance_last_minute_median": float(np.median(stale_bn)) if stale_bn else None}


# ------------------------------------------------------------------------------------------------------------ AS1F
def as1f_counts() -> dict:
    from ai_trader.core.config import load
    from ai_trader.research.untested2 import flow3s as U

    src = inspect.getsource(U.as1)
    st = load().settings["storage"]
    root = C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
    dates = sorted(p.name[5:] for p in root.iterdir() if p.name.startswith("date="))
    return {"as1_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(), "flow3s_file_sha256": hashlib.sha256(
        (C.ROOT / "src/ai_trader/research/untested2/flow3s.py").read_bytes()).hexdigest(),
            "perps": U.PERPS, "flow_3s_min_days": st.get("flow_3s_min_days"), "budget_gb": st.get("budget_gb"),
            "linear_partitions": len(dates), "first_date": dates[0], "last_date": dates[-1]}


def run() -> dict:
    res = {"as_of": datetime.now(UTC).isoformat(timespec="seconds")}
    res["fix5"] = fix5_counts()
    res["fix5"]["pilot"] = fix5_pilot_se(res["fix5"]["days"])
    gc.collect()
    res["tailx"] = tailx_counts()
    gc.collect()
    res["fcap"] = fcap_counts(res["fix5"]["t_end"])
    gc.collect()
    res["rv4"] = rv4_counts()
    gc.collect()
    res["as1f"] = as1f_counts()
    C.save("premise.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    r["tailx"].pop("symbols", None)
    r["rv4"].pop("symbols", None)
    print(json.dumps(C.jsonable(r), indent=1, default=str))
