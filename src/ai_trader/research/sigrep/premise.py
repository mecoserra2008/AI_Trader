"""SIGREP premise step D-SIGREP-P (charter v3 PS-1), run and committed BEFORE the registration.

Parts (each writes data/research/sigrep/premise_<part>.json):
  repro   PS-1a / META2 rule 5: MRA-SIG-2-HOD (spread, peak, Wald) and MRA-REG-2 (share) rebuilt from modelrisk's own code at
          its read time; sigrep.hod.hod_stat equals modelrisk.sig.hod_stat on the same cells; sigrep origins equal MODELRISK's
          stored panel on 3 days; H-BO1 L_4h / L_12h rebuilt from breakout_cipher_kalman_study at its run time, and
          px10.pivot_events_pool(first_day=None) equals the source function on 3 symbols; the trend stop sigma (cards'
          'risk sigma/4h') rebuilt on 3 sessions.
  counts  PS-1c: origins / closes / events per arm and segment (no outcome is read); data ranges; TradFi listings; the
          Binance lake symbol; weekend flat bars on TradFi perps.
  sanity  PS-1d: the registered statistics on synthetic extremes.
  pilot   PS-1e: Binance 2021 (excluded from the HOD / REG tests): SEs of the bias-corrected spreads and of the share.
  pit     12 point-in-time / causality checks per source.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name sigrep_premise -- \
        .venv/Scripts/python.exe -m ai_trader.research.sigrep.premise all
"""

from __future__ import annotations

import re
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.sigrep import common as C
from ai_trader.research.sigrep import data as D
from ai_trader.research.sigrep import hod as HD
from ai_trader.research.sigrep import px10 as PX
from ai_trader.research.sigrep import reg as RG

MR_AS_OF = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)          # MODELRISK's lake read time
BO1_AS_OF = datetime(2026, 11, 10, 22, 59, 24, tzinfo=UTC)   # H-BO1's recorded run time


# ============================================================================ repro
def _mr_hod(seg: str) -> dict:
    from ai_trader.research.modelrisk import sig as S

    p1 = pl.read_parquet(C.ROOT / "data" / "research" / "modelrisk" / "panel_p1.parquet")
    d = S.segment(p1, seg)
    st = S.hod_stat(d, "y_rb", n_boot=200)
    # same cells through sigrep's dense path
    Sx, Nx, _, _ = S.cells(d, "y_rb", by_hour=True)
    mine = HD.hod_stat(Sx, Nx, list(range(24)), n_boot=200, n_perm=200)
    return {"seg": seg, "modelrisk": {k: st[k] for k in ("spread", "argmax", "argmin", "p_wald", "wald", "n", "days")},
            "sigrep": {k: mine[k] for k in ("spread", "argmax", "argmin", "p_wald", "wald", "n", "days", "sc", "mu0_V", "mu0_V_p95", "perm_mu0", "boot_mean")},
            "source_under_bias_corrected_rule": HD.rule(mine, 0.10, (10, 11, 12, 13, 14)),
            "equal": bool(abs(st["spread"] - mine["spread"]) < 1e-12 and abs(st["wald"] - mine["wald"]) < 1e-6 * max(1, st["wald"]))}


def repro() -> dict:
    out: dict = {"checks": {}}
    # (1) MRA-SIG-2-HOD from MODELRISK's stored panel (built by its code at 2026-12-29 00:00) and a fresh rebuild of 3 symbols
    from ai_trader.research.modelrisk import sig as S

    for seg in ("IS", "HO"):
        out[f"hod_{seg}"] = _mr_hod(seg)
    pub = {"IS": (0.108, 12), "HO": (0.133, 12)}
    out["checks"]["hod_published"] = all(abs(out[f"hod_{s}"]["modelrisk"]["spread"] - pub[s][0]) < 0.0015 and out[f"hod_{s}"]["modelrisk"]["argmax"] == pub[s][1] for s in pub)
    out["checks"]["hod_code_path_equal"] = all(out[f"hod_{s}"]["equal"] for s in ("IS", "HO"))
    p1 = pl.read_parquet(C.ROOT / "data" / "research" / "modelrisk" / "panel_p1.parquet")
    p4 = pl.read_parquet(C.ROOT / "data" / "research" / "modelrisk" / "panel_p4.parquet")
    rows = []
    for sym, day in (("BTCUSDT", date(2023, 3, 14)), ("SOLUSDT", date(2025, 6, 2)), ("XRPUSDT", date(2026, 9, 17))):
        f1 = D.lake(sym, "1h", as_of=MR_AS_OF)
        f4 = D.lake(sym, "4h", as_of=MR_AS_OF)
        o1, o4 = HD.origins(f1), HD.origins(f1, f4)
        lo = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)
        a1 = o1.filter((pl.col("ts") >= lo) & (pl.col("ts") < lo + C.DAY)).sort("ts")
        b1 = p1.filter((pl.col("symbol") == sym) & (pl.col("ts") >= lo) & (pl.col("ts") < lo + C.DAY)).sort("ts")
        a4 = o4.filter((pl.col("ts") >= lo) & (pl.col("ts") < lo + C.DAY)).sort("ts")
        b4 = p4.filter((pl.col("symbol") == sym) & (pl.col("ts") >= lo) & (pl.col("ts") < lo + C.DAY)).sort("ts")
        ok1 = a1.height == b1.height == 24 and np.allclose(a1["y"].to_numpy(), b1["y_rb"].to_numpy(), rtol=1e-10)
        ok4 = a4.height == b4.height == 6 and np.allclose(a4["y"].to_numpy(), b4["y_s6"].to_numpy(), rtol=1e-10)
        rows.append({"symbol": sym, "day": str(day), "n1": a1.height, "n4": a4.height, "y1_equal": bool(ok1), "y4_equal": bool(ok4),
                     "hours4": a4["hour"].to_list()})
    out["origins_vs_modelrisk_panel"] = rows
    out["checks"]["origins_equal"] = all(r["y1_equal"] and r["y4_equal"] for r in rows)
    # (2) MRA-REG-2 from MODELRISK's stored label panel
    from ai_trader.research.modelrisk import reg as MR

    pr = pl.read_parquet(C.ROOT / "data" / "research" / "modelrisk" / "panel_reg.parquet")
    rr = {}
    for seg in ("IS", "HO"):
        st = MR.share_stat(MR.segment(pr, seg), "dis_dir")
        rr[seg] = {k: st[k] for k in ("share", "lb95", "ub95", "p_analytic", "n", "days")}
    out["reg2"] = rr
    out["checks"]["reg2_published"] = abs(rr["IS"]["share"] - 0.212) < 0.0015 and abs(rr["HO"]["share"] - 0.214) < 0.0015
    # the label panel rebuilt for 2 symbols from market_frame + regimes.label equals the stored one
    ok = []
    for sym in ("ETHUSDT", "AVAXUSDT"):
        j = RG.pair_labels(D.lake(sym, "1h", as_of=MR_AS_OF), D.lake(sym, "4h", as_of=MR_AS_OF), sym).filter(pl.col("t") < MR_AS_OF)
        s = pr.filter(pl.col("symbol") == sym).select("t", "dis_dir").join(j.select("t", pl.col("dis_dir").alias("m")), on="t", how="inner")
        ok.append({"symbol": sym, "rows": s.height, "stored": pr.filter(pl.col("symbol") == sym).height,
                   "equal": bool(s.height > 1000 and ((s["dis_dir"].fill_null(-1) - s["m"].fill_null(-1)).abs().max() == 0))})
    out["reg2_labels_rebuilt"] = ok
    out["checks"]["reg2_labels_equal"] = all(r["equal"] for r in ok)
    # (3) H-BO1 universe L at its run time, and pivot_events_pool == the source function
    from ai_trader.research import breakout_cipher_kalman_study as B

    evs, same = [], []
    for sym in C.UNIVERSE_L:
        f = D.lake(sym, "1h", as_of=BO1_AS_OF)
        if f.height < 24 * 30:
            continue
        rows_src = B.pivot_events(f, sym)
        evs.extend(rows_src)
        if sym in ("BTCUSDT", "DOGEUSDT", "HYPEUSDT"):
            rows_me = PX.pivot_events_pool(f, sym)
            same.append({"symbol": sym, "n": len(rows_src), "equal": rows_me == rows_src})
    ev = pl.DataFrame(evs, infer_schema_length=None)
    st = B.bo1_stats(ev)
    out["bo1"] = {seg: {h: {k: st[seg][h].get(k) for k in ("n_pivot", "diff_vs_placebo", "t_vs_placebo", "pivot_mean_net", "pivot_mean_gross")} for h in st[seg]} for seg in st}
    out["pool_equal"] = same
    rec = {"llm_in_sample": (26272, 0.005306758961535595, 0.48313229955542636), "clean_holdout": (2024, -0.04573158161922991, -1.2741866224796456)}
    out["checks"]["bo1_published"] = all(out["bo1"][s]["4h"]["n_pivot"] == rec[s][0] and abs(out["bo1"][s]["4h"]["diff_vs_placebo"] - rec[s][1]) < 1e-9 for s in rec)
    out["bo1_published_delta"] = {s: {"n": out["bo1"][s]["4h"]["n_pivot"] - rec[s][0], "diff": out["bo1"][s]["4h"]["diff_vs_placebo"] - rec[s][1]} for s in rec}
    out["checks"]["pool_equal"] = all(r["equal"] for r in same)
    # (4) the trend stop sigma on 3 sessions: cards 'risk sigma/4h' vs the 4h frame's sigma_risk_next at the last close
    out["stop_sigma"] = _cards_check()
    out["checks"]["stop_sigma"] = all(r["ok"] for r in out["stop_sigma"]) and len(out["stop_sigma"]) >= 3
    out["all_pass"] = all(out["checks"].values())
    return out


def _cards_check() -> list[dict]:
    import json

    from ai_trader.agent import trend_sleeves as TS

    res = []
    root = C.ROOT / "data" / "sessions"
    have = sorted(p.name for p in root.iterdir() if (p / "cards.txt").exists() and "risk σ/4h" in (p / "cards.txt").read_text(encoding="utf-8"))
    by_day: dict[str, str] = {}
    for sid in have:
        by_day[sid[1:9]] = sid
    picks = [by_day[d] for d in sorted(by_day)[-3:]]
    for sid in picks:
        p = C.ROOT / "data" / "sessions" / sid
        if not (p / "cards.txt").exists():
            continue
        as_of = datetime.fromisoformat(json.loads((p / "session.json").read_text(encoding="utf-8"))["as_of"])
        txt = (p / "cards.txt").read_text(encoding="utf-8").splitlines()
        n = 0
        for i, line in enumerate(txt):
            m = re.match(r"^([A-Z0-9]+USDT) ", line)
            if not m or i + 1 >= len(txt):
                continue
            v = re.search(r"risk σ/4h ([0-9.]+)%", txt[i + 1])
            if not v:
                continue
            sym = m.group(1)
            f4 = D.lake(sym, "4h", as_of=as_of)
            if f4.height == 0:
                continue
            s4 = float(TS.stop_sigma_4h(f4)[-1]) * 100
            res.append({"session": sid, "as_of": as_of.isoformat(), "symbol": sym, "card": float(v.group(1)), "rebuilt": round(s4, 4),
                        "ok": abs(round(s4, 2) - float(v.group(1))) <= 0.011})
            n += 1
            if n >= 2:
                break
    return res


# ============================================================================ counts (no outcome)
def counts() -> dict:
    out: dict = {}
    # Binance cache: origins per hour per segment, 1h and 4h, and common 4h closes (labels need no outcome)
    hours4 = {"IS": {}, "HO": {}, "pilot": {}}
    n1 = {"IS": 0, "HO": 0, "pilot": 0}
    reg_n = {"IS": 0, "HO": 0, "pilot": 0}
    px_n = {"IS": 0, "HO": 0}
    r9 = {"IS": 0, "HO": 0}
    syms = C.bn_symbols()
    first_last = []
    for i, sym in enumerate(syms):
        f1, f4 = D.bn_1h(sym), D.bn_4h(sym)
        if f1.height == 0:
            continue
        first_last.append((sym, C.iso(f1["event_ts"].dt.epoch("ms")[0]), C.iso(f1["event_ts"].dt.epoch("ms")[-1])))
        ts1 = f1["close_ts"].dt.epoch("ms").to_numpy()[1000:]
        for k, (lo, hi) in {"pilot": C.PILOT, "IS": (C.BN_IS_START, C.CUT), "HO": (C.CUT, C.BN_END - C.DAY)}.items():
            n1[k] += int(((ts1 >= lo) & (ts1 < hi)).sum())
        if f4.height:
            ts4 = f4["close_ts"].dt.epoch("ms").to_numpy()[500:]
            hh = (ts4 // C.H1) % 24
            for k, (lo, hi) in {"pilot": C.PILOT, "IS": (C.BN_IS_START, C.CUT), "HO": (C.CUT, C.BN_END - C.DAY)}.items():
                m = (ts4 >= lo) & (ts4 < hi)
                for h, c in zip(*np.unique(hh[m], return_counts=True), strict=True):
                    hours4[k][int(h)] = hours4[k].get(int(h), 0) + int(c)
            j = RG.pair_labels(f1, f4, sym)
            if j.height:
                t = j["t"].dt.epoch("ms").to_numpy()
                ok = j["dis_dir"].is_not_null().to_numpy()
                c1r9 = (j["c1"] == "R9").fill_null(False).to_numpy() & j["c4"].is_not_null().to_numpy()
                for k, (lo, hi) in {"pilot": C.PILOT, "IS": (C.BN_IS_START, C.CUT), "HO": (C.CUT, C.BN_END)}.items():
                    reg_n[k] += int((ok & (t >= lo) & (t < hi)).sum())
                for k, (lo, hi) in {"IS": (C.BN_IS_START, C.CUT), "HO": (C.CUT, C.BN_END)}.items():
                    r9[k] += int((c1r9 & (t >= lo) & (t < hi)).sum())
        for r in PX.pivot_events_pool(f1, sym):
            if r["kind"] == "pivot":
                px_n["IS" if r["seg"] == "llm_in_sample" else "HO"] += 1
            elif r["kind"] == "skip_nonpos":
                px_n["skip_nonpos"] = px_n.get("skip_nonpos", 0) + 1
        if i % 20 == 0:
            C.log("counts", i, sym)
    out["binance"] = {"symbols": len(first_last), "origins_1h": n1, "origins_4h_by_hour": hours4, "reg_common_closes": reg_n,
                      "c1_R9_closes": r9, "pivot_events": px_n, "first_last": first_last}
    # Bybit universe L (AUD-HOD-4H's re-measurement arm)
    by = {"IS": {}, "HO": {}}
    for sym in C.UNIVERSE_L:
        f4 = D.lake(sym, "4h")
        ts4 = f4["close_ts"].dt.epoch("ms").to_numpy()[500:]
        hh = (ts4 // C.H1) % 24
        end = int(C.BYBIT_AS_OF.timestamp() * 1000) - C.DAY
        for k, (lo, hi) in {"IS": (C.BY_IS_START, C.CUT), "HO": (C.CUT, end)}.items():
            m = (ts4 >= lo) & (ts4 < hi)
            for h, c in zip(*np.unique(hh[m], return_counts=True), strict=True):
                by[k][int(h)] = by[k].get(int(h), 0) + int(c)
    out["bybit_L_4h_by_hour"] = by
    # TradFi perps: first bar, counts of common closes, weekend flat-bar share
    tf = []
    for sym in C.TRADFI:
        f1, f4 = D.lake(sym, "1h"), D.lake_4h_from_1h(sym)
        if f1.height == 0:
            tf.append({"symbol": sym, "rows": 0})
            continue
        from ai_trader.research.calendar import add_calendar

        cal = add_calendar(f1.select("event_ts"))["tradfi_weekend"].to_numpy()
        flat = (f1["ret"].fill_null(0).abs().to_numpy() == 0)
        j = RG.pair_labels(f1, f4, sym)
        t = j["t"].dt.epoch("ms").to_numpy() if j.height else np.zeros(0)
        ok = j["dis_dir"].is_not_null().to_numpy() if j.height else np.zeros(0, bool)
        tf.append({"symbol": sym, "first_after_burn_in": C.iso(f1["event_ts"].dt.epoch("ms")[0]), "rows_1h": f1.height,
                   "weekend_flat_share": float(flat[cal].mean()) if cal.any() else None, "weekday_flat_share": float(flat[~cal].mean()),
                   "closes_IS": int((ok & (t < C.CUT)).sum()), "closes_HO": int((ok & (t >= C.CUT)).sum())})
    out["tradfi"] = tf
    # other lake venues
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1; SET memory_limit='400MB'; SET TimeZone='UTC'")
    for v in ("binance", "deribit"):
        g = str(C.ROOT / "data" / "lake" / "bars" / f"venue={v}" / "price_type=last" / "freq=1h" / "*" / "*.parquet").replace("\\", "/")
        out[f"lake_{v}"] = [(r[0], str(r[1]), str(r[2]), int(r[3])) for r in con.execute(
            f"select symbol, min(event_ts), max(event_ts), count(*) from read_parquet('{g}', hive_partitioning=1) group by 1 order by 1").fetchall()]
    # Bybit crypto symbols for the PX10 post-evidence arm and their pivot-event counts after 2026-11-28
    pc = []
    for sym in C.bybit_crypto_symbols():
        f = D.lake(sym, "1h")
        if f.height < 24 * 3:
            pc.append({"symbol": sym, "events": 0})
            continue
        ev = [r for r in PX.pivot_events_pool(f, sym, first_day=date(2026, 11, 28)) if r["kind"] == "pivot"]
        pc.append({"symbol": sym, "first": C.iso(f["event_ts"].dt.epoch("ms")[0]), "events": len(ev)})
    out["bybit_post"] = {"symbols": len(pc), "events": sum(r["events"] for r in pc), "per_symbol": pc}
    return out


# ============================================================================ sanity (synthetic)
def sanity() -> dict:
    rng = np.random.default_rng(7)
    out = {}
    nd, ns = 400, 30
    hours4 = [0, 4, 8, 12, 16, 20]

    def mk(eff: dict[int, float], hours: list[int], heavy: bool = True):
        S = np.zeros((nd, ns, len(hours)))
        N = np.ones_like(S)
        day = rng.standard_t(4, size=(nd, 1, 1)) * 0.3
        for j, h in enumerate(hours):
            x = rng.standard_t(4, size=(nd, ns)) * 0.6 if heavy else rng.normal(0, 0.6, size=(nd, ns))
            S[:, :, j] = np.exp(x + day[:, :, 0] + eff.get(h, 0.0) - 0.18)
        return S, N

    # (i) null calibration with the real overlap structure: no hour effect, 24 overlapping 24h windows per day, EWMA sigma
    sims = []
    for r_ in range(30):
        g = np.random.default_rng(1000 + r_)
        ns_, nd_ = 10, 250
        T = nd_ * 24 + 48
        S1 = np.zeros((nd_, ns_, 24))
        N1 = np.zeros_like(S1)
        for j in range(ns_):
            lv = np.zeros(T)
            for t in range(1, T):
                lv[t] = 0.995 * lv[t - 1] + 0.07 * g.standard_normal()
            rr = np.exp(lv) * 0.006 * g.standard_t(5, T) / np.sqrt(5 / 3)
            v = np.empty(T)
            v[0] = 0.006 ** 2
            for t in range(1, T):
                v[t] = 0.94 * v[t - 1] + 0.06 * rr[t - 1] ** 2
            c2 = np.r_[0.0, np.cumsum(rr * rr)]
            for t in range(24, T - 24):
                d_ = (t - 24) // 24
                if d_ >= nd_:
                    break
                yv = (c2[t + 25] - c2[t + 1]) / (24 * 0.94 * v[t] + 24 * 0.06 * rr[t] ** 2)
                S1[d_, j, t % 24] += yv
                N1[d_, j, t % 24] += 1
        st = HD.hod_stat(S1, N1, list(range(24)), n_boot=150, n_perm=150, seed=r_)
        sims.append({"spread": st["spread"], "perm_mu0": st["perm_mu0"], "mu0_V": st["mu0_V"], "boot_bias": st["boot_mean"] - st["spread"],
                     "p_wald": st["p_wald"], "sc": st["sc"]})
    out["null_overlap_sim"] = {"n_sims": len(sims), "mean_spread_under_H0": float(np.mean([x["spread"] for x in sims])),
                               "mean_perm_mu0": float(np.mean([x["perm_mu0"] for x in sims])), "mean_mu0_V": float(np.mean([x["mu0_V"] for x in sims])),
                               "mean_boot_bias": float(np.mean([x["boot_bias"] for x in sims])), "mean_sc_basic": float(np.mean([x["sc"] for x in sims])),
                               "wald_reject_rate_5pct": float(np.mean([x["p_wald"] < 0.05 for x in sims]))}
    # (ii) synthetic effect, iid hours (no overlap)
    for name, eff in (("null_iid", {}), ("eff0.15_at12", {12: 0.15})):
        S, N = mk(eff, hours4, heavy=False)
        st = HD.hod_stat(S, N, hours4, n_boot=300, n_perm=300)
        r = HD.rule(st, 0.08, (8, 12))
        out[name] = {"spread": st["spread"], "sc": st["sc"], "mu0_V": st["mu0_V"], "perm_mu0": st["perm_mu0"], "argmax": st["argmax"], "p_wald": st["p_wald"], "rule": r}
    S, N = mk({}, hours4)
    N[:, :, 2] = 0
    S[:, :, 2] = 0
    st = HD.hod_stat(S, N, hours4, n_boot=100, n_perm=100)
    out["missing_hour"] = {"hours": st["hours"], "df": st["df"]}
    S, N = mk({}, hours4)
    S[5, 3, 1] = 1e6          # one origin with a near-zero sigma (y huge)
    st = HD.hod_stat(S, N, hours4, n_boot=100, n_perm=100)
    out["one_extreme_y"] = {"spread": st["spread"], "argmax": st["argmax"], "note": "a single y = 1e6 dominates its hour's pooled mean"}
    out["empty_rule"] = HD.rule({}, 0.08, (8, 12))
    out["px10_empty"] = PX.rule(PX.arm_stat(pl.DataFrame({"kind": ["pivot"], "y4": [0.1], "g4": [0.1], "date": [date(2025, 1, 1)], "symbol": ["X"], "k": [3.0]})))
    d = pl.DataFrame({"symbol": ["A", "B"] * 50, "t": [datetime(2025, 1, 1 + i // 4, tzinfo=UTC) for i in range(100)], "dis_dir": [0.0] * 100})
    out["share_all_agree"] = RG.share(d)["share"]
    return out


# ============================================================================ pilot (Binance 2021; excluded from the HOD / REG tests)
def pilot() -> dict:
    parts1, parts4, regs = {}, {}, []
    for sym in C.bn_symbols():
        f1, f4 = D.bn_1h(sym), D.bn_4h(sym)
        if f1.height == 0 or f1["event_ts"].dt.epoch("ms")[0] >= C.PILOT[1]:
            continue
        parts1[sym] = HD.sparse_cells(HD.origins(f1), *C.PILOT)
        if f4.height:
            parts4[sym] = HD.sparse_cells(HD.origins(f1, f4), *C.PILOT)
            j = RG.pair_labels(f1, f4, sym)
            regs.append(j.filter((pl.col("t").dt.epoch("ms") >= C.PILOT[0]) & (pl.col("t").dt.epoch("ms") < C.PILOT[1])))
    out = {}
    S, N, days, syms = HD.dense(parts1, list(range(24)))
    st = HD.hod_stat(S, N, list(range(24)), n_boot=500, n_perm=500)
    out["hodx"] = HD.slim(st) | {"rule": HD.rule(st, 0.10, (10, 11, 12, 13, 14))}
    S, N, days, syms = HD.dense(parts4, [0, 4, 8, 12, 16, 20])
    st4 = HD.hod_stat(S, N, [0, 4, 8, 12, 16, 20], n_boot=500, n_perm=500)
    out["hod4"] = HD.slim(st4) | {"rule": HD.rule(st4, 0.08, (8, 12))}
    rg = pl.concat(regs) if regs else pl.DataFrame()
    sh = RG.share(rg)
    out["reg"] = {k: sh.get(k) for k in ("share", "lb95", "ub95", "se_analytic", "n", "days", "symbols")}
    return out


# ============================================================================ PIT (12 per source)
def pit() -> dict:
    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.repl2 import common as R2
    from ai_trader.research.rulelive import frames as RF
    from ai_trader.storage.lake import Lake

    rng = np.random.default_rng(C.SEED + 5)
    res: dict = {}
    # (1) Binance cache hour == raw 1m aggregation (filler rule) for 12 random (symbol, hour)
    syms = C.bn_symbols()
    chk = []
    for sym in rng.choice(syms, 12, replace=False):
        h = RF.read_cache_1h(str(sym))
        row = h.row(int(rng.integers(0, h.height)), named=True)
        raw = R2.read_raw(str(sym)).filter((pl.col("ts") >= row["ts"]) & (pl.col("ts") < row["ts"] + C.H1))
        ok = raw.height == row["n_min"] and abs(raw["close"][-1] - row["close"]) < 1e-12 and abs(raw["high"].max() - row["high"]) < 1e-12
        chk.append({"symbol": str(sym), "hour": C.iso(row["ts"]), "ok": bool(ok)})
    res["bn_cache_vs_raw"] = chk
    # (2) Binance frames: sigma_risk_next, labels, 4h sigma unchanged under truncation at a random close t (causal)
    chk = []
    for sym in rng.choice(syms, 12, replace=False):
        f1 = D.bn_1h(str(sym))
        if f1.height < 3000:
            continue
        k = int(rng.integers(2000, f1.height - 50))
        t = f1["close_ts"][k]
        g = D.labelled(f1, 1.0)
        tr = D.labelled(add_robust_vol(enrich_bars(f1.head(k + 1).select(f1.columns[:9]))), 1.0)
        a, b = g.row(k, named=True), tr.row(k, named=True)
        chk.append({"symbol": str(sym), "t": str(t), "ok": bool(abs(a["sigma_risk_next"] - b["sigma_risk_next"]) < 1e-12 and a["cell"] == b["cell"])})
    res["bn_truncation"] = chk
    # (3) Bybit lake: 12 random bars (1h / 4h, L and TradFi) equal Lake.read_asof at known_ts; none after as_of
    lk = Lake()
    chk = []
    pool = [(s, "1h") for s in C.UNIVERSE_L[:6]] + [(s, "4h") for s in C.UNIVERSE_L[6:9]] + [(s, "1h") for s in C.TRADFI[:3]]
    for sym, fr in pool:
        f = D.lake(sym, fr)
        r = f.row(int(rng.integers(500, f.height)), named=True)
        b = lk.read_asof("bars", r["known_ts"], symbols=[sym], start=r["event_ts"], filters={"venue": "bybit", "price_type": "last", "freq": fr})
        b = b.filter(pl.col("event_ts") == r["event_ts"])
        chk.append({"symbol": sym, "freq": fr, "event_ts": str(r["event_ts"]), "ok": bool(b.height == 1 and abs(b["close"][0] - r["close"]) < 1e-12
                                                                                      and f["known_ts"].max() <= C.BYBIT_AS_OF)})
    res["bybit_read_asof"] = chk
    # (4) Bybit labels / 4h sigma at t unchanged under an earlier as_of (t + 1 bar)
    chk = []
    for sym in list(C.UNIVERSE_L[9:21]):
        f4 = D.lake(sym, "4h")
        k = int(rng.integers(600, f4.height - 5))
        t = f4["close_ts"][k]
        g = D.lake(sym, "4h", as_of=f4["known_ts"][k])
        a = f4.row(k, named=True)
        b = g.filter(pl.col("close_ts") == t).row(0, named=True)
        la = D.labelled(f4, 4.0)["cell"][k]
        lb = D.labelled(g, 4.0)["cell"][-1]
        chk.append({"symbol": sym, "t": str(t), "ok": bool(abs(a["sigma_risk_next"] - b["sigma_risk_next"]) < 1e-12 and la == lb)})
    res["bybit_truncation"] = chk
    # (5) other lake venues: Binance ETHUSDT and Deribit 1h bars equal Lake.read_asof (12)
    chk = []
    for sym, ven in [("ETHUSDT", "binance")] * 4 + [("BTC-PERPETUAL", "deribit")] * 4 + [("ETH-PERPETUAL", "deribit")] * 4:
        f = D.lake(sym, "1h", venue=ven)
        r = f.row(int(rng.integers(1000, f.height)), named=True)
        b = lk.read_asof("bars", r["known_ts"], symbols=[sym], start=r["event_ts"], filters={"venue": ven, "price_type": "last", "freq": "1h"})
        b = b.filter(pl.col("event_ts") == r["event_ts"])
        chk.append({"symbol": sym, "venue": ven, "event_ts": str(r["event_ts"]), "ok": bool(b.height == 1 and abs(b["close"][0] - r["close"]) < 1e-12)})
    res["other_venues"] = chk
    # (6) pivot levels of day d use only day d-1 bars: events unchanged when bars after the event's day are cut (12)
    chk = []
    for sym in rng.choice(syms, 12, replace=False):
        f1 = D.bn_1h(str(sym))
        if f1.height < 5000:
            continue
        cut_day = (f1["event_ts"][int(rng.integers(3000, f1.height - 200))]).date()
        full = [r for r in PX.pivot_events_pool(f1, str(sym)) if r["kind"] == "pivot" and r["date"] == cut_day]
        trunc_f = f1.filter(pl.col("event_ts").dt.date() <= cut_day)
        tr = [r for r in PX.pivot_events_pool(trunc_f, str(sym)) if r["kind"] == "pivot" and r["date"] == cut_day]
        # events at the cut day whose 4h / 12h window fits inside the day are identical; others drop (no future data)
        a = {(r["side"], r["hour"]) for r in full if r["hour"] <= 11}
        b = {(r["side"], r["hour"]) for r in tr}
        chk.append({"symbol": str(sym), "day": str(cut_day), "ok": bool(a == b)})
    res["pivot_causal"] = chk
    res["all_pass"] = all(all(x["ok"] for x in v) and len(v) >= 10 for v in res.values() if isinstance(v, list))
    res["sizes"] = {k: len(v) for k, v in res.items() if isinstance(v, list)}
    return res


def main(argv: list[str]) -> None:
    parts = argv or ["all"]
    todo = ["repro", "counts", "sanity", "pilot", "pit"] if parts == ["all"] else parts
    for p in todo:
        C.log("== premise", p)
        r = globals()[p]()
        C.save(f"premise_{p}.json", r)
        C.log(p, "all_pass" if r.get("all_pass", True) else "FAILED", {k: v for k, v in r.get("checks", {}).items()} if isinstance(r, dict) else "")


if __name__ == "__main__":
    main(sys.argv[1:])
