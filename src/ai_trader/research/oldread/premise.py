"""OLDREAD premise step D-OLDREAD-P (charter v3 PS-1), run and committed BEFORE the registration.

Parts (data/research/oldread/premise_<part>.json):
  repro   the packet's central sigma line ('central sigma/h x% (m y)') rebuilt on 3 sessions; H-W1, H-XS1 (mom24 / mom7d /
          rev1 4h IC) and H-S4 rebuilt from their own code at their run times; the Binance XS grid's back / fwd returns equal
          direct per-symbol computations.
  counts  coin-weekends, weekend bar counts, new weekends, XS origins / tokens, post-evidence shock events (no outcome read).
  sanity  the registered statistics on synthetic extremes (the median-ln offset of AUD-WKM under a calibrated forecast; the
          half-life estimator on a known decay; near-zero denominators; empty samples).
  pilot   Binance 2021 weekends (AUD-WKM SE; excluded from AUD-WKM's Binance arm); Bybit crypto shocks 2026-09-01 .. 11-27
          (OLD-VOL3-HL SE; before its window).
  pit     12 point-in-time / causality checks per source.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name oldread_premise -- \
        .venv/Scripts/python.exe -m ai_trader.research.oldread.premise all
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.oldread import common as C
from ai_trader.research.oldread import vol3 as V3
from ai_trader.research.oldread import weekend as WK
from ai_trader.research.oldread import xs2 as X2
from ai_trader.research.sigrep import data as D

W1_AS_OF = datetime(2026, 11, 7, 17, 16, 56, tzinfo=UTC)
S4_AS_OF = datetime(2026, 11, 7, 21, 8, 47, tzinfo=UTC)
WIN_VOL1 = ("2026-11-13", "2026-11-20", "2026-11-27", "2026-12-04", "2026-12-11", "2026-12-18", "2026-12-25")
VOL3_WIN = (C.ms(2026, 11, 28), None)
VOL3_PILOT = (C.ms(2026, 9, 1), C.ms(2026, 11, 28))


def _cards() -> list[dict]:
    root = C.ROOT / "data" / "sessions"
    have = sorted(p.name for p in root.iterdir() if (p / "cards.txt").exists() and "central σ/h" in (p / "cards.txt").read_text(encoding="utf-8"))
    wk = [s for s in have if "[TRADFI WEEKEND]" in (root / s / "cards.txt").read_text(encoding="utf-8")]
    picks = (wk[-2:] if len(wk) >= 2 else wk) + [s for s in have[-1:] if s not in wk[-2:]]
    res = []
    for sid in picks[:3]:
        p = root / sid
        as_of = datetime.fromisoformat(json.loads((p / "session.json").read_text(encoding="utf-8"))["as_of"])
        txt = (p / "cards.txt").read_text(encoding="utf-8").splitlines()
        n = 0
        for i, line in enumerate(txt):
            m = re.match(r"^([A-Z0-9]+USDT) ", line)
            if not m or i + 1 >= len(txt):
                continue
            v = re.search(r"central σ/h ([0-9.]+)% \(m ([0-9.]+)\)", txt[i + 1])
            if not v:
                continue
            f = D.lake(m.group(1), "1h", as_of=as_of)
            last = f.row(f.height - 1, named=True)
            res.append({"session": sid, "weekend": "[TRADFI WEEKEND]" in line, "symbol": m.group(1), "card_sigma": float(v.group(1)), "card_m": float(v.group(2)),
                        "rebuilt_sigma": round(last["sigma_rb_next"] * 100, 4), "rebuilt_m": round(last["wk_m"], 4),
                        "ok": abs(round(last["sigma_rb_next"] * 100, 2) - float(v.group(1))) <= 0.011 and abs(round(last["wk_m"], 2) - float(v.group(2))) <= 0.011})
            n += 1
            if n >= 3:
                break
    return res


def repro() -> dict:
    out: dict = {"checks": {}}
    out["cards"] = _cards()
    out["checks"]["central_sigma_line"] = len({r["session"] for r in out["cards"]}) >= 3 and all(r["ok"] for r in out["cards"])
    # H-W1
    from ai_trader.research import verdicts
    from ai_trader.research.studies import weekend_study
    from ai_trader.research.trend_zoo_study import UNIVERSE

    wk = weekend_study(list(UNIVERSE), W1_AS_OF)
    v = verdicts.h_w1(wk)
    out["h_w1"] = {s: v[s][1] for s in v}
    rec = {"llm_in_sample": (0.7734733787524156, 0.7791411042944786, 326), "clean_holdout": (0.8178811407761732, 0.8333333333333334, 18)}
    out["checks"]["h_w1"] = all(abs(out["h_w1"][s]["median_rv_ratio"] - rec[s][0]) < 1e-9 and out["h_w1"][s]["n_weekends"] == rec[s][2] for s in rec)
    # H-XS1 baselines
    out["h_xs1"] = {s: X2.source_ic(s) for s in ("llm_in_sample", "clean_holdout")}
    recx = {"llm_in_sample": (-0.028684502159885966, 1461), "clean_holdout": (-0.024785190807525986, 138)}
    out["checks"]["h_xs1_mom24"] = all(abs(out["h_xs1"][s]["mom24"]["mean"] - recx[s][0]) < 1e-9 and out["h_xs1"][s]["mom24"]["days"] == recx[s][1] for s in recx)
    # H-S4
    from ai_trader.research import evaluate as ev
    from ai_trader.research.studies import jump_half_life, post_jump_vol

    pj = post_jump_vol(list(UNIVERSE), "1h", 5.0, 24, as_of=S4_AS_OF)
    sp = ev.split_by_cutoff(pj)
    out["h_s4"] = {s: jump_half_life(d) for s, d in sp.items()}
    recs = {"llm_in_sample": (9.677926737156296, 3, 3396), "clean_holdout": (10.944254057851621, 2, 253)}
    out["checks"]["h_s4"] = all(abs(out["h_s4"][s]["excess_h1"] - recs[s][0]) < 1e-9 and out["h_s4"][s]["half_life_bars"] == recs[s][1]
                                and out["h_s4"][s]["n_events"] == recs[s][2] for s in recs)
    # vol3.events reproduces post_jump_vol's x_h on the same frames (2 symbols, z 5, whole history)
    eq = []
    for sym in ("BTCUSDT", "SOLUSDT"):
        f = D.lake(sym, "1h", as_of=S4_AS_OF)
        mine = V3.events(f, sym, 5.0, 0, C.ms(2100, 1, 1))
        src = pj.filter(pl.col("symbol") == sym)
        eq.append({"symbol": sym, "n_mine": mine.height, "n_src": src.height,
                   "equal": bool(mine.height == src.height and np.allclose(mine["x1"].to_numpy(), src["x1"].to_numpy()) and np.allclose(mine["x24"].to_numpy(), src["x24"].to_numpy()))})
    out["vol3_events_equal"] = eq
    out["checks"]["vol3_events_equal"] = all(r["equal"] for r in eq)
    # Binance grid returns vs direct per-symbol
    grid, L, names = X2.bn_grid()
    from ai_trader.ml import xs_net as xs

    b24 = xs.back_ret(L, 24)
    chk = []
    rng = np.random.default_rng(3)
    for j in rng.choice(len(names), 3, replace=False):
        col = L[:, j]
        k = int(rng.choice(np.flatnonzero(np.isfinite(b24[:, j]))))
        chk.append({"symbol": names[j], "row": C.iso(grid[k]), "ok": bool(abs(b24[k, j] - (col[k - 1] - col[k - 25])) < 1e-12)})
    out["grid_returns"] = chk
    out["checks"]["grid_returns"] = all(r["ok"] for r in chk)
    out["grid"] = {"hours": len(grid), "symbols": len(names), "first": C.iso(grid[0]), "last": C.iso(grid[-1])}
    out["all_pass"] = all(out["checks"].values())
    return out


def counts() -> dict:
    out: dict = {}
    cut, end_by = C.CUT, int(C.BYBIT_AS_OF.timestamp() * 1000)
    wk_by, nbars = [], {}
    for sym in C.UNIVERSE_L:
        r = WK.wkm_rows(D.lake(sym, "1h"), sym)
        wk_by.append(r.select("symbol", "weekend_id", "t0_ms", "n"))
    w = pl.concat(wk_by)
    for n_, c in w.group_by("n").len().iter_rows():
        nbars[int(n_)] = int(c)
    out["wkm_bybit"] = {"IS": int((w["t0_ms"] < cut).sum()), "HO": int((w["t0_ms"] >= cut).sum()),
                        "weekends_IS": int(w.filter(pl.col("t0_ms") < cut)["weekend_id"].n_unique()), "weekends_HO": int(w.filter(pl.col("t0_ms") >= cut)["weekend_id"].n_unique()),
                        "bars_per_weekend": nbars}
    wb, v1b = [], []
    for s in C.bn_symbols():
        f = D.bn_1h(s)
        if f.height == 0:
            continue
        r = WK.wkm_rows(f, s)
        if r.height:
            wb.append(r.select("symbol", "weekend_id", "t0_ms", "n"))
        v = WK.vol1_rows(f, s)
        if v.height:
            v1b.append(v.select("symbol", "weekend_id"))
    wb = pl.concat(wb)
    out["wkm_binance"] = {k: int(((wb["t0_ms"] >= lo) & (wb["t0_ms"] < hi)).sum()) for k, (lo, hi) in
                          {"pilot_2021": (C.ms(2021, 1, 1), C.ms(2022, 1, 1)), "IS": (C.ms(2022, 1, 1), cut), "HO": (cut, C.ms(2026, 12, 20))}.items()}
    v1b = pl.concat(v1b).filter(pl.col("weekend_id").is_in(WIN_VOL1))
    out["vol1_binance"] = v1b.group_by("weekend_id").len().sort("weekend_id").to_dicts()
    v1y = []
    for s in C.bybit_crypto_symbols():
        v = WK.vol1_rows(D.lake(s, "1h"), s)
        if v.height:
            v1y.append(v.select("symbol", "weekend_id"))
    v1y = pl.concat(v1y).filter(pl.col("weekend_id").is_in(WIN_VOL1))
    out["vol1_bybit"] = v1y.group_by("weekend_id").len().sort("weekend_id").to_dicts()
    grid, L, names = X2.bn_grid()
    p = X2.ic_panel(grid, L)
    n = p.filter(pl.col("mom24").is_finite())
    out["xs2"] = {"origins_IS": int((n["ts"] < cut).sum()), "origins_HO": int((n["ts"] >= cut).sum()), "days_IS": int(n.filter(pl.col("ts") < cut)["day"].n_unique()),
                  "days_HO": int(n.filter(pl.col("ts") >= cut)["day"].n_unique()), "median_tokens_IS": float(n.filter(pl.col("ts") < cut)["n"].median()),
                  "median_tokens_HO": float(n.filter(pl.col("ts") >= cut)["n"].median()), "first_origin": C.iso(n["ts"][0])}
    ev = []
    for s in C.bybit_crypto_symbols():
        f = D.lake(s, "1h")
        e = V3.events(f, s, 4.0, VOL3_WIN[0], end_by)
        ev.append({"symbol": s, "first_bar": C.iso(f["event_ts"].dt.epoch("ms")[0]) if f.height else None, "events": e.height})
    out["vol3"] = {"events": sum(r["events"] for r in ev), "symbols_with_events": sum(r["events"] > 0 for r in ev), "per_symbol": ev}
    return out


def sanity() -> dict:
    out = {}
    rng = np.random.default_rng(11)
    # AUD-WKM: a calibrated forecast (sigma_hat^2 = true variance x lognormal noise with E[1 / noise] chosen = 1 via
    # E[y] = 1), 49 t5 hourly returns: median ln y vs ln mean y
    res = []
    for noise in (0.0, 0.3, 0.6):
        n = 20000
        eps = rng.standard_t(5, (n, 49)) / math.sqrt(5 / 3)
        rv = (eps ** 2).mean(axis=1)
        u = rng.normal(0, noise, n)
        printed2 = np.exp(u + noise ** 2 / 2) if noise else np.ones(n)    # E[1 / printed2] = exp(noise^2) ... see note
        y = rv / printed2
        res.append({"log_noise_sd": noise, "median_ln_y": float(np.median(np.log(y))), "ln_mean_y": float(np.log(y.mean())),
                    "ln_ratio_of_means": float(np.log(rv.sum() / printed2.sum()))})
    out["wkm_null_offsets"] = {"note": "printed^2 = true variance x exp(u + s^2/2), E[printed^2] = true: the level is unbiased; median ln y is negative "
                                       "even with no noise (heavy-tailed RV), ln mean y is >= 0 by Jensen when the forecast is noisy", "rows": res}
    # vol3: synthetic decay with half-life 3 bars
    n = 3000
    e1 = 8.0
    lam = math.log(2) / 2.0
    ex = np.array([e1 * math.exp(-lam * (h - 1)) for h in range(1, 25)])
    E = rng.chisquare(1, (n, 24)) * (1 + ex)[None, :]
    df = pl.DataFrame({"symbol": ["S"] * n, "t_ms": (np.arange(n) * C.DAY // 3).astype(np.int64), "z": [5.0] * n} | {f"x{h}": E[:, h - 1] for h in range(1, 25)})
    st = V3.stat(df, n_boot=300)
    out["vol3_known_decay"] = {"true_first_h": int(next(h + 1 for h in range(24) if ex[h] <= ex[0] / 2)), "estimated": st["half_life"], "p": st["p"], "R5": st["R5"],
                               "p_analytic": st["p_analytic"], "hl_exp_fit": st["hl_exp_fit"]}
    E2 = rng.chisquare(1, (200, 24)) * 1.0      # no excess: e(1) ~ 0 -> the R5 denominator is near zero
    df2 = pl.DataFrame({"symbol": ["S"] * 200, "t_ms": (np.arange(200) * C.DAY).astype(np.int64), "z": [5.0] * 200} | {f"x{h}": E2[:, h - 1] for h in range(1, 25)})
    s2 = V3.stat(df2, n_boot=200)
    out["vol3_no_excess"] = {"half_life": s2["half_life"], "R5": s2["R5"], "R5_se": s2["R5_se"], "note": "no excess variance: the half-life is noise; R5 unstable"}
    out["vol3_empty"] = V3.rule(V3.stat(pl.DataFrame({"symbol": [], "t_ms": []})))
    out["wkm_empty"] = WK.wkm_rule(WK.wkm_stat(pl.DataFrame({"symbol": ["A"], "weekend_id": ["x"], "y": [1.0], "realised": [1.0], "printed": [1.0], "printed_rbc": [1.0], "wk_m": [1.0]})))
    return out


def pilot() -> dict:
    out = {}
    rows = []
    for s in C.bn_symbols():
        f = D.bn_1h(s)
        if f.height == 0 or f["event_ts"].dt.epoch("ms")[0] >= C.ms(2022, 1, 1):
            continue
        r = WK.wkm_rows(f, s)
        rows.append(r.filter(pl.col("t0_ms") < C.ms(2022, 1, 1)))
    pw = pl.concat(rows)
    st = WK.wkm_stat(pw, n_boot=500)
    out["wkm_binance_2021"] = {k: st.get(k) for k in ("B", "se_analytic", "ci90", "median_ln", "ln_ratio_of_means", "n", "weekends", "symbols")}
    ev = []
    for s in C.bybit_crypto_symbols():
        e = V3.events(D.lake(s, "1h"), s, 4.0, *VOL3_PILOT)
        if e.height:
            ev.append(e)
    pe = pl.concat(ev)
    sv = V3.stat(pe, n_boot=500)
    out["vol3_bybit_sep_nov"] = {k: sv.get(k) for k in ("n_events", "event_days", "symbols", "half_life", "hl_boot_q", "R5", "R5_se", "hl_exp_fit")}
    return out


def pit() -> dict:
    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.repl2 import common as R2
    from ai_trader.research.rulelive import frames as RF
    from ai_trader.storage.lake import Lake

    rng = np.random.default_rng(C.SEED + 9)
    res: dict = {}
    syms = C.bn_symbols()
    chk = []
    for sym in rng.choice(syms, 12, replace=False):
        h = RF.read_cache_1h(str(sym))
        row = h.row(int(rng.integers(0, h.height)), named=True)
        raw = R2.read_raw(str(sym)).filter((pl.col("ts") >= row["ts"]) & (pl.col("ts") < row["ts"] + C.H1))
        chk.append({"symbol": str(sym), "hour": C.iso(row["ts"]), "ok": bool(raw.height == row["n_min"] and abs(raw["close"][-1] - row["close"]) < 1e-12)})
    res["bn_cache_vs_raw"] = chk
    lk = Lake()
    chk = []
    for sym in list(C.UNIVERSE_L[:8]) + C.bybit_crypto_symbols()[-4:]:
        f = D.lake(sym, "1h")
        r = f.row(int(rng.integers(500, f.height)), named=True)
        b = lk.read_asof("bars", r["known_ts"], symbols=[sym], start=r["event_ts"], filters={"venue": "bybit", "price_type": "last", "freq": "1h"}).filter(pl.col("event_ts") == r["event_ts"])
        chk.append({"symbol": sym, "event_ts": str(r["event_ts"]), "ok": bool(b.height == 1 and abs(b["close"][0] - r["close"]) < 1e-12 and f["known_ts"].max() <= C.BYBIT_AS_OF)})
    res["bybit_read_asof"] = chk
    # the printed weekend sigma at the Friday close is unchanged when the frame is cut at that close
    chk = []
    for sym in list(C.UNIVERSE_L[8:14]) + [str(s) for s in rng.choice(syms, 6, replace=False)]:
        f = D.lake(sym, "1h") if sym in C.UNIVERSE_L else D.bn_1h(sym)
        r = WK.wkm_rows(f, sym)
        if r.height < 5:
            continue
        row = r.row(int(rng.integers(1, r.height)), named=True)
        cut = f.filter(pl.col("close_ts").dt.epoch("ms") <= row["t0_ms"]).select(f.columns[:9])
        g = add_robust_vol(enrich_bars(cut))
        chk.append({"symbol": sym, "weekend": row["weekend_id"], "ok": bool(abs(g["sigma_rb_next"][-1] - row["printed"]) < 1e-12)})
    res["wkm_printed_causal"] = chk
    # XS grid: the mom24 input at row t uses closes <= t-1 only
    grid, L, names = X2.bn_grid()
    from ai_trader.ml import xs_net as xs

    chk = []
    for _ in range(12):
        k = int(rng.integers(30000, len(grid) - 10))
        b_full = xs.back_ret(L, 24)[k]
        Lc = L.copy()
        Lc[k:] = np.nan
        b_cut = xs.back_ret(Lc, 24)[k]
        ok = np.allclose(np.nan_to_num(b_full, nan=9.0), np.nan_to_num(b_cut, nan=9.0))
        chk.append({"row": C.iso(grid[k]), "ok": bool(ok)})
    del L
    res["xs_back_causal"] = chk
    # vol3: the event's z and sigma_prev unchanged when the frame is cut at the event bar
    chk = []
    for sym in C.bybit_crypto_symbols()[:30]:
        if len(chk) >= 12:
            break
        f = D.lake(sym, "1h")
        e = V3.events(f, sym, 4.0, VOL3_PILOT[0], int(C.BYBIT_AS_OF.timestamp() * 1000))
        if e.height == 0:
            continue
        t = int(e["t_ms"][0])
        cut = f.filter(pl.col("event_ts").dt.epoch("ms") <= t).select(f.columns[:9])
        g = enrich_bars(cut)
        chk.append({"symbol": sym, "t": C.iso(t), "ok": bool(abs(g["ret"][-1] / g["sigma_prev"][-1] - e["z"][0]) < 1e-9)})
    res["vol3_z_causal"] = chk
    res["all_pass"] = all(all(x["ok"] for x in v) and len(v) >= 10 for v in res.values() if isinstance(v, list))
    res["sizes"] = {k: len(v) for k, v in res.items() if isinstance(v, list)}
    return res


def main(argv: list[str]) -> None:
    todo = ["repro", "counts", "sanity", "pilot", "pit"] if argv in ([], ["all"]) else argv
    for p in todo:
        C.log("== premise", p)
        r = globals()[p]()
        C.save(f"premise_{p}.json", r)
        C.log(p, "all_pass" if r.get("all_pass", True) else "FAILED", r.get("checks", ""))


if __name__ == "__main__":
    main(sys.argv[1:])
