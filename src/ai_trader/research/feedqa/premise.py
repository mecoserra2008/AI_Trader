"""FEEDQA premise D-FEEDQA-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). No statistic on any target: no agreement between
the DVOL and SVI words and no R^2 of the real Fear & Greed is computed here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.feedqa.premise

Steps: (a) frozen extracts of the three lake feeds at DATA_ASOF and sha256 pins; (b) reproductions: live.players._pct and
players.dvol against this module's re-implementation, every printed tape.json DVOL value / word and every printed news.json
Fear & Greed value; (c) counts per era (usable days, word days per series alone, F&G rows with complete features), the BTC-USD
day convention, listing counts for the exact checks; (d) PS-1(d) null simulations and the registered thresholds; (e) IP-1 power.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C
from . import data as DA


# ------------------------------------------------------------------------------------------------ (b) reproductions
def repro_players(n: int = 40) -> dict:
    from ai_trader.live import players as P
    from ai_trader.storage.lake import Lake

    rng = np.random.default_rng(C.SEED + 1)
    xs = [rng.standard_normal(rng.integers(1, 300)) for _ in range(200)]
    xs += [np.round(rng.standard_normal(50), 1) for _ in range(50)]          # ties
    pct_eq = all(P._pct(x, float(x[-1])) == DA.pct(x, float(x[-1])) for x in xs)
    dv, lake = DA.load_input("dvol"), Lake()
    t0, t1 = datetime(2021, 4, 1, tzinfo=UTC).timestamp(), C.DATA_ASOF.timestamp() - 3600
    res = []
    for i in range(n):
        a = datetime.fromtimestamp(float(rng.uniform(t0, t1)), UTC).replace(microsecond=0)
        coin = C.COINS[i % 2]
        live = P.dvol(C.DVOL_SYM[coin], a, lake)
        ev, kn, v = DA.series(dv, coin)
        ts, lv, pc = DA.window_pct(ev, kn, v, int(a.timestamp() * 1000))
        ok = live.get("status") == "ok" and ts == DA.iso_ms(live["ts"]) and lv == live["level"] and pc == live["pct_90d"]
        res.append({"as_of": a.isoformat(), "coin": coin, "ok": bool(ok)})
    return {"pct_equal_live": pct_eq, "dvol_equal_live": sum(r["ok"] for r in res), "n": n, "rows": res}


def repro_printed_dvol() -> dict:
    dv = DA.load_input("dvol")
    ser = {c: DA.series(dv, c) for c in C.COINS}
    rows = DA.printed_dvol()
    n_ok = n_lvl = n_pct = n_word = n_word_ok = n_ts = 0
    mism = []
    for r in rows:
        if r.get("status") != "ok" or r.get("as_of") is None:
            continue
        coin = "BTC" if r["symbol"] == "BTCUSDT" else "ETH"
        a = DA.iso_ms(r["as_of"])
        ts, lv, pc = DA.window_pct(*ser[coin], a)
        n_ok += 1
        e_ts = ts == DA.iso_ms(r["ts"])
        e_l = lv is not None and r["level"] is not None and abs(lv - r["level"]) < 1e-9
        e_p = pc is not None and r["pct"] is not None and abs(pc - r["pct"]) < 1e-9
        n_ts += e_ts
        n_lvl += e_l
        n_pct += e_p
        if r["has_pattern"]:
            n_word += 1
            n_word_ok += DA.word(pc) == r["word"]
        if not (e_ts and e_l and e_p) and len(mism) < 40:
            mism.append({**r, "re_ts": ts, "re_level": lv, "re_pct": pc})
    return {"printed_rows": len(rows), "status_ok": n_ok, "ts_equal": n_ts, "level_equal": n_lvl, "pct_equal": n_pct,
            "with_pattern": n_word, "word_equal": n_word_ok, "mismatch_examples": mism,
            "printed_words": {w: sum(1 for r in rows if r.get("word") == w) for w in ("high", "low")}}


def repro_printed_fng() -> dict:
    import polars as pl

    f = DA.load_input("fng").sort("event_ts")
    ev, kn = DA.to_ms(f["event_ts"]), DA.to_ms(f["known_ts"])
    val = f["value"].cast(pl.Float64).to_numpy()
    rows = DA.printed_fng()
    ok = 0
    mism = []
    for r in rows:
        a = DA.iso_ms(r["as_of"])
        m = (kn <= a) & (ev >= a - 10 * C.DAY_MS)
        if not m.any():
            continue
        day = datetime.fromtimestamp(ev[m][-1] / 1000, UTC).date().isoformat()
        e = day == r["day"] and float(val[m][-1]) == float(r["value"])
        ok += e
        if not e and len(mism) < 20:
            mism.append({**r, "re_day": day, "re_value": float(val[m][-1])})
    return {"printed": len(rows), "equal": ok, "mismatch_examples": mism}


# ------------------------------------------------------------------------------------------------ (c) counts
def counts_dvol(words: dict) -> dict:
    out = {}
    for coin, rows in words.items():
        for era in C.DVOL_ERAS:
            a, b = C.DVOL_ERAS[era]
            r = [x for x in rows if a.isoformat() <= x["day"] < b.isoformat()]
            u = [x for x in r if x["ok"]]
            out[f"{coin}_{era}"] = {"days": len(r), "usable": len(u),
                                    "dvol_words": {w: sum(x["w_dvol"] == w for x in u) for w in ("high", "low")},
                                    "svi_words": {w: sum(x["w_svi"] == w for x in u) for w in ("high", "low")}}
    return out


def btc_convention() -> dict:
    """yfinance BTC-USD day D close vs the lake's Bybit BTCUSDT 1h close of the 23:00 UTC bar of D (end of D) and of D - 1."""
    import polars as pl

    from ai_trader.storage.lake import Lake

    days, close = DA.btc_daily()
    b = Lake().bars("BTCUSDT", "1h", C.DATA_ASOF, start=datetime(2021, 1, 1, tzinfo=UTC))
    b = b.filter(pl.col("event_ts").dt.hour() == 23)
    m = {t.astimezone(UTC).date(): float(c) for t, c in zip(b["event_ts"].to_list(), b["close"].to_list(), strict=True)}
    end_d = [abs(math.log(c / m[d])) for d, c in zip(days, close, strict=True) if d in m]
    end_prev = [abs(math.log(c / m[d - timedelta(days=1)])) for d, c in zip(days, close, strict=True) if d - timedelta(days=1) in m]
    gaps = sum((days[i] - days[i - 1]).days != 1 for i in range(1, len(days)))
    return {"n": len(end_d), "median_abs_log_vs_end_of_D": float(np.median(end_d)), "p99_end_of_D": float(np.quantile(end_d, 0.99)),
            "median_abs_log_vs_end_of_D_minus_1": float(np.median(end_prev)), "first": days[0], "last": days[-1], "calendar_gaps": gaps}


def counts_fng(design: list[dict]) -> dict:
    out = {}
    for era, (a, b) in C.FNG_ERAS.items():
        out[era] = sum(1 for r in design if a <= r["day"] < b)
    return out


def listing_counts() -> dict:
    """Listing only (names and sizes; nothing under the option folders is opened here)."""
    import json

    man = [json.loads(x) for x in C.OPT_MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()]
    on_disk = {}
    for d in C.OPT_DIRS:
        base = C.ROOT / "data" / "research" / d
        on_disk[d] = sum(1 for p in base.rglob("*") if p.is_file())
    per = {}
    for r in man:
        per[r["path"].split("/")[0]] = per.get(r["path"].split("/")[0], 0) + 1
    import polars as pl

    cftc = {p.name: pl.read_parquet(p).height for p in sorted((C.ROOT / "data" / "raw" / "cftc").glob("*.parquet"))}
    return {"manifest_files": len(man), "manifest_per_folder": per, "on_disk_per_folder": on_disk,
            "manifest_sha256": C.sha_file(C.OPT_MANIFEST), "cotx_files": len(list(C.COTX.glob("*.parquet"))), "cftc_raw_rows": cftc}


# ------------------------------------------------------------------------------------------------ (d) PS-1(d) and (e) IP-1
def daily_log(rows: list[dict], key: str) -> np.ndarray:
    return np.log(np.array([r[key] for r in rows if r["ok"] and r[key] and r[key] > 0], float))


def sim_words(n: int, phi: float, z: np.ndarray, window: int = C.WINDOW_DAYS) -> np.ndarray:
    """Trailing 90-observation percentile word of a daily series (sim helper)."""
    w = np.full(n, "", dtype=object)
    for i in range(window, n):
        x = z[i - window + 1:i + 1]
        w[i] = DA.word(DA.pct(x, float(x[-1])))
    return w


RHOS = (0.90, 0.98, 0.99, 0.995, 0.998, 0.999)


def dvol_sims(phis: tuple[float, float], lengths: dict, rng) -> dict:
    """PS-1(d): (i) a series against itself agrees at 1.0; (ii) two independent AR(1) series with the real daily persistence
    agree at the chance level; (iii) operating characteristic of the cell rule (agreement >= 0.85 and block lb95 > 0.80; contradict
    if ub95 < 0.85) on correlated AR(1) pairs, at the real era lengths."""
    pa, pb = phis
    burn = C.WINDOW_DAYS + 50

    def pair(n, rho):
        from scipy.signal import lfilter

        e1 = rng.standard_normal(n + burn)
        e2 = rho * e1 + math.sqrt(1 - rho * rho) * rng.standard_normal(n + burn)
        x, y = lfilter([1.0], [1.0, -pa], e1), lfilter([1.0], [1.0, -pb], e2)
        wx, wy = sim_words(n + burn, pa, x), sim_words(n + burn, pb, y)
        return wx[burn:], wy[burn:]

    self_ag = []
    chance = []
    for _ in range(60):
        wx, wy = pair(700, 0.0)
        self_ag.append(DA.agreement(wx, wx)[0])
        chance.append(DA.agreement(wx, wy)[0])
    oc = {}
    for rho in RHOS:
        for era, n in lengths.items():
            ags, passes, contra = [], 0, 0
            for _ in range(80):
                wx, wy = pair(n, rho)
                ag, _ = DA.agreement(wx, wy)
                bt = DA.boot_agreement(wx, wy, C.DVOL_BLOCK, 400, rng)
                lb, ub = np.nanquantile(bt, 0.025), np.nanquantile(bt, 0.975)
                ags.append(ag)
                passes += bool(ag is not None and ag >= C.AGREE_H1 and lb > C.AGREE_H0)
                contra += bool(ub < C.AGREE_H1)
            oc[f"rho{rho}_{era}"] = {"mean_agreement": float(np.nanmean(ags)), "p_pass": passes / 80, "p_contradict": contra / 80, "n_days": n}
    return {"self_agreement_min": float(min(self_ag)), "chance_agreement_mean": float(np.nanmean(chance)),
            "chance_agreement_q95": float(np.nanquantile(chance, 0.95)), "operating": oc, "phis": list(phis)}


def fng_sims(design: list[dict], rng) -> dict:
    """PS-1(d) for MEC-FNG-PRICE: an F&G series independent of price (AR(1) with F&G's own lag-1 persistence) regressed on the
    REAL BTC features (their real persistence): the spurious R^2 per era (q95 = the calibrated pass threshold), and the false-pass
    rate of the bootstrap rule. IP-1: Y = the standardised equal-weight feature index + AR(1) noise at population R^2 0.5 .. 0.8."""
    y_all = np.array([r["y"] for r in design if r["day"] < C.CUT])
    phi = DA.ar1_phi(y_all)
    out = {"phi_fng": phi, "eras": {}}
    for era, (a, b) in C.FNG_ERAS.items():
        X = np.array([[r[k] for k in C.FNG_FEATURES] for r in design if a <= r["day"] < b])
        n = len(X)
        null = np.array([DA.ols_r2(DA.ar1_sim(n, phi, rng), X) for _ in range(4000)])
        fp = 0
        for _ in range(100):
            y = DA.ar1_sim(n, phi, rng)
            r2 = DA.ols_r2(y, X)
            bt = DA.boot_r2(y, X, C.FNG_BLOCK, 300, rng)
            fp += bool(r2 >= C.R2_H1 and np.quantile(bt, 0.05) > C.R2_H0)
        Xs = (X - X.mean(0)) / X.std(0)
        idx = Xs @ np.array([1.0, 1.0, 1.0, 1.0])
        idx = (idx - idx.mean()) / idx.std()
        power = {}
        q95 = float(np.quantile(null, 0.95))
        for R2 in (0.5, 0.6, 0.7, 0.8):
            s = math.sqrt((1 - R2) / R2)
            pas = con = 0
            for _ in range(80):
                e = DA.ar1_sim(n, phi, rng)
                y = idx + s * e / e.std()
                r2 = DA.ols_r2(y, X)
                bt = DA.boot_r2(y, X, C.FNG_BLOCK, 300, rng)
                lb, ub = np.quantile(bt, 0.05), np.quantile(bt, 0.95)
                pas += bool(r2 >= C.R2_H1 and lb > C.R2_H0 and r2 > q95)
                con += bool(ub < C.R2_H1)
            power[str(R2)] = {"p_pass": pas / 80, "p_contradict": con / 80}
        out["eras"][era] = {"n": n, "null_r2_median": float(np.median(null)), "null_r2_q95": q95, "null_r2_q99": float(np.quantile(null, 0.99)),
                            "null_false_pass_bootstrap_rule": fp / 100, "power": power}
    return out


# ------------------------------------------------------------------------------------------------ assemble
def main() -> dict:
    C.log("FEEDQA premise: extracts")
    ext = DA.extract()
    sha = {f"data/research/feedqa/{v}": C.sha_file(C.OUT / v) for v in DA.INPUTS.values()}
    sha["data/research/cotx/raw/BTC-USD.parquet"] = C.sha_file(C.COTX / "BTC-USD.parquet")
    dv, sv = DA.load_input("dvol"), DA.load_input("svi")
    C.log("words per day")
    words = {c: DA.daily_words(dv, sv, c) for c in C.COINS}
    C.save("words_daily.json", words)
    sha["data/research/feedqa/words_daily.json"] = C.sha_file(C.OUT / "words_daily.json")
    C.log("reproductions")
    rp = repro_players()
    rpd = repro_printed_dvol()
    rpf = repro_printed_fng()
    C.log("counts")
    cd = counts_dvol(words)
    days, close = DA.btc_daily()
    feats = DA.btc_features(days, close)
    design = DA.fng_design(DA.load_input("fng"), feats)
    cf = counts_fng(design)
    conv = btc_convention()
    lst = listing_counts()
    fam = C.ledger_family(C.FAMILY_LABEL)
    reg = C.origin_registry()
    ids = ["AUD-DVOL-LABEL", "MEC-FNG-PRICE", *C.D_IDS]
    C.log("PS-1(d) / IP-1")
    rng = np.random.default_rng(C.SEED + 2)
    phis = (DA.ar1_phi(np.concatenate([daily_log(words[c], "dvol") for c in ("BTC",)])),
            DA.ar1_phi(np.concatenate([daily_log(words[c], "svi") for c in ("BTC",)])))
    lengths = {e: min(cd[f"{c}_{e}"]["usable"] for c in C.COINS) for e in C.DVOL_ERAS}
    ds = dvol_sims(phis, lengths, rng)
    fs = fng_sims(design, np.random.default_rng(C.SEED + 3))
    thr = {"MEC-FNG-PRICE": {e: fs["eras"][e]["null_r2_q95"] for e in C.FNG_ERAS}}
    joint_dvol = {f"rho{r}": float(np.prod([ds["operating"][f"rho{r}_{e}"]["p_pass"] for e in ("E1", "E2", "E3")]) ** 2) for r in RHOS}
    joint_fng = {R2: float(np.prod([fs["eras"][e]["power"][R2]["p_pass"] for e in ("E1", "E2", "E3")])) for R2 in ("0.5", "0.6", "0.7", "0.8")}
    checks = {
        "a_extract_rows": all(v["rows"] > 1000 for v in ext.values()),
        "b1_pct_equals_live_players": rp["pct_equal_live"],
        "b2_window_pct_equals_players_dvol": rp["dvol_equal_live"] == rp["n"],
        "b3_printed_dvol_word_reproduced_95pct": rpd["with_pattern"] > 100 and rpd["word_equal"] >= 0.95 * rpd["with_pattern"],
        "b4_printed_fng_reproduced_95pct": rpf["printed"] > 100 and rpf["equal"] >= 0.95 * rpf["printed"],
        "c1_usable_days": all(cd[f"{c}_{e}"]["usable"] >= (150 if e == "HO" else 400) for c in C.COINS for e in C.DVOL_ERAS),
        "c2_fng_rows": all(cf[e] >= (150 if e == "HO" else 800) for e in C.FNG_ERAS),
        "c3_btc_usd_day_is_utc_day": conv["median_abs_log_vs_end_of_D"] < 0.002 < conv["median_abs_log_vs_end_of_D_minus_1"],
        "c4_btc_usd_no_calendar_gaps_after_2017": all((days[i] - days[i - 1]).days == 1 for i in range(1, len(days)) if days[i] >= date(2017, 1, 1)),
        "c5_manifest_sha": lst["manifest_sha256"] == C.OPT_MANIFEST_SHA,
        "c6_family_maps": fam == C.LEDGER_FAMILY,
        "c7_ids_new": not any(i in reg for i in ids),
        "d1_self_agreement_1": ds["self_agreement_min"] == 1.0,
        "d2_chance_agreement_below_h0": ds["chance_agreement_q95"] < C.AGREE_H0,
        "d3_dvol_rule_false_pass_at_rho_with_agreement_le_080": all(v["p_pass"] <= 0.10 for k, v in ds["operating"].items() if v["mean_agreement"] <= C.AGREE_H0),
        "d4_fng_null_false_pass_le_5pct": all(fs["eras"][e]["null_false_pass_bootstrap_rule"] <= 0.05 for e in C.FNG_ERAS),
    }
    fn_pins = {f"data.{f.__name__}": C.src_sha(f) for f in (DA.pct, DA.word, DA.window_pct, DA.series, DA.daily_words, DA.agreement, DA.block_starts,
                                                          DA.boot_agreement, DA.kappa, DA.btc_daily, DA.btc_features, DA.fng_design, DA.ols_r2,
                                                          DA.ols_fit, DA.boot_r2, DA.ar1_phi, DA.ar1_sim)}
    pr = {"version": C.VERSION, "data_asof": C.DATA_ASOF, "extracts": ext, "sha256": sha, "function_sha256": fn_pins,
          "repro_players": rp, "repro_printed_dvol": rpd, "repro_printed_fng": rpf, "counts_dvol": cd, "counts_fng": cf,
          "btc_convention": conv, "listing": lst, "family": {C.FAMILY_LABEL: fam}, "ps1d_dvol": ds, "ps1d_fng": fs,
          "thresholds": thr, "ip1": {"AUD-DVOL-LABEL_joint_6_cells": joint_dvol, "MEC-FNG-PRICE_joint_3_eras": joint_fng},
          "checks": checks, "all_pass": all(checks.values()), "at": datetime.now(UTC)}
    C.save("premise.json", pr)
    C.log("checks", sum(checks.values()), "/", len(checks), {k: v for k, v in checks.items() if not v})
    return pr


if __name__ == "__main__":
    main()
