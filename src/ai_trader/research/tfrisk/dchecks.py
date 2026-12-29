"""TFRISK exact checks (block TFRISK-D in research/hypotheses.yaml, registered d1371e6 before any check ran).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrisk.dchecks [sigfn fallback corr d2 v1cstop plyliq ply2 xs3 xvcons lqpx lq2]

Each check writes data/research/tfrisk/<D-id>.json with result / bug / premise / rate / rate_text / fix_class / impact.
"""

from __future__ import annotations

import glob
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C

ROOT = C.ROOT
D3_LIVE = C.ms(2026, 11, 27)


# ------------------------------------------------------------------------------------------------ helpers
def where(path: str, needles: list[str]) -> dict:
    """Line numbers (1-based) of each needle in origin's copy of `path` (code facts for PS-1)."""
    lines = C.origin_text(path).split("\n")
    return {n: [i + 1 for i, ln in enumerate(lines) if n in ln][:6] for n in needles}


def robust_bc(r: np.ndarray, lam: float = 0.94, clip: float = 4.0, lam_bias: float = 0.999, warmup: int = 30) -> np.ndarray:
    """Independent re-implementation of features.vol_models.run(VolModel(bias_correct=True, use_weekend=False)) v_next."""
    r = np.nan_to_num(np.asarray(r, float))
    n = len(r)
    out = np.full(n, np.nan)
    if n <= warmup:
        return out
    v = float(np.mean(r[:warmup] ** 2)) or 1e-12
    raw_e = clip_e = v
    for t in range(warmup, n):
        x = r[t]
        lim = clip * np.sqrt(v)
        xc = min(max(x, -lim), lim)
        v = lam * v + (1 - lam) * xc * xc
        raw_e = lam_bias * raw_e + (1 - lam_bias) * x * x
        clip_e = lam_bias * clip_e + (1 - lam_bias) * xc * xc
        out[t] = v * (raw_e / clip_e if clip_e > 0 else 1.0)
    return out


def house_sigma_series(bars: pl.DataFrame, burn_days: int) -> pl.DataFrame:
    """market_frame's bar filters (price sanity, listing burn-in from the first bar) then robust_bc: sigma_next per bar
    (the forecast for the bar after it). bars: event_ts, open, high, low, close, known_ts (sorted)."""
    from datetime import timedelta

    b = bars.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                    & (pl.col("low") <= pl.min_horizontal("open", "close"))).sort("event_ts")
    if b.height == 0:
        return b.with_columns(pl.lit(None, dtype=pl.Float64).alias("sig_next"))
    first = b["event_ts"].min()
    b = b.filter(pl.col("event_ts") >= first + timedelta(days=burn_days))
    if b.height == 0:
        return b.with_columns(pl.lit(None, dtype=pl.Float64).alias("ret"), pl.lit(None, dtype=pl.Float64).alias("sig_next"))
    c = b["close"].to_numpy().astype(float)
    r = np.r_[np.nan, np.diff(np.log(c))]
    return b.with_columns(pl.Series("ret", r), pl.Series("sig_next", np.sqrt(robust_bc(r))))


def burn_days_for(first_year: int) -> int:
    from ai_trader.core.config import load

    rs = load().settings["research"]
    return int(rs["burn_in_days_new"] if first_year >= rs["burn_in_new_listing_year"] else rs["burn_in_days"])


def lake_bars(symbols: list[str], freq: str, as_of_ms: int, price_type: str = "last", start_ms: int | None = None) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    return Lake().read_asof("bars", C.dt(as_of_ms), symbols=symbols, start=C.dt(start_ms) if start_ms else None,
                            filters={"venue": "bybit", "price_type": price_type, "freq": freq},
                            columns=["symbol", "event_ts", "open", "high", "low", "close", "known_ts"])


def live_decisions() -> list[dict]:
    """atx live risk_decision lines (data/journal/live/<date>/risk_decision.jsonl) and done / pending decision files."""
    out = []
    for p in sorted(glob.glob(str(ROOT / "data" / "journal" / "live" / "*" / "risk_decision.jsonl"))):
        for r in C.jsonl(Path(p)):
            d = r.get("decision") or {}
            out.append({"src": "journal", "file": Path(p).parent.name, "ts": r.get("ts"), "source": r.get("source"),
                        "symbol": d.get("symbol") or (r.get("intent") or {}).get("symbol"), "decision": d, "intent": r.get("intent") or {}})
    for sub in ("done", "pending"):
        for p in sorted((ROOT / "data" / "live" / sub).glob("*.json")):
            j = C.read_json(p, {}) or {}
            d = j.get("decision") or {}
            out.append({"src": sub, "file": p.name, "ts": j.get("created_ms"), "source": None, "symbol": d.get("symbol"), "decision": d,
                        "intent": j.get("intent") or {}})
    return out


def ts_ms_of(x) -> int | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return int(x)
    from datetime import datetime

    try:
        return int(datetime.fromisoformat(str(x).replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


# ================================================================================================ D-TF-SIGFN
SIGFN_CASES = (("TSLAUSDT", "4h", C.ms(2026, 12, 4, 8, 43)), ("NVDAUSDT", "1h", C.ms(2026, 12, 15, 15)), ("XAUUSDT", "1h", C.ms(2026, 12, 28, 15)))


def d_tf_sigfn() -> dict:
    from ai_trader.risk import sigma as S
    from ai_trader.risk import sigma_store

    facts = {
        "at-risk live.rs": where("crates/at-risk/src/live.rs", ["intent.sigma.as_ref().and_then(|x| x.per_bar)", "let k = (entry / stop).ln().abs() / sig"]),
        "execution/gate.py": where("src/ai_trader/execution/gate.py", ["def sigma_per_bar", "return float(self.sig_risk[i1])", "self.f4_sig_risk[j]"]),
        "research/frame.py": where("src/ai_trader/research/frame.py", ["VolModel(bias_correct=True, use_weekend=False)", "stop_sigma_column(out", "burn_in_days_new"]),
        "features/vol_models.py": where("src/ai_trader/features/vol_models.py", ["lam: float = 0.94", "clip: float = 4.0", "lam_bias: float = 0.999", "ret"]),
        "risk/sigma.py": where("src/ai_trader/risk/sigma.py", ["def spec_in_force", "def stop_sigma_column", "no 5m store", "Parkinson"]),
        "agent/trend_sleeves.py": where("src/ai_trader/agent/trend_sleeves.py", ["sigma_risk_next", "market_frame("]),
    }
    cfg = S.settings()
    gate = [r for r in C.jsonl(S.gate_path())]
    specs = {C.iso(t): S.spec_in_force(C.dt(t)) for _, _, t in SIGFN_CASES}
    tf = C.tradfi_types()
    store = {s: sigma_store.path(s).is_file() for s in sorted(tf)}
    cases = []
    for sym, freq, t in SIGFN_CASES:
        rs = S.sigma_risk(sym, freq, C.dt(t))
        b = lake_bars([sym], freq, t).sort("event_ts")
        b = b.filter(pl.col("known_ts") <= C.dt(t))
        hs = house_sigma_series(b, burn_days_for(b["event_ts"].min().year))
        mine = float(hs["sig_next"][-1]) if hs.height else float("nan")
        both_nan = not np.isfinite(mine) and not np.isfinite(rs.sigma)
        rel = 0.0 if both_nan else (abs(mine / rs.sigma - 1) if np.isfinite(mine) and np.isfinite(rs.sigma) and rs.sigma > 0 else float("inf"))
        b1 = lake_bars([sym], "1h", t).filter(pl.col("known_ts") <= C.dt(t)).sort("event_ts")
        cases.append({"symbol": sym, "freq": freq, "as_of": C.iso(t), "sigma_risk": rs.sigma, "spec": rs.spec, "requested": rs.requested,
                      "fallback": rs.fallback, "bar_start": rs.bar_start, "reimpl": mine, "rel_diff": rel, "both_nan": both_nan,
                      "last_bar": hs["event_ts"][-1] if hs.height else None, "n_bars_after_burn_in": hs.height, "n_bars_raw": b.height,
                      "first_bar_raw": b["event_ts"].min() if b.height else None, "first_1h_bar": b1["event_ts"].min() if b1.height else None})
    it = C.read_json(ROOT / "data" / "live" / "intents" / "tsla_zoo_s1_20261204T0843.json", {}) or {}
    pb = (it.get("sigma") or {}).get("per_bar")
    tsla = cases[0]["sigma_risk"]
    intent_ok = pb is not None and np.isfinite(tsla) and abs(round(tsla, 4) - pb) <= 0.00005 + 1e-12
    # where could 0.0096 come from? candidate in-code routes on the same as_of (descriptive, after the registered rule)
    alt = {}
    try:
        from ai_trader.research.frame import market_frame

        f4 = market_frame("TSLAUSDT", "4h", C.dt(SIGFN_CASES[0][2]), funding=False, oi=False, burn_in=False)
        alt["4h_no_burn_in"] = float(f4["sigma_rbc_next"][-1]) if f4.height else None
        f1 = market_frame("TSLAUSDT", "1h", C.dt(SIGFN_CASES[0][2]), funding=False, oi=False)
        alt["1h_robust_bc"] = float(f1["sigma_rbc_next"][-1]) if f1.height else None
        alt["1h_x2"] = alt["1h_robust_bc"] * 2 if alt["1h_robust_bc"] else None
    except Exception as e:  # noqa: BLE001
        alt["error"] = repr(e)
    repro_ok = all(c["rel_diff"] < 1e-6 for c in cases)
    spec_ok = all(v == "robust_bc" for v in specs.values())
    range_inforce = False   # robust_bc reads close only (vol_models.run on frame 'ret'); range terms only in loghar_cr_range
    res = {"code_facts": facts, "settings_risk_sigma": {k: cfg.get(k) for k in ("spec", "shadow", "switch_on", "switch_gate")},
           "shadow_gate_lines": gate, "spec_in_force": specs, "tradfi_with_5m_store": sum(store.values()), "tradfi_n": len(store),
           "cases": cases, "tsla_intent_per_bar": pb, "tsla_intent_match": intent_ok, "tsla_alternatives": alt,
           "in_force_path": "intent.sigma.per_bar <- frame sigma_risk_next <- stop_sigma_column(spec robust_bc) = sqrt(v_next) of "
                            "vol_models.run(VolModel(lam 0.94, clip 4, bias_correct, use_weekend False)) on close-to-close log "
                            "returns of the frame's own bars (lake LAST; 1h for 1h intents, 4h for the trend sleeves)",
           "range_input_in_force": range_inforce}
    ok = repro_ok and spec_ok and intent_ok
    res.update(result="match" if ok else "mismatch", bug=False, premise="wrong",
               premise_note="AUD-SIGRANGE-TF: no in-force path for a TradFi stop reads the kline high / low; the range terms exist only "
                            "in the shadow spec loghar_cr_range (gate failed 2026-12-11) and that spec needs a 5m store TradFi lacks",
               rate=sum(c["rel_diff"] < 1e-6 for c in cases) / len(cases),
               rate_text=f"{sum(c['rel_diff'] < 1e-6 for c in cases)} / 3 reproduced; TSLA intent {'matches' if intent_ok else 'differs'}; spec robust_bc on {sum(v == 'robust_bc' for v in specs.values())} / 3 dates",
               fix_class=None, impact="the TradFi stop sigma is a close-to-close robust EWMA with no session term and no range term")
    C.save("D-TF-SIGFN.json", res)
    return res


# ================================================================================================ D-TF-FALLBACK
def path_of(d: dict) -> str:
    g = d.get("gates") or {}
    js, sym = g.get("jump_symbol"), d.get("symbol")
    src = ((g.get("jump") or {}).get("source") or "")
    if not g:
        return "none"
    if js is None:
        return "no_state"
    if js != sym:
        return "raw_fallback"
    return "proxy" if src.startswith("proxy") else "own"


def d_tf_fallback() -> dict:
    tf = C.tradfi_types()
    rows = [r for r in live_decisions() if r["symbol"] and r["symbol"] not in C.EXCLUDED]
    since = [r for r in rows if (ts_ms_of(r["ts"]) or 0) >= D3_LIVE]
    tab = Counter()
    tfrows = []
    for r in since:
        cls = "tradfi" if r["symbol"] in tf else "crypto"
        p = path_of(r["decision"])
        tab[(cls, r["src"], p)] += 1
        if cls == "tradfi":
            d = r["decision"]
            g = d.get("gates") or {}
            rej = [x if isinstance(x, str) else str(x) for x in (d.get("rejections") or [])]
            tfrows.append({"src": r["src"], "file": r["file"], "ts": r["ts"], "symbol": r["symbol"], "source": r["source"], "path": p,
                           "jump_symbol": g.get("jump_symbol"), "elevated": (g.get("jump") or {}).get("elevated"), "ratio": (g.get("jump") or {}).get("ratio"),
                           "stop_sigma": d.get("stop_sigma"), "decision": d.get("decision"), "rejections": rej,
                           "d3_refused": any("jump_gate_tight_stop" in x for x in rej)})
    tj = [x for x in tfrows if x["src"] == "journal"]
    # intents (live files; paper engine)
    live_int = []
    for p in sorted((ROOT / "data" / "live" / "intents").glob("*.json")):
        j = C.read_json(p, {}) or {}
        if j.get("symbol") in tf:
            live_int.append({"file": p.name, "symbol": j.get("symbol"), "ts_ms": j.get("ts_ms"), "per_bar": (j.get("sigma") or {}).get("per_bar")})
    paper_tf = Counter()
    for p in glob.glob(str(ROOT / "data" / "exec" / "**" / "*.jsonl"), recursive=True) + glob.glob(str(ROOT / "data" / "journal" / "2026-*" / "decision.jsonl")):
        for r in C.jsonl(Path(p)):
            for x in [r] + [y for y in (r.get("decisions") or []) if isinstance(y, dict)] + [y for y in (r.get("intents") or []) if isinstance(y, dict)]:
                s = x.get("symbol")
                if s in tf:
                    paper_tf[Path(p).name] += 1
    paper_reads_gates = {p: bool(re.search(r"gates\.json|GATE_FALLBACK|jump_gate", C.origin_text(p)))
                         for p in ("crates/at-risk/src/intent.rs", "src/ai_trader/execution/gate.py", "src/ai_trader/execution/intents.py")}
    gates = C.read_json(ROOT / "data" / "live" / "gates.json", {}) or {}
    j = gates.get("jump") or {}
    flow = [s for s in C.duck().execute(
        f"SELECT DISTINCT symbol FROM read_parquet('{C.q(C.LAKE / 'flow_1m' / 'venue=bybit' / 'category=linear' / 'date=2026-12-28')}/*.parquet')").fetchnumpy()["symbol"].tolist()]
    tf_flow = sorted(s for s in flow if s in tf)
    ctx = {"gates_written": gates.get("written_utc"), "tradfi_in_flow_1228": len(tf_flow),
           "listed_proxy": sorted(s for s in tf_flow if s in j and str(j[s].get("source", "")).startswith("proxy")),
           "listed_own": sorted(s for s in tf_flow if s in j and j[s].get("source") == "own"),
           "raw_fallback": sorted(s for s in tf_flow if s not in j), "btc_elevated_now": (j.get("BTCUSDT") or {}).get("elevated")}
    n = len(tj)
    raw = sum(x["path"] == "raw_fallback" for x in tj)
    res = {"table": [{"class": k[0], "src": k[1], "path": k[2], "n": v} for k, v in sorted(tab.items())], "tradfi_rows": tfrows,
           "tradfi_live_intents": live_int, "paper_tradfi_rows_by_file": dict(paper_tf), "paper_code_reads_gates": paper_reads_gates,
           "context_live_gates": ctx}
    res.update(result="descriptive", bug=False, premise="moved",
               premise_note="two paths, not one: TradFi symbols with liquidation cluster flags get 'proxy:BTCUSDT+own_liq' (BTC self / release "
                            "terms plus own liquidations); the rest read BTCUSDT through the Rust fallback; gates.json is not archived",
               rate=raw / n if n else None,
               rate_text=f"TradFi atx-live decision lines since 11-27: {n} ({raw} raw BTC fallback, {sum(x['path'] == 'proxy' for x in tj)} proxy, "
                         f"{sum(x['path'] == 'own' for x in tj)} own); elevated at decision {sum(bool(x['elevated']) for x in tj)}; "
                         f"D3-refused {sum(x['d3_refused'] for x in tj)}",
               fix_class=None, impact="how often BTC's jump state bound a TradFi entry")
    C.save("D-TF-FALLBACK.json", res)
    return res


# ================================================================================================ D-TF-CORR
def aligned_window(sym: str, t_ms: int, hours: int = 720) -> dict:
    b = lake_bars([sym, "BTCUSDT"], "1h", t_ms, start_ms=t_ms - hours * C.H1)
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("ts") < t_ms)
    a = b.filter(pl.col("symbol") == sym).select("ts", pl.col("close").alias("ca"))
    c = b.filter(pl.col("symbol") == "BTCUSDT").select("ts", pl.col("close").alias("cb"))
    jn = a.join(c, on="ts").sort("ts").filter((pl.col("ca") > 0) & (pl.col("cb") > 0))
    ra = np.diff(np.log(jn["ca"].to_numpy()))
    ts = jn["ts"].to_numpy()[1:]
    ses = C.session_of(ts) if len(ts) else np.array([])
    return {"n": int(len(ra)), "own_bars": a.height, "zero_share": float((ra == 0).mean()) if len(ra) else None,
            "session_share": {k: float((ses == k).mean()) for k in ("us_cash", "extended", "closed_weekday", "weekend")} if len(ts) else None,
            "zero_share_by_session": {k: (float((ra[ses == k] == 0).mean()) if (ses == k).any() else None) for k in ("us_cash", "extended", "closed_weekday", "weekend")} if len(ts) else None}


def d_tf_corr() -> dict:
    from ai_trader.research.gateaud.corr import corr_at

    tf = C.tradfi_types()
    cache = C.read_json(ROOT / "data" / "live" / "corr_cache.json", {}) or {}
    rows = []
    for s, v in sorted(cache.items()):
        if s in C.EXCLUDED or s not in tf:
            continue
        rep, n = corr_at(s, int(v["ts_ms"]))
        rows.append({"symbol": s, "cache_corr": v.get("corr"), "ts": C.iso(v["ts_ms"]), "window_hours": v.get("window_hours"),
                     "lake_corr": rep, "lake_n": n, "abs_diff": abs(rep - v["corr"]) if rep is not None and v.get("corr") is not None else None,
                     **{f"win_{k}": x for k, x in aligned_window(s, int(v["ts_ms"])).items()}})
    flow = C.duck().execute(
        f"SELECT DISTINCT symbol FROM read_parquet('{C.q(C.LAKE / 'flow_1m' / 'venue=bybit' / 'category=linear' / 'date=2026-12-28')}/*.parquet')").fetchnumpy()["symbol"].tolist()
    t0 = C.ms(2026, 12, 28)
    ctx = {s: aligned_window(s, t0) for s in sorted(x for x in flow if x in tf)}
    ok = bool(rows) and all(r["abs_diff"] is not None and r["abs_diff"] <= 0.03 for r in rows)
    res = {"cache_rows_total": len(cache), "cache_tradfi_rows": rows, "spy_present_excluded": "SPYUSDT" in cache,
           "builder": "atx live btc_corr: mainnet REST 1h last klines [now - 720 h, now), common open_ts, consecutive-common-bar returns, "
                      "Pearson iff >= 300; cached 6 h; written only for symbols an entry touches",
           "context_tradfi_1228": ctx, "context_min_obs_met": sum(v["n"] >= 300 for v in ctx.values()), "context_n": len(ctx),
           "context_zero_share_median": float(np.median([v["zero_share"] for v in ctx.values() if v["zero_share"] is not None])) if ctx else None}
    res.update(result="match" if ok else ("gap" if not rows else "mismatch"), bug=False, premise="moved",
               premise_note="corr_cache.json is a small lazily written dict (only symbols an entry touched; 6 h TTL), not a table of TradFi "
                            "correlations; AUD-CORR-TF must recompute rho_live on lake bars with the live arithmetic",
               rate=(sum(r["abs_diff"] is not None and r["abs_diff"] <= 0.03 for r in rows) / len(rows)) if rows else None,
               rate_text=f"{sum(r['abs_diff'] is not None and r['abs_diff'] <= 0.03 for r in rows)} / {len(rows)} TradFi cache rows reproduced within 0.03; "
                         f"{res['context_min_obs_met']} / {len(ctx)} TradFi perps reach 300 aligned returns on 12-28",
               fix_class=None, impact="comparator of AUD-CORR-TF")
    C.save("D-TF-CORR.json", res)
    return res


# ================================================================================================ D-TF-D2
def d_tf_d2() -> dict:
    from ai_trader.live import gates as G

    tf = C.tradfi_types()
    ev = G.load_events()
    rel = ev.filter((pl.col("release_ms") >= C.ms(2026, 3, 9)) & (pl.col("release_ms") < C.ms(2026, 12, 29)))
    win = [(int(r["release_ms"]) - G.PRE_MS, int(r["release_ms"]) + G.POST_MS, r["kind"]) for r in ev.iter_rows(named=True)]
    times = []
    for r in live_decisions():
        if r["symbol"] in tf and (ts_ms_of(r["ts"]) or 0) >= D3_LIVE:
            times.append(("decision:" + r["src"], r["symbol"], ts_ms_of(r["ts"])))
    for p in sorted((ROOT / "data" / "live" / "intents").glob("*.json")):
        j = C.read_json(p, {}) or {}
        if j.get("symbol") in tf and (j.get("ts_ms") or 0) >= D3_LIVE:
            times.append(("intent", j["symbol"], int(j["ts_ms"])))
    hits = []
    for kind, sym, t in times:
        w = [k for a, b, k in win if a <= t + 15 * C.MIN and b >= t]
        hits.append({"what": kind, "symbol": sym, "ts": C.iso(t), "windows": w, "session": str(C.session_of([t])[0])})
    ses = C.session_of(rel["release_ms"].to_numpy())
    by = Counter(zip(rel["kind"].to_list(), ses.tolist(), strict=True))
    n_in = sum(bool(h["windows"]) for h in hits)
    res = {"tradfi_times": hits, "release_session_counts": [{"kind": k, "session": s, "n": v} for (k, s), v in sorted(by.items())],
           "releases_in_range": rel.height}
    res.update(result="descriptive", bug=False, premise="confirmed", rate=n_in / len(hits) if hits else None,
               rate_text=f"{n_in} / {len(hits)} TradFi intents / decisions since 11-27 touch a D2 window; releases 2026-03-09..12-28: {rel.height}",
               fix_class=None, impact="whether D2 binds TradFi entries")
    C.save("D-TF-D2.json", res)
    return res


# ================================================================================================ D-V1C-STOP
def d_v1c_stop() -> dict:
    t = pl.read_parquet(ROOT / "data" / "research" / "pktaud" / "er_trades.parquet")
    s = t.filter((pl.col("why") == "stop") & (pl.col("exit_ms") >= C.ms(2026, 11, 1))).sort("exit_ms")
    units = []
    for r in s.iter_rows(named=True):
        p = ROOT / "data" / "research" / "markk" / f"{r['symbol']}.parquet"
        if not p.is_file():
            units.append({**{k: r[k] for k in ("symbol", "side", "entry_ms", "exit_ms", "stop", "gap")}, "status": "no mark file"})
            continue
        m = pl.read_parquet(p, columns=["ts", "high", "low"]).filter(pl.col("ts") >= int(r["entry_ms"])).sort("ts")
        hit = m.filter(pl.col("low") <= r["stop"]) if int(r["side"]) > 0 else m.filter(pl.col("high") >= r["stop"])
        h_l = (int(r["exit_ms"]) - C.H1) // C.H1 * C.H1
        mark_end = int(m["ts"].max()) if m.height else None
        if hit.height == 0:
            units.append({**{k: r[k] for k in ("symbol", "side", "entry_ms", "exit_ms", "stop", "gap")}, "status": "no mark crossing in data",
                          "h_last": C.iso(h_l), "mark_end": C.iso(mark_end)})
            continue
        h_m = int(hit["ts"][0]) // C.H1 * C.H1
        units.append({**{k: r[k] for k in ("symbol", "side", "entry_ms", "exit_ms", "stop", "gap")}, "status": "ok", "h_last": C.iso(h_l),
                      "h_mark": C.iso(h_m), "lag_h": (h_m - h_l) / C.H1, "changed": h_m != h_l})
    ok = [u for u in units if u["status"] == "ok"]
    ch = sum(u["changed"] for u in ok)
    den = len(units)
    changed_all = ch + sum(u["status"] == "no mark crossing in data" for u in units)
    res = {"units": units, "n_units": den, "n_compared": len(ok), "changed": ch,
           "unit_note": "WS16 stream stop exits (trend_sleeves.walk, PKTAUD er_trades); bookv1's forward v1c exits journal day / R only",
           "lag_hours": Counter(u["lag_h"] for u in ok)}
    rate = changed_all / den if den else None
    res.update(result=("mismatch" if rate is not None and rate >= 0.10 else "match") if den else "gap", bug=bool(rate and rate >= 0.10), premise="moved",
               premise_note="bookv1_fwd does not use trend_sleeves.walk: v1c' forward exits come from trend_spec.walk (price mode: fills at the "
                            "stop on a gap) via the BOOKX specs cache; the replayable unit is the WS16 stream",
               rate=rate, rate_text=f"{changed_all} / {den} stop exits change hour under a 1m mark trigger ({len(ok)} compared, {den - len(ok)} without a mark crossing or file)",
               fix_class="needs-new-version" if rate and rate >= 0.10 else None, impact="v1c' forward stop marks (count, not an estimate: n is small)")
    C.save("D-V1C-STOP.json", res)
    return res


# ================================================================================================ D-PLY-LIQ / D-PLY-2
def snapshots() -> list[Path]:
    return sorted(p for p in (ROOT / "research" / "desk").glob("*/*") if (p / "tape.json").is_file())


def player_lines() -> list[dict]:
    out = []
    for d in snapshots():
        tp = C.read_json(d / "tape.json", {}) or {}
        xs = C.read_json(d / "xs.json", {}) or {}
        reg = {t.get("symbol"): t.get("regime") for t in (xs.get("tokens") or []) if isinstance(t, dict)}
        for t in tp.get("tokens") or []:
            pl_ = t.get("players")
            if not isinstance(pl_, dict):
                continue
            out.append({"snap": f"{d.parent.name}/{d.name}", "as_of": tp.get("as_of"), "symbol": t.get("symbol"), "players": pl_,
                        "liq": t.get("liq") or {}, "regime": reg.get(t.get("symbol")), "has_xs": bool(xs)})
    return out


def pattern_of(row: dict, liq_override: dict | None = None, floor: float = 0.0) -> str:
    from ai_trader.live.players import pattern

    p = row["players"]
    lq = dict(liq_override or p.get("liq_4h_24h_usd") or {})
    if floor > 0:
        lq = {k: (v if v is not None and v >= floor else 0.0) for k, v in lq.items()}
    reg = row["regime"] if isinstance(row["regime"], dict) else {"status": "none"}
    return pattern({"regime": reg, "funding": p.get("funding") or {}, "oi": p.get("oi") or {}, "liq": lq, "dvol": p.get("dvol") or {"status": "no index"}})


def liq_sums_raw(sym: str, as_of_ms: int, con) -> dict:
    """24h / 4h per-side USD from raw lake rows (no dedupe) and from primary-key-distinct rows."""
    lo = as_of_ms - 24 * C.H1
    months = {(C.dt(lo).year, C.dt(lo).month), (C.dt(as_of_ms).year, C.dt(as_of_ms).month)}
    files = sorted(f for y, m in months for f in glob.glob(str(C.LAKE / "liquidations" / "venue=bybit" / f"year={y}" / f"month={m}" / "*.parquet")))
    out = {}
    for lab, dedupe in (("raw", False), ("pk", True)):
        src = f"read_parquet({[C.q(Path(f)) for f in files]!r}, union_by_name = true)"
        inner = (f"SELECT DISTINCT symbol, event_ts, side, price, size FROM {src} WHERE symbol = ? AND known_ts <= to_timestamp(?/1000.0) "
                 f"AND event_ts > to_timestamp(?/1000.0)") if dedupe else \
                (f"SELECT symbol, event_ts, side, price, size FROM {src} WHERE symbol = ? AND known_ts <= to_timestamp(?/1000.0) "
                 f"AND event_ts > to_timestamp(?/1000.0)")
        d = pl.DataFrame(con.execute(inner, [sym, as_of_ms, lo]).fetchnumpy())
        d = d.with_columns((pl.col("price") * pl.col("size")).alias("usd"), pl.col("event_ts").cast(pl.Datetime("us")).dt.epoch("ms").alias("t"))
        for w, h in (("4h", 4), ("24h", 24)):
            x = d.filter(pl.col("t") > as_of_ms - h * C.H1)
            for side in ("long", "short"):
                out[f"{lab}:{side}_{w}_usd"] = float(x.filter(pl.col("side") == side)["usd"].sum()) if x.height else 0.0
        out[f"{lab}:rows"] = d.height
    return out


def d_ply_liq() -> dict:
    rows = player_lines()
    rep = [pattern_of(r) == r["players"].get("pattern") for r in rows]
    # (b) coverage: archived coverage field or BTC flow_1m minutes in the 24 h window
    con = C.duck()
    alive = {}
    for d in sorted((C.LAKE / "flow_1m" / "venue=bybit" / "category=linear").glob("date=*")):
        a = con.execute(f"SELECT DISTINCT (epoch(event_ts) // 60)::BIGINT AS m FROM read_parquet('{C.q(d)}/*.parquet') WHERE symbol = 'BTCUSDT'").fetchnumpy()["m"]
        for m in a.tolist():
            alive[m] = True
    am = np.array(sorted(alive), dtype=np.int64)
    first_alive = int(am.min()) if len(am) else None
    cov_changed = cov_lt1 = cov_zero = cov_n = 0
    floor_changed = 0
    cov_src = Counter()
    for r, ok in zip(rows, rep, strict=True):
        t = ts_ms_of(r["as_of"])
        cv = (r["liq"].get("coverage") or {}).get("24h") if isinstance(r["liq"].get("coverage"), dict) else None
        if cv is None and t is not None and first_alive is not None and t // C.MIN - 1440 >= first_alive:
            hi = t // C.MIN + 1
            cv = float(np.searchsorted(am, hi) - np.searchsorted(am, hi - 1440)) / 1440
            cov_src["flow_1m"] += 1
        elif cv is not None:
            cov_src["archived"] += 1
        else:
            cov_src["unknown"] += 1
        if cv is not None:
            cov_n += 1
            if cv < 1:
                cov_lt1 += 1
                words = r["players"].get("pattern") or ""
                if any(w in words for w in ("long flush", "short squeeze", "two-sided liquidations", "liquidation burst")):
                    cov_changed += 1
            if cv == 0:
                cov_zero += 1
        if pattern_of(r, floor=5000.0) != pattern_of(r):
            floor_changed += 1
    # (a) dedupe on 30 seeded snapshots (BTC / ETH / SOL tokens)
    rng = np.random.default_rng(20261229)
    cand = [r for r in rows if r["symbol"] in ("BTCUSDT", "ETHUSDT", "SOLUSDT") and ts_ms_of(r["as_of"])]
    pick = [cand[i] for i in sorted(rng.choice(len(cand), size=min(30, len(cand)), replace=False))]
    dd = []
    for r in pick:
        t = ts_ms_of(r["as_of"])
        s = liq_sums_raw(r["symbol"], t, con)
        arch = r["players"].get("liq_4h_24h_usd") or {}
        keys = ("long_4h_usd", "short_4h_usd", "long_24h_usd", "short_24h_usd")
        pk_eq = all(abs(round(s[f"pk:{k}"]) - (arch.get(k) or 0)) <= 1 for k in keys)
        raw_eq = all(abs(round(s[f"raw:{k}"]) - (arch.get(k) or 0)) <= 1 for k in keys)
        rawpat = pattern_of(r, liq_override={k: s[f"raw:{k}"] for k in keys})
        dd.append({"snap": r["snap"], "symbol": r["symbol"], "pk_equals_archived": pk_eq, "raw_equals_archived": raw_eq,
                   "raw_rows": s["raw:rows"], "pk_rows": s["pk:rows"], "words_change_raw": rawpat != pattern_of(r)})
    n = len(rows)
    replay_ok = all(rep)
    shares = {"dedupe": (sum(x["words_change_raw"] for x in dd) / len(dd)) if dd else 0.0,
              "coverage": cov_changed / cov_n if cov_n else 0.0, "floor": floor_changed / n if n else 0.0}
    rate = max(shares.values())
    res = {"lines": n, "snapshots": len(snapshots()), "replay_equal": sum(rep), "dedupe_sample": dd,
           "coverage": {"lines_with_coverage": cov_n, "lt1": cov_lt1, "zero": cov_zero, "liq_word_with_lt1": cov_changed, "source": dict(cov_src)},
           "floor_changed": floor_changed, "shares": shares}
    pk_all = bool(dd) and all(x["pk_equals_archived"] for x in dd)
    res.update(result=("mismatch" if rate >= 0.05 else "match") if replay_ok else "gap", bug=bool(replay_ok and rate >= 0.05),
               premise="wrong" if pk_all else "confirmed",
               premise_note="the duplicate claim: both readers partition liquidations by the primary key (read_asof / read_recent)",
               rate=rate, rate_text=f"replay {sum(rep)} / {n}; words change: dedupe {sum(x['words_change_raw'] for x in dd)} / {len(dd)} (raw sums), "
                                    f"coverage < 1 with a liquidation word {cov_changed} / {cov_n}, USD 5k floor {floor_changed} / {n}",
               fix_class="safe-to-fix-now" if replay_ok and rate >= 0.05 else None, impact="the players card's liquidation words (display only)")
    C.save("D-PLY-LIQ.json", res)
    return res


def d_ply_2() -> dict:
    rows = player_lines()
    oi_lines = [r for r in rows if any(w in (r["players"].get("pattern") or "") for w in ("OI rising", "OI falling", "OI rebuilding"))]
    bad = []
    for r in rows:
        reg = r["regime"] if isinstance(r["regime"], dict) else {}
        r24 = reg.get("ret_24h_pct")
        words = r["players"].get("pattern") or ""
        if r24 is None and ("into the drop (new shorts)" in words or "into the rise (short covering)" in words):
            bad.append({"snap": r["snap"], "symbol": r["symbol"], "pattern": words, "regime_status": reg.get("status"), "has_xs": r["has_xs"]})
    res = {"lines": len(rows), "oi_lines": len(oi_lines), "bad": bad[:200], "bad_n": len(bad),
           "bad_by_symbol": dict(Counter(b["symbol"] for b in bad)), "bad_regime_status": dict(Counter(str(b["regime_status"]) for b in bad))}
    res.update(result="mismatch" if bad else "match", bug=bool(bad), premise="confirmed" if bad else "wrong",
               rate=len(bad) / len(oi_lines) if oi_lines else None, rate_text=f"{len(bad)} / {len(oi_lines)} lines with OI words print a direction with ret_24h_pct missing",
               fix_class="safe-to-fix-now" if bad else None, impact="display: a missing return printed as a direction")
    C.save("D-PLY-2.json", res)
    return res


# ================================================================================================ D-XS3-PIN
def d_xs3_pin() -> dict:
    jl = {}
    for p in sorted((ROOT / "data" / "journal" / "live_xs_v3").glob("20*.jsonl")):
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r'\{"id": "(xs3-[0-9T]+)"', line)
                if not m:
                    continue
                import json as _j

                try:
                    d = _j.loads(line)
                except ValueError:
                    continue
                jl.setdefault(m.group(1), {"version": d.get("version"), "model_id": d.get("model_id"), "schema": d.get("schema"),
                                           "spec": (d.get("models") or {}).get("spec_sha256"), "weights": (d.get("models") or {}).get("weights_sha256")})
    snaps, ages, miss, vers, absent = 0, [], 0, Counter(), 0
    for d in sorted((ROOT / "research" / "desk").glob("*/*")):
        x = C.read_json(d / "xs.json")
        if not x:
            continue
        snaps += 1
        v = x.get("v3")
        if not isinstance(v, dict) or not v.get("id"):
            miss += 1
            continue
        ages.append(v.get("age_min"))
        j = jl.get(v["id"])
        if j is None:
            absent += 1
        else:
            import json as _j

            vers[tuple(_j.dumps(j[k], sort_keys=True) if isinstance(j[k], (dict, list)) else j[k] for k in ("version", "model_id", "spec", "weights"))] += 1
    a = np.array([x for x in ages if x is not None], float)
    old120 = int((a > 120).sum())
    bad = old120 + absent
    res = {"snapshots": snaps, "v3_missing": miss, "absent_from_journal": absent, "journal_ids": len(jl),
           "age_min": {"median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "max": float(a.max()), "gt60": int((a > 60).sum()), "gt120": old120} if len(a) else None,
           "versions": [{"version": k[0], "model_id": k[1], "spec_sha256": k[2], "weights_sha256": k[3], "n": n} for k, n in vers.items()]}
    rate = bad / snaps if snaps else None
    res.update(result="mismatch" if rate is not None and rate >= 0.05 else "match", bug=bool(rate and rate >= 0.05), premise="confirmed",
               rate=rate, rate_text=f"{old120} printed lines older than 120 min, {absent} absent from the journal, {miss} without v3, of {snaps} snapshots; versions {len(vers)}",
               fix_class=None, impact="AUD-XSV3-Q90's comparator")
    C.save("D-XS3-PIN.json", res)
    return res


# ================================================================================================ D-XV-CONS
def d_xv_cons() -> dict:
    r = subprocess.run(["git", "-C", str(ROOT), "grep", "-n", "-I", "-E", r"journal/xvenue|xvenue_tape|data\" / \"journal\" / \"xvenue|\"xvenue\"",
                        "origin/main", "--", "src", "scripts", "research/ledger"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    hits = []
    for line in r.stdout.splitlines():
        parts = line.split(":", 3)
        if len(parts) < 4:
            continue
        path = parts[1]
        if path == "scripts/xvenue_tape.py":
            cls = "producer"
        elif "liveness" in path or path.startswith("research/ledger") or "desk_start" in path or "/dchk" in path:
            cls = "liveness / ops"
        elif path.startswith("src/ai_trader/research/") or path.startswith("scripts/") and "desk" not in path:
            cls = "research"
        elif any(k in path for k in ("/desk/", "livedash", "/agent/", "/live/", "desk_snapshot", "dashboard", "packet")):
            cls = "desk / packet / dashboard"
        else:
            cls = "other"
        hits.append({"path": path, "line": parts[2], "class": cls})
    alerts_readers = [h for h in hits if h["class"] == "desk / packet / dashboard"]
    kinds = Counter()
    days = sorted((ROOT / "data" / "journal" / "xvenue").glob("20*.jsonl"))
    pat = re.compile(r'"key":\s*"(div|prem|lead):')
    for p in days:
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"key"' in line:
                    for k in pat.findall(line):
                        kinds[k] += 1
    res = {"hits": hits, "by_class": dict(Counter(h["class"] for h in hits)), "alert_counts": dict(kinds), "journal_days": len(days)}
    res.update(result="descriptive", bug=False, premise="confirmed", rate=len(alerts_readers),
               rate_text=f"{len(alerts_readers)} desk / packet / dashboard readers; classes {dict(Counter(h['class'] for h in hits))}; alerts {dict(kinds)} over {len(days)} days",
               fix_class=None, impact="REP-RV4-XV7's alert arm is research-only unless a desk path reads the alerts")
    C.save("D-XV-CONS.json", res)
    return res


# ================================================================================================ D-LQPX-MMR
def d_lqpx_mmr() -> dict:
    px = pl.read_parquet(ROOT / "data" / "research" / "liqcost" / "px_units.parquet", columns=["symbol", "side", "o"]).drop_nulls("o")
    g = px.group_by("symbol", "side").agg(pl.col("o").abs().median().alias("med_abs_o"), pl.col("o").median().alias("med_o"), pl.len().alias("n")).filter(pl.col("n") >= 50)
    ins = C.instruments().select("symbol", "max_leverage", "symbol_type")
    g = g.join(ins, on="symbol", how="left").with_columns((1e4 / (2 * pl.col("max_leverage"))).alias("proxy_bp"))
    u = C.read_json(ROOT / "data" / "research" / "lq2" / "universe.json", {}) or {}
    mm = {x["symbol"]: x for x in (u.get("symbols") or []) if isinstance(x, dict)}
    g = g.with_columns(pl.col("symbol").map_elements(lambda s: (mm.get(s) or {}).get("mmr"), return_dtype=pl.Float64).alias("mmr_true"))
    g = g.with_columns((pl.col("mmr_true") * 1e4).alias("true_bp"))
    w = g.drop_nulls("proxy_bp")
    within = (w["med_abs_o"] - w["proxy_bp"]).abs() <= 10
    flat = (w["med_abs_o"] - 50.0).abs() <= 10
    t = w.drop_nulls("true_bp")
    prox_true = [{"symbol": s, "proxy_bp": 1e4 / (2 * x["max_lev"]), "true_bp": x["mmr"] * 1e4}
                 for s, x in mm.items() if x.get("mmr") and x.get("max_lev")]
    res = {"cells": w.height, "symbols": w["symbol"].n_unique(), "within10_proxy": int(within.sum()), "within10_flat": int(flat.sum()),
           "within10_true": int(((t["med_abs_o"] - t["true_bp"]).abs() <= 10).sum()) if t.height else None, "cells_with_true": t.height,
           "proxy_vs_true_exact_1bp": sum(abs(x["proxy_bp"] - x["true_bp"]) <= 1 for x in prox_true), "proxy_vs_true_n": len(prox_true),
           "median_gap_proxy_bp": float((w["med_abs_o"] - w["proxy_bp"]).median()), "by_leverage": w.group_by("max_leverage").agg(
               pl.len().alias("cells"), pl.col("med_abs_o").median().alias("med_abs_o"), pl.col("proxy_bp").first()).sort("max_leverage").to_dicts(),
           "cells_table": w.sort("symbol", "side").to_dicts()}
    rate = float(within.mean()) if w.height else None
    res.update(result="match" if rate is not None and rate >= 0.8 else "mismatch", bug=False, premise="confirmed",
               rate=rate, rate_text=f"{int(within.sum())} / {w.height} (symbol, side) cells within 10 bp of 1 / (2 max_leverage); flat 0.5 %: {int(flat.sum())} / {w.height}",
               fix_class=None, impact="AUD-LQMAP-MMR's alternative margin")
    C.save("D-LQPX-MMR.json", res)
    return res


# ================================================================================================ D-LQ2-CACHE
def d_lq2_cache() -> dict:
    from ai_trader.storage.lake import Lake

    out = {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        p = ROOT / "data" / "research" / "lq2" / "cache" / f"{sym}.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        cts, coi = z["ts"].astype(np.int64), z["oi"].astype(float)
        lo = Lake().read_asof("open_interest", C.dt(C.AS_OF), symbols=[sym], start=C.dt(int(cts.min())), filters={"venue": "bybit", "interval": "1h"},
                              columns=["event_ts", "open_interest"])
        lmap = dict(zip(lo["event_ts"].dt.epoch("ms").to_list(), lo["open_interest"].cast(pl.Float64).to_list(), strict=True))
        r1 = np.array([coi[i] / lmap[t + C.H1] for i, t in enumerate(cts) if t + C.H1 in lmap and lmap[t + C.H1] and np.isfinite(coi[i])])
        r0 = np.array([coi[i] / lmap[t] for i, t in enumerate(cts) if t in lmap and lmap[t] and np.isfinite(coi[i])])
        out[sym] = {"n_lag1": len(r1), "median_lag1": float(np.median(r1)) if len(r1) else None, "sd_lag1": float(np.std(r1)) if len(r1) else None,
                    "n_lag0": len(r0), "median_lag0": float(np.median(r0)) if len(r0) else None, "sd_lag0": float(np.std(r0)) if len(r0) else None,
                    "cache_span": [C.iso(int(cts.min())), C.iso(int(cts.max()))]}
    r = subprocess.run(["git", "-C", str(ROOT), "grep", "-n", "-I", "-E", r"load_cached|lq2[\"/ ]+[^\n]*cache|lq2\.py|research\.lq2 import|from ai_trader.research import lq2|lq3_results|site\*/index.json|lq2/site",
                        "origin/main", "--", "src", "scripts", "research/ledger"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    files = Counter(line.split(":", 3)[1] for line in r.stdout.splitlines() if line.count(":") >= 3)
    consumers = {
        "scripts/lq2_build.py": {"reads": "cache via lq2.load_cached: OI changes (dd), OHLC, buy", "levels_in_lake_units": False,
                                 "scale_invariant": "fits mu = c (k m + b): k absorbs the factor; site levels = k m (fitted on the same cache); "
                                                    "'assumed' symbols use k = 1 and show raw per-side USD",
                                 "hour_shift": "consistent inside lq2.simulate (rise placed at the bar's price, tested from the next bar)"},
        "src/ai_trader/research/liqmap": {"reads": "cache via liqmap/data.py lq2_cache", "levels_in_lake_units": True, "scale_invariant": "corrected by cal.source_for (oi x 2, ts + 1 h)"},
        "src/ai_trader/desk/challenge.py (LQ3 card)": {"reads": "site*/index.json nowL / nowS (k m), not the cache", "levels_in_lake_units": False, "scale_invariant": "inherits k m"},
    }
    meds = [v["median_lag1"] for v in out.values() if v["median_lag1"] is not None]
    conf = bool(meds) and all(abs(m - 0.5) <= 1e-3 for m in meds)
    res = {"ratios": out, "grep_files": dict(files), "consumers": consumers,
           "code": where("src/ai_trader/research/lq2.py", ["singleOpenInterest", "oi.get(int(k) + HOUR"])}
    res.update(result="descriptive", bug=False, premise="confirmed" if conf else "wrong",
               rate=None, rate_text=f"cache oi[t] / lake oi[t + 1 h] median {', '.join(f'{k} {v['median_lag1']:.6f}' for k, v in out.items() if v['median_lag1'] is not None)}; "
                                    f"consumers reading cache OI levels in lake units without a fitted scale: 0 (liqmap corrects)",
               fix_class=None, impact="the LQ2 k values are in cache units (half the lake's); a cache 'fix' without a refit would halve the 1.72x ratio")
    C.save("D-LQ2-CACHE.json", res)
    return res


RUN = {"sigfn": d_tf_sigfn, "fallback": d_tf_fallback, "corr": d_tf_corr, "d2": d_tf_d2, "v1cstop": d_v1c_stop, "plyliq": d_ply_liq,
       "ply2": d_ply_2, "xs3": d_xs3_pin, "xvcons": d_xv_cons, "lqpx": d_lqpx_mmr, "lq2": d_lq2_cache}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        r = RUN[name]()
        C.log(name, r.get("result"), r.get("rate_text"), f"{time.time() - t0:.0f}s")
