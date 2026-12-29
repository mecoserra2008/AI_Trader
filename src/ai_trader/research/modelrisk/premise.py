"""D-MODELRISK-P (charter v3 PS-1): reproduce every live number MODELRISK audits from code, before registration.

Counts and mechanics only; no outcome statistic of any registered target is computed. Parts (each writes premise_<part>.json):

  sig   - sigma-shadow robust_bc 1h / 4h / 1d lines == research.frame.market_frame sigma_risk_next (as of the line and as of the
          test read time); tools.market_state robust_sigma_day == sqrt(24) x sigma_risk_next; challenge-card sigma_pct
          (1h, 24h) == desk.challenge.sigma_1h on lake bars; gate risk_daily formula and whether execution.runner runs; the
          spec in force; data spans; the pilot SE of the primary statistic on pre-IS data (2020-07..2021-06, SE only).
  nn    - decision.live_line on logged session times == the PACKET.md line; journal / scores counts, duplicates, flags, model
          hashes, eligible rows per part and horizon, issue hours; scores hit flags == band vs r_pct; v2.1 pin overlap.
  reg   - the packet's printed 1h cells == regimes.label(market_frame(sym, '1h', as_of), 1.0); common 4h closes per segment.
  tz    - trend_sleeves.stream (read-only peg cache) == monitor.json counts; full-history signals and walks run (counts only).

Run: governor light slot. `python -m ai_trader.research.modelrisk.premise <part>`.
"""

from __future__ import annotations

import glob
import json
import math
import sys
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.modelrisk import common as C

SHADOW = C.ROOT / "data" / "journal" / "sigma_shadow"
CHALL = C.ROOT / "data" / "desk" / "challenge"
SESS = C.ROOT / "data" / "sessions"
MON = C.ROOT / "data" / "models" / "risk" / "trend_sleeves"


def _dt(s: str) -> datetime:
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _frame(sym: str, freq: str, as_of: datetime) -> pl.DataFrame:
    from ai_trader.research.frame import market_frame

    return market_frame(sym, freq, as_of, funding=False, oi=False)


def _val_at(f: pl.DataFrame, close_ts: datetime, col: str = "sigma_risk_next") -> float | None:
    r = f.filter(pl.col("close_ts") == close_ts)
    if r.height == 0:
        return None
    v = r[col][0]
    return None if v is None else float(v)


# ============================================================================ sig
def premise_sig() -> dict:
    out: dict = {"checks": {}, "counts": {}, "notes": []}
    # (1) shadow lines: 3 dates x 3 symbols x 3 horizons
    dates = ["2026-12-05", "2026-12-15", "2026-12-28"]
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    rows, spec_counts = [], {}
    full = {}
    for d in dates:
        lines = [json.loads(x) for x in (SHADOW / f"{d}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        for ln in lines:
            spec_counts[ln.get("spec_in_force")] = spec_counts.get(ln.get("spec_in_force"), 0) + 1
        for sym in syms:
            cand = [ln for ln in lines if ln["symbol"] == sym and _dt(ln["as_of"]).hour == 12]
            if not cand:
                continue
            ln = cand[0]
            as_of = _dt(ln["as_of"])
            for g in ("1h", "4h", "1d"):
                h = ln["h"].get(g) or {}
                logged = h.get("robust_bc")
                bar = h.get("bar_start")
                if logged is None or bar is None:
                    rows.append({"date": d, "symbol": sym, "h": g, "logged": None, "note": "null robust_bc in the shadow line"})
                    continue
                bar = _dt(bar)
                f_now = _frame(sym, g, as_of)
                v_now = _val_at(f_now, bar)          # forecast for bar `bar` = sigma_risk_next at the bar closing at `bar`
                key = (sym, g)
                if key not in full:
                    full[key] = _frame(sym, g, C.READ_AS_OF)
                v_full = _val_at(full[key], bar)
                rows.append({"date": d, "symbol": sym, "h": g, "bar_start": bar.isoformat(), "logged": logged, "frame_as_of_line": v_now,
                             "frame_read_as_of": v_full,
                             "rel_diff_line": None if v_now is None else abs(v_now / logged - 1),
                             "rel_diff_full": None if v_full is None else abs(v_full / logged - 1)})
    ok = [r for r in rows if r.get("logged") is not None]
    out["shadow_rows"] = rows
    out["checks"]["shadow_eq_frame_as_of_line"] = bool(ok) and all(r["rel_diff_line"] is not None and r["rel_diff_line"] < 1e-9 for r in ok)
    out["checks"]["shadow_eq_frame_read_as_of_max_rel"] = max((r["rel_diff_full"] or 0) for r in ok) if ok else None
    out["counts"]["shadow_spec_in_force"] = spec_counts
    out["counts"]["shadow_files"] = len(list(SHADOW.glob("20*.jsonl")))

    # (2) tools.market_state robust_sigma_day == sqrt(24) x sigma_risk_next (3 dates, BTC)
    from ai_trader.tools.market_state import market_state

    ms_rows = []
    for d in ("2026-12-05T12:30:00+00:00", "2026-12-15T12:30:00+00:00", "2026-12-28T12:30:00+00:00"):
        as_of = _dt(d)
        t0 = time.time()
        try:
            st = market_state(["BTCUSDT"], as_of)[0]
            vol = st.get("vol") or {}
            f = _frame("BTCUSDT", "1h", as_of)
            s_h = float(f.tail(1)["sigma_risk_next"][0])
            ms_rows.append({"as_of": d, "robust_sigma_day": vol.get("robust_sigma_day"), "sqrt24_sigma_risk_next": s_h * math.sqrt(24),
                            "robust_sigma_1h_risk": vol.get("robust_sigma_1h_risk"), "frame_sigma": s_h, "runtime_s": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            ms_rows.append({"as_of": d, "error": repr(e)[:300]})
    out["market_state_rows"] = ms_rows
    good = [r for r in ms_rows if r.get("robust_sigma_day") is not None]
    out["checks"]["market_state_day_eq_sqrt24"] = bool(good) and all(abs(r["robust_sigma_day"] / r["sqrt24_sigma_risk_next"] - 1) < 1e-4 for r in good)

    # (3) challenge cards: sigma_pct 1h / 24h == challenge.sigma_1h on lake bars as the card reads them
    from ai_trader.desk.challenge import sigma_1h
    from ai_trader.desk.public import closed
    from ai_trader.storage.lake import Lake

    lake = Lake()
    files = sorted(glob.glob(str(CHALL / "2026*.json")))
    pick = [files[0], files[len(files) // 2], files[-1]] if len(files) >= 3 else files
    card_rows = []
    for fp in pick:
        doc = json.loads(open(fp, encoding="utf-8").read())
        as_of = _dt(doc["as_of"])
        for card in [c for c in doc.get("cards", []) if c.get("sigma_pct")][:3]:
            sym = card["symbol"]
            b = lake.read_asof("bars", as_of, symbols=[sym], start=as_of - timedelta(days=200),
                               filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                               columns=["symbol", "event_ts", "close_ts", "open", "high", "low", "close", "volume", "known_ts"]).drop("symbol").sort("event_ts")
            b = closed(b, as_of)
            s1 = sigma_1h(b)
            card_rows.append({"file": fp.split("\\")[-1].split("/")[-1], "symbol": sym, "card_1h": card["sigma_pct"]["1h"], "card_24h": card["sigma_pct"]["24h"],
                              "recomputed_1h": None if s1 is None else round(100 * s1, 3),
                              "recomputed_24h": None if s1 is None else round(100 * s1 * math.sqrt(24), 3)})
    out["card_rows"] = card_rows
    out["checks"]["card_sigma_reproduced"] = bool(card_rows) and all(r["recomputed_1h"] == r["card_1h"] and r["recomputed_24h"] == r["card_24h"] for r in card_rows)
    out["counts"]["challenge_records"] = len(files)

    # (4) gate: risk_daily = sigma_risk_next(1h) x sqrt(24) at execution/gate.py:502-503 is used only for the display field
    # stop_daily_sigma; the stop is STOP_K (1.5) x sqrt(bars per day) x sigma.per_bar. Does execution.runner run?
    n_runner, last_runner = 0, None
    for f in sorted(glob.glob(str(C.ROOT / "data" / "journal" / "20*" / "session_start.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if '"execution.runner"' in line:
                n_runner += 1
                last_runner = f.replace("\\", "/").split("/")[-2]
    out["counts"]["execution_runner_session_starts"] = n_runner
    out["counts"]["execution_runner_last_day"] = last_runner

    # (5) data spans of universe L (1h) as of the read time; pilot SE of the primary on 2020-07-01 .. 2021-06-30 (SE only)
    spans, pilot_cells = {}, []
    for sym in C.UNIVERSE_L:
        f = _frame(sym, "1h", C.READ_AS_OF).select("close_ts", "ret", "sigma_risk_next")
        spans[sym] = {"first": str(f["close_ts"].min()), "last": str(f["close_ts"].max()), "n": f.height}
        from ai_trader.research.modelrisk import sig as S

        p = S.origins_1h(f, warm=1000)
        p = p.filter((pl.col("t") >= datetime(2020, 7, 1, tzinfo=UTC)) & (pl.col("t") < C.IS_START))
        if p.height:
            pilot_cells.append(p.with_columns(pl.lit(sym).alias("symbol")).select("symbol", "t", "y_rb"))
        del f
    out["spans_1h"] = spans
    if pilot_cells:
        from ai_trader.research.modelrisk import sig as S

        pp = pl.concat(pilot_cells)
        se = S.boot_se_logmean(pp, "y_rb", n_boot=200)
        out["pilot"] = {"window": "2020-07-01 .. 2021-06-30", "symbols": pp["symbol"].n_unique(), "origins": pp.height, "se_logmean_two_way": se,
                        "note": "SE only; the point estimate was not printed or saved"}
    return out


# ============================================================================ nn
def _jl(p) -> list[dict]:
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def premise_nn() -> dict:
    from ai_trader.agent.decision import live_line

    out: dict = {"checks": {}, "counts": {}}
    # (1) packet line reproduction on 3 sessions per part
    sess = sorted(SESS.glob("S2026*"))
    picks = []
    for lo, hi in (C.NN_A, C.NN_B):
        cand = []
        for s in sess:
            sj = s / "session.json"
            pk = s / "PACKET.md"
            if not (sj.is_file() and pk.is_file()):
                continue
            t = _dt(json.loads(sj.read_text(encoding="utf-8"))["as_of"])
            if lo <= t < hi:
                cand.append((t, pk))
        if cand:
            picks += [cand[0], cand[len(cand) // 2], cand[-1]]
    rows = []
    for t, pk in picks:
        printed = [ln.strip()[2:] if ln.strip().startswith("- ") else ln.strip() for ln in pk.read_text(encoding="utf-8").splitlines() if "BTC live network" in ln]
        mine = live_line(t, C.NN_V1)
        rows.append({"as_of": t.isoformat(), "printed": printed[0] if printed else None, "equal": bool(printed) and printed[0].endswith(mine) or (bool(printed) and mine in printed[0])})
    out["packet_rows"] = rows
    out["checks"]["packet_line_reproduced"] = bool(rows) and all(r["equal"] for r in rows)

    # (2) v1 journal counts
    lines = []
    for f in sorted(C.NN_V1.glob("20*.jsonl")):
        lines += _jl(f)
    ids = [d.get("id") for d in lines]
    first = {}
    for d in lines:
        first.setdefault(d.get("id"), d)
    flags = {}
    for d in first.values():
        for fl in d.get("flags") or []:
            flags[fl] = flags.get(fl, 0) + 1
    models = {}
    for d in first.values():
        m = d.get("models") or {}
        key = json.dumps({k: (v.get("pt_sha256"), v.get("frozen_json_sha256")) if isinstance(v, dict) else v for k, v in sorted(m.items())}, sort_keys=True)[:400]
        models.setdefault(key, [d["as_of"], d["as_of"], 0])
        models[key][1] = d["as_of"]
        models[key][2] += 1
    out["counts"]["v1_lines"] = len(lines)
    out["counts"]["v1_unique_ids"] = len(first)
    out["counts"]["v1_duplicate_lines"] = len(ids) - len(set(ids))
    out["counts"]["v1_flags_first_lines"] = flags
    out["counts"]["v1_model_sets"] = [{"models": k, "first": v[0], "last": v[1], "n": v[2]} for k, v in models.items()]
    out["counts"]["v1_first_last"] = [min(d["as_of"] for d in lines), max(d["as_of"] for d in lines)]
    # issue hours (forecast_hour) of first lines
    hrs = {}
    for d in first.values():
        h = _dt(d["forecast_hour"]).hour if d.get("forecast_hour") else None
        hrs[h] = hrs.get(h, 0) + 1
    out["counts"]["v1_issue_hours"] = dict(sorted(hrs.items(), key=lambda x: (x[0] is None, x[0])))

    # (3) scores: dedupe, flags, hit flags vs band and r_pct (mechanics; counts only)
    sc = _jl(C.NN_V1 / "scores.jsonl")
    sfirst = {}
    for r in sc:
        sfirst.setdefault((r["id"], r["horizon"]), r)
    out["counts"]["v1_scores_rows"] = len(sc)
    out["counts"]["v1_scores_unique"] = len(sfirst)
    eq, tot, miss = 0, 0, 0
    for (i, h), r in sfirst.items():
        d = first.get(i)
        if d is None:
            miss += 1
            continue
        a = ((d.get("net") or {}).get(h) or {}).get("aci", {}).get("80") or {}
        if "lo_pct" not in a or r.get("r_pct") is None or "hit_aci80" not in r:
            continue
        tot += 1
        eq += int((a["lo_pct"] <= r["r_pct"] <= a["hi_pct"]) == bool(r["hit_aci80"]))
    out["counts"]["v1_hit80_flag_eq_band"] = {"equal": eq, "of": tot, "scores_without_line": miss}
    out["checks"]["v1_hit_flags_reproduced"] = tot > 0 and eq == tot

    def elig(r: dict) -> bool:
        fl = set(r.get("flags") or [])
        return not ({"replay", "rerun"} & fl)

    per = {}
    for (i, h), r in sfirst.items():
        d = first.get(i)
        if d is None or not elig(r):
            continue
        t = _dt(d["as_of"])
        part = "A" if C.NN_A[0] <= t < C.NN_A[1] else "B" if C.NN_B[0] <= t < C.NN_B[1] else "out"
        k = _dt(d["forecast_hour"]).hour if d.get("forecast_hour") else None
        key = f"{part}|{h}"
        per.setdefault(key, {"n": 0, "issue_hours": {}})
        per[key]["n"] += 1
        if h == "24h":
            per[key]["issue_hours"][k] = per[key]["issue_hours"].get(k, 0) + 1
    out["counts"]["v1_eligible_scored_by_part_horizon"] = per
    sflags = {}
    for r in sfirst.values():
        for fl in r.get("flags") or []:
            sflags[fl] = sflags.get(fl, 0) + 1
    out["counts"]["v1_scores_flags"] = sflags

    # (4) v2.1: lines with H-DCAL-2's pin; overlap with v1 1h ids
    pin = {"config_hash": "2d4ba801a6363fe9", "pnn_1h": ("e7c756d55281b7c0", "56ae1e478f50efbd"), "pnn_1d": ("0f22c2a234114985", "76037c1f8f01223c")}
    v2 = []
    for f in sorted(C.NN_V2.glob("20*.jsonl")):
        v2 += _jl(f)
    v2first = {}
    for d in v2:
        v2first.setdefault(d.get("id"), d)

    def pinned(d: dict) -> bool:
        m = d.get("models") or {}
        return (d.get("config_hash") == pin["config_hash"]
                and (m.get("pnn_1h", {}).get("pt_sha256"), m.get("pnn_1h", {}).get("frozen_json_sha256")) == pin["pnn_1h"]
                and (m.get("pnn_1d", {}).get("pt_sha256"), m.get("pnn_1d", {}).get("frozen_json_sha256")) == pin["pnn_1d"])

    pv = [d for d in v2first.values() if pinned(d)]
    out["counts"]["v2_lines"] = len(v2)
    out["counts"]["v2_unique"] = len(v2first)
    out["counts"]["v2_pinned_unique"] = len(pv)
    out["counts"]["v2_pinned_first_last"] = [min(d["as_of"] for d in pv), max(d["as_of"] for d in pv)] if pv else None
    out["counts"]["v2_config_hashes"] = sorted({str(d.get("config_hash")) for d in v2first.values()})
    v2sc = _jl(C.NN_V2 / "scores.jsonl")
    v2s = {}
    for r in v2sc:
        v2s.setdefault((r["id"], r["horizon"]), r)
    pair = {"A": 0, "B": 0}
    for d in pv:
        hr = d["id"].split("-")[-1]
        v1id = f"nn-{hr}"
        if (d["id"], "1h") in v2s and (v1id, "1h") in sfirst and v1id in first and elig(sfirst[(v1id, "1h")]) and elig(v2s[(d["id"], "1h")]):
            t = _dt(first[v1id]["as_of"])
            if C.NN_A[0] <= t < C.NN_A[1]:
                pair["A"] += 1
            elif C.NN_B[0] <= t < C.NN_B[1]:
                pair["B"] += 1
    out["counts"]["v1_v2pinned_paired_1h"] = pair
    a80 = [d for d in pv if (((d.get("net") or {}).get("1h") or {}).get("aci") or {}).get("80")]
    out["counts"]["v2_pinned_with_aci80_1h"] = len(a80)
    out["v2_line_keys"] = sorted((pv[0].get("net") or {}).get("1h", {}).keys()) if pv else []
    return out


# ============================================================================ reg
def premise_reg() -> dict:
    from ai_trader.research.regimes import label

    out: dict = {"checks": {}, "counts": {}}
    rows = []
    sess = sorted(SESS.glob("S2026*"))
    picks = [sess[len(sess) // 4], sess[len(sess) // 2], sess[-1]]
    for s in picks:
        sj = json.loads((s / "session.json").read_text(encoding="utf-8"))
        t = _dt(sj["as_of"])
        txt = (s / "PACKET.md").read_text(encoding="utf-8").splitlines()
        cells = []
        for ln in txt:
            if "| bar " in ln and "| cell " in ln and ln.strip().startswith("- "):
                sym = ln.strip()[2:].split()[0]
                bar = ln.split("| bar ")[1].split("|")[0].strip()
                cell = ln.split("| cell ")[1].split()[0]
                cells.append((sym, bar, cell))
        for sym, bar, cell in cells[:3]:
            f = label(_frame(sym, "1h", t), 1.0)
            bt = datetime.strptime(bar, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            r = f.filter(pl.col("event_ts") == bt)
            mine = r["cell"][0] if r.height else None
            rows.append({"session": s.name, "symbol": sym, "bar": bar, "printed": cell, "recomputed": mine, "equal": mine == cell})
    out["packet_cells"] = rows
    out["checks"]["packet_cells_reproduced"] = bool(rows) and all(r["equal"] for r in rows)
    # common 4h closes per segment (counts only; no labels compared)
    cnt = {}
    for sym in C.UNIVERSE_L:
        f1 = _frame(sym, "1h", C.READ_AS_OF).select("close_ts")
        f4 = _frame(sym, "4h", C.READ_AS_OF).select("close_ts")
        j = f1.join(f4, on="close_ts", how="inner")
        cnt[sym] = {"IS": j.filter((pl.col("close_ts") >= C.REG_IS_START) & (pl.col("close_ts") < C.CUT)).height,
                    "HO": j.filter((pl.col("close_ts") >= C.CUT) & (pl.col("close_ts") < C.READ_AS_OF)).height}
    out["counts"]["common_4h_closes"] = cnt
    out["counts"]["common_4h_closes_total"] = {k: sum(v[k] for v in cnt.values()) for k in ("IS", "HO")}
    out["settings_v0"] = __import__("ai_trader.core.config", fromlist=["load"]).load().settings["regimes"]
    return out


# ============================================================================ tz
def premise_tz() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    out: dict = {"checks": {}, "counts": {}}
    mon = json.loads((MON / "monitor.json").read_text(encoding="utf-8"))
    as_of = _dt(mon["as_of"])
    peg = TS.PegChecker(as_of, MON / "peg_checks.json", write=False)
    st = TS.stream(as_of, peg=peg)
    rep = {}
    for name, v in st.items():
        m = (mon.get("last") or {}).get(name) or {}
        r = [t["R"] for t in v["closed"]]
        rep[name] = {"closed": len(v["closed"]), "monitor_closed": m.get("closed"), "mean": float(np.mean(r)) if r else None, "monitor_mean": m.get("mean"),
                     "open": len(v["open"]), "monitor_open": m.get("open"), "errors": v["errors"]}
    out["stream_vs_monitor"] = rep
    out["checks"]["stream_reproduces_monitor"] = all(x["closed"] == x["monitor_closed"] and x["open"] == x["monitor_open"]
                                                     and (x["mean"] is None or abs(x["mean"] - x["monitor_mean"]) < 1e-9) for x in rep.values())
    # full-history feasibility (counts only): signals + walks for 2 symbols from 2021
    from ai_trader.research.modelrisk import later as LT

    feas = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        t0 = time.time()
        tr = LT.history_trades(sym, C.READ_AS_OF, "trend_zoo_ew")
        feas[sym] = {"trades_2021_on": len(tr), "first_entry": C.iso(tr[0]["entry_ms"]) if tr else None, "runtime_s": round(time.time() - t0, 1)}
    out["history_walk_counts"] = feas
    out["counts"]["walk_source_sha"] = LT.src_sha(TS.walk)
    return out


PARTS = {"sig": premise_sig, "nn": premise_nn, "reg": premise_reg, "tz": premise_tz}

if __name__ == "__main__":
    part = sys.argv[1]
    t0 = time.time()
    res = PARTS[part]()
    res["runtime_s"] = round(time.time() - t0, 1)
    C.save(f"premise_{part}.json", res)
    print(json.dumps(C.jsonable({"checks": res.get("checks"), "counts": res.get("counts")}), indent=1, default=str)[:6000])
