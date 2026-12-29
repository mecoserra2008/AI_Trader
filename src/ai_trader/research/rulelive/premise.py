"""RULELIVE premise step D-RULELIVE-P (charter v3 PS-1): comparators, reproductions, label cross-tabs, counts, a pilot on
data no test uses, and PIT checks. Counts and mechanics only on the test windows; the pilot's outcomes come from Binance 2021,
which every test excludes (disclosed). Parts (each writes data/research/rulelive/premise_<part>.json with `checks`):

  rules    D-RL-PKT-1..5, D-RL-RULE-1..6 (packets, rules.yaml, live code, journaled sessions; no market data)
  labels   D-RL-RULE-7 (start-of-day vs current 1h cell) and D-RL-RULE-8 (1h / 4h / daily / start-of-day cross-tabs and the
           flush-to-1h-R9 lag) on Bybit universe L
  repro    comparators and published numbers: contract.py's R9 warning on 3 snapshots (+ xs.regime_cells rebuilt from the
           lake), packet_rules on 3 real sessions, H-RB1 / R-RB-2 from post_cascade_study's own code as of its run,
           R-PX-2 on 3 journaled blocks, the H-WS16-15 unconstrained stream in a real packet, H-T1's holdout number
  counts   units per segment (no outcome): 1h-R9 episode starts, flush events, R-PX-2 blocked candidates; Binance and Bybit
  pilot    Binance 2021 (excluded from every test): SEs of every registered estimator -> MDE and HO power
  pit      12 PIT / causality checks per source

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name rulelive_premise -- \
        .venv/Scripts/python.exe -m ai_trader.research.rulelive.premise <part>
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.rulelive import common as C
from ai_trader.research.rulelive import core as K
from ai_trader.research.rulelive import frames as F
from ai_trader.research.rulelive import packets as P

PILOT = (C.ms(2021, 1, 1), C.ms(2022, 1, 1))
BN_IS = (C.ms(2022, 1, 1), C.CUT)
BN_HO = (C.CUT, C.BN_END)
BY_IS = (0, C.CUT)
BY_HO = (C.CUT, int(C.BYBIT_AS_OF.timestamp() * 1000))


def win(venue: str) -> dict:
    return {"IS": BN_IS, "HO": BN_HO} if venue == "bn" else {"IS": BY_IS, "HO": BY_HO}


def _in(t: int, w: tuple[int, int]) -> bool:
    return w[0] <= t < w[1]


# ============================================================================ rules
def part_rules() -> dict:
    pk = P.packets()
    out = {"PKT": P.d_pkt(pk), "RULE1": P.d_rule_1(), "RULE2": P.d_rule_2(), "RULE3": P.d_rule_3(), "RULE456": P.d_rule_4_5_6(pk)}
    out["checks"] = {f"{k}.{c}": v for k in ("PKT", "RULE1", "RULE2", "RULE3", "RULE456") for c, v in out[k]["checks"].items()}
    return out


# ============================================================================ labels (Bybit universe L)
def _xtab(a: list, b: list, cells=("R9", "R3", "R6")) -> dict:
    a, b = np.asarray(a, object), np.asarray(b, object)
    ok = np.array([x is not None and y is not None for x, y in zip(a, b, strict=True)])
    a, b = a[ok], b[ok]
    out = {"n": int(len(a)), "agree": float(np.mean(a == b)) if len(a) else None}
    for c in cells:
        na, nb, both = int(np.sum(a == c)), int(np.sum(b == c)), int(np.sum((a == c) & (b == c)))
        out[c] = {"n_a": na, "n_b": nb, "both": both, "P(b|a)": both / na if na else None, "P(a|b)": both / nb if nb else None}
    return out


def part_labels() -> dict:
    from ai_trader.research import post_cascade_study as PC

    rows = {"IS": {"h1_h4": ([], []), "h1_d": ([], []), "h1_sod": ([], []), "h4_d": ([], [])}, "HO": {"h1_h4": ([], []), "h1_d": ([], []), "h1_sod": ([], []), "h4_d": ([], [])}}
    sod_rows = {"IS": ([], []), "HO": ([], [])}
    lags = []
    for sym in K.bybit_symbols():
        f1 = F.bybit_frame(sym, "1h")
        f4 = F.bybit_frame(sym, "4h", oi=True)
        fd = F.bybit_frame(sym, "1d")
        if f1.height == 0 or f4.height == 0:
            continue
        c1 = K._ms(f1["close_ts"])
        cell1 = f1["cell"].to_list()
        hour = (c1 // C.H1) % 24
        sod_idx = {int(t // C.DAY): i for i, t in enumerate(c1) if hour[i] == 0}
        # D-RULE-7: start-of-day cell (1h row closing 00:00 of the bar's day) vs the current cell, every 1h close
        for i, t in enumerate(c1):
            j = sod_idx.get(int((t - 1) // C.DAY))      # the 00:00 row of the day the bar closes in (a 00:00 close is its own)
            if j is None:
                continue
            s = C.seg_of_ms(t)
            sod_rows[s][0].append(cell1[i])
            sod_rows[s][1].append(cell1[j])
        # D-RULE-8: at common 4h closes
        c4 = K._ms(f4["close_ts"])
        cell4 = f4["cell"].to_list()
        pos1 = {int(t): i for i, t in enumerate(c1)}
        cd = K._ms(fd["close_ts"]) if fd.height else np.zeros(0, np.int64)
        celld = fd["cell"].to_list() if fd.height else []
        for k, t in enumerate(c4):
            i = pos1.get(int(t))
            if i is None:
                continue
            s = C.seg_of_ms(t)
            jd = int(np.searchsorted(cd, t, side="right")) - 1
            dcell = celld[jd] if jd >= 0 else None
            js = sod_idx.get(int((t - 1) // C.DAY))
            rows[s]["h1_h4"][0].append(cell1[i]); rows[s]["h1_h4"][1].append(cell4[k])
            rows[s]["h1_d"][0].append(cell1[i]); rows[s]["h1_d"][1].append(dcell)
            rows[s]["h1_sod"][0].append(cell1[i]); rows[s]["h1_sod"][1].append(cell1[js] if js is not None else None)
            rows[s]["h4_d"][0].append(cell4[k]); rows[s]["h4_d"][1].append(dcell)
        # flush -> first 1h-R9 lag (post_cascade's flush definition on the lake 4h frame with 4h OI)
        fp = K.prep_4h(f4)
        for t in PC.flush_events(fp):
            T = int(fp["close_ts"][t].timestamp() * 1000)
            i = pos1.get(T)
            if i is None:
                continue
            if cell1[i] == "R9":
                j = i
                while j > 0 and cell1[j - 1] == "R9":
                    j -= 1
                lag = -(i - j)
            else:
                nx = next((j for j in range(i + 1, min(len(cell1), i + 24 * 14)) if cell1[j] == "R9"), None)
                lag = (nx - i) if nx is not None else None
            lags.append({"symbol": sym, "flush_ms": T, "seg": C.seg_of_ms(T), "h1_cell": cell1[i], "lag_h": lag})
        C.log("labels", sym, len(lags))
    out = {"RULE7": {}, "RULE8": {}}
    for s in ("IS", "HO"):
        cur, sod = sod_rows[s]
        cur_a, sod_a = np.asarray(cur, object), np.asarray(sod, object)
        ok = np.array([x is not None and y is not None for x, y in zip(cur, sod, strict=True)])
        cur_a, sod_a = cur_a[ok], sod_a[ok]
        r89c = np.isin(cur_a, ["R8", "R9"])
        r89s = np.isin(sod_a, ["R8", "R9"])
        out["RULE7"][s] = {"n_1h_closes": int(len(cur_a)), "share_sod_ne_current": float(np.mean(cur_a != sod_a)),
                           "current_in_R8R9": int(r89c.sum()), "P(sod in R8R9 | current in R8R9)": float(np.mean(r89s[r89c])) if r89c.any() else None,
                           "P(current in R8R9 | sod in R8R9)": float(np.mean(r89c[r89s])) if r89s.any() else None,
                           "P(sod != current | current in R8R9)": float(np.mean(cur_a[r89c] != sod_a[r89c])) if r89c.any() else None}
        out["RULE8"][s] = {k: _xtab(*v) for k, v in rows[s].items()}
    L = [x for x in lags if x["lag_h"] is not None]
    out["RULE8"]["flush_lag"] = {"n_flush": len(lags), "share_1h_R9_at_flush_close": float(np.mean([x["h1_cell"] == "R9" for x in lags])) if lags else None,
                                 "lag_h_quantiles": {q: float(np.quantile([x["lag_h"] for x in L], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if L else None,
                                 "no_1h_R9_within_14d": sum(1 for x in lags if x["lag_h"] is None),
                                 "by_seg": {s: sum(1 for x in lags if x["seg"] == s) for s in ("IS", "HO")}, "rows": lags}
    out["checks"] = {"crosstab_IS_nonempty": out["RULE8"]["IS"]["h1_h4"]["n"] > 10000, "crosstab_HO_nonempty": out["RULE8"]["HO"]["h1_h4"]["n"] > 1000,
                     "flush_events_found": len(lags) > 100}
    return out


# ============================================================================ repro
def _repro_post_cascade() -> dict:
    """H-RB1 / R-RB-2 published numbers from post_cascade_study's own functions as of its run (2026-11-15 09:17 UTC)."""
    from ai_trader.research import post_cascade_study as PC
    from ai_trader.research.trend_zoo_study import UNIVERSE
    from ai_trader.storage.lake import Lake

    pub = json.loads((C.ROOT / "data" / "research" / "post_cascade" / "results.json").read_text(encoding="utf-8"))
    as_of = datetime.fromisoformat(pub["as_of"])
    lake = Lake()
    t1, paths, n_ev = [], [], 0
    for sym in UNIVERSE:
        s = PC.load_symbol(sym, as_of, lake)
        if s is None:
            continue
        f = s["f"]
        for t in PC.flush_events(f):
            n_ev += 1
            row = f.row(t, named=True)
            r1 = PC.rb1(s, t)
            if r1 and "R" in r1:
                t1.append(r1)
            st = int(row["close_ts"].timestamp() * 1000)
            h1 = s["h1"]
            i0, i1 = np.searchsorted(h1["ts"], st), np.searchsorted(h1["ts"], st + PC.D["path_hours"] * C.H1)
            if h1["ts"].size and h1["ts"][-1] >= st + (PC.D["path_hours"] - 1) * C.H1 and i1 > i0:
                lo = h1["l"][i0:i1]
                jl = int(np.argmin(lo))
                paths.append({"mdd": math.log(lo[jl] / row["close"]), "hours_to_low": jl + 1, "seg": PC.seg_of(row["event_ts"])})
    mine = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        R = [x["R"] for x in t1 if x["seg"] == seg]
        mine[seg] = {"n": len(R), "mean": float(np.mean(R)) if R else None}
    pubR = {seg: {"n": pub["H-RB1"][f"pooled|{seg}"]["R"]["n"], "mean": pub["H-RB1"][f"pooled|{seg}"]["R"]["mean"]} for seg in ("llm_in_sample", "clean_holdout")}
    pm = {"mdd_median": float(np.median([p["mdd"] for p in paths])), "hours_to_low_median": float(np.median([p["hours_to_low"] for p in paths])), "n": len(paths),
          "ho_mdd_median": float(np.median([p["mdd"] for p in paths if p["seg"] == "clean_holdout"])),
          "ho_hours_median": float(np.median([p["hours_to_low"] for p in paths if p["seg"] == "clean_holdout"]))}
    pp = {"mdd_median": pub["paths"]["pooled"]["mdd"]["median"], "hours_to_low_median": pub["paths"]["pooled"]["hours_to_low"]["median"], "n": pub["paths"]["pooled"]["n"],
          "ho_mdd_median": pub["paths_by_seg"]["clean_holdout"]["mdd"]["median"], "ho_hours_median": pub["paths_by_seg"]["clean_holdout"]["hours_to_low"]["median"]}
    ok = all(mine[s]["n"] == pubR[s]["n"] and abs(mine[s]["mean"] - pubR[s]["mean"]) < 1e-9 for s in mine)
    okp = pm["n"] == pp["n"] and abs(pm["mdd_median"] - pp["mdd_median"]) < 1e-12 and pm["hours_to_low_median"] == pp["hours_to_low_median"]
    return {"as_of": pub["as_of"], "n_events": n_ev, "pub_n_events": pub["n_events"], "rb1_mine": mine, "rb1_published": pubR, "paths_mine": pm,
            "paths_published": pp, "rb1_exact": ok, "paths_exact": okp}


def _repro_px2_blocks() -> dict:
    from ai_trader.execution.gate import SymbolState
    from ai_trader.execution.signals import load_frames, strategy_refs

    v = pl.read_parquet(C.ROOT / "data" / "research" / "biases" / "vetoes.parquet")
    v = v.filter((pl.col("rules") == "R-PX-2") & pl.col("sleeve").is_in(["trend_zoo_ew", "trend_tsmom30", "bookv1_specA"])).sort("t0")
    picks = v.unique(subset=["session", "symbol"], keep="first", maintain_order=True)
    idx = sorted({0, picks.height // 2, picks.height - 1})
    out = []
    for i in idx:
        r = picks.row(i, named=True)
        sj = json.loads((P.SESS / r["session"] / "session.json").read_text(encoding="utf-8"))
        as_of = datetime.fromisoformat(sj["as_of"].replace("Z", "+00:00"))
        st = SymbolState.build(load_frames(r["symbol"], as_of, strategy_refs(["zoo_ensemble"])))
        k = st.row_at(as_of)
        dev = float(st.dev[k])
        cj = json.loads((P.SESS / r["session"] / "candidates.json").read_text(encoding="utf-8"))
        txt = [x for c in cj if c["symbol"] == r["symbol"] for x in ((c.get("gate") or {}).get("reasons") or []) if "R-PX-2" in x]
        import re

        m = re.search(r"fades a ([+-][0-9.]+) sigma", txt[0]) if txt else None
        jv = float(m.group(1)) if m else None
        f1 = F.bybit_frame(r["symbol"], "1h")
        f1 = f1.filter(pl.col("known_ts") <= as_of)
        mine = float(K.dev_1h(f1)[-1])
        side = 1 if r["side"] == "long" else -1
        out.append({"session": r["session"], "symbol": r["symbol"], "side": r["side"], "as_of": sj["as_of"], "dev_gate_now": dev, "dev_journal": jv,
                    "dev_rulelive": mine, "blocks": abs(dev) >= 2 and side == -int(np.sign(dev)),
                    "match": jv is not None and abs(dev - jv) < 0.006 and abs(mine - dev) < 0.02})
    return {"n_vetoes_px2_trend": int(v.height), "rows": out, "all_match": all(x["match"] and x["blocks"] for x in out)}


def _repro_stream() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    sid = "S20261229-0809"
    sj = json.loads((P.SESS / sid / "session.json").read_text(encoding="utf-8"))
    as_of = datetime.fromisoformat(sj["as_of"].replace("Z", "+00:00"))
    st = TS.stream(as_of)
    got = {k: {"closed": len(v["closed"]), "mean": float(np.mean([t["R"] for t in v["closed"]])) if v["closed"] else None} for k, v in st.items()}
    pub = {"trend_zoo_ew": {"closed": 8, "mean": -1.000}, "trend_tsmom30": {"closed": 7, "mean": -0.605}}
    ok = all(got[k]["closed"] == pub[k]["closed"] and abs(got[k]["mean"] - pub[k]["mean"]) < 0.0006 for k in pub)
    return {"session": sid, "as_of": sj["as_of"], "mine": got, "packet": pub, "match": ok}


def _repro_contract() -> dict:
    import glob

    from ai_trader.desk import contract as CT
    from ai_trader.desk.xs import regime_cells
    from ai_trader.storage.lake import Lake

    snaps = []
    for f in sorted(glob.glob(str(C.ROOT / "research" / "desk" / "2026-12-*" / "*" / "xs.json"))):
        try:
            x = json.loads(open(f, encoding="utf-8").read())
        except ValueError:
            continue
        toks = x.get("tokens", [])
        r9 = [t["symbol"] for t in toks if (t.get("regime") or {}).get("cell") == "R9" and t.get("asset_class") == "crypto"]
        non = [t["symbol"] for t in toks if (t.get("regime") or {}).get("cell") not in (None, "R9") and t.get("asset_class") == "crypto"]
        if r9 and non:
            snaps.append((f, r9, non, x.get("as_of")))
    pick = [snaps[0], snaps[len(snaps) // 2], snaps[-1]] if len(snaps) >= 3 else snaps
    lake = Lake()
    rows = []
    for f, r9, non, as_of in pick:
        from pathlib import Path

        d = Path(f).parent
        snap = CT.load_snapshot(d)
        res = {}
        for sym, want in ((r9[0], True), (non[0], False)):
            tok = next(t for t in snap.get("xs", {}).get("tokens", []) if t["symbol"] == sym)
            last = float(tok.get("last") or 1.0)
            prop = {"session_id": "rulelive-probe", "meta": {"model": "probe", "prompt_version": "probe", "as_of": as_of, "snapshot": str(d), "cycle_id": "probe"},
                    "proposals": [{"id": "p1", "symbol": sym, "side": "long", "entry_type": "limit", "entry_mode": "pegged_limit", "peg": "touch",
                                   "cluster": "", "channel": "", "entry": last, "stop": last * 0.97, "take_profit": last * 1.06, "targets": [last * 1.06],
                                   "p_tp": 0.35, "rules": [], "evidence": []}]}
            v = CT.validate_proposals(prop, snap)
            hit = any("R-RB-1" in w for w in v["warnings"])
            res[sym] = {"cell_snapshot": (tok.get("regime") or {}).get("cell"), "warned_R-RB-1": hit, "expected": want, "ok": hit == want}
        t = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
        bars = {s: lake.bars(s, "1h", t, start=t - timedelta(days=200)) for s in (r9[0], non[0])}
        cells = regime_cells(bars, t)
        rows.append({"snapshot": str(d.relative_to(C.ROOT)), "as_of": as_of, "probe": res,
                     "regime_cells_rebuilt": {s: cells[s].get("cell") for s in cells},
                     "rebuilt_equal": all(cells[s].get("cell") == res[s]["cell_snapshot"] for s in cells)})
    return {"snapshots_with_R9": len(snaps), "rows": rows, "all_ok": all(all(v["ok"] for v in r["probe"].values()) and r["rebuilt_equal"] for r in rows),
            "contract_line": f"src/ai_trader/desk/contract.py:{P.lineno('src/ai_trader/desk/contract.py', 'if side == \"long\" and cell == \"R9\"')}"}


def _repro_packet_rules() -> dict:
    """decision.packet_rules rebuilt on real sessions: the current rules.yaml (hash f28cc638b6) and the rules.yaml blob of
    commit 62f3aa4 (hash 56a6916314, 150 sessions), patched into research.rules.load_rules for those sessions."""
    import subprocess
    import tempfile
    from pathlib import Path
    from unittest import mock

    from ai_trader.agent.decision import packet_rules
    from ai_trader.research import rules as RR
    from ai_trader.research.playbook import rules_hash

    h_now = rules_hash()
    blob = subprocess.run(["git", "show", "62f3aa4:research/rules.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout
    tmp = Path(tempfile.gettempdir()) / "rulelive_rules_62f3aa4.yaml"
    tmp.write_bytes(blob)
    old_rules = RR.load_rules(tmp)
    h_old = rules_hash(old_rules)
    allp = P.packets()
    now_p = [p for p in allp if p["rules_hash"] == h_now and p["rules"]]
    old_p = [p for p in allp if p["rules_hash"] == h_old and p["rules"]]
    pick = [(p, None) for p in now_p] + [(p, old_rules) for p in ([old_p[0], old_p[len(old_p) // 2], old_p[-1]] if len(old_p) >= 3 else old_p)]
    rows = []
    for p, rules in pick:
        sj = json.loads((P.SESS / p["session"] / "session.json").read_text(encoding="utf-8"))
        as_of = datetime.fromisoformat(sj["as_of"].replace("Z", "+00:00"))
        withc = [s for s in sj["symbols"] if s in set(p.get("cand_symbols") or [])]
        states = {s: {"cell": p["cells"].get(s), "weekday": as_of.strftime("%a")} for s in withc} or {sj["symbols"][0]: {"cell": p["cells"].get(sj["symbols"][0]), "weekday": as_of.strftime("%a")}}
        if rules is None:
            lines = packet_rules(states, p["fired"])
        else:
            with mock.patch.object(RR, "load_rules", lambda *a, **k: old_rules):
                lines = packet_rules(states, p["fired"])
        ids = [m.group(2) for ln in lines if (m := P.RULE_LINE.match(ln))]
        rows.append({"session": p["session"], "rules_hash": p["rules_hash"], "packet": p["rules"], "rebuilt": ids, "equal": ids == p["rules"]})
    return {"rules_hash_now": h_now, "rules_hash_62f3aa4": h_old, "sessions_now": len(now_p), "sessions_62f3aa4": len(old_p), "rows": rows,
            "all_equal": len(rows) >= 3 and all(r["equal"] for r in rows)}


def _repro_t1() -> dict:
    """H-T1: zscore_reversion gross pooled mean per active bar x100, clean holdout, 23 symbols, as of the recorded row."""
    from ai_trader.research import evaluate as ev
    from ai_trader.research.frame import market_frame
    from ai_trader.research.trend_zoo_study import UNIVERSE
    from ai_trader.strategies import all_strategies

    as_of = datetime(2026, 11, 7, 17, 22, 39, tzinfo=UTC)
    strat = next(s for s in all_strategies() if s.spec.name == "zscore_reversion")
    rows = []
    for sym in UNIVERSE:
        f = market_frame(sym, "1h", as_of, flow=True)
        if f.height < 500:
            continue
        p = ev.strategy_pnl(f, strat(f), cost_bps=0.0)
        rows.append(p.select("event_ts", "pnl", "active").with_columns(pl.lit(sym).alias("symbol")))
    d = pl.concat(rows)
    seg = ev.split_by_cutoff(d)["clean_holdout"]
    act = seg.filter(pl.col("active"))
    pooled = act.group_by("event_ts").agg(pl.col("pnl").mean())
    m = float(pooled["pnl"].mean()) * 100
    return {"mine_x100": m, "recorded_x100": -3.1557308090750626, "n_symbols": len(rows), "match": abs(m - (-3.1557308090750626)) < 0.01}


def part_repro() -> dict:
    out = {}
    for name, fn in (("packet_rules", _repro_packet_rules), ("contract", _repro_contract), ("px2_blocks", _repro_px2_blocks),
                     ("stream", _repro_stream), ("post_cascade", _repro_post_cascade), ("h_t1", _repro_t1)):
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001  (reported, never hidden)
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        C.log("repro", name, json.dumps(C.jsonable({k: v for k, v in out[name].items() if k not in ("rows",)}))[:400])
    out["checks"] = {"packet_rules_equal": bool(out["packet_rules"].get("all_equal")), "contract_R9_warning": bool(out["contract"].get("all_ok")),
                     "px2_blocks_reproduced": bool(out["px2_blocks"].get("all_match")), "stream_reproduced": bool(out["stream"].get("match")),
                     "H-RB1_exact": bool(out["post_cascade"].get("rb1_exact")), "R-RB-2_paths_exact": bool(out["post_cascade"].get("paths_exact")),
                     "H-T1_reproduced": bool(out["h_t1"].get("match"))}
    return out


# ============================================================================ counts and pilot
def _units_counts(venue: str, sym: str) -> dict:
    """Counts only on the test windows (statuses and timestamps; no outcome is read). Pilot outcomes only for 2021 Binance."""
    f1, f4 = K.frames_for(venue, sym, oi=True)
    if f1.height == 0 or f4.height == 0:
        return {}
    r9 = K.r9_units(sym, f1, f4, with_controls=(venue == "bn"))
    fl = K.flush_units(sym, f1, f4) if venue == "bn" else {"events": [], "baseline": []}
    px = K.px2_units(sym, f1, f4)
    W = win(venue)
    out = {"symbol": sym, "r9": {}, "flush": {}, "px2": {}, "r9_weeks": {}, "px2_weeks": {}, "flush_weeks": {}}
    for s, w in W.items():
        u = [x for x in r9["units"] if _in(x["entry_ms"], w)]
        out["r9"][s] = {"units": len(u), "traded": sum(1 for x in u if x["status"] == "traded"), "path_ok": sum(1 for x in u if x["path"])}
        out["r9_weeks"][s] = sorted({C.week_of_ms(x["entry_ms"]) for x in u})
        e = [x for x in fl["events"] if x["entry_ms"] and _in(x["entry_ms"], w)]
        out["flush"][s] = {"events": len(e), "traded": sum(1 for x in e if x["status"] == "traded")}
        out["flush_weeks"][s] = sorted({C.week_of_ms(x["entry_ms"]) for x in e})
        p = [x for x in px["rows"] if _in(x["entry_ms"], w)]
        out["px2"][s] = {"blocked_candidates": len(p), "walk_entries": sum(1 for x in p if x["walk_entry"])}
        out["px2_weeks"][s] = sorted({C.week_of_ms(x["entry_ms"]) for x in p})
    if venue == "bn":
        out["pilot"] = {"r9": [{k: v for k, v in x.items() if k != "rb5"} for x in r9["units"] if _in(x["entry_ms"], PILOT)],
                        "controls": [x for x in r9["controls"] if _in(x["entry_ms"], PILOT)],
                        "flush": [x for x in fl["events"] if x["entry_ms"] and _in(x["entry_ms"], PILOT)],
                        "px2": [x for x in px["rows"] if _in(x["entry_ms"], PILOT)]}
    return out


def part_counts(venue: str) -> dict:
    syms = K.bn_symbols() if venue == "bn" else K.bybit_symbols()
    per = []
    for i, s in enumerate(syms):
        try:
            r = _units_counts(venue, s)
        except Exception as e:  # noqa: BLE001
            r = {"symbol": s, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        if r:
            per.append(r)
        if i % 20 == 0:
            C.log("counts", venue, i, s)
    tot = {}
    for key in ("r9", "flush", "px2"):
        tot[key] = {}
        for s in ("IS", "HO"):
            agg: dict = {}
            for r in per:
                for k, v in (r.get(key, {}).get(s) or {}).items():
                    agg[k] = agg.get(k, 0) + v
            agg["weeks"] = len({w for r in per for w in (r.get(f"{key}_weeks", {}).get(s) or [])})
            tot[key][s] = agg
    pilot = {k: [x for r in per for x in (r.get("pilot", {}).get(k) or [])] for k in ("r9", "controls", "flush", "px2")} if venue == "bn" else None
    errs = [r for r in per if "error" in r]
    C.save(f"pilot_raw_{venue}.json", pilot) if pilot is not None else None
    return {"venue": venue, "symbols": len(syms), "with_data": len([r for r in per if "r9" in r]), "errors": errs, "totals": tot,
            "checks": {"no_errors": not errs, "units_IS": tot["r9"]["IS"].get("units", 0) > 100}}


def _mde(se: float | None) -> float | None:
    return None if se is None or not np.isfinite(se) else 2.49 * se


def _power(effect: float, se: float | None) -> float | None:
    """One-sided 5 % power at `effect` (same sign as H1) for a z-test with standard error se."""
    from scipy.stats import norm

    if se is None or not np.isfinite(se) or se <= 0:
        return None
    return float(norm.sf(1.645 - abs(effect) / se))


def _scale(se_pilot: float | None, n_pilot: int, w_pilot: int, n: int, w: int) -> float | None:
    """Conservative SE at the test counts: the larger of unit scaling (se x sqrt(n_pilot / n)) and week-cluster scaling
    (se x sqrt(w_pilot / w)); R9 episodes are market-wide, so the week count usually binds."""
    if se_pilot is None or not np.isfinite(se_pilot) or not n or not w:
        return None
    return max(se_pilot * math.sqrt(n_pilot / n), se_pilot * math.sqrt(w_pilot / w))


def part_pilot() -> dict:
    """Pilot on Binance 2021 (excluded from every test): cluster SEs of every registered estimator, scaled conservatively to
    the test counts (_scale); REP-RB1-BN falls back to H-RB1's recorded CI when the pilot has < 20 trades or < 10 weeks."""
    pr = C.load("pilot_raw_bn.json")
    cb, cy = C.load("premise_counts_bn.json")["totals"], C.load("premise_counts_by.json")["totals"]
    out = {}
    # RL-RB1-1H: mean R of 1h-R9 longs; diff vs symbol-month controls
    u = [x for x in pr["r9"] if x["status"] == "traded"]
    R = np.array([x["R"] for x in u])
    g = np.array([C.week_of_ms(x["entry_ms"]) for x in u])
    m = C.cluster_mean_t(R, g)
    ctl: dict = {}
    for x in pr["controls"]:
        ctl.setdefault((x["symbol"], C.month_of_ms(x["entry_ms"])), []).append(x["R"])
    keep = [x for x in u if len(ctl.get((x["symbol"], C.month_of_ms(x["entry_ms"])), [])) >= 5]
    d = np.array([x["R"] - np.mean(ctl[(x["symbol"], C.month_of_ms(x["entry_ms"]))]) for x in keep])
    gd = np.array([C.week_of_ms(x["entry_ms"]) for x in keep])
    md = C.cluster_mean_t(d, gd) if len(d) > 2 else {"se": None, "n": len(d), "clusters": 0}
    out["RL-RB1-1H"] = {"pilot": {"n": m["n"], "weeks": m["clusters"], "mean_R": m["mean"], "se": m["se"], "diff_mean": md.get("mean"), "diff_se": md.get("se"),
                                  "diff_n": md.get("n"), "diff_weeks": md.get("clusters")}}
    for s in ("IS", "HO"):
        n, w = cb["r9"][s]["traded"], cb["r9"][s]["weeks"]
        se = _scale(m["se"], m["n"], m["clusters"], n, w)
        sed = _scale(md.get("se"), md.get("n") or 0, md.get("clusters") or 0, n, w)
        out["RL-RB1-1H"][s] = {"n_bn": n, "weeks_bn": w, "se": se, "mde": _mde(se), "se_diff": sed, "mde_diff": _mde(sed),
                               "power_at_-0.05R": _power(-0.05, max(se, sed) if se and sed else None), "power_at_-0.10R": _power(-0.10, max(se, sed) if se and sed else None),
                               "n_bybit": cy["r9"][s]["traded"], "weeks_bybit": cy["r9"][s]["weeks"]}
    # RL-RB2-1H: medians of mdd and hours_to_low
    pth = [x for x in pr["r9"] if x["path"]]
    mdd = np.array([x["path"]["mdd"] for x in pth])
    ttl = np.array([x["path"]["hours_to_low"] for x in pth])
    gp = np.array([C.week_of_ms(x["entry_ms"]) for x in pth])
    bm = C.cluster_boot_quantile(mdd, gp, 0.5)
    bt = C.cluster_boot_quantile(ttl, gp, 0.5)
    wp = len(np.unique(gp))
    out["RL-RB2-1H"] = {"pilot": {"n": len(pth), "weeks": wp, "median_mdd": float(np.median(mdd)), "median_ttl": float(np.median(ttl)),
                                  "se_median_mdd": float(np.nanstd(bm)), "se_median_ttl": float(np.nanstd(bt))}}
    for s in ("IS", "HO"):
        n, w = cb["r9"][s]["path_ok"], cb["r9"][s]["weeks"]
        a1, a2 = _scale(float(np.nanstd(bm)), len(pth), wp, n, w), _scale(float(np.nanstd(bt)), len(pth), wp, n, w)
        out["RL-RB2-1H"][s] = {"n_bn": n, "weeks_bn": w, "se_median_mdd": a1, "se_median_ttl": a2, "mde_median_mdd": _mde(a1), "mde_median_ttl_h": _mde(a2),
                               "power_drop_at_median_-0.06": _power(-0.06 - THR_MDD_P, a1), "power_ttl_at_median_36h": _power(12.0, a2)}
    # REP-RB1-BN
    fl = [x for x in pr["flush"] if x["status"] == "traded"]
    wf = len({C.week_of_ms(x["entry_ms"]) for x in fl})
    if len(fl) >= 20 and wf >= 10:
        mf = C.cluster_mean_t(np.array([x["R"] for x in fl]), np.array([C.week_of_ms(x["entry_ms"]) for x in fl]))
        se0, n0, w0, src = mf["se"], mf["n"], mf["clusters"], f"pilot ({mf['n']} trades, {mf['clusters']} weeks)"
    else:
        se0, n0, w0 = (0.359 - 0.001) / 3.92, 614, 116
        src = f"H-RB1 IS CI [-0.36, -0.00] at n 614 / 116 weeks (pilot has {len(fl)} trades in {wf} weeks)"
    out["REP-RB1-BN"] = {"pilot_trades": len(fl), "pilot_weeks": wf, "se_source": src}
    for s in ("IS", "HO"):
        n, w = cb["flush"][s]["traded"], cb["flush"][s]["weeks"]
        se = _scale(se0, n0, w0, n, w)
        out["REP-RB1-BN"][s] = {"n_bn": n, "weeks_bn": w, "se": se, "mde": _mde(se), "power_at_-0.19R": _power(-0.19, se), "power_at_-0.10R": _power(-0.10, se)}
    # RL-PX2-TREND: paired D
    px = pr["px2"]
    mp = C.cluster_mean_t(np.array([x["D"] for x in px]), np.array([C.week_of_ms(x["entry_ms"]) for x in px])) if len(px) > 2 else {"n": len(px), "se": None, "clusters": 0}
    out["RL-PX2-TREND"] = {"pilot": {"n": mp.get("n"), "mean_D": mp.get("mean"), "se": mp.get("se"), "weeks": mp.get("clusters")}}
    for s in ("IS", "HO"):
        n, w = cb["px2"][s]["blocked_candidates"], cb["px2"][s]["weeks"]
        se = _scale(mp.get("se"), mp.get("n") or 0, mp.get("clusters") or 0, n, w)
        out["RL-PX2-TREND"][s] = {"n_bn": n, "weeks_bn": w, "n_bybit": cy["px2"][s]["blocked_candidates"], "weeks_bybit": cy["px2"][s]["weeks"], "se": se,
                                  "mde": _mde(se), "power_at_-0.10R": _power(-0.10, se), "power_at_-0.16R": _power(-0.16, se)}
    out["checks"] = {"pilot_r9_n": len(u) >= 100, "pilot_paths_n": len(pth) >= 100, "pilot_px2_n": len(px) >= 20}
    return out


THR_MDD_P = math.log(0.97)


# ============================================================================ PIT
def part_pit() -> dict:
    from ai_trader.research.relx_data import load_metrics
    from ai_trader.research.repl2 import common as R2
    from ai_trader.storage.lake import Lake

    rng = np.random.default_rng(C.SEED)
    syms = K.bn_symbols()
    res: dict = {"bn_cache": [], "bn_oi": [], "bn_label_1h": [], "bn_label_4h": [], "bn_sigma4": [], "bn_dev": [], "bn_zoo": [], "bybit_asof": [], "bybit_label": []}
    pick = [syms[i] for i in rng.choice(len(syms), 12, replace=False)]
    for sym in pick:
        h = F.read_cache_1h(sym)
        raw = R2.read_raw(sym)
        mask, _ = R2.filler_mask(raw["ts"].to_numpy(), raw["open"].to_numpy(), raw["high"].to_numpy(), raw["low"].to_numpy(), raw["close"].to_numpy(),
                                 raw["volume"].to_numpy(), raw["n_trades"].to_numpy(), raw["quote_vol"].to_numpy())
        raw = raw.filter(~pl.Series(mask))
        i = int(rng.integers(0, h.height))
        t = int(h["ts"][i])
        m = raw.filter((pl.col("ts") >= t) & (pl.col("ts") < t + C.H1))
        ok = m.height > 0 and abs(m["close"][-1] - h["close"][i]) < 1e-9 and abs(m["high"].max() - h["high"][i]) < 1e-9 and abs(m["low"].min() - h["low"][i]) < 1e-9 \
            and int(m["ts"].max()) + C.MIN <= t + C.H1
        res["bn_cache"].append({"symbol": sym, "hour": C.iso(t), "ok": bool(ok)})
        o = pl.read_parquet(C.BN / f"{sym}_oi4h.parquet") if (C.BN / f"{sym}_oi4h.parquet").exists() else pl.DataFrame()
        if o.height:
            j = int(rng.integers(0, o.height))
            T = int(o["close_ms"][j])
            mt = load_metrics(sym).filter(pl.col("known_ts") <= T).sort("known_ts")
            okk = mt.height > 0 and abs(float(mt["sum_open_interest"][-1]) - float(o["oi"][j])) < 1e-3 * max(1.0, abs(float(o["oi"][j]))) and int(mt["known_ts"][-1]) <= T
            res["bn_oi"].append({"symbol": sym, "close": C.iso(T), "ok": bool(okk)})
        f1 = F.bn_frame_1h(sym)
        b1 = F.bn_1h_raw(sym)
        if f1.height > 3000:
            k = int(rng.integers(2500, f1.height - 1))
            T = f1["close_ts"][k]
            ft = F.enrich_label(b1.filter(pl.col("close_ts") <= T), 1.0)
            ok1 = ft["cell"][-1] == f1["cell"][k] and abs(float(ft["sigma_risk_next"][-1]) - float(f1["sigma_risk_next"][k])) < 1e-12
            res["bn_label_1h"].append({"symbol": sym, "t": str(T), "ok": bool(ok1)})
            dv_full = K.dev_1h(f1)[k]
            dv_tr = K.dev_1h(ft)[-1]
            res["bn_dev"].append({"symbol": sym, "t": str(T), "ok": bool(np.isclose(dv_full, dv_tr, equal_nan=True))})
        f4 = F.bn_frame_4h(sym, oi=False)
        if f4.height > 700:
            from ai_trader.agent import trend_sleeves as TS

            k = int(rng.integers(600, f4.height - 1))
            T = f4["close_ts"][k]
            b4 = F._sanity_burn(F._bars(F.agg_4h(F.read_cache_1h(sym)), C.H4))
            ft = F.enrich_label(b4.filter(pl.col("close_ts") <= T), 4.0)
            ok4 = ft["cell"][-1] == f4["cell"][k]
            res["bn_label_4h"].append({"symbol": sym, "t": str(T), "ok": bool(ok4)})
            res["bn_sigma4"].append({"symbol": sym, "t": str(T), "ok": bool(abs(float(ft["sigma_risk_next"][-1]) - float(f4["sigma_risk_next"][k])) < 1e-12)})
            zf, zt = TS.compute_signals(f4)["zoo_ew"][k], TS.compute_signals(ft)["zoo_ew"][-1]
            res["bn_zoo"].append({"symbol": sym, "t": str(T), "ok": bool(np.isclose(zf, zt, equal_nan=True))})
    lake = Lake()
    for sym in K.bybit_symbols()[:12]:
        t = datetime(2026, 9, 1, 3, 30, tzinfo=UTC) + timedelta(days=int(rng.integers(0, 90)), hours=int(rng.integers(0, 24)))
        from ai_trader.research.frame import market_frame
        from ai_trader.research.regimes import label

        f = market_frame(sym, "1h", t, funding=False, oi=False)
        res["bybit_asof"].append({"symbol": sym, "as_of": t.isoformat(), "max_known": str(f["known_ts"].max()), "ok": bool(f["known_ts"].max() <= t)})
        full = F.bybit_frame(sym, "1h")
        lt = label(f, 1.0)
        T = lt["close_ts"][-1]
        row = full.filter(pl.col("close_ts") == T)
        res["bybit_label"].append({"symbol": sym, "t": str(T), "ok": bool(row.height == 1 and row["cell"][0] == lt["cell"][-1])})
    _ = lake
    out = {k: {"n": len(v), "pass": sum(1 for x in v if x["ok"]), "rows": v} for k, v in res.items()}
    out["checks"] = {f"{k}_all_pass": (v["n"] >= 10 and v["pass"] == v["n"]) for k, v in out.items() if isinstance(v, dict) and "n" in v}
    return out


def main(part: str) -> None:
    if part == "rules":
        r = part_rules()
    elif part == "labels":
        r = part_labels()
    elif part == "repro":
        r = part_repro()
    elif part in ("counts_bn", "counts_by"):
        r = part_counts(part.split("_")[1])
    elif part == "pilot":
        r = part_pilot()
    elif part == "pit":
        r = part_pit()
    else:
        raise SystemExit(f"unknown part {part}")
    C.save(f"premise_{part}.json", r)
    C.log(part, json.dumps(C.jsonable(r.get("checks")), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
