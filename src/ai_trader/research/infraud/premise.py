"""D-INFRAUD-P: the premise step for MEC-COL-STALL (charter v3 PS-1). Counts and mechanics only: no stall pair, no silent
run, no event share is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name infraud --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.infraud.premise

Builds (data/research/infraud/):
- masks.npz: the minute grid 2026-11-07 00:00 .. 2026-12-29 00:00 UTC (74,880 minutes) per category (linear, spot):
  row[s, m] (a flow_1m row, latest revision per (symbol, minute), known_ts < 2026-12-29), act[s, m] (that row has a trade or
  a book update), liveness_ok[m] (a collector log line in the 1,500 s before the minute's end: liveness's RED limit for
  the collector, 2 x 600 s + 300 s lag), up[c, m] (the collector process ticking for category c: rows for >= 50 % of the
  category's symbols seen that day), packed bits;
- premise_{comparator,connections,liveness,liquid,counts,power,sanity,pit}.json, each with `checks` (all must pass, RB-1).

Activity rule (declared before counting, TW-1: thresholds fixed a priori): a symbol on a configured connection with rows
on >= 80 % of the data days of Part A and of Part B, and median book_updates >= 60 and median trades >= 5 per minute over
its liveness-OK, process-up minutes with a row. The first count passed 82 linear symbols, TradFi perps and the sector
stream included; their underlying markets close or thin out, so a 2-minute silence there can be the market, not the feed.
The PRIMARY universe is therefore the configured liquid tiers (linear streams 0-2 of settings.yaml flow.streams: BTC/ETH,
Tier A, Tier B crypto perps, tiered by 7-day turnover in research/reports/bybit_instruments_2026-11-07.md) that pass the
activity rule; the other tiers and spot are descriptive arms. (Changed after the first count, before any outcome; disclosed
in the premise report.)"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from . import common as C
from . import stall as ST

T0, T1 = C.ms(2026, 11, 7), C.ms(2026, 12, 29)
SPLIT = C.ms(2026, 12, 1)                  # Part A = November (11-07 .. 11-30), Part B = December (12-01 .. 12-28)
M = (T1 - T0) // C.MIN
CATS = ("linear", "spot")
LIVE_LIMIT_S = 2 * 600 + 300               # liveness RED limit for the collector's log output (loops.yaml:20, lag 300)
UP_FRAC = 0.5
LIQ_BOOK, LIQ_TRADES, LIQ_DAYS = 60, 5, 0.8
PRIMARY_STREAMS = (0, 1, 2)                # linear BTC/ETH, Tier A, Tier B (the configured liquid tiers)
CFG_REF = "origin/main"
D8_REF = "340a060"                         # the D8 collector config (2026-11-27)


# ------------------------------------------------------------------------------------------------- connections
def connections(settings_text: str) -> list[dict]:
    """The collector's websocket connections from a settings.yaml text: streams chunked by symbols_per_conn, in order
    (collector.rs run); per category a running conn index (the log's conn counts across categories)."""
    import yaml

    f = yaml.safe_load(settings_text)["flow"]
    per = int(f.get("symbols_per_conn", 25))
    out, ci = [], 0
    for si, st in enumerate(f["streams"]):
        syms = list(st["symbols"])
        for k in range(0, len(syms), per):
            ch = syms[k:k + per]
            out.append({"conn": ci, "stream": si, "category": st["category"], "depth": int(st["depth"]), "symbols": ch,
                        "label": f"{st['category']}/{st['depth']} {ch[0]}+{len(ch) - 1}"})
            ci += 1
    return out


def tier_of(stream: int, cat: str) -> str:
    names = {0: "A0_btc_eth", 1: "A_tier", 2: "B_tier", 3: "tradfi", 4: "tradfi_wave2", 5: "sector", 6: "mm_universe"}
    return ("spot_" if cat == "spot" else "") + names.get(stream if cat == "linear" else stream - 7, f"s{stream}")


# ------------------------------------------------------------------------------------------------- the grid
def day_files(cat: str) -> list:
    d = C.LAKE / "flow_1m" / "venue=bybit" / f"category={cat}"
    return sorted(p for p in d.glob("date=*") if T0 <= C.ms(*map(int, p.name[5:].split("-"))) < T1)


def read_day(path, sym_index: dict[str, int]):
    """One day's minutes: (sym idx, minute idx, act, book_updates, trades) after the latest revision per (symbol, minute),
    known_ts < AS_OF; plus counts (rows, duplicates, unknown symbols)."""
    import polars as pl
    import pyarrow.parquet as pq

    parts = []
    for f in sorted(path.glob("*.parquet")):
        t = pl.from_arrow(pq.read_table(f, columns=["symbol", "event_ts", "n_buy", "n_sell", "book_updates", "known_ts"]))
        parts.append(t.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t"), pl.col("known_ts").dt.epoch("ms").alias("k")).drop("event_ts", "known_ts"))
    t = pl.concat(parts)
    n_raw = t.height
    t = t.filter(pl.col("k") < C.AS_OF)
    n_pit = n_raw - t.height
    t = t.sort(["symbol", "t", "k"], descending=[False, False, True])
    n0 = t.height
    t = t.unique(["symbol", "t"], keep="first")
    dup = n0 - t.height
    unknown = sorted(set(t["symbol"].unique().to_list()) - set(sym_index))
    t = t.filter(pl.col("symbol").is_in(list(sym_index)))
    si = np.array([sym_index[s] for s in t["symbol"].to_list()], np.int32)
    mi = ((t["t"].to_numpy() - T0) // C.MIN).astype(np.int64)
    bu = t["book_updates"].fill_null(0).to_numpy().astype(np.int64)
    tr = (t["n_buy"].fill_null(0) + t["n_sell"].fill_null(0)).to_numpy().astype(np.int64)
    off_grid = int(np.sum((t["t"].to_numpy() - T0) % C.MIN != 0))
    return si, mi, bu, tr, {"rows": n_raw, "dropped_known_after_as_of": n_pit, "duplicates": dup, "unknown_symbols": unknown, "off_grid": off_grid}


def liveness_mask() -> tuple[np.ndarray, dict]:
    """liveness_ok[m]: a collector log line (any timestamped line or a '### start') in the LIVE_LIMIT_S seconds before the
    minute's end (minute bins m - 24 .. m)."""
    has = np.zeros(M, bool)
    n_lines = 0
    for kind, t, _s in C.iter_log(C.log_files("collector")):
        if kind in ("line", "start") and t is not None:
            k = (t - T0) // C.MIN
            if 0 <= k < M:
                has[k] = True
                n_lines += 1
    w = LIVE_LIMIT_S // 60 - 1                         # 24 earlier bins + the minute itself
    c = np.r_[0, np.cumsum(has.astype(np.int64))]
    idx = np.arange(M)
    lo = np.maximum(idx - w, 0)
    ok = (c[idx + 1] - c[lo]) > 0
    return ok, {"lines_in_window": n_lines, "minutes_with_a_line": int(has.sum())}


def build() -> dict:
    cfg_text = C.origin_text("config/settings.yaml", CFG_REF)
    conns = connections(cfg_text)
    cats = {}
    for cat in CATS:
        syms = [s for c in conns if c["category"] == cat for s in c["symbols"]]
        cats[cat] = {"symbols": syms, "index": {s: i for i, s in enumerate(syms)}}
    row = {c: np.zeros((len(cats[c]["symbols"]), M), bool) for c in CATS}
    act = {c: np.zeros((len(cats[c]["symbols"]), M), bool) for c in CATS}
    bu16 = {c: np.zeros((len(cats[c]["symbols"]), M), np.uint16) for c in CATS}
    tr16 = {c: np.zeros((len(cats[c]["symbols"]), M), np.uint16) for c in CATS}
    days = {c: [] for c in CATS}
    read = {c: {} for c in CATS}
    for cat in CATS:
        for p in day_files(cat):
            si, mi, bu, tr, info = read_day(p, cats[cat]["index"])
            ok = (mi >= 0) & (mi < M)
            si, mi, bu, tr = si[ok], mi[ok], bu[ok], tr[ok]
            row[cat][si, mi] = True
            act[cat][si, mi] = (bu + tr) > 0
            bu16[cat][si, mi] = np.clip(bu, 0, 65535)
            tr16[cat][si, mi] = np.clip(tr, 0, 65535)
            days[cat].append(p.name[5:])
            read[cat][p.name[5:]] = info
            C.log(cat, p.name, info["rows"])
    live, live_info = liveness_mask()
    up = {}
    for cat in CATS:
        cnt = row[cat].sum(0)
        ref = np.zeros(M)
        for d in range(M // 1440):
            sl = slice(d * 1440, (d + 1) * 1440)
            seen = int(row[cat][:, sl].any(1).sum())
            ref[sl] = seen
        up[cat] = (ref > 0) & (cnt >= UP_FRAC * ref)
    return {"conns": conns, "cats": cats, "row": row, "act": act, "bu": bu16, "tr": tr16, "days": days, "read": read,
            "live": live, "live_info": live_info, "up": up, "cfg_text": cfg_text}


def conn_of(conns: list[dict], cat: str) -> dict[str, dict]:
    return {s: c for c in conns if c["category"] == cat for s in c["symbols"]}


def eligibility(G: dict, cat: str) -> tuple[np.ndarray, np.ndarray]:
    """(elig_lv, elig_conn) [symbols x minutes]: liveness OK and the category's process ticking; and, in addition, at least
    one OTHER symbol on the same connection active in the minute."""
    base = G["live"] & G["up"][cat]
    syms = G["cats"][cat]["symbols"]
    idx = G["cats"][cat]["index"]
    a = G["act"][cat]
    lv = np.broadcast_to(base, a.shape).copy()
    cn = np.zeros_like(lv)
    for c in G["conns"]:
        if c["category"] != cat:
            continue
        ii = [idx[s] for s in c["symbols"] if s in idx]
        tot = a[ii].sum(0)
        for i in ii:
            cn[i] = base & ((tot - a[i]) >= 1)
    assert len(syms) == a.shape[0]
    return lv, cn


def part_masks() -> tuple[np.ndarray, np.ndarray]:
    t = T0 + C.MIN * np.arange(M, dtype=np.int64)
    return t < SPLIT, t >= SPLIT


def liquid(G: dict, cat: str) -> tuple[list[str], dict]:
    syms = G["cats"][cat]["symbols"]
    pa, pb = part_masks()
    base = G["live"] & G["up"][cat]
    da = [d for d in G["days"][cat] if C.ms(*map(int, d.split("-"))) < SPLIT]
    db = [d for d in G["days"][cat] if C.ms(*map(int, d.split("-"))) >= SPLIT]
    out, info = [], {}
    for i, s in enumerate(syms):
        r = G["row"][cat][i]
        dA = sum(1 for d in range(len(da)) if r[(C.ms(*map(int, da[d].split("-"))) - T0) // C.MIN:][:1440].any())
        dB = sum(1 for d in range(len(db)) if r[(C.ms(*map(int, db[d].split("-"))) - T0) // C.MIN:][:1440].any())
        m = base & r
        mb = float(np.median(G["bu"][cat][i][m])) if m.any() else 0.0
        mt = float(np.median(G["tr"][cat][i][m])) if m.any() else 0.0
        ok = dA >= LIQ_DAYS * len(da) and dB >= LIQ_DAYS * len(db) and mb >= LIQ_BOOK and mt >= LIQ_TRADES
        info[s] = {"days_A": dA, "days_B": dB, "median_book": mb, "median_trades": mt, "liquid": ok}
        if ok:
            out.append(s)
    return out, info


def hour_units(elig: np.ndarray, rows: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Eligible symbol-hours (bool [len(rows) x H]) and hour starts for the given symbol rows (no outcome used)."""
    e = elig[rows]
    H = M // 60
    return e[:, :H * 60].reshape(len(rows), H, 60).all(axis=2), T0 + 3_600_000 * np.arange(H, dtype=np.int64)


def counts(G: dict, cat: str, symbols: list[str]) -> dict:
    idx = G["cats"][cat]["index"]
    rows = [idx[s] for s in symbols]
    lv, cn = eligibility(G, cat)
    out = {}
    for name, el in (("primary_conn_flowing", cn), ("secondary_liveness_only", lv)):
        eh, hrs = hour_units(el, rows)
        per = {}
        for part, msk in (("A", hrs < SPLIT), ("B", hrs >= SPLIT)):
            e = eh[:, msk]
            day = (hrs[msk] - T0) // C.DAY
            cl = {(r, int(d)) for r in range(len(rows)) for d in np.unique(day[e[r]])}
            per[part] = {"units": int(e.sum()), "clusters": len(cl), "days": int(len(np.unique(np.broadcast_to(day, e.shape)[e]))) if e.any() else 0,
                         "hours_any_symbol": int(e.any(0).sum())}
        out[name] = per
    return out


# ------------------------------------------------------------------------------------------------- the premise
def run() -> dict:
    t0 = time.time()
    G = build()
    pa, pb = part_masks()
    res = {}

    # comparator: the cited mechanics at origin
    cites = [C.cited("crates/at-flow/src/collector.rs", 285, 287, ["for ((si, _), f) in flows.iter_mut()", "f.advance(now, &mut buffers[*si]);"]),
             C.cited("crates/at-flow/src/candle.rs", 367, 379, ["if self.quiet()", "self.jump_to(target);", "self.emit_front(now, out);"]),
             C.cited("crates/at-flow/src/collector.rs", 120, 121, ["pub fn next_silence_limit"]),
             C.cited("crates/at-flow/src/collector.rs", 126, 126, ["let mut limit = silence_ms;"]),
             C.cited("research/ledger/loops.yaml", 20, 20, ['collector:    {outputs: [{path: "logs/collector_*.log", cadence_s: 600}]}']),
             C.cited("config/settings.yaml", 149, 157, ["grace_ms: 1500", "silence_secs: 30", "heartbeat_secs: 60", "symbols_per_conn: 25"])]
    res["comparator"] = {"cites": cites, "mechanics": [
        "collector.rs run: every 500 ms tick calls advance() on every configured symbol, so while the process ticks each symbol gets a 3 s candle (an empty one if nothing arrived): a missing row means the process was down or suspended, not a silent symbol",
        "candle.rs close_until: a quiet symbol that is more than 200 candles (10 min) behind jumps without emitting, which happens only after the process was suspended",
        "a silent symbol therefore shows as rows with book_updates == 0 and n_buy + n_sell == 0 (book state carried forward); the spec's 'gap with no 3 s candle' is recast as 'no row, or a row with no trade and no book update'",
        "supervise(): the silence limit is set when a session ends and kept for the whole next session (D-COL-1)"],
        "checks": {"cites_confirmed": all(c["premise"] == "confirmed" for c in cites)}}

    # connections: the config map, unchanged for the liquid streams since the D8 build; data symbols vs config
    d8 = connections(C.origin_text("config/settings.yaml", D8_REF))
    now_c = G["conns"]
    same = {c["label"]: c["symbols"] for c in d8 if c["stream"] <= 3 or c["category"] == "spot"}
    cur = {c["label"]: c["symbols"] for c in now_c if c["stream"] <= 3 or c["category"] == "spot"}
    unknown = Counter(s for cat in CATS for info in G["read"][cat].values() for s in info["unknown_symbols"])
    res["connections"] = {"n_conns": len(now_c), "labels": [c["label"] for c in now_c], "d8_vs_now_first_streams_equal": same == cur,
                          "d8_only": sorted(set(same) - set(cur)), "now_only": sorted(set(cur) - set(same)),
                          "symbols_in_data_not_in_config": dict(unknown.most_common(20)),
                          "checks": {"first_streams_unchanged": all(cur.get(k) == v for k, v in same.items() if k in cur),
                                     "config_parses": len(now_c) > 0}}

    # liveness mask and the process-up masks
    live = G["live"]
    li = {"minutes": M, "liveness_ok": {"A": int(live[pa].sum()), "B": int(live[pb].sum())}, **G["live_info"]}
    for cat in CATS:
        up = G["up"][cat]
        li[f"up_{cat}"] = {"A": int(up[pa].sum()), "B": int(up[pb].sum())}
        li[f"up_and_live_{cat}"] = {"A": int((up & live)[pa].sum()), "B": int((up & live)[pb].sum())}
        li[f"up_not_live_{cat}"] = int((up & ~live).sum())
        li[f"live_not_up_{cat}"] = int((live & ~up).sum())
    li["checks"] = {"live_minutes_nonzero": li["liveness_ok"]["A"] > 0 and li["liveness_ok"]["B"] > 0,
                    "up_implies_live_mostly": li["up_not_live_linear"] <= 0.02 * max(1, int(G["up"]["linear"].sum()))}
    res["liveness"] = li

    # liquid rule (medians only)
    liq, info = liquid(G, "linear")
    liq_s, info_s = liquid(G, "spot")
    conn_l = conn_of(G["conns"], "linear")
    conn_s = conn_of(G["conns"], "spot")
    prim = [s for s in liq if conn_l[s]["stream"] in PRIMARY_STREAMS]
    res["liquid"] = {"rule": {"rows_days_share_each_part": LIQ_DAYS, "median_book_updates_min": LIQ_BOOK, "median_trades_min": LIQ_TRADES,
                              "primary_streams": list(PRIMARY_STREAMS)},
                     "primary": prim, "n_primary": len(prim), "primary_configured_not_passing": [s for c in G["conns"] if c["category"] == "linear" and c["stream"] in PRIMARY_STREAMS for s in c["symbols"] if s not in prim],
                     "linear": liq, "spot": liq_s, "n_linear": len(liq), "n_spot": len(liq_s),
                     "linear_by_tier": dict(Counter(tier_of(conn_l[s]["stream"], "linear") for s in liq)),
                     "linear_by_conn": dict(Counter(conn_l[s]["label"] for s in liq)),
                     "spot_by_conn": dict(Counter(conn_s[s]["label"] for s in liq_s)),
                     "medians": {s: {k: v for k, v in x.items() if k != "liquid"} for s, x in info.items() if x["median_book"] > 0},
                     "spot_medians": info_s,
                     "checks": {"primary_nonempty": len(prim) >= 10}}

    # counts of eligible symbol-hours (no outcome)
    cnt = {"linear_liquid": counts(G, "linear", prim), "linear_activity_rule_all": counts(G, "linear", liq),
           "spot_liquid": counts(G, "spot", liq_s) if liq_s else None}
    cnt["checks"] = {"gate_reachable_primary": all(cnt["linear_liquid"]["primary_conn_flowing"][p]["units"] >= ST.MIN_UNITS for p in "AB"),
                     "gate_reachable_secondary": all(cnt["linear_liquid"]["secondary_liveness_only"][p]["units"] >= ST.MIN_UNITS for p in "AB")}
    res["counts"] = cnt

    # power at the pre-stated point share (1.0 %) against the bar (0.5 %), from counts; deff bracket (no pilot of the
    # estimator: any pilot on these data would be the target itself)
    pw = {}
    for arm in ("primary_conn_flowing", "secondary_liveness_only"):
        pw[arm] = {p: {f"deff_{d}": ST.power(cnt["linear_liquid"][arm][p]["units"], d) for d in (1, 3, 10, 30)} for p in "AB"}
    res["power"] = {"point": ST.POINT, "bar": ST.BAR, "power": pw,
                    "checks": {"power_ge_0_5_at_deff_10": all(pw[a][p]["deff_10"] >= 0.5 for a in pw for p in "AB")}}

    # sanity: the estimators on synthetic extremes
    sil = np.zeros((2, 120), bool)
    sil[0, 58:61] = True                      # a 3-minute run straddling the first hour's end
    el = np.ones_like(sil)
    pr = ST.stall_pairs(sil, el)
    ev, eh, _ = ST.hourly(pr, el, 0)
    allsil = ST.stall_pairs(np.ones((1, 60), bool), np.ones((1, 60), bool))
    one = ST.stall_pairs(np.r_[np.zeros(30, bool), [True], np.zeros(29, bool)][None, :], np.ones((1, 60), bool))
    inel = ST.stall_pairs(np.ones((1, 60), bool), np.r_[np.ones(30, bool), [False], np.ones(29, bool)][None, :])
    empty = ST.share_cell(np.array([]), np.array([]), np.array([]), 1)
    zero = ST.cr1_share(np.zeros(50), np.full(50, 24.0))
    res["sanity"] = {"straddle_counts_in_first_hour": ev.tolist(), "all_silent_hour_is_event": bool(ST.hourly(allsil, np.ones((1, 60), bool), 0)[0][0, 0]),
                     "single_silent_minute_no_event": not bool(one.any()), "ineligible_minute_breaks_run": int(inel.sum()),
                     "empty_part": {k: empty[k] for k in ("gate_ok", "pass", "fail")}, "all_zero_cr1": zero,
                     "checks": {"straddle": ev.tolist() == [[True, False], [False, False]] and eh.all(),
                                "single": not bool(one.any()), "ineligible_break": int(inel.sum()) == 57,
                                "empty_not_pass": empty["gate_ok"] is False and empty["pass"] is False,
                                "zero_share_finite": zero["share"] == 0.0 and zero["p_gt"] is not None}}

    # PIT and the grid
    reads = {cat: {"days": len(G["days"][cat]), "rows": int(sum(v["rows"] for v in G["read"][cat].values())),
                   "duplicates": int(sum(v["duplicates"] for v in G["read"][cat].values())),
                   "dropped_known_after_as_of": int(sum(v["dropped_known_after_as_of"] for v in G["read"][cat].values())),
                   "off_grid_rows": int(sum(v["off_grid"] for v in G["read"][cat].values())),
                   "missing_days": sorted(set(C.iso(T0 + C.DAY * k)[:10] for k in range(M // 1440)) - set(G["days"][cat]))} for cat in CATS}
    res["pit"] = {"as_of": C.iso(C.AS_OF), "window": [C.iso(T0), C.iso(T1)], "reads": reads,
                  "checks": {"no_off_grid": all(reads[c]["off_grid_rows"] == 0 for c in CATS), "days_present": reads["linear"]["days"] >= 45}}

    for k, v in res.items():
        C.save(f"premise_{k}.json", v)
    # the masks for the run (packed bits; frozen inputs, no outcome)
    lv, cn = eligibility(G, "linear")
    np.savez_compressed(C.guard(C.OUT / "masks.npz"),
                        row_linear=np.packbits(G["row"]["linear"], axis=1), act_linear=np.packbits(G["act"]["linear"], axis=1),
                        row_spot=np.packbits(G["row"]["spot"], axis=1), act_spot=np.packbits(G["act"]["spot"], axis=1),
                        live=np.packbits(G["live"]), up_linear=np.packbits(G["up"]["linear"]), up_spot=np.packbits(G["up"]["spot"]))
    C.save("grid.json", {"T0": T0, "T1": T1, "M": M, "split": SPLIT, "symbols": {c: G["cats"][c]["symbols"] for c in CATS},
                         "conns": G["conns"]})
    summary = {k: v.get("checks") for k, v in res.items()}
    C.save("premise_summary.json", {"checks": summary, "all_pass": all(all(c.values()) for c in summary.values()), "secs": time.time() - t0})
    return summary


def gate() -> None:
    """RB-1: refuse unless every premise output exists with all checks passed."""
    names = ("comparator", "connections", "liveness", "liquid", "counts", "power", "sanity", "pit")
    for n in names:
        if not C.exists(f"premise_{n}.json"):
            raise SystemExit(f"premise output missing: premise_{n}.json")
        chk = C.load(f"premise_{n}.json").get("checks") or {}
        bad = [k for k, v in chk.items() if not v]
        if bad and not (n == "power" and bad == ["power_ge_0_5_at_deff_10"]):     # low power -> IP-1 later read, not a stop
            raise SystemExit(f"premise check failed: {n}: {bad}")


if __name__ == "__main__":
    import json

    print(json.dumps(C.jsonable(run()), indent=1))
