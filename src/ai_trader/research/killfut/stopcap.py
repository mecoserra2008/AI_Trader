"""AUD-STOPCAP-F025-L: frozen statistic, premise (RB-1, IP-1 power, PS-1(d) null) and the later read.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name killfut --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.stopcap premise
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.stopcap read [--allow-changed]
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.stopcap record <registration commit>

Claim (post hoc re-test, cap 0.03): with the MAE floor at 0.25 sigma, the replayed H-STOP1 cap lies within 0.25 sigma of
the q90 adverse excursion of the 6-sigma winners entered 2027-01-04 .. 2027-06-25, and the bootstrap 90 % interval of that
truth lies inside cap +- 0.25.

Frozen design:
  stream   WS16 spec A (trend_zoo_ew) on universe L, every lake read as of READ_AS_OF (2027-07-06 00:00 UTC), 1h bars
           from 2021-06-01, loaded one symbol at a time (load_stream: killmon.stopcap.load_stream_per_symbol with the
           as-of as a parameter).
  replay   killmon.stopcap.replay_variant(stream, WIN[0], READ_AS_OF, 'exit', 0.25): GATEAUD's Stepper restarted flat and
           from the H-STOP1 prior at 2027-01-04 00:00 UTC; each Monday the pinned stop_posterior prior / update / bounds
           on the replay's own winners closed before that Monday (exit order) with the MAE floor 0.25 sigma; the cap in
           force sets each entry's stop multiple through trend_sleeves.stop_k.
  cap      the path's cap at the read Monday READ_MONDAY (2027-07-05 00:00 UTC).
  truth    gateaud.cap.truth_walk (6-sigma stop, same signal exit) of the replay's entries; winners = net_r6 > 0 with
           entry in [2027-01-04, 2027-06-26); truth q90 = np.quantile(mae6_sigma, 0.9) (needs >= MIN_WIN winners).
           Entries whose 6-sigma walk has not exited by READ_AS_OF are dropped by truth_walk (disclosed).
  interval stationary bootstrap of the window's 25 entry weeks (Monday weeks; circular, mean block 4 weeks, B 2,000,
           seed BOOT_SEED): q05 / q95 of the resampled winners' q90.
  verdict  supports iff |truth q90 - cap| < 0.25 and cap - 0.25 < q05 and q95 < cap + 0.25; contradicts iff
           q05 > cap + 0.25 or q95 < cap - 0.25; else inconclusive (the ideation's rule, unchanged). Premise IP-1 (HO
           design, 58 winners, 26 weeks): median 90 % interval width 1.0 sigma, so P(supports | gap 0) = 0.00 and
           P(contradicts | |gap| 0.5) = 0.12-0.15; the read can in practice only contradict. Arm (reported, decides nothing):
           the support band for the interval widened to +-0.50 ('arm_support_band_0.50'; P(supports) 0.09 at gap 0 and
           0.05 at gap +0.5, so it does not discriminate either). Data-failed (inconclusive, run false) if fewer than
           MIN_WIN winners, or BTCUSDT has no lake 1h bar opening on or after DATA_LAST_REQUIRED.
Gates: refuses before READ_ON; refuses when a pinned source changed (--allow-changed reads and records the deviations).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

HID = "AUD-STOPCAP-F025-L"
WIN = (C.ms(datetime(2027, 1, 4, tzinfo=UTC)), C.ms(datetime(2027, 6, 26, tzinfo=UTC)))   # entries 2027-01-04 .. 06-25
READ_AS_OF = datetime(2027, 7, 6, tzinfo=UTC)          # every lake read as of this instant
READ_MONDAY = C.ms(datetime(2027, 7, 5, tzinfo=UTC))   # the cap read off the replay path
READ_ON = datetime(2027, 7, 6, tzinfo=UTC)             # earliest read (refuses earlier)
DATA_LAST_REQUIRED = datetime(2027, 7, 4, tzinfo=UTC)  # BTCUSDT 1h bar opening on / after this, else data-failed
FLOOR = 0.25
BAND = 0.25                 # point condition |gap| < BAND and the contradiction band
ARM_SUP_BAND = 0.50         # arm only: support band for the interval (premise IP-1: the registered 0.25 band has power 0.00)
MIN_WIN = 10
BOOT_B = 2000
BOOT_SEED = 20261241
BOOT_BLOCK = 4.0
HOW = "exit"


# ------------------------------------------------------------------------------------------------ frozen pieces
def load_stream(as_of: datetime) -> dict:
    """killmon.stopcap.load_stream_per_symbol with the as-of as a parameter (identical reads at GATEAUD's AS_OF)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lk = Lake()
    out = {"symbols": [], "data": {}}
    for s in TS.UNIVERSE_L:
        b1 = lk.read_asof("bars", as_of, symbols=[s], start=datetime(2021, 6, 1, tzinfo=UTC), filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        if b1.height == 0:
            continue
        f4 = market_frame(s, "4h", as_of, funding=False, oi=False, lake=lk)
        if f4.height == 0:
            continue
        sg = TS.signals_from_frame(s, f4, as_of)
        if not sg.warm:
            continue
        out["symbols"].append(s)
        out["data"][s] = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sg.s["zoo_ew"], "path": TS._path_from_bars(b1)}
        del b1, f4
    return out


def statistic(path: list[dict], truth: pl.DataFrame, monday_ms: int, win: tuple[int, int]) -> dict:
    """Cap at monday_ms and the truth q90 of the 6-sigma winners entered in [win[0], win[1])."""
    hit = next((p for p in path if p["monday_ms"] == monday_ms), None)
    if hit is None:
        return {"cap": None, "reason": "read Monday not on the replay path"}
    tw = truth.filter((pl.col("entry_ms") >= win[0]) & (pl.col("entry_ms") < win[1]) & (pl.col("net_r6") > 0)) if truth.height else truth
    n = int(tw.height)
    q90 = float(np.quantile(tw["mae6_sigma"].to_numpy(), 0.9)) if n >= MIN_WIN else float("nan")
    return {"monday": C.iso(monday_ms), "cap": float(hit["cap"]), "n_winners_input": int(hit["n_winners"]), "truth_q90": q90, "truth_n": n,
            "gap": q90 - float(hit["cap"]) if math.isfinite(q90) else float("nan")}


def week_index(entry_ms: np.ndarray, win: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Monday-based week number of each entry inside the window (0 = the window's first week) and the number of weeks."""
    wk = 7 * C.DAY_MS
    w0 = (win[0] + 3 * C.DAY_MS) // wk
    w1 = (win[1] - 1 + 3 * C.DAY_MS) // wk
    return ((entry_ms + 3 * C.DAY_MS) // wk - w0).astype(np.int64), int(w1 - w0 + 1)


def boot_truth(truth: pl.DataFrame, win: tuple[int, int], b: int = BOOT_B, seed: int = BOOT_SEED, block: float = BOOT_BLOCK) -> dict:
    """Circular stationary bootstrap of the window's entry weeks: q05 / q95 of the resampled 6-sigma winners' q90."""
    tw = truth.filter((pl.col("entry_ms") >= win[0]) & (pl.col("entry_ms") < win[1]) & (pl.col("net_r6") > 0)) if truth.height else truth
    if tw.height == 0:
        return {"q05": float("nan"), "q95": float("nan"), "B": b, "weeks": 0, "valid_draws": 0}
    wk, nw = week_index(tw["entry_ms"].to_numpy().astype(np.int64), win)
    x = tw["mae6_sigma"].to_numpy().astype(float)
    by = [x[wk == i] for i in range(nw)]
    rng = np.random.default_rng(seed)
    qs = np.full(b, np.nan)
    for j in range(b):
        seq, i = [], int(rng.integers(nw))
        while len(seq) < nw:
            seq.append(i)
            i = int(rng.integers(nw)) if rng.random() < 1.0 / block else (i + 1) % nw
        v = np.concatenate([by[k] for k in seq])
        if len(v) >= MIN_WIN:
            qs[j] = float(np.quantile(v, 0.9))
    ok = np.isfinite(qs)
    return {"q05": float(np.quantile(qs[ok], 0.05)) if ok.any() else float("nan"), "q95": float(np.quantile(qs[ok], 0.95)) if ok.any() else float("nan"),
            "B": b, "seed": seed, "mean_block_weeks": block, "weeks": nw, "valid_draws": int(ok.sum())}


def verdict(stat: dict, bt: dict, band: float = BAND, sup_band: float = BAND) -> str:
    cap, q90, lo, hi = stat.get("cap"), stat.get("truth_q90"), bt.get("q05"), bt.get("q95")
    if cap is None or not all(v is not None and math.isfinite(v) for v in (q90, lo, hi)):
        return "inconclusive"
    if abs(q90 - cap) < band and cap - sup_band < lo and hi < cap + sup_band:
        return "supports"
    if lo > cap + band or hi < cap - band:
        return "contradicts"
    return "inconclusive"


def pins() -> dict:
    """sha256 of every source the read depends on (checked at the read)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.gateaud import common as GCm
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.risk import stop_posterior as SP

    fns = {"trend_sleeves.signals_from_frame": TS.signals_from_frame, "trend_sleeves.compute_signals": TS.compute_signals,
           "trend_sleeves.stop_sigma_4h": TS.stop_sigma_4h, "trend_sleeves._path_from_bars": TS._path_from_bars, "trend_sleeves.net_r": TS.net_r,
           "trend_sleeves._costs": TS._costs, "trend_sleeves.stop_k": TS.stop_k, "trend_sleeves.lookback_bars": TS.lookback_bars,
           "gateaud.cap.Stepper": GC.Stepper, "gateaud.cap.truth_walk": GC.truth_walk, "gateaud.common.mondays": GCm.mondays,
           "killmon.stopcap.replay_variant": KS.replay_variant, "killmon.stopcap.cap_from": KS.cap_from, "killmon.stopcap.select": KS.select,
           "stop_posterior.prior": SP.prior, "stop_posterior.update": SP.update, "stop_posterior.bounds": SP.bounds,
           "killfut.load_stream": load_stream, "killfut.statistic": statistic, "killfut.week_index": week_index, "killfut.boot_truth": boot_truth,
           "killfut.verdict": verdict}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["stop_posterior.py"] = C.sha_file(C.ROOT / "src" / "ai_trader" / "risk" / "stop_posterior.py")
    consts = {"WIN": list(WIN), "READ_AS_OF": READ_AS_OF.isoformat(), "READ_MONDAY": READ_MONDAY, "READ_ON": READ_ON.isoformat(),
              "DATA_LAST_REQUIRED": DATA_LAST_REQUIRED.isoformat(), "FLOOR": FLOOR, "BAND": BAND, "ARM_SUP_BAND": ARM_SUP_BAND, "MIN_WIN": MIN_WIN, "BOOT": [BOOT_B, BOOT_SEED, BOOT_BLOCK],
              "HOW": HOW, "UNIVERSE_L": list(TS.UNIVERSE_L), "THETA": TS.THETA, "STOP_K": TS.STOP_K, "SP": [SP.PRIOR_CAP_SIGMA, SP.PRIOR_QUANTILE],
              "CAP_TRUTH_K": GCm.CAP_TRUTH_K}
    out["constants"] = hashlib.sha256(json.dumps(consts, sort_keys=True, default=str).encode()).hexdigest()
    return out


def read_statistic(st: dict, lo: int, end_ms: int, monday_ms: int, win: tuple[int, int], floor: float = FLOOR) -> dict:
    """The full frozen path: replay from lo to end_ms, truth walk, statistic at monday_ms, bootstrap interval, verdict."""
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.killmon import stopcap as KS

    rp = KS.replay_variant(st, lo, end_ms, HOW, floor)
    truth = GC.truth_walk(st, rp["trades"]) if rp["trades"].height else pl.DataFrame()
    stat = statistic(rp["path"], truth, monday_ms, win)
    bt = boot_truth(truth, win)
    n_entries = int(rp["trades"].filter((pl.col("entry_ms") >= win[0]) & (pl.col("entry_ms") < win[1])).height) if rp["trades"].height else 0
    n_truth = int(truth.filter((pl.col("entry_ms") >= win[0]) & (pl.col("entry_ms") < win[1])).height) if truth.height else 0
    return {"stat": stat, "boot": bt, "verdict": verdict(stat, bt), "arm_support_band_0.50": verdict(stat, bt, BAND, ARM_SUP_BAND), "entries_in_window": n_entries, "truth_walks_closed": n_truth,
            "truth_walks_dropped_open": n_entries - n_truth, "path_tail": [{"monday": C.iso(p["monday_ms"]), "cap": p["cap"], "n": p["n_winners"]} for p in rp["path"][-8:]],
            "_truth": truth}


# ------------------------------------------------------------------------------------------------ premise (before registration)
def premise() -> dict:
    """RB-1: the frozen path reproduces D-STOPCAP-ORDER's exit|0.25 cells (IS at the statistic Monday, HO at the end Monday);
    IP-1: power of the registered rule on the HO-sized design; PS-1(d): the rule under a cap that is 0.5 sigma off."""
    from ai_trader.research.gateaud import common as G

    ref = C.load_json(C.R / "killmon" / "D-STOPCAP-ORDER.json")
    st = load_stream(G.AS_OF)
    C.log(f"[premise] {len(st['symbols'])} symbols loaded (ref {len(ref['symbols'])})")
    out = {"id": "D-KILLFUT-P", "symbols_equal": st["symbols"] == ref["symbols"], "rb": {}}
    truths = {}
    for seg, (lo, hi), key, mkey in (("IS", G.CAP_IS, "at_statistic", "statistic_monday"), ("HO", G.CAP_HO, "at_end", "end_monday")):
        r0 = ref["segments"][seg]["variants"]["exit|0.25"][key]
        mon = C.ms(datetime.fromisoformat(ref["segments"][seg][mkey]))
        res = read_statistic(st, lo, hi, mon, (lo, mon))
        truths[seg] = res.pop("_truth")
        s = res["stat"]
        d_cap, d_q = abs(s["cap"] - r0["cap"]), abs(s["truth_q90"] - r0["truth_q90"])
        out["rb"][seg] = {"mine": s, "ref": r0, "abs_diff_cap": d_cap, "abs_diff_truth_q90": d_q, "truth_n_equal": s["truth_n"] == r0["truth_n"],
                          "ok": bool(d_cap < 1e-9 and d_q < 1e-9 and s["truth_n"] == r0["truth_n"]), "boot": res["boot"], "verdict_if_read": res["verdict"],
                          "entries": res["entries_in_window"], "truth_walks_dropped_open": res["truth_walks_dropped_open"]}
        C.log(f"[premise] RB {seg}: {out['rb'][seg]['ok']} cap {s['cap']:.4f} / {r0['cap']:.4f}, q90 {s['truth_q90']:.4f} / {r0['truth_q90']:.4f}")
    out["rb_all_ok"] = bool(out["symbols_equal"] and all(v["ok"] for v in out["rb"].values()))
    # IP-1 power and PS-1(d) on the HO design (26 weeks, the HO 6-sigma winners as the population)
    lo, hi = G.CAP_HO
    mon = C.ms(datetime.fromisoformat(ref["segments"]["HO"]["end_monday"]))
    out["power"] = power_sim(truths["HO"], (lo, mon))
    # the frozen read path on synthetic dates: the 2027 window constants and pins
    out["pins"] = pins()
    out["window"] = {"WIN": [C.iso(WIN[0]), C.iso(WIN[1])], "READ_AS_OF": READ_AS_OF.isoformat(), "READ_MONDAY": C.iso(READ_MONDAY), "weeks": week_index(np.array([WIN[0]]), WIN)[1]}
    C.save("D-KILLFUT-P.json", out)
    return out


def power_sim(truth: pl.DataFrame, win: tuple[int, int], reps: int = 400, inner: int = 500, seed: int = C.SEED + 7) -> dict:
    """Pseudo-2027 samples = stationary bootstraps of the window's weeks (mean block 4); for each, the registered rule with
    its own inner bootstrap (B inner) against a cap at the population q90 + offset (offset 0 = the claim true)."""
    tw = truth.filter((pl.col("entry_ms") >= win[0]) & (pl.col("entry_ms") < win[1]) & (pl.col("net_r6") > 0))
    x = tw["mae6_sigma"].to_numpy().astype(float)
    wk, nw = week_index(tw["entry_ms"].to_numpy().astype(np.int64), win)
    pop = float(np.quantile(x, 0.9))
    rng = np.random.default_rng(seed)

    def draw_weeks():
        seq, i = [], int(rng.integers(nw))
        while len(seq) < nw:
            seq.append(i)
            i = int(rng.integers(nw)) if rng.random() < 1.0 / BOOT_BLOCK else (i + 1) % nw
        return seq

    by = [x[wk == i] for i in range(nw)]
    out = {"population_q90": pop, "winners": int(len(x)), "weeks": nw, "reps": reps, "inner": inner, "by_offset": {}}
    samples = []
    for _ in range(reps):
        sw = draw_weeks()
        samples.append([by[k] for k in sw])
    widths = []
    res = {(off, sb): {"supports": 0, "contradicts": 0} for off in (0.0, 0.15, 0.25, 0.5, -0.25, -0.5) for sb in (BAND, ARM_SUP_BAND)}
    for smp in samples:
        v = np.concatenate(smp)
        if len(v) < MIN_WIN:
            continue
        qh = float(np.quantile(v, 0.9))
        qs = []
        for _ in range(inner):
            sw = draw_weeks()
            vv = np.concatenate([smp[k] for k in sw])
            if len(vv) >= MIN_WIN:
                qs.append(float(np.quantile(vv, 0.9)))
        lo_, hi_ = float(np.quantile(qs, 0.05)), float(np.quantile(qs, 0.95))
        widths.append(hi_ - lo_)
        for off, sb in res:
            cap = pop - off                      # truth - cap = off in the population
            vd = verdict({"cap": cap, "truth_q90": qh}, {"q05": lo_, "q95": hi_}, BAND, sb)
            if vd in ("supports", "contradicts"):
                res[(off, sb)][vd] += 1
    n = len(widths)
    out["valid_reps"] = n
    out["interval_width"] = C.q(widths, (0.1, 0.5, 0.9))
    for (off, sb), r in res.items():
        out["by_offset"][f"gap{off:+.2f}|support_band{sb:.2f}"] = {"P_supports": r["supports"] / n, "P_contradicts": r["contradicts"] / n}
    C.log(f"[premise] power: {out}")
    return out


# ------------------------------------------------------------------------------------------------ the later read
PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (stopcap.pins(); D-KILLFUT-P.json)
    "trend_sleeves.signals_from_frame": "775604a6dc97787e5d27b3754fad537502bf0ed0aaaa8430ee54121856491536",
    "trend_sleeves.compute_signals": "74d06c6f859bef456a5229df4ca18933b2ea5ac7499b508d296046808c5e071f",
    "trend_sleeves.stop_sigma_4h": "d7b0d5997189c905dbeceec13d6e10ce9d9142af8ce797ad675637cdfc78c347",
    "trend_sleeves._path_from_bars": "466ac62ada206b5a1c770f5ebe6ba7e2929371fd3941589d7d3c39dd23bd8fba",
    "trend_sleeves.net_r": "ff70a928dcce8501335c89e95f7f0120d14a39697b930960416dbd2d9f0ebcc1",
    "trend_sleeves._costs": "9e597fcb2e65df4d01c57b089638c8a431bc8e5299323fadf32bbe479974ad2b",
    "trend_sleeves.stop_k": "42e01056d4a54e7bf5ce2b654d9724d45b434c8c599a7cf44b79868f1113f5e0",
    "trend_sleeves.lookback_bars": "85a1af6745d95910013ccc95e79e579d484e5dcfdedded7282c58480f82f62ce",
    "gateaud.cap.Stepper": "d6fbc2cd1efdd588bc8115ed149863527e7cd066f8173eb44a50d200af1155c9",
    "gateaud.cap.truth_walk": "cb2d60ea9fba894a24e926c609faca1bb0a85d676b886dab8916ab87364aedd9",
    "gateaud.common.mondays": "2da108cb1ba5da0d630ac50888598015c14116435aa723b6d7e6541361dbf832",
    "killmon.stopcap.replay_variant": "179fcd90f7ca75ef96b7fc7f5a62ced2e3962bde97fbb56c9bb8d592990575da",
    "killmon.stopcap.cap_from": "978a65ced7e008af8893172705c388b015ab35922850b5be2a22dea938cd34b5",
    "killmon.stopcap.select": "53253d84d65b590d014af44a8a46b7c701a1ffced49704711a303e4781735a5f",
    "stop_posterior.prior": "40f64a7d6bf188ec85ace71d326f6f59602a4ba37f636a487b6f74b3b8661804",
    "stop_posterior.update": "7a5b69f096a99091b8082138b49797867bd50214caa64800efa8ab65c7ceca3d",
    "stop_posterior.bounds": "38c9ad199417c4dfd21bcd7fc9c053ab06f9caa13ddbdd2e0feb311955ff8cf5",
    "killfut.load_stream": "27e135256f512b49acd2822503a5b5c619d935d3ff2d29729502adf99a2ea2a8",
    "killfut.statistic": "15c0b4b45d28d1f7f373844c2559faa53c826e8529b6cdb564fac303d9344073",
    "killfut.week_index": "57dbf57bf88a713c6607113703222d5f217694950054dd1ecbf630d44264bf1e",
    "killfut.boot_truth": "faa263ec208487457c546cb58153cd61f9ca99812d24e25a3c41c04d637f2a27",
    "killfut.verdict": "559e8d7b6a28a4b9fe1eb62800d1abc5ac101188f6555bf6c3da9b57112a7aed",
    "stop_posterior.py": "6d002aee85c28e78bd14c8513bc8b2e9e97402dddbbcdcfdfd0ae3c1d8f05655",
    "constants": "4f4d465d874132cdfa127eec4e0e34429966322715a51e80f504756ba242ddac",
}


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now < READ_ON:
        raise SystemExit(f"{HID} is read on or after {READ_ON.date()}; now {now.isoformat()}")
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    changed.update({k: [None, v] for k, v in got.items() if k not in PINS})
    if changed and not allow_changed:
        raise SystemExit(f"{HID}: pinned sources changed since registration: {sorted(changed)} (use --allow-changed to read and record them)")
    return {"changed_pins": changed}


def read(now: datetime, allow_changed: bool = False) -> dict:
    from ai_trader.storage.lake import Lake

    g = _gate(now, allow_changed)
    b = Lake().read_asof("bars", READ_AS_OF, symbols=["BTCUSDT"], start=DATA_LAST_REQUIRED, filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
    out = {"id": HID, "segment": "clean_holdout", "read_at": now.isoformat(), "as_of": READ_AS_OF.isoformat(), **g}
    if b.height == 0:
        out.update(verdict="inconclusive", run=False, reason=f"data-failed: no BTCUSDT 1h bar on / after {DATA_LAST_REQUIRED.date()}")
        C.save("later_stopcap.json", out)
        return out
    st = load_stream(READ_AS_OF)
    res = read_statistic(st, WIN[0], C.ms(READ_AS_OF), READ_MONDAY, WIN)
    res.pop("_truth")
    s = res["stat"]
    if s.get("cap") is None or s["truth_n"] < MIN_WIN:
        out.update(res, verdict="inconclusive", run=False, reason=f"data-failed: {s.get('truth_n')} winners (< {MIN_WIN}) or no cap at the read Monday")
    else:
        out.update(res, run=True)
    C.save("later_stopcap.json", out)
    return out


def record(reg_commit: str) -> dict:
    res = C.load("later_stopcap.json")
    metrics = {"registered": reg_commit, "family": "DESKAUD", "programme": C.PROGRAMME, "tier3a": False, "run": res.get("run"), "as_of": res["as_of"],
               "changed_pins": res.get("changed_pins"), "stat": res.get("stat"), "boot": res.get("boot"), "reason": res.get("reason")}
    note = f"KILLFUT {HID}: cap {res.get('stat', {}).get('cap')}, truth q90 {res.get('stat', {}).get('truth_q90')}; verdict {res['verdict']}"
    return C.record(HID, "clean_holdout", res["verdict"], metrics, note=note, data="data/research/killfut/later_stopcap.json")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "premise":
        r = premise()
        print(json.dumps(C.jsonable({k: r[k] for k in ("rb_all_ok", "power")}), indent=1))
    elif cmd == "pins":
        d = C.load("D-KILLFUT-P.json")
        d["pins_superseded_band_edit"] = d.get("pins")
        d["pins"] = pins()
        C.save("D-KILLFUT-P.json", d)
        print(json.dumps(d["pins"], indent=1))
    elif cmd == "read":
        r = read(datetime.now(UTC), allow_changed="--allow-changed" in sys.argv[2:])
        print(json.dumps(C.jsonable({k: r.get(k) for k in ("id", "verdict", "run", "stat", "boot", "changed_pins")}), indent=1))
    elif cmd == "record":
        print(json.dumps(record(sys.argv[2])["note"]))
