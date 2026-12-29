"""OPTREC premise step D-OPTREC-P (charter v3 PS-1; before registration; counts and mechanics only).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrec.premise   -> data/research/optrec/premise_*.json

(a) comparator: the cited lines exist at origin (svix_fwd's decision path, the GX recorder's delivery fetch, H-GX-7's index
    window);
(b) replay: svix_fwd's 08:00 decision rebuilt on its recorded days from its own functions (svixin.print_cells on
    svix_fwd's own fits, forward._entry) equals its ledger (instrument, side, z, status, cell count);
(c) recorder coverage: deribit_rec hour files and websocket downtime around 07:00-08:05 per day; GX ref hour-07 files;
(d) quote availability at svix_fwd's decision time (the 08:00:00 tob row of each print cell: present, two-sided);
(e) pilot counts on the print side only (cells and print fires per coin-day, 12-25 .. 12-29) and the metric-sanity finding
    they decide; GX expiries so far and how many qualify under the registered rule (counts only);
(f) PIT: every quote row used is known at D 08:00:05 and every print row is from [07:00, 08:00).
NOT computed: any quote-side IV, z or fire flag, any agreement between the arms, any delivery-minus-index deviation.
all_passed = (a), (b), the reader proxy and (f); (c)-(e) are counts that set the registration (gates, power, later read).
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import deribit_rec as DR
from ai_trader.research.svix import forward as F

from . import common as C
from . import gx7 as G
from . import svixin as S

REC_DAYS = [date(2026, 12, 25) + timedelta(days=i) for i in range(5)]      # deribit_rec days on disk at the premise
LIVE_DAYS = [date(2026, 12, 28), date(2026, 12, 29)]                       # svix_fwd's decided days
OLD_GX = [date(2026, 12, 6) + timedelta(days=i) for i in range(12)]        # GX expiries recorded before the restart


def _origin(path: str) -> str:
    r = subprocess.run(["git", "show", f"origin/main:{path}"], cwd=C.ROOT, capture_output=True)
    return r.stdout.decode("utf-8", errors="replace") if r.returncode == 0 else ""


def _lines(s: str, a: int, b: int) -> str:
    return "\n".join(s.splitlines()[a - 1:b])


def comparator() -> dict:
    fw, sg, sf = _origin("src/ai_trader/research/svix/forward.py"), _origin("src/ai_trader/research/svix/signals.py"), \
        _origin("src/ai_trader/research/optw2/surface.py")
    gx, gf, reg = _origin("crates/at-gx/src/lib.rs"), _origin("scripts/gx_facts.py"), _origin("research/hypotheses.yaml")
    checks = {
        "forward.py:3-9 decision from prints known by 08:00:05": "known by 08:00:05" in _lines(fw, 3, 9),
        "forward.py:63-77 rec_ticks drops block / combo prints": "block_trade_id" in _lines(fw, 63, 77),
        "forward.py:91-135 decide fires z >= 1.0": 'pl.col("z") >= 1.0' in _lines(fw, 91, 135),
        "signals.py:55-70 hour_rows takes the last print's mark": 'pl.col("mark").last().alias("last_mark")' in _lines(sg, 55, 70),
        "surface.py:100-114 parity_basis from marks": "def parity_basis" in _lines(sf, 100, 101) and "last_mark" in _lines(sf, 100, 114),
        "surface.py:117-160 snapshot usable rule": "usable = otm" in _lines(sf, 117, 160),
        "at-gx lib.rs:998-1015 delivery fetched after expiry": "delivery-price?category=option" in _lines(gx, 998, 1015),
        "at-gx lib.rs:833 delivery only for expiries seen while running": "expiry_sym" in _lines(gx, 833, 833),
        "gx_facts.py:127-128 index window [E - 30 min, E)": "index-price-kline" in _lines(gf, 127, 127) and "t8 - 1800000 <= t < t8" in _lines(gf, 128, 128),
        "H-GX-7 registered (07:30..07:59 mean, 2 bp, 95 %)": "H-GX-7:" in reg and "07:30..07:59" in reg,
        "H-SVIX-F1 registered (read 2027-06-30)": "H-SVIX-F1:" in reg and "2027-06-30" in reg,
    }
    return {"checks": checks, "passed": all(checks.values())}


def _key(df: pl.DataFrame) -> dict:
    if df.height == 0 or "z" not in df.columns:
        return {}
    return {(r["instrument"], int(r["q"])): float(r["z"]) for r in df.iter_rows(named=True)}


def _cmp(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    ka, kb = _key(a), _key(b)
    same = set(ka) == set(kb)
    dz = max((abs(ka[k] - kb[k]) for k in ka if k in kb), default=0.0)
    return {"n_a": len(ka), "n_b": len(kb), "same_set": same, "max_abs_dz": dz, "exact": bool(same and dz < 1e-9)}


def replay() -> dict:
    """svix_fwd's decisions rebuilt from its own functions (svixin.print_cells: rec_ticks, hour_rows, snapshot, warm_fits on
    svix_fwd's fits, fit_expiry, model_iv_svi, half_vec; then forward._entry on the 08:01-08:03 tob rows) against its ledger.
    forward.decide itself is not called: its whole-day DuckDB read of the tob does not fit the 300 MB cap."""
    out = {"days": {}}
    for d in LIVE_DAYS:
        for coin in F.COINS:
            live_f = C.SVIXF / "decisions" / f"{coin}_{d}.parquet"
            live = pl.read_parquet(live_f) if live_f.exists() else pl.DataFrame()
            pc = S.print_cells(coin, d)
            fired = pc.filter(pl.col("fire")) if pc.height else pc
            st_rep = []
            if fired.height:
                tob = S._rec_window("tob", coin, C.utc(d, 8, 1), C.utc(d, 8, 3), fired["instrument"].to_list())
                st_rep = sorted(F._entry(tob, r)["status"] for r in fired.iter_rows(named=True))
            st_live = sorted(live["status"].to_list()) if live.height and "status" in live.columns else []
            out["days"][f"{coin} {d}"] = {"live_file": live_f.exists(), "print_cells_vs_live": _cmp(live, fired),
                                         "status_live": st_live, "status_replay": st_rep, "cells": pc.height,
                                         "n_rows_live": int(live["n_rows"][0]) if live.height and "n_rows" in live.columns else None}
    ok = all(v["live_file"] and v["print_cells_vs_live"]["exact"] and v["status_live"] == v["status_replay"]
             and (v["n_rows_live"] is None or v["n_rows_live"] == v["cells"]) for v in out["days"].values())
    out["passed"] = bool(ok)
    return out


def proxy(coin: str, d: date) -> dict:
    """PS-1(b) proxy rule for the reader: svixin.rec_ticks_light's hour rows equal forward.rec_ticks' (DuckDB) hour rows
    exactly on one coin-day. Run one coin-day per governor job (the DuckDB read alone needs most of the 300 MB cap)."""
    a = S._raw_print(coin, d, light=False)
    b = S._raw_print(coin, d, light=True)
    res = {"coin": coin, "day": str(d), "rows_duckdb": a.height, "rows_light": b.height}
    if a.height == 0 or b.height == 0:
        res["equal"] = a.height == b.height
    else:
        a, b = a.sort("instrument"), b.sort("instrument")
        res["exact_all_columns"] = bool(a.equals(b, null_equal=True))
        dec = ["instrument", "expiry", "strike", "cp", "n", "last_mark", "last_index", "last_ts", "hour"]
        res["decision_inputs_exact"] = bool(a.select(dec).equals(b.select(dec), null_equal=True))
        rel = 0.0
        for c in ("volume", "last_price", "vwap", "last_iv"):
            x, y = a[c].to_numpy().astype(float), b[c].to_numpy().astype(float)
            with np.errstate(all="ignore"):
                r = np.abs(x - y) / np.maximum(np.abs(x), 1e-300)
            r = r[np.isfinite(r)]
            rel = max(rel, float(r.max()) if len(r) else 0.0)
        res["max_rel_diff_other_columns"] = rel
        # vwap is a float sum whose order differs between the readers (1 ulp); it feeds only iv_vwap, never the decision.
        res["equal"] = bool(res["decision_inputs_exact"] and rel <= 1e-12)
    C.save(f"premise_proxy_{coin}_{d}.json", res)
    return res


def proxies() -> dict:
    rows = [C.load(f"premise_proxy_{c}_{d}.json") if C.exists(f"premise_proxy_{c}_{d}.json") else {"coin": c, "day": str(d), "equal": None}
            for d in REC_DAYS for c in F.COINS]
    return {"rows": rows, "passed": all(r.get("equal") is True for r in rows)}


def _down_overlaps(d: date, coin: str) -> list[dict]:
    g = DR.gaps(as_of=datetime.now(UTC))
    if g is None or len(g) == 0 or "kind" not in g.columns:
        return []
    a, b = C.utc(d, 7), C.utc(d, 8, 5)
    out = []
    for r in g[(g["kind"] == "up") & (g["cur"] == coin)].to_dict("records"):
        ds = r.get("down_since")
        if ds is None or (isinstance(ds, float) and math.isnan(ds)):
            continue
        t0 = datetime.fromisoformat(str(ds).replace("Z", "+00:00"))
        t1 = r["ts"].to_pydatetime() if hasattr(r["ts"], "to_pydatetime") else datetime.fromisoformat(str(r["ts"]).replace("Z", "+00:00"))
        if t0 < b and t1 > a:
            out.append({"from": t0.isoformat(), "to": t1.isoformat(), "gap_s": r.get("gap_s")})
    return out


def coverage() -> dict:
    rec = {}
    for d in REC_DAYS:
        for ds in ("trades", "tob", "fwd"):
            for coin in F.COINS:
                hrs = sorted(p.name.split("_")[1][:2] for p in (C.REC / ds / f"{d}").glob(f"{coin}_*.parquet"))
                rec[f"{ds} {coin} {d}"] = {"hours": len(hrs), "has_07": "07" in hrs, "has_08": "08" in hrs}
    down = {f"{coin} {d}": _down_overlaps(d, coin) for d in REC_DAYS for coin in F.COINS}
    status = json.loads((C.REC / "status.json").read_text(encoding="utf-8")) if (C.REC / "status.json").exists() else {}
    gx = {}
    for d in OLD_GX + [date(2026, 12, 18), date(2026, 12, 29)]:
        gx[str(d)] = {"ref_hour07_files": len(list((C.GX / "ref" / f"date={d:%Y-%m-%d}").glob("07_*.parquet")))}
    return {"deribit_rec": rec, "ws_down_overlapping_07_0805": down, "deribit_status": {k: status.get(k) for k in
            ("free_gb", "min_free_gb", "retention_days", "est_mb_per_day", "write_enabled", "started", "updated")}, "gx_ref": gx}


def availability_and_pilot(stamp: str) -> dict:
    """Print side only: cells and print fires per coin-day, and the 08:00:00 quote availability of those cells."""
    pilot_fits = C.guard(C.OUT / f"pilot_fits_{stamp}" / "x").parent   # empty: pre-start days warm-start from the SVIX fits only
    pilot_fits.mkdir(parents=True, exist_ok=True)
    rows, pit = [], []
    for d in REC_DAYS:
        for coin in F.COINS:
            fits = C.SVIXF / "fits" if d >= S.START else pilot_fits
            pc = S.print_cells(coin, d, fits=fits)
            if pc.height == 0:
                rows.append({"coin": coin, "day": str(d), "pre_start": d < S.START, "cells": 0, "fired": 0})
                continue
            raw = S._raw_print(coin, d)
            qr = S.quote_rows(coin, d, raw["instrument"].to_list(), rule="0800")
            qr2 = S.quote_rows(coin, d, raw["instrument"].to_list(), rule="latest_two_sided")
            q_max = max((r["snap_ts"].to_pydatetime() for r in qr.values()), default=None)
            p_max = datetime.fromtimestamp(int(raw["last_ts"].max()) / 1000, tz=UTC)
            p_min = datetime.fromtimestamp(int(raw["last_ts"].min()) / 1000, tz=UTC)
            pit.append({"coin": coin, "day": str(d), "quote_max": q_max, "print_min": p_min, "print_max": p_max,
                        "ok": bool((q_max is None or q_max <= C.utc(d, 8, 0, 5)) and p_min >= C.utc(d, 7) and p_max < C.utc(d, 8))})
            cells = pc["instrument"].to_list()
            fired = pc.filter(pl.col("fire"))["instrument"].to_list()
            at8 = {i: (i in qr and qr[i]["snap_ts"].to_pydatetime() == C.utc(d, 8)) for i in raw["instrument"].to_list()}
            rf = S.recorder_forward(coin, d)
            exps = set(pc["expiry"].to_list())
            rows.append({"coin": coin, "day": str(d), "pre_start": d < S.START, "raw_instruments": raw.height, "cells": len(cells),
                         "fired": len(fired), "fired_q_plus": int(pc.filter(pl.col("fire") & (pl.col("q") > 0)).height),
                         "cells_row_0800": sum(at8[i] for i in cells), "cells_row_fallback_0759": sum((i in qr) and not at8[i] for i in cells),
                         "cells_two_sided": sum(S.two_sided(qr.get(i)) for i in cells),
                         "fired_two_sided": sum(S.two_sided(qr.get(i)) for i in fired),
                         "cells_two_sided_registered_rule": sum(S.two_sided(qr2.get(i)) for i in cells),
                         "fired_two_sided_registered_rule": sum(S.two_sided(qr2.get(i)) for i in fired),
                         "raw_two_sided": sum(S.two_sided(qr.get(i)) for i in raw["instrument"].to_list()),
                         "cell_expiries": len(exps), "cell_expiries_with_recorder_fwd": sum(1 for e in exps if e in rf)})
    return {"rows": rows, "pit": pit, "pit_ok": bool(pit) and all(p["ok"] for p in pit)}


def metric_sanity(pilot: dict) -> dict:
    """Counts on the print side decide whether the ideation's all-cells agreement can fail at all, and the power of the
    re-specified statistic (share of print-fired cells the quote rule also fires) at the projected n."""
    from scipy.stats import beta, binom

    r = [x for x in pilot["rows"] if x["cells"]]
    cells = sum(x["cells"] for x in r)
    fired = sum(x["fired"] for x in r)
    coin_days = len(pilot["rows"])
    pa = fired / cells if cells else float("nan")
    q_share = (sum(x["cells_two_sided_registered_rule"] for x in r) / cells) if cells else float("nan")
    fq_share = (sum(x["fired_two_sided_registered_rule"] for x in r) / fired) if fired else float("nan")
    q_share_0800 = (sum(x["cells_two_sided"] for x in r) / cells) if cells else float("nan")
    per_cd = fired / coin_days if coin_days else float("nan")
    qs = fq_share if np.isfinite(fq_share) else (q_share if np.isfinite(q_share) else 1.0)
    proj30 = per_cd * 2 * S.FIRST_DAYS * qs
    proj45 = per_cd * 2 * 45 * qs
    # The ideation's metric (all-cells agreement >= 0.8, lb > 0.7): with fire rates pa (print) and pb (quote) agreement is at
    # least 1 - (pa + pb); at pb = pa its floor is 1 - 2 pa, so the claim holds mechanically when that floor exceeds 0.8.
    floor_equal = 1 - 2 * pa if np.isfinite(pa) else float("nan")
    pw = {}
    rng = np.random.default_rng(C.SEED)
    for n in sorted({max(1, int(round(proj30))), max(1, int(round(proj45)))}):
        for p_true in (0.6, 0.7, 0.8, 0.9):
            ks = rng.binomial(n, p_true, size=20_000)
            lo = np.where(ks > 0, beta.ppf(0.05, np.maximum(ks, 1), n - ks + 1), 0.0)
            pv = binom.sf(ks - 1, n, S.H0_P)
            ok = (lo > S.H0_P) & (ks / n >= S.POINT_P) & (pv < 0.05) & (n >= S.MIN_FIRED)
            pw[f"n{n}_P{p_true}"] = float(ok.mean())
    return {"pilot_cells": cells, "pilot_print_fired": fired, "pilot_coin_days": coin_days, "print_fire_rate": pa,
            "print_fires_per_coin_day": per_cd, "two_sided_share_of_cells": q_share, "two_sided_share_of_cells_0800_only": q_share_0800, "two_sided_share_of_fired": fq_share,
            "ideation_metric_floor_at_equal_rates": floor_equal,
            "ideation_metric_mechanical": bool(np.isfinite(floor_equal) and floor_equal > 0.8),
            "projected_fired_quoted_cells_first30": proj30, "projected_fired_quoted_cells_later45": proj45, "power_pass": pw}


def gx_counts() -> dict:
    deliv_all = G.deliveries(first=date(2026, 12, 1))
    old = [G.expiry_row(d, deliv_all) for d in OLD_GX]
    new = G.scan()
    return {"old_expiries": [{k: (str(v) if isinstance(v, date) else v) for k, v in r.items()} for r in old],
            "old_qualifying": sum(r["qualifies"] for r in old), "old_with_delivery": sum(r["has_delivery"] for r in old),
            "new_expiries_seen": len(new), "new_qualifying": sum(r["qualifies"] for r in new),
            "deliveries_on_disk": len(deliv_all), "first_new_expiry": str(G.FIRST_E)}


def main(stage: str = "all") -> None:
    """Stages run as separate governor jobs (each fits the 300 MB cap): comparator, replay, coverage, pilot, sanity, gx, final."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    if stage in ("all", "comparator"):
        comp = comparator()
        C.save("premise_comparator.json", comp)
        C.log("comparator", comp["passed"])
    if stage in ("all", "replay"):
        rep = replay()
        C.save("premise_replay.json", rep)
        C.log("replay", rep["passed"])
    if stage in ("all", "coverage"):
        C.save("premise_coverage.json", coverage())
    if stage in ("all", "pilot"):
        pil = availability_and_pilot(stamp)
        C.save("premise_pilot.json", pil)
        C.log("pilot pit", pil["pit_ok"])
    if stage in ("all", "sanity"):
        C.save("premise_sanity.json", metric_sanity(C.load("premise_pilot.json")))
    if stage in ("all", "gx"):
        C.save("premise_gx.json", gx_counts())
    if stage in ("all", "final"):
        comp, rep, pil = C.load("premise_comparator.json"), C.load("premise_replay.json"), C.load("premise_pilot.json")
        px = proxies()
        C.save("premise_proxies.json", px)
        res = {"comparator": comp["passed"], "replay": rep["passed"], "reader_proxy": px["passed"], "pit": pil["pit_ok"],
               "all_passed": bool(comp["passed"] and rep["passed"] and px["passed"] and pil["pit_ok"]), "computed_at": datetime.now(UTC)}
        C.save("premise_D-OPTREC-P.json", res)
        C.log(json.dumps(C.jsonable(res), default=str))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "proxy":
        C.log(json.dumps(proxy(sys.argv[2], date.fromisoformat(sys.argv[3]))))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "all")
