"""BOOKFWD premise D-BOOKFWD-P (charter v3 PS-1 / RB-1), before registration. Reproductions, producer mechanics, counts and
power from the v1c history only: no 2027 book statistic exists or is computed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name bookfwd -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookfwd.premise [a b c d e | all]

a  RB-1: D-V1C-LKCAL's medians / p10 / p90 / outside shares (book 1.02-1.07) rebuilt exactly from bookv1.v1c.books('v1b').
b  Producer: frozen_spec_v1cprime.json's code / data hashes match the files (v1cfwd.common.frozen_hashes); the forward
   producer's last cycle is recent; book days finalised so far, entries, producer sources, the 2027 window size.
c  Mechanics: compose_prime on synthetic streams (v1cp = contrib_CRYPTO + contrib_FUT, carry 0); the first-seen reader keeps
   the first line per day; vol_test / corr_test recover known truths on synthetic data.
d  Ledger family of the label BOOKV1-AUD (origin's ledger files) and its n_trials.
e  Power from the v1c history (IS 2021-01-01 .. 2026-06-30): the registered rules applied to non-overlapping 174-day windows
   of v1c (share passing, ratio / correlation distributions), and the 2026 H2 window as one more draw.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from ai_trader.research.bookfwd import common as C


def _lkcal_rebuild() -> dict:
    from ai_trader.research.bookv1 import v1c as VC

    bk = VC.books("v1b")
    K = 3
    series = {"L_CRYPTO_c_CRYPTO": bk["L_CRYPTO"] * bk["c_CRYPTO"], "L_FUT_c_FUT": bk["L_FUT"] * bk["c_FUT"],
              "M_b_uncapped": bk["M"] * sum(bk[f"L_{k}"] * bk[f"c_{k}"] for k in ("CRYPTO", "FUT", "CARRY")) / K, "v1c": bk["v1c"]}
    IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
    res = {}
    for nm, x in series.items():
        x = x.loc[:END]
        fwd = x[::-1].rolling(60, min_periods=60).std()[::-1].shift(-1) * math.sqrt(365) / 0.10
        row = {}
        for lab, (a, b) in (("IS", (IS0, CUT - pd.Timedelta(days=1))), ("HO", (CUT, END))):
            r = fwd.loc[a:b].dropna()
            row[lab] = {"days": len(r), "median": float(r.median()), "p10": float(r.quantile(0.1)), "p90": float(r.quantile(0.9)),
                        "below_0.7": float((r < 0.7).mean()), "above_1.4": float((r > 1.4).mean())}
        res[nm] = row
    return res, bk


def part_a() -> dict:
    got, _ = _lkcal_rebuild()
    ref = json.loads(C.LKCAL.read_text(encoding="utf-8"))["series"]
    diffs = {}
    for nm, row in got.items():
        for lab in ("IS", "HO"):
            for k in ("days", "median", "p10", "p90", "below_0.7", "above_1.4"):
                diffs[f"{nm}.{lab}.{k}"] = abs(float(row[lab][k]) - float(ref[nm][lab][k]))
    res = {"rebuilt": got, "max_abs_diff": max(diffs.values()), "v1c_IS_median": got["v1c"]["IS"]["median"], "book_IS_median": got["M_b_uncapped"]["IS"]["median"]}
    res["checks"] = {"a.lkcal_exact": bool(res["max_abs_diff"] < 1e-12)}
    C.save("premise_a.json", res)
    return res


def part_b() -> dict:
    from ai_trader.research.v1cfwd import common as VF

    fh = VF.frozen_hashes()
    key = "data/research/bookv1_prime/frozen_spec_v1cprime.json"
    fz = json.loads(C.FROZEN_PRIME.read_text(encoding="utf-8"))
    cyc = VF.jsonl(C.PRIME / "forward" / "cycles.jsonl")
    last = pd.Timestamp(cyc[-1]["ts"]) if cyc else None
    now = pd.Timestamp.now(tz="UTC")
    st = json.loads((C.PRIME / "forward" / "status.json").read_text(encoding="utf-8"))
    rows = C.load_rows()
    days = pd.date_range(C.WINDOW[0], C.WINDOW[1], freq="D")
    res = {"frozen_hashes_prime": fh.get(key), "frozen_set_2027H1": fz.get("set_2027H1"), "frozen_read_day": fz.get("read_day"),
           "cycles": len(cyc), "last_cycle": str(last) if last is not None else None, "last_cycle_age_h": float((now - last).total_seconds() / 3600) if last is not None else None,
           "book_days_finalised": len(rows), "book_marks_exists": C.MARKS.exists(), "pending_from": cyc[-1].get("pending_from") if cyc else None,
           "entries": st.get("entries"), "producer_source": st.get("producer_source"), "last_marked": st.get("last_marked"),
           "window_days": len(days), "window_rows_now": len(C.window_rows(rows)),
           "note": ("no v1c' book day is finalised yet (book_marks.jsonl absent; the 2026-12-28 day waits for BTC / SOL marks); the "
                    "ZEC slot is empty (no lake data) and counts 0 at its 1/6 weight, as the producer's frozen rule")}
    res["checks"] = {"b.frozen_hashes_match": bool(fh.get(key) is not None and fh[key]["mismatch"] == []),
                     "b.producer_cycle_recent": bool(res["last_cycle_age_h"] is not None and res["last_cycle_age_h"] <= 36),
                     "b.window_174_days_no_2027_rows": bool(len(days) == C.N_WINDOW and res["window_rows_now"] == 0)}
    C.save("premise_b.json", res)
    return res


def part_c() -> dict:
    import tempfile
    from pathlib import Path

    from ai_trader.research.bookv1 import forward_prime as FP
    from ai_trader.research.bookv1 import spec as SP

    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-01-01", periods=400, freq="D")
    cols = [FP.sid(c) for c in FP.SET_2027H1] + [SP.FUT]
    V = pd.DataFrame(rng.normal(0, 0.10 / math.sqrt(365), (len(idx), len(cols))), index=idx, columns=cols)
    bk = FP.compose_prime(V)
    gap = float((bk["v1cp"] - bk["contrib_CRYPTO"] - bk["contrib_FUT"]).abs().max())
    carry0 = float(bk["contrib_CARRY"].abs().max())
    tmp = Path(tempfile.mkdtemp(prefix="bookfwd_c_")) / "marks.jsonl"
    tmp.write_text("\n".join(json.dumps(r) for r in ({"day": "2027-01-05", "v1cp_raw": 0.01}, {"day": "2027-01-04", "v1cp_raw": 0.02},
                                                      {"day": "2027-01-05", "v1cp_raw": 9.0})) + "\n", encoding="utf-8")
    rr = C.load_rows(tmp)
    first_ok = [r["day"] for r in rr] == ["2027-01-04", "2027-01-05"] and rr[1]["v1cp_raw"] == 0.01
    x1 = rng.normal(0, 0.10 / math.sqrt(365), 174)
    x2 = rng.normal(0, 0.05 / math.sqrt(365), 174)
    v1, v2 = C.vol_test(x1, reps=500), C.vol_test(x2, reps=500)
    a = rng.normal(size=174)
    c0 = C.corr_test(a, rng.normal(size=174), reps=500)
    c6 = C.corr_test(a, 0.75 * a + 0.66 * rng.normal(size=174), reps=500)
    res = {"compose_gap": gap, "carry_abs_max": carry0, "first_seen_ok": first_ok, "vol_at_1": {k: v1[k] for k in ("ratio", "verdict")}, "vol_at_0.5": {k: v2[k] for k in ("ratio", "verdict")},
           "corr_0": {k: c0[k] for k in ("r", "decisive_ub95", "verdict")}, "corr_0.75": {k: c6[k] for k in ("r", "decisive_lb95", "verdict")}}
    res["checks"] = {"c.compose_prime_sum": bool(gap < 1e-12 and carry0 == 0.0), "c.first_seen_reader": bool(first_ok),
                     "c.rules_recover_truth": bool(v1["verdict"] != "contradicts" and v2["verdict"] == "contradicts" and c0["verdict"] == "supports" and c6["verdict"] == "contradicts")}
    C.save("premise_c.json", res)
    return res


def part_d() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of("BOOKV1-AUD", root=root)
    res = {"label": "BOOKV1-AUD", "ledger_family": fam, "n_trials_family": n_trials(fam, root=root), "n_trials_program": n_trials("PROGRAM", root=root)}
    res["checks"] = {"d.family_mapped": fam is not None}
    C.save("premise_d.json", res)
    return res


def part_e() -> dict:
    _, bk = _lkcal_rebuild()
    IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
    b = bk.loc[IS0:CUT - pd.Timedelta(days=1)]
    n = C.N_WINDOW
    wins = [b.iloc[i:i + n] for i in range(0, len(b) - n + 1, n)]
    vol, cor = [], []
    for j, w in enumerate(wins):
        v = C.vol_test(w["v1c"].to_numpy(), reps=500, seed=C.SEED + 100 + j)
        c = C.corr_test(w["contrib_CRYPTO"].to_numpy(), w["contrib_FUT"].to_numpy(), reps=500, seed=C.SEED + 200 + j)
        vol.append({"start": str(w.index[0].date()), "ratio": v["ratio"], "p05": v["boot"]["p05"], "p95": v["boot"]["p95"], "verdict": v["verdict"]})
        cor.append({"start": str(w.index[0].date()), "r": c["r"], "ub95": c["decisive_ub95"], "verdict": c["verdict"]})
    ho = bk.loc[CUT:END]
    vh = C.vol_test(ho["v1c"].to_numpy(), reps=500, seed=C.SEED + 300)
    ch = C.corr_test(ho["contrib_CRYPTO"].to_numpy(), ho["contrib_FUT"].to_numpy(), reps=500, seed=C.SEED + 301)
    share_v = float(np.mean([x["verdict"] == "supports" for x in vol]))
    share_c = float(np.mean([x["verdict"] == "supports" for x in cor]))
    rs = np.array([x["ratio"] for x in vol])
    cs = np.array([x["r"] for x in cor])
    res = {"windows_IS": len(wins), "vol_windows": vol, "corr_windows": cor, "power_vol_share_supports_IS": share_v, "power_corr_share_supports_IS": share_c,
           "vol_ratio_IS_mean_sd": [float(rs.mean()), float(rs.std(ddof=1))], "corr_IS_mean_sd": [float(cs.mean()), float(cs.std(ddof=1))],
           "HO_2026H2": {"days": len(ho), "vol": {k: vh[k] for k in ("ratio", "verdict")} | {"p05": vh["boot"]["p05"], "p95": vh["boot"]["p95"]},
                         "corr": {k: ch[k] for k in ("r", "decisive_ub95", "verdict")}},
           "note": "v1c history (BTC / ETH / SOL crypto cluster, carry 0) as the analog of v1c' (six LIQ6-H slots); in-sample with hindsight (components chosen on IS+HO)"}
    res["checks"] = {"e.power_computed": bool(len(wins) >= 8)}
    C.save("premise_e.json", res)
    return res


def assemble() -> dict:
    from ai_trader.research.bookfwd import later as LT

    parts = {q: C.load(f"premise_{q}.json") for q in "abcde"}
    checks = {}
    for q in "abcde":
        checks |= parts[q]["checks"]
    checks["pins_frozen"] = bool(LT.PINS) and LT.pins() == LT.PINS
    pr = {"all_pass": all(checks.values()), "checks": checks, "window": list(C.WINDOW), "read": C.READ.isoformat(), "n_pins": len(LT.PINS),
          "sha256": {"frozen_spec_v1cprime.json": C.sha_file(C.FROZEN_PRIME), "ideation13/D-V1C-LKCAL.json": C.sha_file(C.LKCAL)},
          "ledger_family": parts["d"]["ledger_family"], "built": C.iso_now()}
    C.save("premise.json", pr)
    return pr


def main(argv: list[str]) -> None:
    todo = argv or ["all"]
    if todo == ["all"]:
        todo = list("abcde") + ["assemble"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "assemble": assemble}
    for q in todo:
        C.log("premise", q)
        r = fn[q]()
        C.log(q, json.dumps(C.jsonable(r.get("checks", r)), default=str)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
