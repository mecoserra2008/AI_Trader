"""GATEAUD later reads (IP-1), frozen with the results commit. Each read refuses before its registered date.

    .venv/Scripts/python.exe -m ai_trader.research.gateaud.later d3|cap|corr|nu|jmp|ptp [--record]

Registered read dates: H-AUD-D3-L 2027-02-01 (and before 2027-04-01: the gate cache keeps 90 days), H-TRT-JMP-L 2027-02-07,
H-AUD-PTP-L 2027-07-01, H-AUD-NU-L 2027-07-15, H-AUD-CORR-L 2027-08-01, H-AUD-CAP-L 2027-09-06.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from . import common as C

READ_DATES = {"d3": date(2027, 2, 1), "jmp": date(2027, 2, 7), "ptp": date(2027, 7, 1), "nu": date(2027, 7, 15), "corr": date(2027, 8, 1),
              "cap": date(2027, 9, 6)}
IDS = {"d3": "H-AUD-D3-L", "jmp": "H-TRT-JMP-L", "ptp": "H-AUD-PTP-L", "nu": "H-AUD-NU-L", "corr": "H-AUD-CORR-L", "cap": "H-AUD-CAP-L"}
CAP_FINAL = date(2028, 1, 3)


class TooEarly(RuntimeError):
    pass


def guard(name: str, today: date | None = None) -> None:
    today = today or datetime.now(UTC).date()
    if today < READ_DATES[name]:
        raise TooEarly(f"{IDS[name]} is registered to be read on or after {READ_DATES[name]}; today is {today}")


def _asof() -> datetime:
    return datetime.now(UTC).replace(minute=0, second=0, microsecond=0)


def read_d3() -> dict:
    from ai_trader.live import gates as G

    from . import d3

    m1 = d3.read_cache(hi_ms=C.D3_C[1])
    days = m1.filter(pl.col("minute") >= C.D3_C[0] // C.MIN)
    if days.height == 0:
        raise TooEarly("no Part C minutes in data/live/gates_cache")
    lo = int(m1["minute"].min()) * C.MIN
    liq, _ = d3.read_liq(lo - 31 * C.H1, C.D3_C[1], G.POOL)
    p = d3.panel(m1, liq, d3.releases_ms(), G.POOL)
    c = d3.part_stats(p, *C.D3_C)
    if c["days"] < 20:
        raise TooEarly(f"only {c['days']} Part C days with valid bins (needs 20)")
    v = "supports" if c["pass"] else ("contradicts" if c["fail_up"] else "inconclusive")
    return {"id": IDS["d3"], "C": c, "verdict": v}


def read_corr() -> dict:
    from . import corr

    P = corr.load_panel(_asof())
    cls = corr.classify_all(P, *C.CORR_L)
    df = corr.outcomes(P, cls)
    s = corr.segment_stat(df, *C.CORR_L)
    v = "supports" if s["pass"] else ("contradicts" if s["fail"] else "inconclusive")
    return {"id": IDS["corr"], "stat": s, "verdict": v}


def read_nu() -> dict:
    from . import nu

    is_dir = _parent_direction("H-AUD-NU")
    out = {"id": IDS["nu"]}
    ps = {}
    for h in ("4h", "1d"):
        p = nu.panel(h)
        out[h] = nu.ratio_stat(p, h, *C.NU_L)
        ps[h] = out[h]["k4"]["p_over" if is_dir == "over" else "p_under"] if is_dir else out[h]["k4"]["p"]
    pm = min(1.0, 2.0 * min(ps.values()))
    inside = out["4h"]["k4"]["inside_band"] and out["1d"]["k4"]["inside_band"]
    out["p"] = pm
    out["verdict"] = "supports" if pm < 0.05 else ("contradicts" if inside else "inconclusive")
    return out


def read_ptp() -> dict:
    from . import ptp

    df = ptp.panel(*C.PTP_L)
    s = ptp.stat(df)
    is_dir = _parent_direction("H-AUD-PTP")
    ok_dir = (is_dir is None) or (s["direction"] == is_dir)
    v = "supports" if (s["p"] < 0.05 and ok_dir) else ("contradicts" if s["inside_band"] else "inconclusive")
    return {"id": IDS["ptp"], "stat": s, "verdict": v}


def read_jmp() -> dict:
    from scipy import stats

    from . import jmp

    ab = pl.read_parquet(C.OUT / "jmp_trait_AB.parquet")
    lo, hi = C.ms(2027, 1, 1), C.ms(2027, 2, 1)
    end_min = hi // C.MIN - 1
    btc = jmp.jumps("BTCUSDT", jmp.read_flow1m(["BTCUSDT"], lo - 3 * C.DAY, hi).with_columns(pl.lit(True).alias("v")), end_min).rename({"ok": "ok_b", "y": "y_b"})
    btc_bins = int(btc.filter((pl.col("bin_ms") >= lo) & pl.col("ok_b")).height)
    rows = []
    syms = ab["symbol"].to_list()
    part = jmp.read_flow1m(syms, lo - 3 * C.DAY, hi)
    for s in syms:
        d = part.filter(pl.col("symbol") == s)
        if d.height < 288 * 5:
            continue
        j = jmp.jumps(s, d.with_columns(pl.lit(True).alias("v")), end_min).join(btc, on="bin_ms").filter(pl.col("ok") & pl.col("ok_b") & (pl.col("bin_ms") >= lo))
        if j.height >= C.JMP_MIN_COVER * btc_bins:
            rows.append({"symbol": s, "jumps_C": int(j["y"].sum()), "btc_C": int(j["y_b"].sum())})
    w = ab.join(pl.DataFrame(rows), on="symbol")
    xa, xc = w["x_AB"].to_numpy(), np.log((w["jumps_C"].to_numpy() + 0.5) / (w["btc_C"].to_numpy() + 0.5))
    rho = float(stats.spearmanr(xa, xc).statistic)
    rng = np.random.default_rng(C.SEED)
    d = np.array([stats.spearmanr(xa[i], xc[i]).statistic for i in rng.integers(0, len(xa), size=(C.N_BOOT, len(xa)))])
    top = xa >= np.quantile(xa, 2 / 3)
    tt = w.filter(pl.Series(top))
    tr = float(tt["jumps_C"].sum() / max(tt["btc_C"].sum(), 1))
    p = float((1 + np.sum(d <= 0.3)) / (len(d) + 1))
    v = "supports" if (rho >= 0.5 and tr >= 1.5 and p < 0.05) else ("contradicts" if np.quantile(d, 0.9) < 0.3 else "inconclusive")
    return {"id": IDS["jmp"], "coins": int(len(xa)), "spearman": rho, "p": p, "top_ratio": tr, "verdict": v}


def read_cap(today: date | None = None) -> dict:
    from . import cap

    st = cap.load_stream(_asof())
    rp = cap.replay(st, C.CAP_HO[0], int(_asof().timestamp() * 1000))
    tr = rp["trades"]
    truth = cap.truth_walk(st, tr)
    stat = cap.statistic(rp["path"], tr, truth, n_target=C.CAP_N)
    today = today or datetime.now(UTC).date()
    if not stat["reached_target"] and today < CAP_FINAL:
        raise TooEarly(f"{stat['n_winners']} HO winners (< 150) before {CAP_FINAL}: re-read later")
    cut = int(datetime.fromisoformat(stat["monday"].replace("Z", "+00:00")).timestamp() * 1000)
    b = cap.boot(tr, truth, cut, C.CAP_N if stat["reached_target"] else None)
    ok = stat["cap"] < 3.5 and np.isfinite(stat["gap"]) and stat["gap"] >= 0.5 and b["p"] < 0.05
    return {"id": IDS["cap"], "stat": stat, "boot": b, "verdict": "supports" if ok else ("contradicts" if b["p_opp"] < 0.05 else "inconclusive")}


def _parent_direction(hid: str) -> str | None:
    from ai_trader.research.hypotheses import results

    rows = [r for r in results(hid) if r["segment"] == "llm_in_sample"]
    return rows[-1]["metrics"].get("direction") if rows else None


READS = {"d3": read_d3, "corr": read_corr, "nu": read_nu, "ptp": read_ptp, "jmp": read_jmp, "cap": read_cap}


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    name = a[0]
    guard(name)
    r = READS[name]()
    C.save(f"later_{name}.json", r)
    if "--record" in a:
        from . import notes

        notes.record(r["id"], "clean_holdout", r["verdict"], {k: v for k, v in r.items() if k not in ("id", "verdict")}, note="IP-1 later read (frozen gateaud.later)")
    print(json.dumps(C.jsonable({"id": r["id"], "verdict": r["verdict"]})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
