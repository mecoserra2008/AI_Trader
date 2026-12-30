"""IP-1 later read registered with block AUDIT3 (frozen code; sources sha256-pinned in PINS, constants in CONSTS).

MEC-TFSTOPSLIP-SESS-L: MEC-TFSTOPSLIP-SESS's frozen statistic on NEW data, January 2027.
    data   flow_3s (lake, else data/archive) for 2027-01-04 .. 2027-01-31, compacted per day to a 3 s cache by LATEREAD2's
           frozen c3 builder (lateread2.frozen.c3_build_day) into data/research/audit3/c3_jan_tf/, restricted to the TradFi
           perps (lake instruments known at the read: linear, symbol_type in stock / ETF / commodity / forex) that flow_3s
           carries, SPYUSDT excluded;
    rows   per perp: COSTAUD's frozen measure (load_sym on the January files, arrays, sigma_1h, the 15-minute grid of usable
           decision candles, stop_rows with trigger 'trade' at USD 100), triggered rows with a finite slip; trigger time =
           the trigger candle's start; session = costaud.premise.session_of with the 2027 NYSE closures (01-01, 01-18,
           02-15) added; cash = us_cash, off = extended / closed_weekday / weekend;
    parts  A' = the first floor(n / 2) of the n collected days (days with a c3 file holding rows), B' = the rest (robust to
           the disk floor, data gap 1);
    rule   per part: tfstop.perp_table (>= 50 rows in each of cash and off, q 0.90) and stats.ratio_rule (perp bootstrap,
           B 2,000, seed 20261230): passes iff the median ratio >= 1.5, lb95 > 1.1 and p < 0.05; fails iff ub95 < 1.5;
           supports iff both parts pass, contradicts iff both fail, else inconclusive (also data-failed: fewer than 4
           collected days or fewer than 5 perps in a part).
    read   on or after 2027-02-03; refuses if a pinned source or constant changed (unless --allow-changed, which records it).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name audit3_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.audit3.later tfstop [--allow-changed]
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

READ_FROM = datetime(2027, 2, 3, tzinfo=UTC)
WIN = (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC))
HOL_2027 = {"2027-01-01", "2027-01-18", "2027-02-15"}       # NYSE closures (New Year, MLK, Presidents' Day)
C3_DIR = C.OUT / "c3_jan_tf"
SEED_L = C.SEED + 500
CONSTS = {"STOP_K": (1.0, 2.0, 4.0), "STOP_H": 28_800, "GAP_C": 10, "GRID_C": 300, "S3": 3_000, "TF_NOTIONAL": 100.0}
PINS: dict[str, str] = {   # sha256 of the pinned sources at registration (later.pins(); premise_pins.json)
    "costaud.measure.load_sym": "98d28094e5d549a9ab34f0fdf7398d2e2f1f011fab16360020ff683b42a98fe3",
    "costaud.measure.arrays": "f23a7c71bd5c5148b69d85fce8a552aa338249f6fb21d69668f66a896c3fdf61",
    "costaud.measure.sigma_1h": "15574b24259ea4590917e9fbe15e8fa783ca703499c19a83694246101531b5c4",
    "costaud.measure.grid_idx": "bbd02e65be2297fcf943a0363e11a8f1c1a1861008a6d50688b10e033789b9c4",
    "costaud.measure.fill_state": "e00d4ab7f13c513a62ba012608b10fb45cfdfb5cce3ee7f0868548f90295e862",
    "costaud.measure.stop_rows": "a04fd875036b0de5fa295814a9a18b80dc5fb46fadcddb5419a52a41a8d97e54",
    "costaud.common.walk_bp": "7674001938335541d310c459f215ff78b137bcd6501ff32c85abe393161869db",
    "costaud.common.sparse_table": "6a3b0e9e581ed635b2e728e982575953c086bd4f191894c94cf65c407694c98e",
    "costaud.common.first_hit": "48f6a8831e7ce1ebd192af5ba59e69a19b64e830dfe3763d27d0dec3ef460387",
    "costaud.common.next_gap_start": "9ff86b0432ee885e7786fb18a197398807f2e8428c7afe9a8f451369d1b6487e",
    "costaud.build.compact": "896c8361a5f62833b588355a87f3e52239af05e1fdff087122592da7f25f020d",
    "costaud.premise.session_of": "13e4a581573fe56caaf4ea133b67f2a5aa7b383ea186aca8aff4f8ceaa7a0369",
    "lateread2.frozen.c3_build_day": "09e33fae893201f55b895ac648650798a816981aac1d5c24e8461582be879587",
    "lateread2.frozen.day_symbols_asof": "4c66be391bc47b69c97116d19283b5342675d029bac12fccc566cfce0ec576b9",
    "lateread2.frozen.instruments_hist": "2ea9e3f68139d28b9144908a27ba2c194552375e1f08a9276f470ad3c2f7b0e5",
    "audit3.tfstop.perp_table": "4d822c9c47dce9134a46e51390300334d00fb68e4ab39a9d542533eb7d2f0a9f",
    "audit3.tfstop.cash_off": "cfe12a3209f022f62f15bc017aa24ee8289ad2d1bbe962fe50ceaba6e5c1cf40",
    "audit3.stats.ratio_rule": "be07705cc5e4f8ec5eae8ea6c6b889e6d3d702f67fde807aa29da03417eb61c4",
    "audit3.stats.both_parts": "dfb5396b3e6c81cdb8d27f04dc19b649d04ae6a79641172f856ed44355a11f00",
    "audit3.stats.binom_sf": "0bc3bb465d3294056978bb0af191d4d199c264f3d9fa961a9d53408c7a71ec54",
    "audit3.later.tradfi_symbols": "fac5bbe8a057f98fc508d508fe0e177e543416297da15729a9644e8658b5decd",
    "audit3.later.build_cache": "ea43aa4f4f204607ca5e3c9881070f9850b677bcc99a842f8408566326e45bbe",
    "audit3.later.symbol_rows": "fe511bf61013c71a2c4da57a56d5bb8a99f0d0360c3d57e79ca4c86435f218f1",
    "audit3.later.parts_rule": "f0ab76d12991ee910f934e61931c4be3800116687a4ddf706c18956ccbcbeb20",
    "audit3.later.tfstop_l": "c125b0f8f4efba8ee5b200cd2ca10881677d5524b8844276da698e202ece9cba",
}


def _sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).replace("\r\n", "\n").encode()).hexdigest()


def pinned_functions() -> dict:
    from ai_trader.research.costaud import build as CB
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costaud import premise as PR
    from ai_trader.research.lateread2 import frozen as LF

    from . import stats as ST
    from . import tfstop as TF

    return {"costaud.measure.load_sym": M.load_sym, "costaud.measure.arrays": M.arrays, "costaud.measure.sigma_1h": M.sigma_1h,
            "costaud.measure.grid_idx": M.grid_idx, "costaud.measure.fill_state": M.fill_state, "costaud.measure.stop_rows": M.stop_rows,
            "costaud.common.walk_bp": CA.walk_bp, "costaud.common.sparse_table": CA.sparse_table, "costaud.common.first_hit": CA.first_hit,
            "costaud.common.next_gap_start": CA.next_gap_start, "costaud.build.compact": CB.compact, "costaud.premise.session_of": PR.session_of,
            "lateread2.frozen.c3_build_day": LF.c3_build_day, "lateread2.frozen.day_symbols_asof": LF.day_symbols_asof,
            "lateread2.frozen.instruments_hist": LF.instruments_hist, "audit3.tfstop.perp_table": TF.perp_table, "audit3.tfstop.cash_off": TF.cash_off,
            "audit3.stats.ratio_rule": ST.ratio_rule, "audit3.stats.both_parts": ST.both_parts, "audit3.stats.binom_sf": ST.binom_sf,
            "audit3.later.tradfi_symbols": tradfi_symbols, "audit3.later.build_cache": build_cache, "audit3.later.symbol_rows": symbol_rows,
            "audit3.later.parts_rule": parts_rule, "audit3.later.tfstop_l": tfstop_l}


def pins() -> dict:
    return {k: _sha(f) for k, f in pinned_functions().items()}


def consts_now() -> dict:
    from ai_trader.research.costaud import common as CA

    return {k: (tuple(getattr(CA, k)) if isinstance(getattr(CA, k), tuple) else getattr(CA, k)) for k in CONSTS}


def tradfi_symbols(as_of: datetime) -> list[str]:
    from ai_trader.research.lateread2.frozen import instruments_hist

    d = instruments_hist(as_of).sort("k_ms").unique("symbol", keep="last")
    s = d.filter(pl.col("symbol_type").is_in(["stock", "ETF", "commodity", "forex"]))["symbol"].to_list()
    return sorted(set(s) - C.EXCLUDED)


def build_cache(syms: list[str], as_of: datetime) -> list[dict]:
    from ai_trader.research.lateread2 import common as LC
    from ai_trader.research.lateread2.frozen import c3_build_day
    from ai_trader.research.lateread2.later import _lakes

    lakes, out, d = _lakes("300MB"), [], WIN[0]
    g0 = LC.guard
    LC.guard = C.guard                      # the frozen builder writes through its module's guard: point it at audit3's
    try:
        while d < WIN[1]:
            r = {"day": d.date().isoformat(), "rows": 0}
            for lk in lakes:
                r = c3_build_day(lk, d, syms, C.guard(C3_DIR / "x").parent, as_of)
                if r.get("rows") or r.get("skipped"):
                    break
            out.append(r)
            d += timedelta(days=1)
            gc.collect()
    finally:
        LC.guard = g0
    return out


def symbol_rows(sym: str, files: list) -> pl.DataFrame:
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud import measure as M

    d = M.load_sym(sym, WIN[0], WIN[1], files)
    if d.height == 0:
        return pl.DataFrame()
    a = M.arrays(d)
    del d
    sig = M.sigma_1h(a["mid"], a["usable"])
    dec = M.grid_idx(a["ms"], CA.GRID_C)
    dec = dec[a["usable"][dec]]
    if len(dec) == 0:
        return pl.DataFrame()
    S = M.stop_rows(a, dec, sig[dec], np.full(len(dec), CA.TF_NOTIONAL), False, "trade")
    S = S.filter((pl.col("j") >= 0) & pl.col("slip").is_not_nan())
    t = a["ms"][S["j"].to_numpy()]
    return S.select("i", "side", "k", "j", "slip").with_columns(pl.lit(sym).alias("symbol"), pl.Series("t", t, dtype=pl.Int64))


def parts_rule(S: pl.DataFrame, days: list[str]) -> dict:
    from ai_trader.research.costaud import premise as PR

    from . import stats as ST
    from . import tfstop as TF

    PR.HOLIDAYS.update(HOL_2027)
    u = np.unique(S["t"].to_numpy())
    lab = pl.DataFrame({"t": u, "sess4": [str(x) for x in PR.session_of(u)]})
    S = S.join(lab, on="t", how="left").with_columns(pl.from_epoch("t", time_unit="ms").dt.strftime("%Y-%m-%d").alias("dday"))
    h = len(days) // 2
    pa, pb = set(days[:h]), set(days[h:])
    res = {"days_A": sorted(pa), "days_B": sorted(pb)}
    flags = []
    for p, ds, sd in (("A", pa, SEED_L), ("B", pb, SEED_L + 1)):
        g = S.filter(pl.col("dday").is_in(sorted(ds)))
        t = TF.perp_table(g)
        r = ST.ratio_rule(t["lr"].to_numpy(), seed=sd)
        r["perps"] = t["symbol"].to_list()
        r["rows"] = g.height
        r["by_session4"] = dict(g.group_by("sess4").len().sort("sess4").iter_rows())
        res[p] = r
        flags += [r["pass"], r["fail"]]
    va, vb, ov = ST.both_parts(*flags)
    failed = len(days) < 4 or any(res[p]["n"] < 5 for p in ("A", "B"))
    res.update(part_A_verdict=va, part_B_verdict=vb, verdict="inconclusive" if failed else ov, data_failed=failed)
    return res


def tfstop_l(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_FROM:
        raise SystemExit("MEC-TFSTOPSLIP-SESS-L is read on or after 2027-02-03")
    if not (C.exists("premise_comparator_tf.json") and all(C.load("premise_comparator_tf.json")["checks"].values())):
        raise SystemExit("RB-1: AUDIT3 premise output missing or not passed")
    got, cn = pins(), consts_now()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    changed.update({k: [v, cn.get(k)] for k, v in CONSTS.items() if cn.get(k) != v})
    if not PINS:
        changed["PINS"] = ["empty", "pins were not recorded"]
    if changed and not allow_changed:
        raise SystemExit(f"MEC-TFSTOPSLIP-SESS-L: pinned sources changed since registration: {sorted(changed)}")
    as_of = READ_FROM
    syms = tradfi_symbols(as_of)
    built = build_cache(syms, as_of)
    files = sorted(C3_DIR.glob("2027-01-*.parquet"))
    days = sorted(f.stem for f in files)
    parts = [symbol_rows(s, files) for s in syms]
    parts = [p for p in parts if p.height]
    out = {"id": "MEC-TFSTOPSLIP-SESS-L", "segment": "clean_holdout", "changed": changed, "tradfi_symbols": len(syms), "build": built,
           "collected_days": days}
    if not parts or len(days) < 4:
        out.update(verdict="inconclusive", run=False, why="no or too few January c3 days (data-failed)")
    else:
        out.update(parts_rule(pl.concat(parts, how="diagonal_relaxed"), days), run=True)
    C.save("later_tfstopslip_sess_l.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["tfstop"]:
        print(tfstop_l(allow_changed="--allow-changed" in sys.argv)["verdict"])
    elif sys.argv[1:2] == ["pins"]:
        import json

        print(json.dumps(pins(), indent=1))
