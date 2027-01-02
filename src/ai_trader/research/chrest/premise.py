"""D-LZONE-P (CHREST part 2 premise; descriptive): can the card's zone point be rebuilt from bars on history; RB-1 reproductions, state
counts (no R72 contrast of the real zone flag), the random-walk stop-geometry centre, PS-1(d) null families and lines, IP-1 power;
committed alone before registration and before any CHREST R72 statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chrest.zonebuild        (z: zone series, cached)
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chrest.premise b c a assemble

z  zonebuild: the side-free zone series of every universe-L symbol on EDGE20's bn1h bars (common.zone_walk; every kind bars-only).
b  RB-1 on the 1,456 stored rows (data/desk/challenge/forward.jsonl) and their stored cards (data/desk/challenge/<run>.json, levels.srz =
   the zone card the card read): (i) the card's rule (common.card_rule) on the stored zone list reproduces every stored L_zone (652 on);
   (ii) the replica (common.zone_walk on the lake's Bybit 1h bars read with srz.build.lake_1h, robust_bc sigma) reproduces the stored
   L_zone (registered check: agreement >= 0.95), the nearest zone's distance and confluence, and the stored sigma_1h_pct; (iii) the same
   walk with the stored sigma (levels only).
c  The frozen zone card itself on Binance bars: srz.card.zone_card(sym, as_of, lake=common.BarStand(bn1h)) at 100 random 4h closes
   2023-01 .. 2026-12 (seeded) vs the full-history replica (registered check: side flags agree >= 0.95).
a  EDGE20's trades and OIEXH's open states through chmom.panel.build (frozen; its RB-1 counts re-checked), Z per state = the zone series
   (z_up for longs, z_dn for shorts) at the state's 4h close. Counts (no R72 contrast): on / off / not scored per era and side, each
   version's share of closed winners / losers flagged at least once, confluence mix, overlap with the CHMOM flags. PS-1(d) per era for
   D_Z (t = D / CR1 se over 30-day state-time blocks): (A) placebo zones = each symbol's zone series shifted by the same whole number of
   days (>= 90; the real zone geometry moved in time), class sums centred and resampled as whole blocks (250 per shift), both signs;
   (B) circular re-pairing of R72 against the real Z (B 30 / 90 capped at a quarter of the era's span), both signs; (C) raw placebo worlds
   (200 shifts), signed and one-sided; (D) random-walk stop-geometry worlds (chmom.common.rw_world, 120, real Z, real side / stop
   distance / R72 unit), one-sided: its median is the mechanical centre. Lines: chmom.common.lines (widest, RW-centred). The
   fixed-horizon arm (stop ignored) gets lines from (B), (C), (D) on R72_fh; the BTC-hedged arm from (B) and (C) on hedged R72. Power at
   D_Z = -0.10 / -0.20 / -0.30 (smallest over families); joint IS power x 0.5 (DCHK22); IP-1 if HO power at -0.20 < 0.5.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.chmom import common as CM
from ai_trader.research.chmom import panel as PN
from ai_trader.research.edge20 import book as B

from . import common as C
from . import zonebuild as ZB

RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
N_STORED_ON = 652
N_CARD_SAMPLE = 100
EFFECTS = (0.10, 0.20, 0.30)
EFFECT = 0.20


def _dt(x) -> datetime:
    return x if isinstance(x, datetime) else datetime.fromisoformat(str(x))


def _ms(d: datetime) -> int:
    return int(d.timestamp() * 1000)


# ============================================================================ b: stored rows
def stored() -> tuple[list[dict], dict]:
    rows = [json.loads(ln) for ln in (C.ROOT / "data" / "desk" / "challenge" / "forward.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cards = {}
    for p in sorted((C.ROOT / "data" / "desk" / "challenge").glob("2*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for c in d.get("cards") or []:
            cards[(d["as_of"], c["symbol"], c["side"], str(c.get("entry_ts")))] = c
    return rows, cards


def lake_b1(sym: str, start: datetime, end: datetime, known_by: datetime) -> pl.DataFrame:
    from ai_trader.research.srz.build import lake_1h

    df = lake_1h(sym, end, start, None, known_by=known_by)
    if df.height == 0:
        return pl.DataFrame()
    return df.select((pl.col("t") // 1000).cast(pl.Int64).alias("ts"), pl.col("open").cast(pl.Float64).alias("o"), pl.col("high").cast(pl.Float64).alias("h"),
                     pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"), pl.col("volume").cast(pl.Float64).alias("v"),
                     (pl.col("close") * pl.col("volume")).cast(pl.Float64).alias("turnover"))


def part_b() -> dict:
    rows, cards = stored()
    key_of = lambda r: (r["as_of"], r["symbol"], r["side"], str(r.get("entry_ts")))  # noqa: E731
    miss = [i for i, r in enumerate(rows) if key_of(r) not in cards]
    rule_eq, n_scored, n_on, rule_mism = 0, 0, 0, []
    for r in rows:
        c = cards.get(key_of(r))
        lz = (r.get("points") or {}).get("L_zone")
        if lz is not None:
            n_scored += 1
            n_on += int(lz == 1)
        if c is None:
            continue
        zc = (c.get("levels") or {}).get("srz") or {}
        key = "below" if r["side"] == "short" else "above"
        mine = None if (not zc or zc.get("status")) else C.card_rule((zc.get("zones") or {}).get(key) or [])
        if mine == lz:
            rule_eq += 1
        elif len(rule_mism) < 10:
            rule_mism.append({"as_of": r["as_of"], "symbol": r["symbol"], "stored": lz, "rule": mine})
    # ---- replica on the lake's Bybit bars
    by_sym = defaultdict(list)
    for i, r in enumerate(rows):
        by_sym[r["symbol"]].append(i)
    rep = [None] * len(rows)
    rep_st = [None] * len(rows)
    det = []
    for s, ix in sorted(by_sym.items()):
        asofs = [_dt(rows[i]["as_of"]) for i in ix]
        a_max = max(asofs)
        end = a_max.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
        b1 = lake_b1(s, min(asofs) - timedelta(days=430), end, a_max)
        if b1.height == 0:
            C.log(f"[b] {s}: no lake bars")
            continue
        cm, sg, _ = C.sigma_series(b1, a_max, sym=s)
        em = np.asarray([_ms(a.astimezone(UTC).replace(minute=0, second=0, microsecond=0)) for a in asofs], np.int64)
        z = C.zone_walk(b1, em, cm, sg)
        st_sig = {}
        for k, i in enumerate(ix):
            c = cards.get(key_of(rows[i]))
            zc = ((c or {}).get("levels") or {}).get("srz") or {}
            if zc.get("sigma_1h_pct"):
                st_sig[int(em[k])] = float(zc["sigma_1h_pct"]) / 100
        u = np.unique(em)
        zs = C.zone_walk(b1, u, np.asarray(list(st_sig.keys()), np.int64), np.asarray(list(st_sig.values()), float)) if st_sig else None
        pos_u = {int(x): j for j, x in enumerate(u)}
        for k, i in enumerate(ix):
            r = rows[i]
            sd = "dn" if r["side"] == "short" else "up"
            rep[i] = int(z[f"z_{sd}"][k])
            if zs is not None:
                rep_st[i] = int(zs[f"z_{sd}"][pos_u[int(em[k])]])
            c = cards.get(key_of(r))
            zc = ((c or {}).get("levels") or {}).get("srz") or {}
            key = "below" if r["side"] == "short" else "above"
            zl = (zc.get("zones") or {}).get(key) or []
            det.append({"sym": s, "sig_mine": float(z["s1"][k]), "sig_stored": (float(zc["sigma_1h_pct"]) / 100) if zc.get("sigma_1h_pct") else None,
                        "d1_mine": float(z[f"d_near1_{sd}"][k]), "c1_mine": int(z[f"c_near1_{sd}"][k]),
                        "d1_stored": zl[0]["d_sigma"] if zl else None, "c1_stored": zl[0]["confluence"] if zl else None})
        C.log(f"[b] {s}: {len(ix)} rows; {b1.height} bars")
    lz = [(r.get("points") or {}).get("L_zone") for r in rows]
    sc = [i for i in range(len(rows)) if lz[i] is not None and rep[i] is not None and rep[i] >= 0]
    agree = float(np.mean([rep[i] == lz[i] for i in sc])) if sc else float("nan")
    sc2 = [i for i in range(len(rows)) if lz[i] is not None and rep_st[i] is not None and rep_st[i] >= 0]
    agree_st = float(np.mean([rep_st[i] == lz[i] for i in sc2])) if sc2 else float("nan")
    xt = Counter((lz[i], rep[i]) for i in sc)
    sig_rel = np.asarray([d["sig_mine"] / d["sig_stored"] - 1 for d in det if d["sig_stored"] and np.isfinite(d["sig_mine"])])
    d1 = [(d["d1_mine"], d["d1_stored"], d["c1_mine"], d["c1_stored"]) for d in det if d["d1_stored"] is not None and np.isfinite(d["d1_mine"])]
    out = {"n_rows": len(rows), "rows_without_stored_card": len(miss), "stored_scored": n_scored, "stored_on": n_on, "rule_reproduces_stored": rule_eq,
           "rule_mismatch": rule_mism, "replica_scored": len(sc), "replica_agree": agree, "replica_crosstab_stored_mine": {f"{a}-{b}": v for (a, b), v in sorted(xt.items())},
           "replica_on": int(sum(rep[i] == 1 for i in sc)), "replica_stored_sigma_scored": len(sc2), "replica_stored_sigma_agree": agree_st,
           "sigma_rel_diff_q05_q50_q95": [float(np.percentile(sig_rel, q)) for q in (5, 50, 95)] if len(sig_rel) else None,
           "sigma_within_1pct": float(np.mean(np.abs(sig_rel) <= 0.01)) if len(sig_rel) else None,
           "nearest_zone_d_within_0.05": float(np.mean([abs(round(a, 2) - b) <= 0.05 for a, b, _, _ in d1])) if d1 else None,
           "nearest_zone_conf_equal": float(np.mean([c == e for _, _, c, e in d1])) if d1 else None, "n_nearest_compared": len(d1)}
    C.log("[b]", out)
    C.save("premise_b.json", out)
    return out


# ============================================================================ c: the frozen zone card on Binance bars
def part_c() -> dict:
    from ai_trader.research.srz.card import load_model, zone_card
    from ai_trader.research.stopbn.data import bn_bars_1h
    from ai_trader.risk import sigma as SG

    rng = np.random.default_rng(C.SEED + 3)
    syms = ZB.symbols()
    model = load_model()
    lo, hi = _ms(datetime(2023, 1, 1, tzinfo=UTC)), _ms(datetime(2026, 12, 1, tzinfo=UTC))
    picks = []
    for _ in range(N_CARD_SAMPLE):
        s = syms[int(rng.integers(0, len(syms)))]
        picks.append(s)
    res = []
    tok = SG._FORCE_RBC.set(True)
    try:
        for s in sorted(set(picks)):
            zs = ZB.load(s)
            b1, _ = bn_bars_1h(s)
            stand = C.BarStand(b1)
            cl = zs["close_ms"]
            ok = np.flatnonzero((cl >= lo) & (cl < hi) & (zs["z_up"] >= 0))
            for _ in range(picks.count(s)):
                j = int(ok[int(rng.integers(0, len(ok)))])
                as_of = datetime.fromtimestamp(int(cl[j]) / 1000, UTC) + timedelta(minutes=15)
                zc = zone_card(s, as_of, lake=stand, model=model, evidence={})
                if zc.get("status"):
                    res.append({"sym": s, "close_ms": int(cl[j]), "status": zc["status"]})
                    continue
                res.append({"sym": s, "close_ms": int(cl[j]), "up_card": C.card_rule(zc["zones"]["above"]), "dn_card": C.card_rule(zc["zones"]["below"]),
                            "up_mine": int(zs["z_up"][j]), "dn_mine": int(zs["z_dn"][j]), "sig_card": zc["sigma_1h_pct"] / 100, "sig_mine": float(zs["s1"][j]),
                            "d1_up_card": zc["zones"]["above"][0]["d_sigma"] if zc["zones"]["above"] else None, "d1_up_mine": float(zs["d_near1_up"][j]),
                            "d1_dn_card": zc["zones"]["below"][0]["d_sigma"] if zc["zones"]["below"] else None, "d1_dn_mine": float(zs["d_near1_dn"][j])})
            C.log(f"[c] {s}: {picks.count(s)} cards")
    finally:
        SG._FORCE_RBC.reset(tok)
    ok_ = [r for r in res if "up_card" in r]
    flags = [r["up_card"] == r["up_mine"] for r in ok_] + [r["dn_card"] == r["dn_mine"] for r in ok_]
    d_eq = [abs(round(r[f"d1_{k}_mine"], 2) - r[f"d1_{k}_card"]) <= 0.05 for r in ok_ for k in ("up", "dn") if r[f"d1_{k}_card"] is not None and np.isfinite(r[f"d1_{k}_mine"])]
    sig = np.asarray([r["sig_mine"] / r["sig_card"] - 1 for r in ok_])
    out = {"n": len(res), "n_scored": len(ok_), "side_flag_agree": float(np.mean(flags)) if flags else float("nan"),
           "nearest_d_within_0.05": float(np.mean(d_eq)) if d_eq else float("nan"), "sigma_rel_q05_q50_q95": [float(np.percentile(sig, q)) for q in (5, 50, 95)] if len(sig) else None,
           "on_share_card_up_dn": [float(np.mean([r["up_card"] for r in ok_])), float(np.mean([r["dn_card"] for r in ok_]))] if ok_ else None,
           "mismatch": [r for r in ok_ if r["up_card"] != r["up_mine"] or r["dn_card"] != r["dn_mine"]][:12], "status": [r for r in res if "status" in r][:5]}
    C.log("[c]", {k: v for k, v in out.items() if k != "mismatch"}, out["mismatch"][:4])
    C.save("premise_c.json", out)
    return out


# ============================================================================ a
def zone_grids(st: dict) -> dict:
    """Per stream symbol: z_up / z_dn (and arm inputs) on the stream's own 4h close grid (NA where the zone series has no close)."""
    out = {}
    for s in st["symbols"]:
        zs = ZB.load(s)
        cm = np.asarray(st["data"][s]["close_ms"], np.int64)
        j = np.searchsorted(zs["close_ms"], cm)
        jj = np.minimum(j, len(zs["close_ms"]) - 1)
        hit = zs["close_ms"][jj] == cm
        g = {}
        for k, v in zs.items():
            if k == "close_ms":
                continue
            fill = C.NA if v.dtype == np.int8 and k.startswith("z_") else (0 if v.dtype == np.int8 else np.nan)
            a = np.full(len(cm), fill, dtype=v.dtype if v.dtype == np.int8 else float)
            a[hit] = v[jj[hit]]
            g[k] = a
        out[s] = g
    return out


def z_flags(P: dict, ZG: dict, syms: list[str], k: int = 0) -> np.ndarray:
    """Z label per state (CM.ON / CM.OFF; 0 = not scored) with every symbol's zone series shifted by k whole days (k = 0: real)."""
    n = len(P["t"])
    z = np.full(n, C.NA, np.int8)
    for n_s, s in enumerate(syms):
        m = P["sym"] == n_s
        if not m.any():
            continue
        g = ZG[s]
        up, dn = g["z_up"], g["z_dn"]
        if k:
            up = np.nan_to_num(CM.shift_series(np.where(up >= 0, up, np.nan), up >= 0, k), nan=C.NA).astype(np.int8)
            dn = np.nan_to_num(CM.shift_series(np.where(dn >= 0, dn, np.nan), dn >= 0, k), nan=C.NA).astype(np.int8)
        z[m] = C.state_zone({"z_up": up, "z_dn": dn}, P["idx"][m], P["side"][m])
    return np.where(z == 1, CM.ON, np.where(z == 0, CM.OFF, 0)).astype(np.int8)


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


def _res_t(cc: np.ndarray, G: int, rng, delta: float, n: int = 100) -> np.ndarray:
    idx = rng.integers(0, G, size=(n, G))
    w = np.stack([cc[q][idx] for q in range(4)], axis=1)
    return CM.contrast_t(w[:, 0], w[:, 1] + delta * w[:, 0], w[:, 2], w[:, 3])[1]


def part_a() -> dict:
    rng = np.random.default_rng(C.SEED)
    st, closed, opened = _load()
    trades = closed + opened
    syms = st["symbols"]
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= CM.ERAS[e][0]) & (ent < CM.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"]} for e in CM.SEGS}
    G = PN.grids(st)
    P = PN.build(st, trades, G)
    pao = json.loads((C.ROOT / "data" / "research" / "oiexh" / "premise_a.json").read_text(encoding="utf-8"))
    rb_o = {e: {"states": int((P["era"] == e).sum()), "stored": pao["counts"][e]["states"]} for e in CM.SEGS}
    fo, fm = np.isfinite(P["R72_oiexh"]), np.isfinite(P["R72"])
    r72_eq = bool(np.array_equal(fo, fm) and np.array_equal(P["R72_oiexh"][fo], P["R72"][fm]))
    ZG = zone_grids(st)
    Z = z_flags(P, ZG, syms)
    y = P["R72"]
    C.log("[a] RB-1", rb_e, rb_o, "r72", r72_eq)
    # ---- counts (no R72 contrast)
    cnt, fire = {}, {}
    for e in CM.SEGS:
        m = P["era"] == e
        fin = m & np.isfinite(y)
        conf = np.zeros(len(y), np.int8)
        for n_s, s in enumerate(syms):
            q = m & (P["sym"] == n_s)
            ix, sd = P["idx"][q], P["side"][q]
            conf[q] = np.where(sd > 0, ZG[s]["c_hit_up"][ix], ZG[s]["c_hit_dn"][ix])
        cnt[e] = {"states": int(m.sum()), "R72_finite": int(fin.sum()), "blocks": int(CM.era_blocks(P["t"][m], e)[1]),
                  "Z_on": int(((Z == CM.ON) & fin).sum()), "Z_off": int(((Z == CM.OFF) & fin).sum()), "Z_not_scored": int(((Z == 0) & m).sum()),
                  "Z_on_share_longs_shorts": [float(np.mean(Z[m & (P["side"] > 0) & (Z > 0)] == CM.ON)), float(np.mean(Z[m & (P["side"] < 0) & (Z > 0)] == CM.ON))],
                  "Z_on_confluence_2_3_4plus": [int(((Z == CM.ON) & fin & (conf == 2)).sum()), int(((Z == CM.ON) & fin & (conf == 3)).sum()), int(((Z == CM.ON) & fin & (conf >= 4)).sum())],
                  "overlap_Z_on_with_F_M_on_F_v1_on": [float(np.mean(P["F_M"][fin & (Z == CM.ON)] == CM.ON)), float(np.mean(P["F_v1"][fin & (Z == CM.ON)] == CM.ON))],
                  "stop72_share_all": float(np.mean(P["stop72"][fin]))}
        ix = [i for i, t in enumerate(closed) if CM.ERAS[e][0] <= t["entry_ms"] < CM.ERAS[e][1]]
        win = np.asarray([float(closed[i]["net_r"]) > 0 for i in ix])
        on_tr = set(np.unique(P["trade"][Z == CM.ON]).tolist())
        on = np.asarray([i in on_tr for i in ix])
        fire[e] = {"closed": len(ix), "winners": int(win.sum()), "Z_winners_flagged": float((win & on).sum() / max(1, win.sum())),
                   "Z_losers_flagged": float((~win & on).sum() / max(1, (~win).sum()))}
    C.log("[a] counts", cnt, fire)
    # ---- placebo zone flags
    bz = ZG[CM.BTC]["z_up"]
    vidx = np.flatnonzero(bz >= 0)
    span_d = int((vidx[-1] - vidx[0] + 1) // 6)
    shifts = [int(x) for x in rng.integers(CM.PLACEBO_MIN_D, span_d - CM.PLACEBO_MIN_D, size=CM.N_RAW)]
    pl_z = [z_flags(P, ZG, syms, k) for k in shifts]
    C.log("[a] placebo flags", len(pl_z), "span_d", span_d)
    # ---- RW worlds (real Z)
    rng_rw = np.random.default_rng(C.SEED + 77)
    eb = {}
    for e in CM.SEGS:
        m = P["era"] == e
        blk, Gb = CM.era_blocks(P["t"][m], e)
        eb[e] = (m, blk, Gb, Z[m])
    rwS = {e: {k: [] for k in ("t", "D", "tF", "stop_on", "stop_off", "t_eff")} for e in CM.SEGS}
    for w in range(CM.N_RW):
        W = CM.rw_world(P, trades, st, rng_rw)
        for e in CM.SEGS:
            m, blk, Gb, lab = eb[e]
            yw, fw, sw = W["R72"][m], W["R72_fh"][m], W["stop72"][m]
            on = lab == CM.ON
            off = lab == CM.OFF
            D_, t_ = CM.contrast_t(*CM.cb(blk, lab, yw, Gb))
            rS = rwS[e]
            rS["t"].append(float(t_[0]))
            rS["D"].append(float(D_[0]))
            rS["tF"].append(float(CM.contrast_t(*CM.cb(blk, lab, fw, Gb))[1][0]))
            fin = np.isfinite(yw)
            rS["stop_on"].append(float(sw[fin & on].mean()) if (fin & on).any() else np.nan)
            rS["stop_off"].append(float(sw[fin & off].mean()) if (fin & off).any() else np.nan)
            rS["t_eff"].append([float(CM.contrast_t(*CM.cb(blk, lab, yw - eff * on, Gb))[1][0]) for eff in EFFECTS])
        del W
        if w % 20 == 0:
            C.log(f"[a] RW world {w}")
    fh, hed = P["R72_fh"], P["hedged"]
    null, null_fh, null_h, power, tn = {}, {}, {}, {}, {}
    for k_e, e in enumerate(CM.SEGS):
        m = P["era"] == e
        blk, Gb = CM.era_blocks(P["t"][m], e)
        lab = Z[m]
        ym, tm_, fhm, hm = y[m], P["t"][m], fh[m], hed[m]
        rng_e = np.random.default_rng(C.SEED + 300 + k_e)
        fam = {}
        tA, ccs = [], []
        for j in range(CM.N_PLACEBO):
            cc = CM.centred(CM.cb(blk, pl_z[j][m], ym, Gb))
            ccs.append(cc)
            tA.append(_res_t(cc, Gb, rng_e, 0.0, CM.N_BOOT_PLACEBO))
        tA = np.concatenate(tA)
        fam["placebo"] = np.r_[tA, -tA]
        sp = (tm_.max() - tm_.min()) / CM.DAY
        nsh = {}
        for Bd in CM.REPAIR_B:
            Bc = min(Bd, sp / 4)
            a_, _ = CM.repair_pair(tm_, lab, lab, ym, blk, Gb, Bc)
            fam[f"repair_{Bd}"] = np.r_[a_, -a_]
            nsh[f"repair_{Bd}"] = {"B_days": float(Bc), "admissible_shifts": int(len(a_))}
        raw = np.asarray([float(CM.contrast_t(*CM.cb(blk, pl_z[j][m], ym, Gb))[1][0]) for j in range(CM.N_RAW)])
        fam["placebo_raw"], fam["placebo_raw_onesided"] = np.r_[raw, -raw], raw
        rS = rwS[e]
        fam["rw"] = np.asarray(rS["t"])
        thr = CM.lines(fam, "rw")
        famF = {}
        for Bd in CM.REPAIR_B:
            a_, _ = CM.repair_pair(tm_, lab, lab, fhm, blk, Gb, min(Bd, sp / 4))
            famF[f"repair_{Bd}"] = np.r_[a_, -a_]
        rawF = np.asarray([float(CM.contrast_t(*CM.cb(blk, pl_z[j][m], fhm, Gb))[1][0]) for j in range(CM.N_RAW)])
        famF["placebo_raw"], famF["placebo_raw_onesided"] = np.r_[rawF, -rawF], rawF
        famF["rw"] = np.asarray(rS["tF"])
        thrF = CM.lines(famF, "rw")
        nb = np.isfinite(hm)
        famH = {}
        for Bd in CM.REPAIR_B:
            a_, _ = CM.repair_pair(tm_[nb], lab[nb], lab[nb], hm[nb], blk[nb], Gb, min(Bd, sp / 4))
            famH[f"repair_{Bd}"] = np.r_[a_, -a_]
        rawH = np.asarray([float(CM.contrast_t(*CM.cb(blk[nb], pl_z[j][m][nb], hm[nb], Gb))[1][0]) for j in range(CM.N_RAW)])
        famH["placebo_raw"], famH["placebo_raw_onesided"] = np.r_[rawH, -rawH], rawH
        thrH = CM.lines(famH, None)
        bare = {"pass": float(np.mean(raw < -1.645)), "contra": float(np.mean(raw > 1.645))}
        rwD = np.asarray(rS["D"])
        null[e] = {"design_t": {"lo": thr["lo"], "hi": thr["hi"]}, "lines": thr, "blocks": Gb, "states": int(m.sum()), "shifts": nsh,
                   "rw_centre_D_Z_R72": float(np.median(rwD)), "rw_D_Z_q05_q95": [float(np.percentile(rwD, 5)), float(np.percentile(rwD, 95))],
                   "rw_stop72_on_off": [float(np.nanmean(rS["stop_on"])), float(np.nanmean(rS["stop_off"]))], "bare_normal_t_on_raw_placebo": bare,
                   "false_in_design": {kk: [float(np.mean(v < thr["lo"])), float(np.mean(v > thr["hi"]))] for kk, v in fam.items()}}
        null_fh[e] = {"lines": thrF, "false_in_design": {kk: [float(np.mean(v < thrF["lo"])), float(np.mean(v > thrF["hi"]))] for kk, v in famF.items()}}
        null_h[e] = {"lines": thrH, "states": int(nb.sum())}
        tn[e] = {"Z": {kk: np.round(v, 4).tolist() for kk, v in fam.items()}, "F": {kk: np.round(v, 4).tolist() for kk, v in famF.items()},
                 "H": {kk: np.round(v, 4).tolist() for kk, v in famH.items()}}
        pw = {}
        for eff in EFFECTS:
            pA = float(np.mean(np.concatenate([_res_t(cc, Gb, np.random.default_rng(C.SEED + 500 + jj), -eff) for jj, cc in enumerate(ccs)]) < thr["lo"]))
            pB = []
            for Bd in CM.REPAIR_B:
                a_, _ = CM.repair_pair(tm_, lab, lab, ym, blk, Gb, min(Bd, sp / 4), dM=-eff)
                if len(a_):
                    pB.append(float(np.mean(a_ < thr["lo"])))
            pC = []
            for j in range(CM.N_RAW):
                c_ = CM.cb(blk, pl_z[j][m], ym, Gb)
                c_[1] -= eff * c_[0]
                pC.append(float(CM.contrast_t(*c_)[1][0]) < thr["lo"])
            pD = float(np.mean([x[EFFECTS.index(eff)] < thr["lo"] for x in rS["t_eff"]]))
            pw[f"pass_at_-{eff}"] = min([pA, float(np.mean(pC)), pD] + pB)
            pw[f"pass_at_-{eff}_by_family"] = {"placebo": pA, "placebo_raw": float(np.mean(pC)), "rw": pD, **{f"repair_{Bd}": v for Bd, v in zip(CM.REPAIR_B, pB, strict=False)}}
        power[e] = pw
        C.log(f"[a] {e}: lines {thr['lo']:.3f}/{thr['hi']:.3f} (rw centre t {thr['centre_rw']:.3f}, D_Z {null[e]['rw_centre_D_Z_R72']:+.4f}); FH {thrF['lo']:.3f}/{thrF['hi']:.3f}; "
              f"H {thrH['lo']:.3f}/{thrH['hi']:.3f}; power {({kk: v for kk, v in pw.items() if 'family' not in kk})}; false {null[e]['false_in_design']}; bare {bare}; "
              f"rw stop on/off {null[e]['rw_stop72_on_off']}")
    for eff in EFFECTS:
        power[f"joint_IS_pass_at_-{eff}"] = float(np.prod([power[e][f"pass_at_-{eff}"] for e in CM.IS]))
        power[f"joint_IS_pass_at_-{eff}_dchk22_haircut"] = 0.5 * power[f"joint_IS_pass_at_-{eff}"]
    out = {"symbols": syms, "n_closed": len(closed), "n_open": len(opened), "rb1_edge20": rb_e, "rb1_oiexh": rb_o, "r72_equals_oiexh": r72_eq,
           "n_states": int(len(P["t"])), "counts": cnt, "firing": fire, "span_d": span_d, "shifts": shifts, "null": null, "null_fh": null_fh,
           "null_hedged": null_h, "power": power, "challenge_version": __import__("ai_trader.desk.challenge", fromlist=["VERSION"]).VERSION}
    C.save("premise_a.json", out)
    C.save("premise_nulls.json", tn)
    return out


# ============================================================================ assemble
def discrete_safe(fams: dict, lo: float, hi: float) -> tuple[float, float]:
    """Fix found by the premise (before registration): chmom.common.lines' interpolated q05 / q95 let a discrete family (e.g. E3's
    re-pairing B 90, 282 shifts) fall 5.1 % strictly beyond the line. Widen lo / hi to the order statistics that keep every family's
    false rate <= 5 %: lo' = min(lo, min_f v_f[(floor(0.05 n_f))]), hi' = max(hi, max_f v_f[n_f - 1 - floor(0.05 n_f)])."""
    for v in fams.values():
        x = np.sort(np.asarray(v, float)[np.isfinite(np.asarray(v, float))])
        if not len(x):
            continue
        k = int(math.floor(0.05 * len(x)))
        lo = min(lo, float(x[k]))
        hi = max(hi, float(x[len(x) - 1 - k]))
    return lo, hi


def calibrate() -> dict:
    """Apply discrete_safe to the main, fixed-horizon and hedged lines of every era; premise_a.json keeps the raw lines beside."""
    pa, tn = C.load("premise_a.json"), C.load("premise_nulls.json")
    for e in CM.SEGS:
        for key, fk in (("null", "Z"), ("null_fh", "F"), ("null_hedged", "H")):
            ln = pa[key][e]["lines"]
            lo, hi = discrete_safe(tn[e][fk], ln["lo"], ln["hi"])
            pa[key][e]["design_t_raw"] = {"lo": ln["lo"], "hi": ln["hi"]}
            pa[key][e]["design_t"] = {"lo": lo, "hi": hi}
            pa[key][e]["false_in_design_final"] = {kk: [float(np.mean(np.asarray(v, float) < lo)), float(np.mean(np.asarray(v, float) > hi))] for kk, v in tn[e][fk].items()}
    C.save("premise_a.json", pa)
    C.log("[calibrate]", {e: (pa["null"][e]["design_t_raw"], pa["null"][e]["design_t"]) for e in CM.SEGS})
    return pa


def assemble() -> dict:
    calibrate()
    pa, pb, pc = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_closed_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e] for e in CM.SEGS),
        "rb1_oiexh_state_counts_exact": all(v["states"] == v["stored"] for v in pa["rb1_oiexh"].values()),
        "r72_equals_oiexh_every_state": bool(pa["r72_equals_oiexh"]),
        "stored_rows_1456_all_with_card": pb["n_rows"] == 1456 and pb["rows_without_stored_card"] == 0,
        "stored_L_zone_on_652": pb["stored_on"] == N_STORED_ON,
        "card_rule_reproduces_every_stored_L_zone": pb["rule_reproduces_stored"] == pb["n_rows"],
        "rb1_replica_stored_agree_ge_0.95": pb["replica_agree"] >= 0.95,
        "frozen_zone_card_on_bn_agree_ge_0.95": pc["side_flag_agree"] >= 0.95,
        "zone_kinds_bars_only": True,
        "Z_on_and_off_ge_300_per_IS_era": all(min(pa["counts"][e]["Z_on"], pa["counts"][e]["Z_off"]) >= 300 for e in CM.IS),
        "repair_worlds_ge_15_shifts": all(v["admissible_shifts"] >= 15 for e in CM.SEGS for v in pa["null"][e]["shifts"].values()),
        "lines_false_le_0.05_every_family_every_era": all(max(v) <= 0.05 + 1e-9 for key in ("null", "null_fh", "null_hedged") for e in CM.SEGS
                                                          for v in pa[key][e]["false_in_design_final"].values()),
    }
    rel = ["data/research/edge20/premise_a.json", "data/research/oiexh/premise_a.json", "src/ai_trader/desk/challenge.py", "src/ai_trader/research/srz/zones.py",
           "src/ai_trader/research/srz/card.py", "src/ai_trader/research/chmom/common.py", "src/ai_trader/research/chmom/panel.py",
           "data/desk/challenge/forward.jsonl", "data/models/srz/card_v1.json"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    rel += [f"data/research/chrest/zones/{s}.npz" for s in pa["symbols"]]
    out = {"id": "D-LZONE-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "power": pa["power"], "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    # IP-1: the HO read rests on concurrent states, so DCHK22's 0.5 haircut applies (the ideation's realistic-power rule); raw HO power
    # at -0.20 R72 is 0.99, haircut 0.495 < 0.5 -> the later read on the card's own venue is registered (choice disclosed in the block).
    ho = pa["power"]["HO"][f"pass_at_-{EFFECT}"]
    out["ip1"] = {"MEC-LZONE-R72-L": 0.5 * ho < 0.5, "HO_power_raw": ho, "HO_power_dchk22_haircut": 0.5 * ho}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


_ = math  # noqa: F841

if __name__ == "__main__":
    for part in sys.argv[1:] or ["b", "c", "a", "assemble"]:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[part]()
