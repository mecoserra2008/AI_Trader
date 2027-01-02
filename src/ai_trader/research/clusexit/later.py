"""CLUSEXIT later reads (IP-1; frozen at the premise commit): MEC-CLUS-POSTSTOP-BY-L and OVL-CLUSEXIT-BY-L on 2027 H1 entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusexit.later

BLOCKED at registration: the Bybit-only universe is not in the lake and no job refreshes data/research/casclong/by1h; the read needs
a user-approved refresh (Bybit USDT perp 1h klines for CAPTRUE's 595 coins through at least 2027-09-07; IDEATION-22 / IDEATION-23
data gap 3). Nothing is downloaded here. Before 2027-09-14 the read refuses.

Construction (the parents' registered statistics; nulls recomputed on the window by the premise's construction):
  stream    CAPTRUE's 595 coins walked by tstop.core.walk_symbol at stop_k(4.0) from 2026-09-01 to AS_OF 2027-09-07 (bybook.later's
            construction, with entry / stop prices kept); trades entered in [2027-01-04, 2027-06-28) are the OVL sample; MEC states
            are those with trigger close c in the same window (survivors of any entry date from the walk).
  clusters  bybook.later._rows_2027 (frozen): CLUSX's 'unlab' partition rebuilt at the 2027 month starts from trailing by1h data.
  MEC-L     as MEC-CLUS-POSTSTOP-BY (R72 from by1h paths, comparator from 400 persistent relabels); lines = widest over the six
            MEC families (500 worlds each) computed at the read; supports iff D < 0 and t < lo; contradicts iff t > hi.
  OVL-L     as OVL-CLUSEXIT-BY; trades open at AS_OF count their last close's mark; lines over the TSTOPBY proxies and the
            persistent / renamed / monthly placebo overlays (centred; 300 worlds each) computed at the read.
  DATA-FAILED (inconclusive) with < 100 coins with a bar opening on or after 2027-09-06, < 30 triggered states, < 30 affected
            trades or < 4 cluster origins.
"""

from __future__ import annotations

import numpy as np

from . import common as C

READ_FROM = C.ms(2027, 9, 14)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_FROM = C.ms(2026, 9, 1)
MIN_COINS, MIN_S, MIN_AFF, MIN_ORIGINS = 100, 30, 30, 4
N_W_MEC, N_W_OVL = 500, 300


def _stream() -> tuple[dict, int]:
    from datetime import UTC, datetime

    from ai_trader.agent.trend_sleeves import net_r, stop_k
    from ai_trader.research.captrue import common as CC
    from ai_trader.research.captrue import data as CD
    from ai_trader.research.tstop import core as K
    from ai_trader.research.tstop import data as TD

    old = (CC.AS_OF, CC.BY_END)
    CC.AS_OF, CC.BY_END = datetime.fromtimestamp(AS_OF_MS / 1000, UTC), AS_OF_MS
    rows, fresh = [], 0
    try:
        for s in TD.by_universe():
            try:
                st, inf, _ = CD.coin_stream(s)
            except Exception:  # noqa: BLE001 - counted as not fresh
                continue
            if inf.get("last_ms") is not None and inf["last_ms"] >= AS_OF_MS - C.DAY:
                fresh += 1
            if st is None:
                continue
            d = st["data"][s]
            tr, op = K.walk_symbol(s, d, stop_k(4.0), WALK_FROM, AS_OF_MS)
            rows += [{"symbol": t["symbol"], "side": int(t["side"]), "entry_ms": int(t["entry_ms"]), "exit_ms": int(t["exit_ms"]), "why": t["why"],
                      "net_r": float(t["net_r"]), "entry": float(t["entry"]), "stop": float(t["stop"]), "m2m": np.nan} for t in tr]
            if op is not None:
                last = float(np.asarray(d["path"]["c"], float)[-1])
                rows.append({"symbol": s, "side": int(op["side"]), "entry_ms": int(op["entry_ms"]), "exit_ms": C.INF, "why": "open", "net_r": np.nan,
                             "entry": float(op["entry"]), "stop": float(op["stop"]), "m2m": float(net_r(op["side"], op["entry"], op["stop"], last))})
            del st, d
    finally:
        CC.AS_OF, CC.BY_END = old
    S = {k: np.asarray([r[k] for r in rows]) for k in ("side", "entry_ms", "exit_ms", "net_r", "entry", "stop", "m2m")}
    S["symbol"] = np.asarray([r["symbol"] for r in rows], dtype=object)
    S["why"] = np.asarray([r["why"] for r in rows], dtype=object)
    S["exit_i"] = S.pop("exit_ms").astype(np.int64)
    S["R"] = S.pop("net_r").astype(float)
    return S, fresh


def read(now_ms: int | None = None) -> dict:
    from ai_trader.agent.trend_sleeves import _costs
    from ai_trader.research.bybook import later as BL
    from ai_trader.research.clusrisk import common as CR

    from .premise import mec_worlds

    if (now_ms if now_ms is not None else int(np.datetime64("now", "ms").astype(np.int64))) < READ_FROM:
        raise SystemExit("CLUSEXIT later reads refuse before 2027-09-14")
    S, fresh = _stream()
    rows = BL._rows_2027()
    if fresh < MIN_COINS or len(rows) < MIN_ORIGINS:
        return {"data_failed": True, "fresh": fresh, "origins": len(rows)}
    costs = _costs()
    syms = sorted(set(S["symbol"].tolist()))
    six = {s: i for i, s in enumerate(syms)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    Tc = CR.id_table(rows, syms, C.PART)
    entry_ms, exit_i, side = S["entry_ms"].astype(np.int64), S["exit_i"], S["side"].astype(np.int64)
    ent, stp = S["entry"].astype(float), S["stop"].astype(float)
    rng = np.random.default_rng(C.SEED + 2027)
    # MEC-L
    Ps = C.stop_pairs(S["symbol"], side, entry_ms, exit_i, S["why"], C.MIN_AGE_H, True)
    inv, so, sc = C.states_of(Ps)
    PC = C.pair_codes(Ps, entry_ms, sym_i, rows)
    el, same = C.same_el(Tc, PC)
    n = len(so)
    Sf, Ef = C.any_by(inv, same, n), C.any_by(inv, el, n)
    w = C.comparator_w(Tc, PC, inv, n, np.flatnonzero(el), rng, C.N_DEN)
    y = np.full(n, np.nan)
    bars = {}
    for j, s in enumerate(syms):
        b = C.read_bars(s)
        if b is None:
            continue
        keep = b["ts"] < AS_OF_MS
        b = {k: v[keep] for k, v in b.items()}
        bars[j] = b
        kk = np.flatnonzero(sym_i[so] == j)
        if len(kk):
            y[kk], _ = C.r72(b, side[so[kk]], ent[so[kk]], stp[so[kk]], sc[kk])
    used = (sc >= WIN[0]) & (sc < WIN[1]) & Ef & np.isfinite(y)
    ui = np.flatnonzero(used)
    out = {"fresh": fresh, "origins": len(rows), "data_failed": False}
    if int(Sf[ui].sum()) < MIN_S:
        out["MEC-CLUS-POSTSTOP-BY-L"] = {"data_failed": True, "n_S": int(Sf[ui].sum())}
    else:
        posmap = np.full(n, -1, np.int64)
        posmap[ui] = np.arange(len(ui))
        pk = np.flatnonzero(el & (posmap[inv] >= 0))
        d_abs = sc[ui] // C.DAY
        blk = (d_abs - WIN[0] // C.DAY) // C.BLOCK_D
        dz = {"y": y[ui], "S": Sf[ui].astype(float), "w": w[ui], "blk": blk, "day": d_abs - d_abs.min(), "nd": int(d_abs.max() - d_abs.min() + 1),
              "pst": posmap[inv[pk]], "sub": {k: v[pk] for k, v in PC.items()}, "n": len(ui)}
        TT = {f: mec_worlds(f, dz, Tc, rng, N_W_MEC)["t"] for f in C.MEC_FAMS}
        thr = C.lines(TT)
        D, se, _ = C.wdiff(dz["y"], dz["S"], dz["w"], C.onehot(blk))
        cell = C.mec_cell(float(D[0]), float(se[0]), thr, TT)
        cell["verdict"] = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
        out["MEC-CLUS-POSTSTOP-BY-L"] = cell
    # OVL-L
    Pv = C.stop_pairs(S["symbol"], side, entry_ms, exit_i, S["why"], 0, True)
    PCv = C.pair_codes(Pv, entry_ms, sym_i, rows)
    elv, samev = C.same_el(Tc, PCv)
    tm = np.flatnonzero((entry_ms >= WIN[0]) & (entry_ms < WIN[1]))
    R_sig = np.where(exit_i < C.INF, S["R"], S["m2m"]).astype(float)[tm]
    blk = (entry_ms[tm] // C.DAY - WIN[0] // C.DAY) // C.BLOCK_D

    def d_of(flag):
        trig = C.first_trigger(Pv["o"], Pv["c"], flag, len(entry_ms))[tm]
        hit = trig < C.INF
        px = np.full(len(tm), np.nan)
        for k in np.flatnonzero(hit):
            b = bars.get(int(sym_i[tm[k]]))
            if b is not None:
                px[k] = C.close_at(b, np.asarray([trig[k]]))[0]
        r = np.where(hit & np.isfinite(px), C.net_r_vec(side[tm], ent[tm], stp[tm], px, costs), R_sig)
        return r - R_sig, hit

    d, hit = d_of(samev)
    if int(hit.sum()) < MIN_AFF:
        out["OVL-CLUSEXIT-BY-L"] = {"data_failed": True, "n_affected": int(hit.sum())}
    else:
        TO = {}
        for fam in ("all+", "all-", "affected+", "affected-"):
            sub = np.ones(len(tm), bool) if fam.startswith("all") else hit
            TO[fam] = C.proxy_boot(R_sig, sub, blk, rng, C.N_WORLD_T, 1.0 if fam.endswith("+") else -1.0)[2]
        for fam in ("persistent", "rename", "monthly"):
            Dm = np.zeros((N_W_OVL, len(tm)))
            for i in range(N_W_OVL):
                _, s = C.same_el(C.relabel_table(Tc, rng, fam), PCv)
                Dm[i] = d_of(s & elv)[0]
            Dw, sew, _ = C.ovl_t_rows(Dm, blk)
            TO[fam] = np.where(sew > 0, (Dw - np.nanmean(Dw)) / sew, np.nan)
        thr = C.lines(TO)
        st = C.ovl_t(d, blk)
        cell = C.ovl_cell(st["D"], st["se"], thr, TO)
        cell.update({"n_affected": int(hit.sum()), "verdict": "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")})
        out["OVL-CLUSEXIT-BY-L"] = cell
    return out


def main() -> dict:
    r = read()
    C.save("later.json", r)
    C.log(r)
    return r


if __name__ == "__main__":
    main()
