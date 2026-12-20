"""SHMM H-SHMM-4: pump gate (filtered 3-state Markov-switching Student-t with OI / funding drivers, and a CUSUM) on
15m bars of DCX tier 4-6 perps; event lead times, false-alarm ARL, and squeeze-loss removal for a short ladder replayed in
the bar engine (crates/at-shmm). Operational reading: the dated SHMM clarification block in research/hypotheses.yaml.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_gate build    -> data/research/shmm/gate/*.npz
    ... fit       (EM on 120 seeded IS tokens, IS bars only)                    -> data/research/shmm/gate/ms_params.json
    ... signals   (filtered pi_P, CUSUM, gate bits, events)                     -> data/research/shmm/gate/{gate_*.bin, events.parquet}
    ... ladder    (bar engine: short ladder ungated / CUSUM / MS)               -> data/research/shmm/runs/h4_ladder.*
    ... eval                                                                     -> data/research/shmm/eval/h4.json
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import special

from ai_trader.research import shmm_data as D
from ai_trader.research import shmm_engine as E
from ai_trader.research import shmm_stats as St

G = D.OUT / "gate"
GRID0 = int(datetime(2024, 12, 1, tzinfo=UTC).timestamp() * 1000)      # common 15m grid start
NGRID = (D.HI_MS - GRID0) // D.M15
IS_END = (D.CUT_MS - GRID0) // D.M15
IS_BEG = (int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000) - GRID0) // D.M15
NU = 4.0
COOL = 16          # 4 h cool-off in 15m bars
SEGS = ("llm_in_sample", "clean_holdout")


# ------------------------------------------------------------------ per-symbol 15m features on the common grid


def build() -> None:
    G.mkdir(parents=True, exist_ok=True)
    syms = D.symbols()
    codes, tsyms, _ = D.tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    mm = np.lib.format.open_memmap
    Z = mm(G / "Z.npy", mode="w+", dtype=np.float32, shape=(len(syms), NGRID))
    OIZ = mm(G / "OIZ.npy", mode="w+", dtype=np.float32, shape=(len(syms), NGRID))
    FZ = mm(G / "FZ.npy", mode="w+", dtype=np.float32, shape=(len(syms), NGRID))
    TR = mm(G / "TR.npy", mode="w+", dtype=np.int8, shape=(len(syms), NGRID))
    for a_ in (Z, OIZ, FZ):
        a_[:] = np.nan
    TR[:] = 0
    for k, s in enumerate(syms):
        d = D.load_k15(s)
        if d is None or d.height < 1000:
            continue
        g = D.grid15(d)
        a = (int(g["ts"][0]) - GRID0) // D.M15
        n = min(len(g["ts"]), NGRID - a)
        lc = np.log(g["c"][:n])
        r = np.diff(lc, prepend=np.nan)
        sd = pl.Series(r).shift(1).rolling_std(window_size=672, min_samples=300).to_numpy()
        z = r / sd
        Z[k, a:a + n] = z
        close_ms = g["ts"][:n] + D.M15
        oi = D.load_oi(s)
        if oi is not None and oi.height > 60:
            ots, ov = oi["ts"].to_numpy(), oi["oi"].to_numpy()
            dl = np.full(len(ots), np.nan)
            cons = np.diff(ots) == D.H4
            dl[1:][cons] = np.diff(np.log(ov))[cons]
            sdo = pl.Series(dl).shift(1).rolling_std(window_size=180, min_samples=60).to_numpy()
            oz = dl / sdo
            j = np.searchsorted(ots + D.H4, close_ms, side="right") - 1       # bucket known at ts + 4 h
            ok = j >= 0
            v = np.full(n, np.nan)
            v[ok] = oz[j[ok]]
            OIZ[k, a:a + n] = v
        fu = D.load_funding(s)
        if fu is not None and fu.height > 30:
            fts, fr = fu["ts"].to_numpy(), fu["rate"].to_numpy()
            sdf = pl.Series(fr).shift(1).rolling_std(window_size=270, min_samples=30).to_numpy()
            fz = fr / np.where(sdf > 0, sdf, np.nan)
            j = np.searchsorted(fts, close_ms, side="right") - 1
            ok = j >= 0
            v = np.full(n, np.nan)
            v[ok] = fz[j[ok]]
            FZ[k, a:a + n] = v
        day = (close_ms - 1 - D.DAY0_MS) // D.DAY
        i = tix[s]
        TR[k, a:a + n] = np.where((day >= 0) & (day < codes.shape[1]), codes[i, np.clip(day, 0, codes.shape[1] - 1)], 0)
        if k % 100 == 0:
            print("gate build", k, s, flush=True)
    for a_ in (Z, OIZ, FZ, TR):
        a_.flush()
    (G / "syms.json").write_text(json.dumps(syms), encoding="utf-8")


def _feat() -> dict:
    return {k: np.load(G / f"{k}.npy", mmap_mode="r") for k in ("Z", "OIZ", "FZ", "TR")} | {
        "syms": json.loads((G / "syms.json").read_text(encoding="utf-8"))}


def _prices(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """ln close / ln high on the common grid (NaN outside the symbol's life)."""
    lc = np.full(NGRID, np.nan)
    lh = np.full(NGRID, np.nan)
    d = D.load_k15(sym)
    if d is None:
        return lc, lh
    g = D.grid15(d)
    a = (int(g["ts"][0]) - GRID0) // D.M15
    n = min(len(g["ts"]), NGRID - a)
    lc[a:a + n] = np.log(g["c"][:n])
    lh[a:a + n] = np.log(g["h"][:n])
    return lc, lh


# ------------------------------------------------------------------ Markov switching (3 states, Student-t + Gaussian drivers)


def _emis(z: np.ndarray, x1: np.ndarray, x2: np.ndarray, p: dict) -> np.ndarray:
    """Emission densities (N, T, 3); missing z -> 1 (no information), missing driver -> factor 1."""
    mu, sc = np.array(p["mu"]), np.array(p["sc"])
    m1, m2, v1, v2 = np.array(p["m1"]), np.array(p["m2"]), p["v1"], p["v2"]
    c = special.gammaln((NU + 1) / 2) - special.gammaln(NU / 2) - 0.5 * math.log(NU * math.pi)
    out = np.ones(z.shape + (3,), dtype=np.float32 if z.dtype == np.float32 else np.float64)
    for s in range(3):
        u = (z - mu[s]) / sc[s]
        dz = np.exp(c - math.log(sc[s]) - (NU + 1) / 2 * np.log1p(u * u / NU))
        d1 = np.exp(-0.5 * (x1 - m1[s]) ** 2 / v1) / math.sqrt(2 * math.pi * v1)
        d2 = np.exp(-0.5 * (x2 - m2[s]) ** 2 / v2) / math.sqrt(2 * math.pi * v2)
        e = np.where(np.isfinite(z), dz, 1.0) * np.where(np.isfinite(x1), d1, 1.0) * np.where(np.isfinite(x2), d2, 1.0)
        out[..., s] = e
    return np.maximum(out, 1e-30 if out.dtype == np.float32 else 1e-300)


def _forward(B: np.ndarray, P: np.ndarray, pi0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N, T, K = B.shape
    al = np.empty((N, T, K))
    ll = np.zeros(N)
    a = pi0[None, :] * B[:, 0]
    c = a.sum(1)
    al[:, 0] = a / c[:, None]
    ll += np.log(c)
    for t in range(1, T):
        a = (al[:, t - 1] @ P) * B[:, t]
        c = a.sum(1)
        al[:, t] = a / c[:, None]
        ll += np.log(c)
    return al, ll


def _backward(B: np.ndarray, P: np.ndarray) -> np.ndarray:
    N, T, K = B.shape
    be = np.empty((N, T, K))
    be[:, -1] = 1.0
    for t in range(T - 2, -1, -1):
        b = (B[:, t + 1] * be[:, t + 1]) @ P.T
        be[:, t] = b / b.sum(1, keepdims=True)
    return be


def fit(n_tok: int = 120, iters: int = 40) -> dict:
    f = _feat()
    Z, OIZ, FZ, TR = f["Z"], f["OIZ"], f["FZ"], f["TR"]
    # eligible IS tokens: tier 4-6 on >= 60 days of IS
    elig = np.flatnonzero((np.isin(TR[:, IS_BEG:IS_END], [4, 5, 6]).sum(1) >= 60 * 96))
    rng = np.random.default_rng(D.SEED)
    pick = np.sort(rng.choice(elig, min(n_tok, len(elig)), replace=False))
    sl = slice(IS_BEG, IS_END)
    z = np.clip(np.asarray(Z[pick, sl], dtype=np.float32), -30, 30)
    x1 = np.clip(np.asarray(OIZ[pick, sl], dtype=np.float32), -10, 10)
    x2 = np.clip(np.asarray(FZ[pick, sl], dtype=np.float32), -10, 10)
    p = {"mu": [-0.6, 0.0, 0.6], "sc": [1.6, 0.7, 1.6], "m1": [-0.5, 0.0, 0.3], "m2": [0.0, 0.0, 0.3], "v1": 1.0, "v2": 1.0}
    P = np.array([[0.97, 0.02, 0.01], [0.01, 0.98, 0.01], [0.01, 0.02, 0.97]])
    pi0 = np.array([0.1, 0.8, 0.1])
    hist = []
    N, T = z.shape
    okz, o1, o2 = np.isfinite(z), np.isfinite(x1), np.isfinite(x2)
    zz, a1, a2 = np.where(okz, z, 0).astype(np.float32), np.where(o1, x1, 0).astype(np.float32), np.where(o2, x2, 0).astype(np.float32)
    for it in range(iters):
        B = _emis(z, x1, x2, p)                                   # float32 (N, T, 3)
        al = np.empty((N, T, 3), dtype=np.float32)
        ll = np.zeros(N)
        a = pi0[None, :] * B[:, 0]
        c = a.sum(1)
        al[:, 0] = a / c[:, None]
        ll += np.log(c)
        for t in range(1, T):
            a = (al[:, t - 1].astype(np.float64) @ P) * B[:, t]
            c = a.sum(1)
            al[:, t] = a / c[:, None]
            ll += np.log(c)
        # backward pass with on-the-fly gamma (stored in al) and xi accumulation
        xi = np.zeros((3, 3))
        be = np.ones((N, 3))
        for t in range(T - 1, -1, -1):
            if t < T - 1:
                bnext = B[:, t + 1] * be
                m = al[:, t].astype(np.float64)[:, :, None] * P[None] * bnext[:, None, :]
                m /= m.sum((1, 2), keepdims=True)
                xi += m.sum(0)
                b = bnext @ P.T
                be = b / b.sum(1, keepdims=True)
            gt = al[:, t] * be
            al[:, t] = gt / gt.sum(1, keepdims=True)
        ga = al
        del B
        P = xi / xi.sum(1, keepdims=True)
        pi0 = ga[:, 0].astype(np.float64).mean(0)
        mu, sc, m1, m2 = [], [], [], []
        for k in range(3):
            g = ga[..., k] * okz
            u = (zz - p["mu"][k]) / p["sc"][k]
            w = (NU + 1) / (NU + u * u)
            gw = g * w
            m_ = float((gw * zz).sum(dtype=np.float64) / gw.sum(dtype=np.float64))
            s2 = float((gw * (zz - m_) ** 2).sum(dtype=np.float64) / g.sum(dtype=np.float64))
            mu.append(m_)
            sc.append(math.sqrt(s2))
            g1, g2 = ga[..., k] * o1, ga[..., k] * o2
            m1.append(float((g1 * a1).sum(dtype=np.float64) / g1.sum(dtype=np.float64)))
            m2.append(float((g2 * a2).sum(dtype=np.float64) / g2.sum(dtype=np.float64)))
        v1 = float(sum((ga[..., k] * o1 * (a1 - m1[k]) ** 2).sum(dtype=np.float64) for k in range(3)) / o1.sum())
        v2 = float(sum((ga[..., k] * o2 * (a2 - m2[k]) ** 2).sum(dtype=np.float64) for k in range(3)) / o2.sum())
        del ga, al
        p = {"mu": mu, "sc": sc, "m1": m1, "m2": m2, "v1": v1, "v2": v2}
        hist.append(float(ll.sum()))
        print("EM", it, round(hist[-1], 1), [round(v, 3) for v in mu], [round(v, 3) for v in sc], [round(v, 3) for v in np.diag(P)], flush=True)
        if it > 5 and abs(hist[-1] - hist[-2]) < 1e-6 * abs(hist[-1]):
            break
    pump = int(np.argmax(p["mu"]))
    res = {"params": p, "P": P.tolist(), "pi0": pi0.tolist(), "pump_state": pump, "loglik": hist, "tokens": [f["syms"][i] for i in pick],
           "n_bars": int(okz.sum())}
    (G / "ms_params.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------ signals, gates, events


def _hyst(pi: np.ndarray, hi: float, lo: float) -> np.ndarray:
    on = np.zeros(len(pi), dtype=bool)
    st = False
    for t in range(len(pi)):
        v = pi[t]
        if not np.isfinite(v):
            on[t] = st
            continue
        if not st and v > hi:
            st = True
        elif st and v < lo:
            st = False
        on[t] = st
    return on


def _cusum(z: np.ndarray, k: float = 0.5, h: float = 5.0) -> np.ndarray:
    on = np.zeros(len(z), dtype=bool)
    S, st = 0.0, False
    for t in range(len(z)):
        v = z[t]
        if np.isfinite(v):
            S = max(0.0, S + min(v, 30.0) - k)
        if not st and S > h:
            st = True
        elif st and S == 0.0:
            st = False
        on[t] = st
    return on


def _cool(on: np.ndarray, n: int = COOL) -> np.ndarray:
    out = on.copy()
    off_idx = np.flatnonzero(on[:-1] & ~on[1:]) + 1
    for i in off_idx:
        out[i:i + n] = True
    return out


def signals() -> dict:
    f = _feat()
    Z, OIZ, FZ, TR, syms = f["Z"], f["OIZ"], f["FZ"], f["TR"], f["syms"]
    prm = json.loads((G / "ms_params.json").read_text(encoding="utf-8"))
    p, P, pi0, ps = prm["params"], np.array(prm["P"]), np.array(prm["pi0"]), prm["pump_state"]
    N = len(syms)
    ev_rows = []
    gates = {}
    raw = {"cusum": np.zeros((N, NGRID), dtype=bool), "ms": np.zeros((N, NGRID), dtype=bool)}
    for c0 in range(0, N, 60):
        sl = slice(c0, min(N, c0 + 60))
        B = _emis(np.clip(np.asarray(Z[sl], dtype=float), -30, 30), np.clip(np.asarray(OIZ[sl], dtype=float), -10, 10),
                  np.clip(np.asarray(FZ[sl], dtype=float), -10, 10), p)
        al, _ = _forward(B, P, pi0)
        piP = al[..., ps]
        for kk, k in enumerate(range(sl.start, sl.stop)):
            ok = np.isfinite(np.asarray(Z[k], dtype=float)) | (np.asarray(TR[k]) > 0)
            if ok.sum() < 1000:
                continue
            msr = _hyst(np.where(ok, piP[kk], np.nan), 0.7, 0.3) & ok
            cur = _cusum(np.asarray(Z[k], dtype=float)) & ok
            raw["ms"][k], raw["cusum"][k] = msr, cur
            bits = (_cool(cur).astype(np.uint8) * 1) | (_cool(msr).astype(np.uint8) * 2)
            bits[~ok] = 0
            path = G / f"gate_{syms[k]}.bin"
            path.write_bytes(bits.tobytes())
            gates[syms[k]] = (GRID0, path)
        del B, al
        print("signals", c0, flush=True)
    # events: 16-bar log return >= 3 x sd of non-overlapping 4h returns (trailing 30 d, lagged, >= 20 d), tier 4-6
    for k in range(N):
        tr = np.asarray(TR[k])
        if not np.isin(tr, [4, 5, 6]).any():
            continue
        lc, lh = _prices(syms[k])
        if np.isfinite(lc).sum() < 3000:
            continue
        r16 = lc - np.roll(lc, 16)
        r16[:16] = np.nan
        bnd = np.arange(31, NGRID, 16)           # last bar of each UTC 4h block (its close ends the block)
        r4 = lc[bnd] - lc[bnd - 16]
        sd4 = pl.Series(r4).shift(1).rolling_std(window_size=180, min_samples=120).to_numpy()
        jb = np.searchsorted(bnd, np.arange(NGRID), side="right") - 1
        sd_at = np.where(jb >= 0, sd4[np.maximum(jb, 0)], np.nan)
        cand = np.flatnonzero((r16 >= 3 * sd_at) & np.isin(tr, [4, 5, 6]) & np.isfinite(sd_at))
        last = -10 ** 9
        for t in cand:
            if t - last < 96 or t + 96 >= NGRID:
                continue
            last = t
            w = lh[t:t + 97]
            if not np.isfinite(w).any():
                continue
            pk = t + int(np.nanargmax(w))
            row = {"symbol": syms[k], "onset": int(t), "peak": int(pk), "r16": float(r16[t]), "sd4": float(sd_at[t]),
                   "up_to_peak": float(lh[pk] - lc[t - 16]) if t >= 16 else np.nan}
            for det in ("cusum", "ms"):
                g = raw[det][k]
                a = max(0, t - 16)
                hit = np.flatnonzero(g[a:pk + 1])
                row[f"lead_{det}"] = float((pk - (a + hit[0])) * 0.25) if len(hit) else -1.0
                row[f"hit_{det}"] = bool(len(hit))
            ev_rows.append(row)
    ev = pl.DataFrame(ev_rows)
    ev = ev.with_columns(onset_ms=GRID0 + (pl.col("onset") + 1) * D.M15, peak_ms=GRID0 + (pl.col("peak") + 1) * D.M15)
    ev = ev.with_columns(day=((pl.col("onset_ms") - 1 - D.DAY0_MS) // D.DAY))
    ev = ev.with_columns(seg=pl.when(pl.col("day") >= D.CUT_DAY).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample")),
                         week=(pl.col("day") - 1) // 7).filter(pl.col("day") >= D.IS_START_DAY).with_row_index("eid")
    ev.write_parquet(G / "events.parquet")
    # ARL: tier 4-6 time outside [onset - 4h, peak + 24h] windows / detector episodes starting there
    arl = {}
    win = np.zeros((N, NGRID), dtype=bool)
    sidx = {s: i for i, s in enumerate(syms)}
    for s, o, pk in ev.select("symbol", "onset", "peak").iter_rows():
        win[sidx[s], max(0, o - 16):min(NGRID, pk + 97)] = True
    t_day = (GRID0 + (np.arange(NGRID) + 1) * D.M15 - 1 - D.DAY0_MS) // D.DAY
    for det in ("cusum", "ms"):
        arl[det] = {}
        for seg in SEGS:
            seg_m = (t_day >= D.CUT_DAY) if seg == "clean_holdout" else ((t_day < D.CUT_DAY) & (t_day >= D.IS_START_DAY))
            tot_bars, tot_ep, per = 0, 0, []
            for k in range(N):
                base = np.isin(TR[k], [4, 5, 6]) & ~win[k] & seg_m
                g = raw[det][k]
                starts = np.zeros(NGRID, dtype=bool)
                starts[1:] = g[1:] & ~g[:-1]
                nb, ne = int(base.sum()), int((starts & base).sum())
                tot_bars += nb
                tot_ep += ne
                if nb > 96 * 14:
                    per.append(nb / 96 / max(ne, 0.5))
            arl[det][seg] = {"days_per_false_alarm": tot_bars / 96 / max(tot_ep, 1), "episodes": tot_ep, "symbol_days": tot_bars / 96,
                             "per_symbol_median": float(np.median(per)) if per else np.nan,
                             "share_on": float(np.mean([raw[det][k][np.isin(TR[k], [4, 5, 6]) & seg_m].mean() for k in range(N)
                                                        if (np.isin(TR[k], [4, 5, 6]) & seg_m).sum() > 0]))}
    (G / "arl.json").write_text(json.dumps(arl, indent=1), encoding="utf-8")
    import pickle

    (G / "gates.pkl").write_bytes(pickle.dumps({s: (int(t0), str(pth)) for s, (t0, pth) in gates.items()}))
    print(ev.group_by("seg").len(), arl)
    return arl


def ladder() -> dict:
    import pickle

    from pathlib import Path

    gates = {s: (t0, Path(pth)) for s, (t0, pth) in pickle.loads((G / "gates.pkl").read_bytes()).items()}
    ev = pl.read_parquet(G / "events.parquet")
    wins: dict[str, list] = {}
    for eid, s, o, pk in ev.select("eid", "symbol", "onset_ms", "peak_ms").iter_rows():
        wins.setdefault(s, []).append([int(o - 4 * 3_600_000), int(pk + 24 * 3_600_000), int(eid)])
    syms = E.symbols_block(gates=gates, windows=wins)
    base = dict(mode="grid", k=1.0, g=1.0, J=3, w_mu=0.0, q_long=0.0, q_short=3.0, omega=0.25, k_stop=2.0, drift_centre=True)
    cfgs = [E.cfg(0, **base, gate_bits=0), E.cfg(1, **base, gate_bits=1), E.cfg(2, **base, gate_bits=2)]
    return E.run("h4_ladder", cfgs, D.IS_START_DAY, E.LAST_FULL_DAY, symbols=syms, n_events=ev.height)


def eval_() -> dict:
    ev = pl.read_parquet(G / "events.parquet")
    arl = json.loads((G / "arl.json").read_text(encoding="utf-8"))
    L = E.load("h4_ladder")
    evn = L["events"]                 # (3, n_events)
    daily = L["daily"]
    day = np.arange(daily.shape[1])
    res = {"events": {}, "arl": arl}
    for seg in SEGS:
        g = ev.filter(pl.col("seg") == seg)
        res["events"][seg] = {"n": g.height, "symbols": g["symbol"].n_unique(), "median_up_to_peak": float(g["up_to_peak"].median()),
                              "median_hours_onset_to_peak": float(((g["peak"] - g["onset"]) * 0.25).median())}
        eid = g["eid"].to_numpy()
        seg_days = (day >= D.CUT_DAY) if seg == "clean_holdout" else ((day < D.CUT_DAY) & (day >= D.IS_START_DAY))
        ung_loss = float(np.minimum(evn[0, eid], 0).sum())
        np_ung = float(daily[0, seg_days, E.COLS.index("net_out")].sum())
        for ci, det in ((1, "cusum"), (2, "ms")):
            lead = g[f"lead_{det}"].to_numpy()
            med = float(np.median(lead))
            bs = St.cluster_boot(lead, g["week"].to_numpy(), np.median, reps=2000, seed=D.SEED)
            p1 = float((bs <= 0).mean())
            gl = float(np.minimum(evn[ci, eid], 0).sum())
            np_g = float(daily[ci, seg_days, E.COLS.index("net_out")].sum())
            res[f"{det}_{seg}"] = {"median_lead_h": med, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_lead_le0": p1,
                                   "hit_rate": float(g[f"hit_{det}"].mean()), "share_lead_gt0": float((lead > 0).mean()),
                                   "arl_days": arl[det][seg]["days_per_false_alarm"], "arl_per_symbol_median": arl[det][seg]["per_symbol_median"],
                                   "squeeze_loss_ungated": ung_loss, "squeeze_loss_gated": gl,
                                   "removed": 1 - gl / ung_loss if ung_loss < 0 else np.nan,
                                   "nonpump_ungated": np_ung, "nonpump_gated": np_g,
                                   "nonpump_cost": (np_ung - np_g) / abs(np_ung) if np_ung != 0 else np.nan,
                                   "event_net_ungated": float(evn[0, eid].sum()), "event_net_gated": float(evn[ci, eid].sum())}
    hp = St.holm([res[f"{d}_llm_in_sample"]["p_lead_le0"] for d in ("cusum", "ms")])
    for d, h in zip(("cusum", "ms"), hp):
        res[f"{d}_llm_in_sample"]["holm_p"] = h

    def crit_is(d: str) -> dict:
        r = res[f"{d}_llm_in_sample"]
        return {"lead": r["holm_p"] < 0.05 and r["median_lead_h"] > 0, "arl": r["arl_days"] >= 7.0,
                "removal": (r["removed"] > 0.5) and (r["nonpump_cost"] < 0.2)}

    def crit_ho(d: str) -> dict:
        r = res[f"{d}_clean_holdout"]
        return {"lead": r["p_lead_le0"] < 0.05 and r["median_lead_h"] > 0, "removal": r["removed"] > 0.5}

    res["criteria"] = {d: {"is": crit_is(d), "ho": crit_ho(d)} for d in ("cusum", "ms")}
    sup_is = [d for d in ("cusum", "ms") if all(res["criteria"][d]["is"].values())]
    con_is = all(res[f"{d}_llm_in_sample"]["median_lead_h"] <= 0 for d in ("cusum", "ms"))
    is_v = "supports" if sup_is else "contradicts" if con_is else "inconclusive"
    ho_sup = [d for d in sup_is if all(res["criteria"][d]["ho"].values())]
    con_ho = all(res[f"{d}_clean_holdout"]["median_lead_h"] <= 0 for d in ("cusum", "ms"))
    ho_v = "supports" if ho_sup else "contradicts" if con_ho else "inconclusive"
    res["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    res["params"] = json.loads((G / "ms_params.json").read_text(encoding="utf-8"))["params"]
    (D.OUT / "eval").mkdir(parents=True, exist_ok=True)
    (D.OUT / "eval" / "h4.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "fit", "signals", "ladder", "eval"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "fit":
        fit()
    elif a.cmd == "signals":
        signals()
    elif a.cmd == "ladder":
        ladder()
    else:
        print(json.dumps(eval_(), default=float)[:4000])


if __name__ == "__main__":
    main()
