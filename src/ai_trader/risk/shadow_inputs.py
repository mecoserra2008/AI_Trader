"""Risk inputs v1, SHADOW ONLY (tool version 'risk_inputs.v1'). Nothing here is read by crates/at-risk, config/risk.yaml,
`atx live` or any paper book: it logs what three confirmed research inputs WOULD change, next to the values in force.

Mappings (fixed in the diary, 2026-12-21 19:17 UTC, before any shadow value was computed):

1. Stop distance d (log, from entry; long stop = entry exp(-d), short = entry exp(+d)).
   primary 4h   d = K_M0 sigma_M0_4h   (RVX H-RVX-3 coverage k, M0 = frozen per-asset log-HAR, data/models/rvx/m0_4h.json)
   alongside    d = K_M2 sigma_M2_4h   (pooled ridge M2, m2_4h.json)
   sigma = sqrt(F), F = exp(m + s2 / 2) the 4h variance forecast for the window opening at the origin hour. Source order:
   (a) data/research/rvx/forward/forecasts.jsonl (known_ms <= as_of, newest origin, origin >= as_of - 2 h);
   (b) M0 recomputed from the local 5m RV store (risk.sigma_store, known_ts <= as_of, n5 = 12 hours only) + frozen fit;
   (c) none -> the EWMA stop below is primary. No downloads anywhere.
   reference    4h d = K_EWMA_4H sigma_ewma, 24h d = K_EWMA_24H sqrt(6) sigma_ewma  (H-RELX-12; sigma_ewma = sqrt EWMA(0.94)
                of 4h log returns on lake 4h bars closed by as_of)
                4h d = K_ATR_4H ATR14 / close, 24h d = K_ATR_24H ATR14 / close           (H-RELX-12, Wilder ATR14, 4h bars)
2. crowding_mult (H-RELX-16 / R3a-1): g = 1 - clip((LS_mkt - 1.0) / 1.5, 0, 1) on LONGS only (shorts / undefined -> 1).
   LS_mkt = mean over the TRX majors (never SPY) of the z of buy_ratio vs its trailing 540 4h observations incl. the
   current one (lake ls_ratio, bybit 4h, known_ts <= as_of); undefined with < 10 majors.
3. scale_mult in [0.5, 1]: min of m_nnx = clip(1 / rho, 0.5, 1) (NNX-Q 4h q95 - q05 over the desk-t B0 spread, see
   shadow_nnxq) and m_f4 = 1 - 0.5 clip((p_hi - 1/3) / (1/3), 0, 1) (HFFX F4 chain: P(next 4h bar in the top range
   tertile | current state)); 1.0 when neither is available.
4. size_mult = crowding_mult x scale_mult in [0, 1]. Fixed risk per trade is unchanged; the notional ratio at fixed risk
   (size_mult d_current / d_shadow) is information only.

    python -m ai_trader.risk.shadow_inputs log --session <id|latest> [--as-of ISO] [--no-nnx] [--no-positions]
      -> data/research/risk_shadow/<UTC date of the run>.jsonl (append) + data/research/risk_shadow/LATEST.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

VERSION = "risk_inputs.v1"
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "risk_shadow"
RVX_MODELS = ROOT / "data" / "models" / "rvx"
RVX_FWD = ROOT / "data" / "research" / "rvx" / "forward"

HOUR_MS, BAR4_MS, DAY_MS = 3_600_000, 14_400_000, 86_400_000
# stop k (see the module docstring for the sources)
K_M0 = 1.5466609156167677        # data/research/rvx/res/h3.json coverage HO M0 k (fit on all IS rows)
K_M2 = 1.5434589344277854        # same, challenger W = M2
K_EWMA_4H = 1.7104451141985366   # data/research/relx_r2a/res/H-RELX-12.json cell 4h HO k_sig
K_EWMA_24H = 1.8183993236442695  # cell 24h HO k_sig (sigma scaled by sqrt(6))
K_ATR_4H = 1.0560976288381922    # cell 4h HO k_atr
K_ATR_24H = 2.7549814209034142   # cell 24h HO k_atr
RVX_MAX_AGE_MS = 2 * HOUR_MS
# crowding (R3a-1 as registered)
LS_Z0, LS_WIDTH, LS_WIN, LS_MIN_MAJORS = 1.0, 1.5, 540, 10
LS_READ_DAYS = 110
# scale
SCALE_FLOOR = 0.5
F4_KAPPA = {"T1": 30.0, "T23": 100.0}  # data/research/hffx/p2/f4.json kappa_median, crypto_T1|4h / crypto_T23|4h
F4_TRAIN_DAYS = 730
F4_MIN_ROWS = 50
F4_MAX_GAP_MS = 3 * BAR4_MS
T1 = ("BTCUSDT", "ETHUSDT")
BAR_READ_DAYS = 120


def majors() -> list[str]:
    from ai_trader.research.trx_data import MAJORS

    return [s for s in MAJORS if "SPY" not in s.upper()]


# ====================================================================== pure functions


def norm_side(side) -> int:
    """+1 long, -1 short."""
    if isinstance(side, (int, float)) and side in (1, -1):
        return int(side)
    s = str(side).strip().lower()
    if s in ("long", "buy", "1", "+1"):
        return 1
    if s in ("short", "sell", "-1"):
        return -1
    raise ValueError(f"unknown side {side!r}")


def k_sigma_stop(k: float, sigma: float | None) -> float | None:
    """Log stop distance k x sigma (None if sigma is missing / non-positive)."""
    if sigma is None or not np.isfinite(sigma) or sigma <= 0:
        return None
    return float(k * sigma)


def stop_price(entry: float, d: float | None, side) -> float | None:
    """Stop price at log distance d from entry, on the losing side of the position."""
    if d is None or entry is None or not entry > 0:
        return None
    return float(entry * math.exp(-norm_side(side) * d))


def stop_log_dist(entry: float | None, stop: float | None, side) -> float | None:
    """Log distance of an existing stop on the losing side (None if missing or on the wrong side)."""
    if entry is None or stop is None or not (entry > 0 and stop > 0):
        return None
    d = norm_side(side) * math.log(entry / stop)
    return float(d) if d > 0 else None


def pct_of(d: float | None, side) -> float | None:
    """|stop - entry| / entry in % for a log distance d."""
    if d is None:
        return None
    return float(100 * abs(math.exp(-norm_side(side) * d) - 1))


def crowding_mult(ls_mkt: float | None, side, z0: float = LS_Z0, width: float = LS_WIDTH) -> float:
    """R3a-1 gate on longs: 1 - clip((LS_mkt - z0) / width, 0, 1); 1 for shorts or undefined LS_mkt. In [0, 1]."""
    if norm_side(side) < 0 or ls_mkt is None or not np.isfinite(ls_mkt):
        return 1.0
    return float(1.0 - min(1.0, max(0.0, (ls_mkt - z0) / width)))


def nnx_mult(rho: float | None, floor: float = SCALE_FLOOR) -> float | None:
    """clip(1 / rho, floor, 1): NNX-Q 4h dispersion over the desk-t dispersion."""
    if rho is None or not np.isfinite(rho) or rho <= 0:
        return None
    return float(min(1.0, max(floor, 1.0 / rho)))


def f4_mult(p_hi: float | None, floor: float = SCALE_FLOOR) -> float | None:
    """1 - (1 - floor) clip((p_hi - 1/3) / (1/3), 0, 1): the chain's P(next bar in the top range tertile)."""
    if p_hi is None or not np.isfinite(p_hi):
        return None
    return float(1.0 - (1.0 - floor) * min(1.0, max(0.0, (p_hi - 1 / 3) / (1 / 3))))


def scale_mult(*ms: float | None, floor: float = SCALE_FLOOR) -> float:
    """Most conservative available multiplier, floored; 1.0 when none is available. In [floor, 1]."""
    v = [m for m in ms if m is not None and np.isfinite(m)]
    if not v:
        return 1.0
    return float(min(1.0, max(floor, min(v))))


def ls_z_last(buy_ratio: np.ndarray, w: int = LS_WIN) -> float:
    """z of the last buy_ratio vs its trailing w observations incl. itself (R3a ls_z_series, last value)."""
    from ai_trader.research.relx_r3a_core import ls_z_series

    br = np.asarray(buy_ratio, dtype=float)
    if len(br) <= w:   # R3a: a major with <= LS_WIN observations contributes nothing
        return float("nan")
    return float(ls_z_series(br, w)[-1])


def ls_mkt_from(zs: Sequence[float], min_n: int = LS_MIN_MAJORS) -> float:
    z = np.asarray([x for x in zs if x is not None and np.isfinite(x)], dtype=float)
    return float(z.mean()) if len(z) >= min_n else float("nan")


def ewma_sigma_last(ts_ms: np.ndarray, close: np.ndarray, step_ms: int = BAR4_MS) -> float:
    from ai_trader.research.relx_r2a_data import ewma_sig, log_ret

    if len(close) < 32:
        return float("nan")
    s = ewma_sig(log_ret(np.asarray(ts_ms, dtype=np.int64), np.asarray(close, dtype=float), step_ms))
    return float(s[-1])


def atr14_last(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    from ai_trader.research.relx_r2a_oi import atr

    if len(close) < 16:
        return float("nan")
    return float(atr(np.asarray(high, float), np.asarray(low, float), np.asarray(close, float), 14)[-1])


# ---------------------------------------------------------------- F4 chain (pure)

NS = 15


def f4_edges(r: np.ndarray, rng: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return quintile edges and range tertile edges of one instrument's training rows (None with < F4_MIN_ROWS)."""
    ok = np.isfinite(r) & np.isfinite(rng)
    if ok.sum() < F4_MIN_ROWS:
        return None
    return np.quantile(r[ok], (0.2, 0.4, 0.6, 0.8)), np.quantile(rng[ok], (1 / 3, 2 / 3))


def f4_state(r: np.ndarray, rng: np.ndarray, edges) -> np.ndarray:
    """State = 3 x (number of return edges exceeded) + (number of range edges exceeded), as hffx_f4.add_states; -1 if NaN."""
    rq, vq = edges
    r, rng = np.asarray(r, float), np.asarray(rng, float)
    s = (r[:, None] > rq[None, :]).sum(1) * 3 + (rng[:, None] > vq[None, :]).sum(1)
    return np.where(np.isfinite(r) & np.isfinite(rng), s, -1)


def f4_probs(C: np.ndarray, n_next: np.ndarray, kappa: float) -> np.ndarray:
    """p(j | i) = (C_ij + kappa pi_j) / (C_i. + kappa), pi = (next-state counts + 0.5) / (n + 7.5)."""
    pi = (n_next + 0.5) / (n_next.sum() + 0.5 * NS)
    return (C + kappa * pi[None, :]) / (C.sum(1, keepdims=True) + kappa)


def f4_p_high(P: np.ndarray, s: int) -> float:
    """P(next state's range tertile = top | current state s)."""
    if s < 0:
        return float("nan")
    return float(P[s, [j for j in range(NS) if j % 3 == 2]].sum())


def bar_features(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ts_ms, log return close-to-close on consecutive bars, range (H - L) / O) of a sorted 4h bar frame."""
    ts = df["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    c = df["close"].to_numpy().astype(float)
    r = np.full(len(c), np.nan)
    if len(c) > 1:
        ok = (np.diff(ts) == BAR4_MS) & (c[1:] > 0) & (c[:-1] > 0)
        r[1:] = np.where(ok, np.log(np.where(ok, c[1:], 1.0) / np.where(ok, c[:-1], 1.0)), np.nan)
    rng = (df["high"].to_numpy().astype(float) - df["low"].to_numpy().astype(float)) / df["open"].to_numpy().astype(float)
    return ts, r, rng


def f4_counts(frames: Sequence[pl.DataFrame]) -> tuple[np.ndarray, np.ndarray, int]:
    """Pooled transition counts over instruments (edges per instrument on its own rows)."""
    C = np.zeros((NS, NS))
    for df in frames:
        ts, r, rng = bar_features(df)
        e = f4_edges(r, rng)
        if e is None:
            continue
        s = f4_state(r, rng, e)
        ok = (s[:-1] >= 0) & (s[1:] >= 0) & (np.diff(ts) <= F4_MAX_GAP_MS)
        np.add.at(C, (s[:-1][ok], s[1:][ok]), 1)
    return C, C.sum(0), int(C.sum())


# ====================================================================== point-in-time loaders


def _utc(t: datetime) -> datetime:
    return t.astimezone(UTC) if t.tzinfo else t.replace(tzinfo=UTC)


def _ms(t: datetime) -> int:
    return int(_utc(t).timestamp() * 1000)


@dataclass
class Context:
    """Per-run caches (one lake connection, shared market-wide inputs). Every loader filters on as_of."""

    lake: object = None
    with_nnx: bool = True
    _bars: dict = field(default_factory=dict)
    _ls: dict = field(default_factory=dict)
    _f4: dict = field(default_factory=dict)
    _nnx: dict = field(default_factory=dict)
    _rvx_rows: list | None = None
    _m0: dict | None = None

    def get_lake(self):
        if self.lake is None:
            from ai_trader.storage.lake import Lake

            self.lake = Lake()
        return self.lake

    # ---------------------------------------------------------------- bars
    def bars4h(self, symbol: str, as_of: datetime, days: int = BAR_READ_DAYS) -> pl.DataFrame:
        key = (symbol, _ms(as_of), days)
        if key not in self._bars:
            df = self.get_lake().bars(symbol, "4h", as_of, start=_utc(as_of) - timedelta(days=days))
            if df.height:
                df = (df.filter((pl.col("close_ts") <= pl.lit(_utc(as_of))) & (pl.col("known_ts") <= pl.lit(_utc(as_of))))
                      .filter((pl.col("close_ts") - pl.col("event_ts")) == timedelta(hours=4))
                      .sort("event_ts").unique("event_ts", keep="last", maintain_order=True))
                if df.height and df["known_ts"].max() > _utc(as_of):
                    raise AssertionError("bars after as_of")
            self._bars[key] = df
        return self._bars[key]

    # ---------------------------------------------------------------- crowding
    def ls_mkt(self, as_of: datetime) -> dict:
        key = _ms(as_of)
        if key in self._ls:
            return self._ls[key]
        mj = majors()
        df = self.get_lake().read_asof("ls_ratio", as_of, symbols=mj, start=_utc(as_of) - timedelta(days=LS_READ_DAYS),
                                       filters={"venue": "bybit", "period": "4h"})
        zs, last_known = {}, {}
        for s in mj:
            d = df.filter(pl.col("symbol") == s).sort("known_ts") if df.height else df
            if not d.height:
                zs[s] = float("nan")
                continue
            zs[s] = ls_z_last(d["buy_ratio"].cast(pl.Float64).to_numpy())
            last_known[s] = d["known_ts"].max()
        v = ls_mkt_from(list(zs.values()))
        newest = max(last_known.values()) if last_known else None
        out = {"ls_mkt": v if np.isfinite(v) else None, "n_majors": int(sum(np.isfinite(x) for x in zs.values())),
               "newest_known": newest.isoformat() if newest is not None else None,
               "age_h": round((_utc(as_of) - newest).total_seconds() / 3600, 2) if newest is not None else None,
               "z": {k: (round(x, 3) if np.isfinite(x) else None) for k, x in zs.items()}}
        self._ls[key] = out
        return out

    # ---------------------------------------------------------------- F4 chain
    def f4_matrix(self, cls: str, as_of: datetime) -> dict:
        day = _utc(as_of).replace(hour=0, minute=0, second=0, microsecond=0)
        key = (cls, day)
        if key in self._f4:
            return self._f4[key]
        pool = list(T1) if cls == "T1" else [s for s in majors() if s not in T1]
        frames = [self.bars4h(s, day, F4_TRAIN_DAYS) for s in pool]
        C, n_next, n = f4_counts([f for f in frames if f.height])
        P = f4_probs(C, n_next, F4_KAPPA[cls])
        self._f4[key] = {"P": P, "n": n, "fit_end": day.isoformat(), "pool": len(pool), "kappa": F4_KAPPA[cls]}
        return self._f4[key]

    def f4_p_high(self, symbol: str, as_of: datetime) -> dict:
        cls = "T1" if symbol in T1 else "T23"
        fit = self.f4_matrix(cls, as_of)
        df = self.bars4h(symbol, as_of, F4_TRAIN_DAYS)
        if df.height < F4_MIN_ROWS + 1:
            return {"p_hi": None, "why": f"{df.height} 4h bars"}
        ts, r, rng = bar_features(df)
        e = f4_edges(r, rng)
        if e is None:
            return {"p_hi": None, "why": "too few finite rows for edges"}
        s = int(f4_state(r[-1:], rng[-1:], e)[0])
        return {"p_hi": f4_p_high(fit["P"], s) if s >= 0 else None, "state": s, "class": cls, "bar": int(ts[-1]),
                "n_train": fit["n"], "fit_end": fit["fit_end"]}

    # ---------------------------------------------------------------- NNX-Q
    def nnx(self, as_of: datetime, symbol: str | None = None) -> dict:
        from ai_trader.research.nnx_data import universe
        from ai_trader.risk import shadow_nnxq

        if symbol is not None and symbol not in universe():
            return {"tokens": {}, "outside_universe": True}      # no build (about 5 min) for a token NNX-Q cannot score
        origin = shadow_nnxq.origin_of(as_of)
        if origin not in self._nnx:
            try:
                self._nnx[origin] = shadow_nnxq.rho_at(as_of, lake=self.get_lake())
            except Exception as e:  # noqa: BLE001 - a failed NNX-Q build never blocks the log
                self._nnx[origin] = {"error": repr(e)[:300], "tokens": {}}
        return self._nnx[origin]

    # ---------------------------------------------------------------- RVX sigma
    def rvx_sigma(self, symbol: str, as_of: datetime) -> dict:
        a = _ms(as_of)
        if self._rvx_rows is None:
            p = RVX_FWD / "forecasts.jsonl"
            self._rvx_rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []
        rows = [r for r in self._rvx_rows if r.get("sym") == symbol and r["known_ms"] <= a and a - RVX_MAX_AGE_MS <= r["origin"] <= a]
        out: dict = {}
        for nm in ("M0", "M2"):          # per model: the newest finite forecast in the window (a NaN origin falls back one hour)
            ok = [r for r in rows if _sq(r.get(f"F_{nm}")) is not None]
            if ok:
                r = max(ok, key=lambda x: x["origin"])
                out[nm.lower()], out[f"origin_{nm.lower()}"], out["models"] = _sq(r[f"F_{nm}"]), _iso_ms(r["origin"]), r.get("models")
        if "m0" in out:
            return {"m0": out["m0"], "m2": out.get("m2"), "origin": out["origin_m0"], "origin_m2": out.get("origin_m2"),
                    "source": "rvx_forward", "models": out["models"]}
        rec = self._m0_recompute(symbol, as_of)
        if rec.get("m2") is None and "m2" in out:
            rec["m2"], rec["origin_m2"] = out["m2"], out["origin_m2"]
        return rec

    def _m0_recompute(self, symbol: str, as_of: datetime) -> dict:
        from ai_trader.research import rvx_forward as RF
        from ai_trader.risk import sigma_store

        if self._m0 is None:
            self._m0 = json.loads((RVX_MODELS / "m0_4h.json").read_text(encoding="utf-8"))
        fit = self._m0["fits"].get(symbol)
        if fit is None:
            return {"m0": None, "m2": None, "source": None, "why": "no frozen M0 fit and no rvx_forward row"}
        st = sigma_store.load(symbol, as_of)
        if not st.height:
            return {"m0": None, "m2": None, "source": None, "why": "no rvx_forward row and no local 5m RV store"}
        origin = _ms(as_of) // HOUR_MS * HOUR_MS
        h0 = origin - RF.HIST_H * HOUR_MS
        ev = st["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        rv = st["rv"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        n5 = st["n5"].cast(pl.Float64).fill_null(0).to_numpy()
        arr = np.full(RF.HIST_H, np.nan)
        k = (ev - h0) // HOUR_MS
        ok = (k >= 0) & (k < RF.HIST_H) & (n5 >= 12)
        arr[k[ok]] = rv[ok]
        X = RF.features(origin, arr, np.full(RF.HIST_H, np.nan))
        x = X["M0"]
        if not np.isfinite(x).all():
            return {"m0": None, "m2": None, "source": None, "why": "incomplete 5m RV history for the M0 lags"}
        m = float(x @ np.array(fit["b"]))
        return {"m0": _sq(math.exp(m + fit["s2"] / 2)), "m2": None, "origin": _iso_ms(origin), "source": "m0_recompute_sigma_store",
                "why_m2": "no local Binance 1m data for this symbol (no downloads)"}


def _sq(f) -> float | None:
    return float(math.sqrt(f)) if f is not None and np.isfinite(f) and f > 0 else None


def _iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat()


def _r(x, n: int = 6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


# ====================================================================== compute


def compute(as_of: datetime, symbol: str, side, entry: float | None, current_stop: float | None, *, ctx: Context | None = None) -> dict:
    """Shadow risk inputs for one (symbol, side) at as_of. Pure in its inputs: every read is point in time on as_of.
    Returns {sigma_hat_m0, sigma_hat_m2, stop_k_sigma, stop_atr14, crowding_mult, scale_mult, notes, ...}."""
    if "SPY" in symbol.upper():
        raise ValueError("SPY / SPYUSDT is never touched")
    ctx = ctx or Context()
    as_of = _utc(as_of)
    sd = norm_side(side)
    notes: list[str] = []
    bars = ctx.bars4h(symbol, as_of)
    last_close = float(bars["close"][-1]) if bars.height else None
    if entry is None:
        entry = last_close
        notes.append("entry missing: last closed 4h close used")
    # ---- sigma
    rv = ctx.rvx_sigma(symbol, as_of)
    s0, s2 = rv.get("m0"), rv.get("m2")
    if s0 is None:
        notes.append(f"sigma_M0: {rv.get('why', 'unavailable')}")
    if s2 is None and s0 is not None:
        notes.append(f"sigma_M2: {rv.get('why_m2', 'unavailable')}")
    if s0 is not None and s2 is not None and max(s0, s2) / min(s0, s2) > 2:
        notes.append(f"M0 / M2 disagree by {max(s0, s2) / min(s0, s2):.2f}x (per-asset M0 extrapolation risk, RVX caveat)")
    if bars.height:
        ts = bars["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        sig_e = ewma_sigma_last(ts, bars["close"].to_numpy())
        atrp = atr14_last(bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy()) / last_close
        last_bar = _iso_ms(int(ts[-1]))
    else:
        sig_e, atrp, last_bar = float("nan"), float("nan"), None
        notes.append("no lake 4h bars")
    stops = {"4h_m0": k_sigma_stop(K_M0, s0), "4h_m2": k_sigma_stop(K_M2, s2),
             "4h_ewma": k_sigma_stop(K_EWMA_4H, sig_e), "24h_ewma": k_sigma_stop(K_EWMA_24H, sig_e * math.sqrt(6) if np.isfinite(sig_e) else None)}
    primary = "4h_m0" if stops["4h_m0"] is not None else "4h_ewma"
    atr_stops = {"4h": k_sigma_stop(K_ATR_4H, atrp), "24h": k_sigma_stop(K_ATR_24H, atrp)}
    sigma_ref = s0 if s0 is not None else (sig_e if np.isfinite(sig_e) else None)
    # ---- crowding
    ls = ctx.ls_mkt(as_of)
    cm = crowding_mult(ls["ls_mkt"], sd)
    if ls["ls_mkt"] is None:
        notes.append(f"LS_mkt undefined ({ls['n_majors']} majors) -> crowding 1")
    elif ls["age_h"] is not None and ls["age_h"] > 8:
        notes.append(f"ls_ratio newest row {ls['age_h']} h old")
    # ---- scale
    f4 = ctx.f4_p_high(symbol, as_of)
    m_f4 = f4_mult(f4.get("p_hi"))
    nn = ctx.nnx(as_of, symbol) if ctx.with_nnx else {"tokens": {}, "skipped": True}
    tok = nn.get("tokens", {}).get(symbol)
    m_nn = nnx_mult(tok.get("rho")) if tok else None
    if not ctx.with_nnx:
        notes.append("NNX-Q skipped (--no-nnx)")
    elif nn.get("error"):
        notes.append(f"NNX-Q failed: {nn['error'][:120]}")
    elif tok is None:
        notes.append("NNX-Q: symbol outside universe L or not present at the origin")
    sm = scale_mult(m_nn, m_f4)
    # ---- current vs shadow
    d_cur = stop_log_dist(entry, current_stop, sd)
    d_sh = stops[primary]
    size = cm * sm
    out = {
        "version": VERSION, "as_of": as_of.isoformat(), "symbol": symbol, "side": "long" if sd > 0 else "short",
        "entry": entry, "last_close": last_close, "last_4h_bar": last_bar,
        "sigma_hat_m0": _r(s0), "sigma_hat_m2": _r(s2), "sigma_source": rv.get("source"), "sigma_origin": rv.get("origin"),
        "sigma_ewma_4h": _r(sig_e), "atr14_pct": _r(100 * atrp if np.isfinite(atrp) else None, 4),
        "stop_k_sigma": {k: _r(v) for k, v in stops.items()} | {"primary": primary,
                                                                "k": {"4h_m0": K_M0, "4h_m2": K_M2, "4h_ewma": K_EWMA_4H, "24h_ewma": K_EWMA_24H}},
        "stop_atr14": {k: _r(v) for k, v in atr_stops.items()} | {"k": {"4h": K_ATR_4H, "24h": K_ATR_24H}},
        "shadow_stop_price": _r(stop_price(entry, d_sh, sd), 10),
        "crowding_mult": round(cm, 4), "ls_mkt": _r(ls["ls_mkt"], 4), "ls_n_majors": ls["n_majors"], "ls_age_h": ls["age_h"],
        "scale_mult": round(sm, 4), "m_nnx": _r(m_nn, 4), "nnx_rho": _r(tok.get("rho") if tok else None, 4),
        "nnx_model": nn.get("model"), "m_f4": _r(m_f4, 4), "f4": {k: v for k, v in f4.items() if k != "why"} | ({"why": f4["why"]} if "why" in f4 else {}),
        "size_mult": round(size, 4),
        "current": {"stop": current_stop, "d_log": _r(d_cur), "pct": _r(pct_of(d_cur, sd), 4),
                    "in_sigma_ref": _r(d_cur / sigma_ref if d_cur is not None and sigma_ref else None, 3)},
        "shadow": {"d_log": _r(d_sh), "pct": _r(pct_of(d_sh, sd), 4),
                   "in_sigma_ref": _r(d_sh / sigma_ref if d_sh is not None and sigma_ref else None, 3)},
        "change": {"stop_dist_ratio": _r(d_sh / d_cur if d_cur and d_sh else None, 4),
                   "size_mult": round(size, 4),
                   "notional_ratio_at_fixed_risk": _r(size * d_cur / d_sh if d_cur and d_sh else None, 4)},
        "sigma_ref": {"value": _r(sigma_ref), "spec": "M0 4h" if s0 is not None else "EWMA 4h"},
        "notes": notes,
    }
    assert 0.0 <= out["crowding_mult"] <= 1.0 and SCALE_FLOOR <= out["scale_mult"] <= 1.0 and out["size_mult"] <= 1.0
    return out


# ====================================================================== items (session candidates + paper positions)


def session_dir(sid: str) -> Path:
    base = ROOT / "data" / "sessions"
    if sid == "latest":
        ds = sorted(d for d in base.iterdir() if d.is_dir() and (d / "candidates.json").exists())
        return ds[-1]
    return base / sid


def session_items(sid: str) -> tuple[str, datetime, list[dict]]:
    d = session_dir(sid)
    meta = json.loads((d / "session.json").read_text(encoding="utf-8")) if (d / "session.json").exists() else {}
    as_of = datetime.fromisoformat(meta["as_of"].replace("Z", "+00:00")) if meta.get("as_of") else datetime.now(UTC)
    items = []
    for c in json.loads((d / "candidates.json").read_text(encoding="utf-8")):
        if "SPY" in str(c.get("symbol", "")).upper():
            continue
        items.append({"source": f"session:{d.name}", "item_id": c.get("id"), "symbol": c["symbol"], "side": c["side"],
                      "entry": c.get("entry"), "stop": c.get("stop"), "sleeve": c.get("sleeve"),
                      "extra": {"stop_sigma_desk": c.get("stop_sigma"), "sigma_per_bar_desk": c.get("sigma_per_bar"), "freq": c.get("freq"),
                                "flags": c.get("flags")}})
    return d.name, as_of, items


def paper_items() -> list[dict]:
    items = []
    p = ROOT / "data" / "research" / "dcx" / "paper" / "state.json"
    if p.exists():
        for x in json.loads(p.read_text(encoding="utf-8")).get("pos", []):
            side = "long" if x.get("stop", 0) < x.get("entry_px", 0) else "short"
            items.append({"source": "dcx_paper", "item_id": f"dcx-{x['symbol']}-{x.get('entry_ts')}", "symbol": x["symbol"], "side": side,
                          "entry": x.get("entry_px"), "stop": x.get("stop"), "sleeve": "dcx_paper",
                          "extra": {"sigma4h_book": x.get("sigma4h"), "target": x.get("target")}})
    p = ROOT / "data" / "research" / "altwk" / "forward" / "state.json"
    if p.exists():
        st = json.loads(p.read_text(encoding="utf-8"))
        book_side = {"S1": "long", "S2": "long", "F5": "short"}
        for book, pos in (st.get("open") or {}).items():
            for sym, v in (pos or {}).items():
                side = v.get("side", book_side.get(book, "long")) if isinstance(v, dict) else book_side.get(book, "long")
                items.append({"source": f"altwk:{book}", "item_id": f"altwk-{book}-{sym}-{v.get('fill_ms') if isinstance(v, dict) else ''}",
                              "symbol": sym, "side": side, "entry": (v or {}).get("entry_px") if isinstance(v, dict) else None,
                              "stop": None, "sleeve": f"altwk_{book}", "extra": {"exit": "time exit, no stop"}})
    base = ROOT / "data" / "exec" / "paper_book" / "paper"
    if base.exists():
        for run in sorted(d for d in base.iterdir() if d.is_dir() and d.name != "pipeline_test"):
            pp = run / "positions.json"
            if not pp.exists():
                continue
            for x in json.loads(pp.read_text(encoding="utf-8")).get("positions", []):
                items.append({"source": f"paper_book:{run.name}", "item_id": x.get("id"), "symbol": x["symbol"], "side": str(x.get("side", "long")),
                              "entry": x.get("entry_price"), "stop": x.get("stop"), "sleeve": x.get("strategy"), "extra": {"qty": x.get("qty")}})
    return [i for i in items if "SPY" not in i["symbol"].upper()]


def run_log(sid: str, *, as_of: datetime | None = None, with_nnx: bool = True, positions: bool = True, out_dir: Path = OUT) -> list[dict]:
    ctx = Context(with_nnx=with_nnx)
    run_ts = datetime.now(UTC)
    name, s_as_of, cand = session_items(sid)
    s_as_of = _utc(as_of) if as_of else s_as_of
    work = [(s_as_of, i) for i in cand]
    if positions:
        work += [(_utc(as_of) if as_of else run_ts, i) for i in paper_items()]
    rows = []
    for t, it in work:
        try:
            sh = compute(t, it["symbol"], it["side"], it["entry"], it["stop"], ctx=ctx)
        except Exception as e:  # noqa: BLE001 - one item never stops the log
            sh = {"error": repr(e)[:300]}
        rows.append({"version": VERSION, "run_ts": run_ts.isoformat(), "as_of": t.isoformat(), "session": name, **{k: it[k] for k in
                     ("source", "item_id", "symbol", "side", "entry", "stop", "sleeve")}, "book_extra": it["extra"], "shadow": sh})
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{run_ts:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    (out_dir / "LATEST.md").write_text(markdown(rows), encoding="utf-8")
    return rows


def _f(x, fmt: str = ".2f") -> str:
    return "-" if x is None else format(x, fmt)


def markdown(rows: list[dict]) -> str:
    """Short desk-readable summary (<= 40 lines). Shadow only."""
    if not rows:
        return "# Risk shadow (risk_inputs.v1)\n\nNo items.\n"
    r0 = next((r["shadow"] for r in rows if "error" not in r["shadow"]), {})
    L = [f"# Risk shadow ({VERSION}): SHADOW ONLY, nothing here changes a stop or a size", "",
         f"run {rows[0]['run_ts'][:16]}Z, session {rows[0]['session']}. LS_mkt {_f(r0.get('ls_mkt'))} "
         f"({r0.get('ls_n_majors', '-')} majors) -> long crowding mult {_f(crowding_mult(r0.get('ls_mkt'), 1), '.3f')}.", "",
         "| source | symbol | side | cur stop % | cur / sigma | shadow stop % | shadow / sigma | sigma spec | crowd | scale (nnx, f4) | size |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["shadow"]
        if "error" in s:
            L.append(f"| {r['source']} | {r['symbol']} | {r['side']} | error: {s['error'][:60]} |||||||||")
            continue
        L.append(f"| {r['source']} | {r['symbol']} | {s['side']} | {_f(s['current']['pct'])} | {_f(s['current']['in_sigma_ref'])} | "
                 f"{_f(s['shadow']['pct'])} | {_f(s['shadow']['in_sigma_ref'])} | {s['sigma_ref']['spec']} | {_f(s['crowding_mult'], '.3f')} | "
                 f"{_f(s['scale_mult'], '.3f')} ({_f(s['m_nnx'], '.2f')}, {_f(s['m_f4'], '.2f')}) | {_f(s['size_mult'], '.3f')} |")
    L += ["", "Shadow stop = 1.547 x sigma_M0(4h) (RVX; EWMA 1.71 x sigma fallback): a 90 % 4h-MAE stop, NOT the trend book's "
          "signal-flat exit. Multipliers only ever cut size (<= 1); side never changes. Promotion needs the user's approval."]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ai_trader.risk.shadow_inputs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("log", help="log shadow risk inputs for a session's candidates and the paper books' open positions")
    lg.add_argument("--session", default="latest")
    lg.add_argument("--as-of", default=None, help="override the as_of (ISO, UTC) for every item")
    lg.add_argument("--no-nnx", action="store_true")
    lg.add_argument("--no-positions", action="store_true")
    a = ap.parse_args(argv)
    as_of = datetime.fromisoformat(a.as_of.replace("Z", "+00:00")) if a.as_of else None
    rows = run_log(a.session, as_of=as_of, with_nnx=not a.no_nnx, positions=not a.no_positions)
    print(markdown(rows))


if __name__ == "__main__":
    main()
