"""FPT forward scorer (H-FPT-21): the frozen bar-only GLM-L (GLM-L/1h) against the frozen Student-t mixture, from
2026-12-07 00:00 UTC for 90 forward origin dates. Point in time, lake 1h bars only, idempotent; safe to call every hour.

    uv run python -m ai_trader.research.fpt.forward run [--as-of ISO]      # emit + resolve + status
    uv run python -m ai_trader.research.fpt.forward status                  # print the status JSON

    rows = emit(as_of)      # predictions for every origin hour t in [FORWARD_FROM, as_of - LAG] not yet emitted
    rows = resolve(as_of)   # labels and scores for every emitted row whose 24 h window closed by as_of - LAG

Origin t = open of hour bar t; inputs use bars <= t-1 (close_ts <= t); reference price c0 = log close of bar t-1; targets
T(k, side, h) = 1[max log High over bars t .. t+h-1 - c0 >= k sig_h] (up) / min log Low <= -k sig_h (down), k in
{0.5,1,1.5,2,3}, h in {1,4,24}; sig_h = s_t sqrt(h exp(lfac_h)) (desk sigma and hour-of-week factors rebuilt with the NNX
feature code, ai_trader.research.xs_network_study.token_rows on fpt-wide market_frame 1h frames without funding / OI).
Model = data/models/fpt/glm_l1h_v1.json (fpt.s3.freeze; llm_in_sample fit only). Catch-up: when the scorer was not running
(laptop lid), the missed origins are emitted later from bars <= t-1 only (bars are immutable once closed); such rows carry
`late` = True (emitted more than 2 h after t) and are counted, with the late share reported in the status.

Files (data/research/fpt/forward/): pred_<YYYY-MM-DD>.parquet, res_<YYYY-MM-DD>.parquet (per origin UTC date) and
status.json + status_history.jsonl (one line per run), whose `tests` list has the bias ledger's forward-test entry format
(data/research/forward_tests/status.json; the ledger's forward streams read the newest history line <= its as_of).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.core.atomic import atomic_write_parquet, atomic_write_text, run_lock
from ai_trader.research.fpt import common as C

SCHEMA = "fpt.forward.v1"
HYP = "H-FPT-21"
FORWARD_FROM = datetime(2026, 12, 7, tzinfo=UTC)
NEED_DAYS = 90
LAG = timedelta(minutes=10)  # a closed 1h bar is in the lake within a few minutes
HIST_H = 1100  # hours of cross-sectional history kept for ret168 / 720 h betas (token features use the full history)
CRITERION = "daily mean of TLS(GLM-L/1h) - TLS(t mixture) < 0 (one-sided NW lag 5, 90 forward origin dates)"
HOUR = timedelta(hours=1)


def out_dir() -> Path:
    return C.sub("forward")


def load_model(path: Path | None = None) -> dict:
    from ai_trader.research.fpt.s3 import model_dir

    return json.loads((path or model_dir() / "glm_l1h_v1.json").read_text(encoding="utf-8"))


def universe() -> tuple[list[str], list[str]]:
    from ai_trader.research import nnx_data as D
    from ai_trader.research import xs_network_study as xsn

    syms = [s for s in D.universe()]
    sec = xsn.sectors(syms)
    return syms, [x if x in D.SECTORS else "other" for x in sec]


# ====================================================================== inputs (point in time)


def _frame(sym: str, as_of: datetime, lake) -> pl.DataFrame:
    from ai_trader.research.frame import market_frame

    f = market_frame(sym, "1h", as_of, funding=False, oi=False, lake=lake)
    if not f.height:
        return f
    return f.filter(pl.col("close_ts") <= as_of).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)


def _us(s: pl.Series) -> np.ndarray:
    return s.dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()


def extend_to(base: pl.DataFrame, last_us: int) -> pl.DataFrame:
    """Append empty bar rows (all values null) up to hour last_us, so the feature grid has a row for an origin whose own bar
    has not closed yet (row t of every feature uses bars <= t-1 only)."""
    lt = int(_us(base["event_ts"]).max())
    if lt >= last_us:
        return base
    ts = [datetime.fromtimestamp(x / 1e6, UTC) for x in range(lt + C.HOUR, last_us + 1, C.HOUR)]
    pad = pl.DataFrame({"event_ts": pl.Series(ts).cast(base["event_ts"].dtype)})
    return pl.concat([base, pad], how="diagonal_relaxed")


def panel_at(as_of: datetime, origins: list[datetime], lake=None) -> dict:
    """NNX-style inputs (bar-only subset) for every universe token at each origin (origin <= as_of): returns dict with
    X (n_orig, N, F) in the frozen model's name order (sector one-hots and the market block included), s, lfac (n, N, 3),
    c0 (n, N), present (n, N). Pure, read-only."""
    from ai_trader.ml import xs_net as xs
    from ai_trader.ml.hourly import HOURLY_FEATURES
    from ai_trader.research import xs_network_study as xsn
    from ai_trader.research.regimes import label
    from ai_trader.storage.lake import Lake

    if lake is None:
        lake = Lake()
        try:
            lake.con.execute("SET memory_limit = '350MB'")
        except Exception:  # noqa: BLE001
            pass
    syms, secs = universe()
    N = len(syms)
    o_us = np.array([int(o.timestamp() * 1e6) for o in origins], dtype=np.int64)
    lo = int(o_us.min()) - HIST_H * C.HOUR
    T = int((int(o_us.max()) - lo) // C.HOUR) + 1
    grid = lo + np.arange(T, dtype=np.int64) * C.HOUR
    cols = (*HOURLY_FEATURES, "s2", "lfac4", "lfac24", "logc")
    A = {c: np.full((T, N), np.nan) for c in (*cols, "v0_dir", "v0_vol")}
    for j, sym in enumerate(syms):
        f = _frame(sym, as_of, lake)
        if f.height < 24 * 120:
            continue
        base = f.select("event_ts", "close_ts", "known_ts", "open", "high", "low", "close", "ret", "sigma_risk_next").with_columns(
            pl.lit(None, dtype=pl.Float64).alias("funding_rate"), pl.lit(None, dtype=pl.Float64).alias("open_interest"))
        base = extend_to(base, int(o_us.max()))
        rows = xsn.token_rows(base)
        r_us = _us(rows["event_ts"])
        idx = (r_us - lo) // C.HOUR
        ok = (idx >= 0) & (idx < T)
        for c in cols:
            A[c][idx[ok], j] = rows[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[ok]
        lab = label(f, bar_hours=1.0).select("event_ts", "dir_state", "vol_state")
        l_us = _us(lab["event_ts"]) + C.HOUR  # the state of bar t-1 is the input of origin t
        li = (l_us - lo) // C.HOUR
        okl = (li >= 0) & (li < T)
        dmap = {"up": 1.0, "down": -1.0, "range": 0.0}
        vmap = {"low": 0.0, "normal": 1.0, "high": 2.0}
        A["v0_dir"][li[okl], j] = np.array([dmap.get(x, np.nan) for x in lab["dir_state"].to_list()])[okl]
        A["v0_vol"][li[okl], j] = np.array([vmap.get(x, np.nan) for x in lab["vol_state"].to_list()])[okl]
    s2, logc = A.pop("s2"), A.pop("logc")
    with np.errstate(all="ignore"):
        s = np.sqrt(np.where(s2 > 0, s2, np.nan))
    F = {c: A[c] for c in (*HOURLY_FEATURES, "lfac4", "lfac24", "v0_dir", "v0_vol")}
    hr = ((grid // C.HOUR) % 24).astype(float)
    F["hod_sin"] = np.broadcast_to(np.sin(2 * np.pi * hr / 24)[:, None], (T, N))
    F["hod_cos"] = np.broadcast_to(np.cos(2 * np.pi * hr / 24)[:, None], (T, N))
    back = {}
    for h in (1, 4, 24, 168):
        b = xs.back_ret(logc, h)
        with np.errstate(all="ignore"):
            F[f"ret{h}_z"] = b / (np.sqrt(h) * s)
            F[f"rel{h}_z"] = xs.relative(b, np.isfinite(b), min_n=3) / (np.sqrt(h) * s)
        back[h] = b
    r1 = np.full((T, N), np.nan)
    r1[1:] = logc[1:] - logc[:-1]
    fin = np.isfinite(r1)
    with np.errstate(all="ignore"):
        r_ew = np.where(fin.sum(1) >= 3, np.nansum(r1, axis=1) / fin.sum(1), np.nan)
    F["beta_btc"] = xs.rolling_beta(r1, r1[:, syms.index("BTCUSDT")])
    F["beta_ew"] = xs.rolling_beta(r1, r_ew)
    core = [c for c in xs.feature_names() if c not in xs.OPTIONAL and c in F]
    present = np.all(np.stack([np.isfinite(F[c]) for c in core], -1), axis=-1) & np.isfinite(s) & (s > 0)
    npres = present.sum(1)
    with np.errstate(all="ignore"):
        cnt = np.maximum(npres, 1)
        ms = np.where(present, s, 0).sum(1) / cnt
        mk = {f"mkt_r{h}_z": np.where(present, back[h], 0).sum(1) / cnt / (np.sqrt(h) * ms) for h in (1, 4, 24, 168)}
        mk["mkt_lu1"] = np.where(present, F["lu_1"], 0).sum(1) / cnt
        mk["mkt_lsig2"] = np.where(present, F["lsig2"], 0).sum(1) / cnt
        mk["mkt_disp24"] = np.log(np.nanstd(np.where(present, back[24], np.nan), axis=1) / (np.sqrt(24) * ms))
        mk["n_frac"] = npres / N
    M = np.stack([mk[c] for c in xs.MKT_FEATURES], -1)
    valid = (npres >= xs.MIN_TOKENS) & np.all(np.isfinite(M), axis=1)
    present &= valid[:, None]
    gi = ((o_us - lo) // C.HOUR).astype(np.int64)
    return {"grid_idx": gi, "syms": syms, "secs": secs, "F": {k: v[gi] for k, v in F.items()}, "M": M[gi], "s": s[gi],
            "lfac": np.stack([F["lfac"][gi], F["lfac4"][gi], F["lfac24"][gi]], -1), "c0": logc[gi - 1], "present": present[gi]}


def design(P: dict, model: dict) -> np.ndarray:
    """(n_orig, N, F) raw inputs in the frozen model's name order."""
    names = model["names"]
    n, N = P["s"].shape
    X = np.full((n, N, len(names)), np.nan)
    for i, nm in enumerate(names):
        if nm in P["F"]:
            X[..., i] = P["F"][nm]
        elif nm.startswith("m") and nm[1:].isdigit():
            X[..., i] = P["M"][:, int(nm[1:])][:, None]
        elif nm.startswith("sec_"):
            X[..., i] = np.array([1.0 if s_ == nm[4:] else 0.0 for s_ in P["secs"]])[None, :]
        else:
            raise KeyError(f"input {nm} cannot be built from 1h bars")
    return X


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    from scipy import special

    mu, sd = np.asarray(model["mu"]), np.asarray(model["sd"])
    Z = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), -6, 6)
    th = np.asarray(model["theta"])
    return special.expit(np.asarray(model["off"]) + Z @ th[:, :-1].T + th[:, -1])


def p_tmix(model: dict) -> np.ndarray:
    from scipy import stats

    out = []
    for h in C.H_HOURS:
        tf = model["tfit"][str(h)]
        for k in C.K:
            p = float(min(1.0, 2 * stats.t.sf(k / tf["c"], tf["nu"])))
            out += [p, p]
    return np.array(out)


# ====================================================================== emit / resolve


def _read_one(f: Path) -> pl.DataFrame:
    try:
        return pl.read_parquet(f)
    except Exception as e:  # noqa: BLE001 - name the file: a torn file is repaired by hand, never skipped silently
        raise RuntimeError(f"fpt.forward: cannot read {f} ({type(e).__name__}: {e}); move it aside to <name>.corrupt-<date> "
                           "and repair or regenerate it (missing origins are re-emitted late, from bars <= t-1)") from e


def _read_all(prefix: str) -> pl.DataFrame:
    fs = sorted(out_dir().glob(f"{prefix}_*.parquet"))
    return pl.concat([_read_one(f) for f in fs], how="diagonal_relaxed") if fs else pl.DataFrame()


def _append(prefix: str, df: pl.DataFrame) -> None:
    for (day,), part in df.group_by(["day"], maintain_order=True):
        p = out_dir() / f"{prefix}_{day}.parquet"
        old = _read_one(p) if p.is_file() else None
        new = pl.concat([old, part], how="diagonal_relaxed") if old is not None else part
        new = new.unique(["origin_ts", "symbol"], keep="first", maintain_order=True).sort("origin_ts", "symbol")
        atomic_write_parquet(new, p)  # unique temp name + read-back + os.replace (a shared ".tmp" tore pred_2026-12-11)


def emit(as_of: datetime, *, lake=None, model: dict | None = None, write: bool = True) -> pl.DataFrame:
    as_of = as_of.astimezone(UTC)
    model = model or load_model()
    last = (as_of - LAG).replace(minute=0, second=0, microsecond=0)
    if last < FORWARD_FROM:
        return pl.DataFrame()
    have = _read_all("pred")
    done = set(have["origin_ts"].unique().to_list()) if have.height else set()
    origins = []
    t = FORWARD_FROM
    while t <= last:
        if t.isoformat() not in done:
            origins.append(t)
        t += HOUR
    if not origins:
        return pl.DataFrame()
    P = panel_at(as_of, origins, lake)
    X = design(P, model)
    n, N = P["s"].shape
    pg = predict(model, X.reshape(n * N, -1)).reshape(n, N, 30)
    pa = p_tmix(model)
    tnames = [f"{k:g}_{s_}_{h}" for h in C.H_HOURS for k in C.K for s_ in C.SIDES]
    rows = []
    now_iso = as_of.isoformat()
    for i, o in enumerate(origins):
        for j, sym in enumerate(P["syms"]):
            if sym in C.EXCLUDED or not P["present"][i, j] or not np.isfinite(P["c0"][i, j]) or not np.all(np.isfinite(P["lfac"][i, j])):
                continue
            rows.append({"origin_ts": o.isoformat(), "day": o.strftime("%Y-%m-%d"), "symbol": sym, "emitted_ts": now_iso,
                         "late": bool(as_of - o > timedelta(hours=2)), "model": model["version"], "schema": SCHEMA,
                         "c0": float(P["c0"][i, j]), "s": float(P["s"][i, j]),
                         "lf1": float(P["lfac"][i, j, 0]), "lf4": float(P["lfac"][i, j, 1]), "lf24": float(P["lfac"][i, j, 2]),
                         **{f"pg_{nm}": float(pg[i, j, c]) for c, nm in enumerate(tnames)},
                         **{f"pa_{nm}": float(pa[c]) for c, nm in enumerate(tnames)}})
    df = pl.DataFrame(rows) if rows else pl.DataFrame()
    if write and df.height:
        _append("pred", df)
    return df


def labels_for(pred: pl.DataFrame, bars: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Touch labels of prediction rows from 1h bars (pure). bars: symbol -> frame with t (us), high, low."""
    tnames = [f"{k:g}_{s_}_{h}" for h in C.H_HOURS for k in C.K for s_ in C.SIDES]
    out = []
    for r in pred.iter_rows(named=True):
        b = bars.get(r["symbol"])
        if b is None or not b.height:
            continue
        o = int(datetime.fromisoformat(r["origin_ts"]).timestamp() * 1e6)
        t = b["t"].to_numpy()
        i = np.searchsorted(t, o)
        hi, lo = b["high"].to_numpy(), b["low"].to_numpy()
        y = {}
        lf = np.array([r["lf1"], r["lf4"], r["lf24"]])
        for hj, h in enumerate(C.H_HOURS):
            sl = slice(i, i + h)
            ok = i + h <= len(t) and np.array_equal(t[sl], o + np.arange(h, dtype=np.int64) * C.HOUR)
            sig = r["s"] * math.sqrt(h * math.exp(lf[hj]))
            U = float(np.log(hi[sl]).max()) - r["c0"] if ok else np.nan
            D = float(np.log(lo[sl]).min()) - r["c0"] if ok else np.nan
            for k in C.K:
                y[f"{k:g}_up_{h}"] = float(U >= k * sig) if ok else np.nan
                y[f"{k:g}_dn_{h}"] = float(D <= -k * sig) if ok else np.nan
        yv = np.array([y[nm] for nm in tnames])
        if not np.all(np.isfinite(yv)):
            continue
        pg = np.clip(np.array([r[f"pg_{nm}"] for nm in tnames]), 1e-6, 1 - 1e-6)
        pa = np.clip(np.array([r[f"pa_{nm}"] for nm in tnames]), 1e-6, 1 - 1e-6)
        ll_g = float(-(yv * np.log(pg) + (1 - yv) * np.log(1 - pg)).mean())
        ll_a = float(-(yv * np.log(pa) + (1 - yv) * np.log(1 - pa)).mean())
        out.append({"origin_ts": r["origin_ts"], "day": r["day"], "symbol": r["symbol"], "late": r["late"],
                    **{f"y_{nm}": y[nm] for nm in tnames}, "tls_glm": ll_g, "tls_at": ll_a, "d_tls": ll_g - ll_a})
    return pl.DataFrame(out) if out else pl.DataFrame()


def resolve(as_of: datetime, *, lake=None, write: bool = True) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    as_of = as_of.astimezone(UTC)
    pred = _read_all("pred")
    if not pred.height:
        return pl.DataFrame()
    res = _read_all("res")
    done = set(zip(res["origin_ts"].to_list(), res["symbol"].to_list())) if res.height else set()
    cut = (as_of - LAG - timedelta(hours=24)).isoformat()
    todo = pred.filter(pl.col("origin_ts") <= cut)
    if done:
        todo = todo.filter(~pl.struct("origin_ts", "symbol").map_elements(lambda s: (s["origin_ts"], s["symbol"]) in done,
                                                                           return_dtype=pl.Boolean))
    if not todo.height:
        return pl.DataFrame()
    lake = lake or Lake()
    bars = {}
    for sym in todo["symbol"].unique().to_list():
        sub = todo.filter(pl.col("symbol") == sym)
        start = datetime.fromisoformat(sub["origin_ts"].min())
        end = datetime.fromisoformat(sub["origin_ts"].max()) + timedelta(hours=24)
        b = lake.read_asof("bars", as_of, symbols=[sym], start=start, end=end,
                           filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["event_ts", "high", "low", "close_ts"])
        if b.height:
            b = b.filter(pl.col("close_ts") <= as_of).with_columns(pl.Series("t", _us(b.filter(pl.col("close_ts") <= as_of)["event_ts"])))
            b = b.sort("t").unique("t", keep="last", maintain_order=True)
        bars[sym] = b
    df = labels_for(todo, bars)
    if write and df.height:
        df = df.with_columns(pl.lit(as_of.isoformat()).alias("resolved_ts"))
        _append("res", df)
    return df


# ====================================================================== status (bias-ledger forward-test entry)


def summarize(res: pl.DataFrame, as_of: datetime, n_pred: int = 0) -> list[dict]:
    if res.height:
        g = res.group_by("day").agg(pl.col("d_tls").mean().alias("d"), pl.len().alias("n"), pl.col("late").mean().alias("late"),
                                    pl.col("tls_glm").mean(), pl.col("tls_at").mean()).sort("day")
        st = C.nw_mean(g["d"].to_numpy())
        days, n_obs = g.height, int(g["n"].sum())
        late = float(res["late"].mean())
        extra = {"tls_glm": float(res["tls_glm"].mean()), "tls_at": float(res["tls_at"].mean()),
                 "gain_pct": float(100 * (1 - res["tls_glm"].mean() / res["tls_at"].mean()))}
    else:
        st, days, n_obs, late, extra = {"mean": float("nan"), "t": float("nan"), "se": float("nan")}, 0, 0, None, {}
    st = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in st.items()}
    t = st["t"] if st["t"] is not None else float("nan")
    from scipy import stats as SS

    return [{"hypothesis": HYP, "registered": "2026-12-07", "forward_from": FORWARD_FROM.isoformat(), "need": NEED_DAYS,
             "unit": "forward origin dates", "criterion": CRITERION, "n": days, "n_obs": n_obs, "n_pred": n_pred,
             "est": st["mean"], "t": st["t"], "se": st["se"],
             "p_one_sided": (float(SS.norm.cdf(t)) if t == t else None),
             "interim_sign": ("+" if t > 0 else "-") if t == t else None, "z_claim": (-t if t == t else None),
             "late_share": late, **extra, "verdict": "pending",
             "status": "collecting" if days < NEED_DAYS else "ready", "as_of": as_of.isoformat(),
             "source": "src/ai_trader/research/fpt/forward.py", "model": "data/models/fpt/glm_l1h_v1.json"}]


def write_status(as_of: datetime) -> dict:
    res = _read_all("res")
    pred = _read_all("pred")
    st = {"as_of": as_of.astimezone(UTC).isoformat(), "version": SCHEMA, "source": "fpt.forward",
          "tests": summarize(res, as_of, pred.height)}
    atomic_write_text(out_dir() / "status.json", json.dumps(st, indent=1, default=C._js))
    hist = out_dir() / "status_history.jsonl"  # one line per run: the ledger reads the newest line <= its as_of
    with hist.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(st, default=C._js) + "\n")
    return st


def run(as_of: datetime | None = None) -> dict:
    """One emit + resolve + status pass under an exclusive lock: a second concurrent run (a duplicated desk loop) skips."""
    with run_lock(out_dir() / ".run.lock") as got:
        if not got:
            print("fpt.forward: another run holds data/research/fpt/forward/.run.lock; skipping this pass", flush=True)
            return {"skipped": "locked"}
        return _run(as_of)


def _run(as_of: datetime | None = None) -> dict:
    from ai_trader.core.time import now
    from ai_trader.storage.lake import Lake

    as_of = (as_of or now()).astimezone(UTC)
    lake = Lake()
    try:
        lake.con.execute("SET memory_limit = '350MB'")
    except Exception:  # noqa: BLE001
        pass
    e = emit(as_of, lake=lake)
    r = resolve(as_of, lake=lake)
    st = write_status(as_of)
    return {"emitted": e.height, "resolved": r.height, "status": st["tests"][0]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fpt.forward")
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--as-of", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        as_of = datetime.fromisoformat(a.as_of).astimezone(UTC) if a.as_of else None
        print(json.dumps(run(as_of), indent=1, default=C._js))
    else:
        p = out_dir() / "status.json"
        print(p.read_text(encoding="utf-8") if p.is_file() else "{}")


if __name__ == "__main__":
    main()
