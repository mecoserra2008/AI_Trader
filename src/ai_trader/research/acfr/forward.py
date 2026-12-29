"""H-ACFR-F4 forward shadow (registered 7c34037): PAPER ONLY. Every hour, the frozen V2_g2 (GJR rough kernel with H and a
level constant per v0 vol state) and per-asset log-HAR 24h forecasts of the Bybit hourly-RV sum, for the A20 symbols, from
public REST klines (Bybit /v5/market/kline only: no keys, no private endpoint, no orders). The realised 24h sum is filled
in once the window has closed. Day-60 read: one-sided DM on daily-averaged QLIKE (NW lag 5, HLN), as H-RVX-F.

    .venv/Scripts/python.exe -m ai_trader.research.acfr.forward freeze    # ONCE, offline, before 2026-12-23 00:00 UTC
    .venv/Scripts/python.exe -m ai_trader.research.acfr.forward cycle     # one cycle (idempotent per origin hour)
    .venv/Scripts/python.exe -m ai_trader.research.acfr.forward status    # counts, last cycle, errors, read so far
    .venv/Scripts/python.exe -m ai_trader.research.acfr.forward read      # forward DM (day 60 = the verdict)

Definitions = acfr.p3vol at h = 24. Row i is the hour [O - 1h, O); origin O; information = hours <= i; target = sum of the
Bybit hourly RV of the 24 hours [O, O + 24h). x = log rv - hour-of-week profile of the hour's own week (expanding, updated
weekly from strictly earlier weeks: frozen up to the week containing the panel edge, then from complete forward weeks in the
cache); the forecast is exp(pred + c) x the seasonal sum under the profile of the origin's week. Hourly RV = sum of the 12
squared Bybit 5m log returns of the hour (12 / 12 required; rvx_forward.hourly_rv). v0 vol state = regimes.label on Bybit
public daily klines, the state at the previous UTC day's close (the backtest used Binance daily bars; disclosed).
Frozen inputs: data/models/acfr/v2_24h.json. Logs: data/research/acfr/forward/{forecasts,realised,cycles,profile}.jsonl
and cache/. Forecasts are first-seen only (one row per (origin, symbol), never rewritten); nothing is logged for origins
before FORWARD_START_MS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import p3vol as PV
from ai_trader.research.rvx_forward import BYBIT, Cache, Http, append_jsonl, hourly_rv, read_jsonl

ROOT = Path(__file__).resolve().parents[4]
MODELS = ROOT / "data" / "models" / "acfr"
FROZEN = MODELS / "v2_24h.json"
FWD = ROOT / "data" / "research" / "acfr" / "forward"
HOUR = 3_600_000
DAY = 86_400_000
M5 = 300_000
H = 24
EDGE_MS = 1797627600000                # 2026-12-18 21:00 UTC: RELX-R2b panel edge (training targets end by then)
FORWARD_START_MS = 1797984000000       # 2026-12-23 00:00 UTC: first forward origin
HIST_H = 740                           # hours of Bybit 5m history kept (HAR 720 h + margin; kernel 500 h)
DAILY_N = 420                          # Bybit daily bars for the v0 labeller (180-day quantile window + warm-up)
FORWARD_DAYS = 60
SEASON_WEEKS_KEPT = 6


# ------------------------------------------------------------------ pure pieces (shared by freeze, cycle and tests)


def profile_from(s: np.ndarray, c: np.ndarray, min_weeks: int = 8) -> np.ndarray | None:
    """acfr.data.weekly_profile shape: circular [1/4, 1/2, 1/4] smoothing of s / c, mean zero; None if too few weeks."""
    if c.min() < min_weeks:
        return None
    m = s / c
    m = 0.25 * np.roll(m, 1) + 0.5 * m + 0.25 * np.roll(m, -1)
    return m - m.mean()


def seasonal_sum(P_origin_week: np.ndarray, origin: int) -> float:
    how = D.hour_of_week(origin + np.arange(H, dtype=np.int64) * HOUR)
    return float(np.exp(P_origin_week[how]).sum())


def forecast_row(x: np.ndarray, origin: int, P_origin_week: np.ndarray, g2: int, p: dict) -> dict:
    """V2_g2 and HAR_log log-level 24h forecasts at `origin` from deseasonalised hourly log RV x whose last element is the
    hour [origin - 1h, origin). p = one symbol's frozen parameters."""
    u = np.exp(x)
    lss = math.log(seasonal_sum(P_origin_week, origin))
    Xh = np.r_[1.0, [math.log(v) if np.isfinite(v) and v > 0 else np.nan for v in (PV.back_mean(u, w)[-1] for w in PV.HAR_W[H])]]
    har = float(Xh @ np.array(p["har_b"])) + p["har_c"] if np.isfinite(Xh).all() else float("nan")
    Hg = p["H_g"].get(str(g2)) if g2 >= 0 else None
    Huse = Hg if (Hg is not None and np.isfinite(Hg)) else p["H_all"]
    kp = float(PV.kernel_info(x, PV.gjr_wbar(round(float(Huse), 2), H))[-1])
    if g2 < 0:
        k1 = float(PV.kernel_info(x, PV.gjr_wbar(round(float(p["H_all"]), 2), H))[-1])
        v2 = k1 + p["c1"]
    else:
        cg = p["c_g"].get(str(g2))
        v2 = kp + (cg if cg is not None else p["c_single"])
    return {"lf_V2": v2 + lss if np.isfinite(v2) else float("nan"), "lf_HAR": har + lss if np.isfinite(har) else float("nan"),
            "H_used": float(Huse), "g2": int(g2), "n_x": int(np.isfinite(x).sum())}


def code_hash() -> str:
    h = hashlib.sha256()
    for f in (Path(__file__), Path(PV.__file__), Path(D.__file__)):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ freeze (offline, once)


def freeze(syms: list[str] | None = None) -> dict:
    """One final per-symbol refit on all h = 24 rows of the RELX-R2b panel (targets end by EDGE_MS), same estimators as
    p3vol: H from the structure function D = 1..48 (all increments, and per v0 vol state of the origin), c's QLIKE-optimal
    on the training rows, HAR_log OLS. Saves data/models/acfr/v2_24h.json; refuses to overwrite."""
    if FROZEN.exists():
        raise FileExistsError(f"{FROZEN} exists: the frozen model is written once")
    if int(time.time() * 1000) >= FORWARD_START_MS:
        raise RuntimeError("freeze must run before the first forward origin (2026-12-23 00:00 UTC)")
    out = {"edge_ms": EDGE_MS, "forward_start_ms": FORWARD_START_MS, "h": H, "har_w": list(PV.HAR_W[H]), "ds": PV.DS_H.tolist(),
           "l_kernel": PV.L_KERNEL, "fits": {}, "made_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    for s in syms or D.A20:
        a = PV.load_sym(s)
        ts, rv = a["ts"], a["rv"]
        keep = ts + HOUR <= EDGE_MS
        ts, rv = ts[keep], rv[keep]
        g2 = a["g2"][keep]
        T = len(ts)
        with np.errstate(divide="ignore"):
            lrv = np.log(rv)
        P, w0 = D.weekly_profile(ts, lrv, shape=True)
        x = lrv - D.profile_at(P, w0, ts)
        u = np.exp(x)
        origin = ts + HOUR
        wk_o = D.week_index(origin) - w0
        Y, Ss, okY = np.zeros(T), np.zeros(T), np.ones(T, bool)
        wi = np.clip(wk_o, 0, len(P) - 1)
        for j in range(1, H + 1):
            r = np.r_[rv[j:], np.full(j, np.nan)]
            okY &= np.isfinite(r)
            Y += np.where(np.isfinite(r), r, 0.0)
            Ss += np.exp(np.nan_to_num(P[wi, D.hour_of_week(ts + j * HOUR)], nan=0.0))
        okY &= (wk_o >= 0) & (wk_o < len(P)) & np.isfinite(P[wi, 0])
        Yds = np.where(okY, Y, np.nan) / Ss
        with np.errstate(divide="ignore", invalid="ignore"):
            ly = np.log(Yds)
            Xh = np.column_stack([np.ones(T)] + [np.log(PV.back_mean(u, w)) for w in PV.HAR_W[H]])
        tr = np.flatnonzero(np.isfinite(ly) & np.isfinite(Xh).all(1))

        def cfit(pred, rows):
            rr = rows[np.isfinite(pred[rows])]
            return math.log(np.mean(Yds[rr] / np.exp(pred[rr]))) if len(rr) > 50 else 0.0

        b = PV.ols(Xh[tr], ly[tr])
        har_c = cfit(Xh @ b, tr)
        sm = PV.struct_by_month(x, ts, {"g2": g2, "g3": np.full(T, -1, np.int8), "g7": np.full(T, -1, np.int8)})
        mlast = int(PV.month_of(np.array([ts[-1]]))[0]) + 1                # all label-end months
        H1 = PV.H_train(sm, "all", mlast)
        Hg = {v: PV.H_train(sm, f"g2:{v}", mlast) for v in range(3)}
        k1 = PV.kernel_info(x, PV.gjr_wbar(round(H1, 2), H))
        c1 = cfit(k1, tr)
        pv = k1.copy()
        for v in range(3):
            if np.isfinite(Hg[v]):
                pv[g2 == v] = PV.kernel_info(x, PV.gjr_wbar(round(Hg[v], 2), H))[g2 == v]
        c_single = cfit(pv, tr)
        c_g = {}
        for v in range(3):
            rv_ = tr[g2[tr] == v]
            c_g[str(v)] = cfit(pv, rv_) if len(rv_) > 500 else None
        out["fits"][s] = {"har_b": b.tolist(), "har_c": har_c, "H_all": H1, "H_g": {str(k): (v if np.isfinite(v) else None) for k, v in Hg.items()},
                          "c1": c1, "c_single": c_single, "c_g": c_g, "n_train": int(len(tr)),
                          "n_train_g": {str(v): int((g2[tr] == v).sum()) for v in range(3)}}
        # per-symbol seasonal state: P rows of the last SEASON_WEEKS_KEPT weeks up to the edge week, and the (s, c) sums of
        # all hours before the edge week's Monday (the base the forward weeks are added to)
        w_edge = int(D.week_index(np.array([EDGE_MS - HOUR]))[0])
        how = D.hour_of_week(ts)
        wk = D.week_index(ts)
        base = (wk < w_edge) & np.isfinite(lrv)
        s_ = np.bincount(how[base], lrv[base], minlength=168)
        c_ = np.bincount(how[base], minlength=168).astype(float)
        prows = {str(w): P[w - w0].tolist() for w in range(w_edge - SEASON_WEEKS_KEPT + 1, w_edge + 1) if 0 <= w - w0 < len(P)
                 and np.isfinite(P[w - w0]).all()}
        out["fits"][s]["season"] = {"w_edge": w_edge, "base_s": s_.tolist(), "base_c": c_.tolist(), "P": prows}
        print(s, "H", round(H1, 3), {k: (round(v, 3) if v is not None else None) for k, v in out["fits"][s]["H_g"].items()},
              "n", len(tr), flush=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    body = json.dumps(out, default=float, indent=0)
    FROZEN.write_text(body, encoding="utf-8")
    params_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    meta = {"params_sha256_16": params_hash, "code_sha256_16": code_hash(), "file": str(FROZEN.relative_to(ROOT)),
            "symbols": len(out["fits"]), "made_utc": out["made_utc"]}
    (MODELS / "v2_24h.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ------------------------------------------------------------------ live inputs (public REST)


def bybit_kline(http: Http, sym: str, interval: str, step: int, start: int, end: int, tries: int = 3) -> dict[int, float]:
    """Closed Bybit linear closes {bar open ms: close} with open in [start, end). A page whose retCode is not 0 (e.g. a
    rate-limit reply with an empty list) is retried and then raises: a silent empty page would leave a hole."""
    out, cur = {}, start
    while cur < end:
        params = {"category": "linear", "symbol": sym, "interval": interval, "start": cur,
                  "end": min(end, cur + 1000 * step) - 1, "limit": 1000}
        for i in range(tries):
            d = http.get(BYBIT, "/v5/market/kline", params)
            if isinstance(d, dict) and d.get("retCode", 0) == 0 and isinstance(d.get("result"), dict):
                break
            time.sleep(1.0 + 2 * i)
        else:
            raise RuntimeError(f"Bybit kline {sym} {interval} retCode {d.get('retCode') if isinstance(d, dict) else d}")
        for r in d["result"].get("list") or []:
            t = int(r[0])
            if start <= t < end:
                out[t] = float(r[4])
        cur += 1000 * step
    return out


def bybit_daily(http: Http, sym: str, end: int, n: int = DAILY_N) -> dict[int, float]:
    """Closed Bybit linear daily closes for the n days before `end` (end = a UTC midnight)."""
    return bybit_kline(http, sym, "D", DAY, end - n * DAY, end)


def v0_state(daily: dict[int, float], origin: int) -> int:
    """v0 vol state (0 low / 1 normal / 2 high / -1 n.a.) at the close of the UTC day before the origin's day."""
    import polars as pl

    from ai_trader.research.frame import enrich_bars
    from ai_trader.research.regimes import label

    day = origin // DAY * DAY
    ks = sorted(k for k in daily if k < day)                          # days closed by the origin's day open
    if len(ks) < 200 or ks[-1] != day - DAY:
        return -1
    f = pl.DataFrame({"event_ts": np.array(ks, np.int64), "close": np.array([daily[k] for k in ks])}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
    f = f.with_columns((pl.col("event_ts") + pl.duration(days=1)).alias("close_ts"))
    v = label(enrich_bars(f), bar_hours=24.0)["vol_state"].to_list()[-1]
    return {"low": 0, "normal": 1, "high": 2}.get(v, -1) if v else -1


def update_5m(http: Http, cache: Cache, sym: str, start: int, end: int) -> dict[int, float]:
    """Cached 5m closes on [start, end); refetches from the first missing bar (the last cached bar is always refetched), so
    a hole left by a failed page is filled on a later cycle."""
    d = {k: v for k, v in cache.load("by", sym).items() if start <= k < end}
    grid = np.arange(start, end, M5, dtype=np.int64)
    miss = [int(t) for t in grid if int(t) not in d]
    have = sorted(d)
    s0 = min(miss[0] if miss else end, have[-1] if have else start)
    d.update(bybit_kline(http, sym, "5", M5, max(s0, start), end))
    cache.save("by", sym, d, start)
    return d


# ------------------------------------------------------------------ seasonal state (point in time)


def week_profiles(season: dict, added: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[int, np.ndarray]:
    """Profile per week: frozen rows up to the edge week; for later weeks w, base + complete weeks w_edge..w-1 added."""
    out = {int(k): np.array(v) for k, v in season["P"].items()}
    s, c = np.array(season["base_s"]), np.array(season["base_c"])
    w = season["w_edge"]
    while w in added:
        s, c = s + added[w][0], c + added[w][1]
        w += 1
        p = profile_from(s, c)
        if p is not None:
            out[w] = p
    return out


def load_added(root: Path, sym: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for r in read_jsonl(root / "profile.jsonl"):
        if r["sym"] == sym:
            out[int(r["week"])] = (np.array(r["s"]), np.array(r["c"]))
    return out


# ------------------------------------------------------------------ cycle / read / status


def cycle_as_of(now_ms: int) -> str:
    """ISO-8601 UTC timestamp of a cycle (seconds), written next to now_ms in cycles.jsonl."""
    return datetime.fromtimestamp(now_ms / 1000, UTC).isoformat(timespec="seconds")


def cycle(now_ms: int | None = None, http: Http | None = None, root: Path = FWD, frozen: dict | None = None) -> dict:
    """One shadow cycle for the origin at the top of the current hour. Idempotent per origin; first-seen rows only."""
    fz = frozen if frozen is not None else json.loads(FROZEN.read_text(encoding="utf-8"))
    ver = hashlib.sha256(json.dumps(fz, sort_keys=True, default=float).encode()).hexdigest()[:12]
    http = http or Http()
    cache = Cache(root)
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    origin = now_ms // HOUR * HOUR
    fc_all = read_jsonl(root / "forecasts.jsonl")
    done = {(r["origin"], r["sym"]) for r in fc_all}
    filled = {(r["origin"], r["sym"]) for r in read_jsonl(root / "realised.jsonl")}
    pending = [r for r in fc_all if (r["origin"], r["sym"]) not in filled]
    fc_rows, rl_rows, pr_rows, errors = [], [], [], {}
    for s, p in fz["fits"].items():
        try:
            h0 = origin - HIST_H * HOUR
            c5 = update_5m(http, cache, s, h0 - M5, origin)
            rv = hourly_rv(c5, M5, h0, HIST_H, 12)                       # hours h0 .. origin - 1h
            ts_h = h0 + np.arange(HIST_H, dtype=np.int64) * HOUR
            with np.errstate(divide="ignore"):
                lrv = np.log(np.where(rv > 0, rv, np.nan))
            # add complete forward weeks to the seasonal state (once each, only if the whole week is in the cache)
            added = load_added(root, s)
            w = fz["fits"][s]["season"]["w_edge"]
            while w in added:
                w += 1
            while True:
                ws = int(w * 7 * DAY - 3 * DAY)                            # Monday 00:00 of week index w
                if ws + 7 * DAY > origin or ws < h0:
                    break
                sel = (ts_h >= ws) & (ts_h < ws + 7 * DAY) & np.isfinite(lrv)
                how = D.hour_of_week(ts_h[sel])
                row = {"sym": s, "week": w, "s": np.bincount(how, lrv[sel], minlength=168).tolist(),
                       "c": np.bincount(how, minlength=168).astype(float).tolist(), "n": int(sel.sum()), "added_ms": now_ms}
                pr_rows.append(row)
                added[w] = (np.array(row["s"]), np.array(row["c"]))
                w += 1
            prof = week_profiles(fz["fits"][s]["season"], added)
            wk_h = D.week_index(ts_h)
            Pmat = np.array([prof[int(k)][D.hour_of_week(np.array([t]))[0]] if int(k) in prof else np.nan
                             for k, t in zip(wk_h, ts_h, strict=True)])
            x = lrv - Pmat
            if origin >= FORWARD_START_MS and (origin, s) not in done:
                wo = int(D.week_index(np.array([origin]))[0])
                row = {"origin": origin, "sym": s, "known_ms": now_ms, "models": ver}
                if wo in prof:
                    daily = bybit_daily(http, s, origin // DAY * DAY)
                    g2 = v0_state(daily, origin)
                    fr = forecast_row(x, origin, prof[wo], g2, p)
                    row.update(fr)
                    row["F_V2"] = math.exp(fr["lf_V2"]) if np.isfinite(fr["lf_V2"]) else None
                    row["F_HAR"] = math.exp(fr["lf_HAR"]) if np.isfinite(fr["lf_HAR"]) else None
                else:
                    row.update({"lf_V2": None, "lf_HAR": None, "why": "no seasonal profile for the origin week"})
                fc_rows.append(row)
            for r in pending:
                if r["sym"] != s or r["origin"] + H * HOUR > origin:
                    continue
                k0 = (r["origin"] - h0) // HOUR
                if k0 < 0:
                    rl_rows.append({"origin": r["origin"], "sym": s, "rv": None, "why": "window left the cache"})
                    continue
                v = rv[k0:k0 + H]
                rl_rows.append({"origin": r["origin"], "sym": s, "rv": float(v.sum()) if np.isfinite(v).all() else None,
                                "filled_ms": now_ms})
        except Exception as e:  # noqa: BLE001 - one symbol never stops the cycle
            errors[s] = str(e)[:200]
    append_jsonl(root / "profile.jsonl", pr_rows)
    append_jsonl(root / "forecasts.jsonl", fc_rows)
    append_jsonl(root / "realised.jsonl", rl_rows)
    out = {"origin": origin, "forecasts": len(fc_rows), "realised": len(rl_rows), "profile_weeks": len(pr_rows),
           "errors": errors, "calls": http.calls}
    # "as_of" (ISO UTC of now_ms) is additive (DCHK-6 D-FRH-10): readers of now_ms are unchanged
    append_jsonl(root / "cycles.jsonl", [{**out, "now_ms": now_ms, "as_of": cycle_as_of(now_ms)}])
    return out


def qlike(rv: float, F: float) -> float:
    q = rv / F
    return q - math.log(q) - 1


def read(root: Path = FWD, days: int = FORWARD_DAYS) -> dict:
    from ai_trader.research import relx_r2a_stats as S
    from ai_trader.research import rvx_core as K

    fc = {(r["origin"], r["sym"]): r for r in read_jsonl(root / "forecasts.jsonl")}
    rl = {(r["origin"], r["sym"]): r["rv"] for r in read_jsonl(root / "realised.jsonl") if r.get("rv") is not None}
    day0 = FORWARD_START_MS // DAY - 1                                  # day 1 = 2026-12-23
    rows = []
    for k, r in fc.items():
        d = k[0] // DAY
        if k in rl and rl[k] > 0 and r.get("F_V2") and r.get("F_HAR") and day0 + 1 <= d <= day0 + days:
            rows.append((d, qlike(rl[k], r["F_HAR"]), qlike(rl[k], r["F_V2"])))
    if len(rows) < 10:
        return {"status": "too few scored rows", "rows": len(rows)}
    a = np.array(rows)
    ud, qh = K.daily_mean(a[:, 1], a[:, 0])
    _, qv = K.daily_mean(a[:, 2], a[:, 0])
    dmr = S.dm_hln(qh - qv, 6)                                          # > 0 = V2 better; NW lag 5
    n_days = len(ud)
    p = dmr["p"]
    if n_days < days:
        verdict = "pending (day < 60)"
    elif np.isfinite(p) and p < 0.05:
        verdict = "supports"
    elif dmr["mean"] < 0 and np.isfinite(p) and (1 - p) < 0.05:
        verdict = "contradicts"
    else:
        verdict = "inconclusive" + (" (protocol 3a risk-input candidate)" if dmr["mean"] > 0 and p < 0.15 else "")
    return {"scored_days": n_days, "rows": len(rows), "qlike_HAR": float(qh.mean()), "qlike_V2": float(qv.mean()), "dm": dmr,
            "verdict_if_final": verdict}


def status(root: Path = FWD) -> dict:
    cy = read_jsonl(root / "cycles.jsonl")
    fc = read_jsonl(root / "forecasts.jsonl")
    rl = read_jsonl(root / "realised.jsonl")
    meta = json.loads((MODELS / "v2_24h.meta.json").read_text(encoding="utf-8")) if (MODELS / "v2_24h.meta.json").exists() else None
    last = cy[-1] if cy else None
    return {"frozen": meta, "cycles": len(cy), "forecasts": len(fc), "forecasts_ok": sum(1 for r in fc if r.get("F_V2")),
            "realised": len(rl), "realised_ok": sum(1 for r in rl if r.get("rv") is not None),
            "last_cycle": {k: last[k] for k in ("origin", "forecasts", "realised", "errors")} if last else None,
            "last_cycle_utc": datetime.fromtimestamp(last["now_ms"] / 1000, UTC).isoformat(timespec="minutes") if last else None,
            "read": read(root)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "cycle", "status", "read"])
    a = ap.parse_args()
    if a.cmd == "freeze":
        print(json.dumps(freeze()))
    elif a.cmd == "cycle":
        print(json.dumps(cycle()))
    elif a.cmd == "status":
        print(json.dumps(status(), indent=1, default=float))
    else:
        print(json.dumps(read(), indent=1, default=float))


if __name__ == "__main__":
    main()
