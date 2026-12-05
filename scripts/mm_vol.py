"""Quote volatility and median anchors for `atx mm` (vol_file), from public Bybit 1m klines.

User 2026-12-05: "look at the past 4 hour vol and assume vol is GARCH E updated and t-GARCH updated from this prior ...
not too tight ... anchors from the median in certain time windows of where price was".

Per symbol, every --every seconds:
  prior   : the realised variance of the last 4 h of 1m log returns (240 returns)
  models  : GARCH(1,1)-t and EGARCH(1,1)-t, zero mean, fitted on the last ~16 h of 1m returns (refit every --refit-min)
  update  : each model's variance recursion starts at the 4 h prior at t-240 and runs through the last 240 returns;
            each model capped at x0.25..x6 of the prior; the 1m forecast is the median of prior, GARCH and EGARCH
  sigma_h : sqrt(H) x the 1m forecast, H = --horizon-min (the quote horizon the MM's offsets are expressed in)
  anchor  : median of the medians of 1m closes over the last 15, 60 and 240 minutes
Writes data/mm/vol.json atomically: {"SYM": {"sigma_h", "sigma_1m", "prior_1m", "garch_1m", "egarch_1m", "anchor",
"med15", "med60", "med240", "horizon_min", "ts_ms"}}. Public endpoints only; never touches orders.

    .venv/Scripts/python.exe scripts/mm_vol.py --config config/mm_weekend.yaml --until 2026-12-06T22:00:00Z
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from arch import arch_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mm" / "vol.json"
API = "https://api.bybit.com/v5/market/kline"
UA = {"User-Agent": "AI_Trader mm_vol (public market data)"}
SCALE = 1e4  # fit in basis points of log return for numerical stability


def log(msg: str) -> None:
    print(f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}", flush=True)


def closes_1m(sym: str, limit: int = 1000) -> np.ndarray:
    q = f"{API}?category=linear&symbol={sym}&interval=1&limit={limit}"
    with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=15) as r:
        rows = json.load(r)["result"]["list"]
    rows = sorted(rows, key=lambda x: int(x[0]))[:-1]  # drop the forming minute
    return np.array([float(x[4]) for x in rows])


def e_abs_t(nu: float) -> float:
    """E|z| for a unit-variance Student t with nu degrees of freedom."""
    return 2.0 * math.sqrt(nu - 2.0) * math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / ((nu - 1.0) * math.sqrt(math.pi))


def fit(r_bp: np.ndarray) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, kw in (("garch", dict(vol="GARCH", p=1, q=1)), ("egarch", dict(vol="EGARCH", p=1, o=1, q=1))):
            try:
                res = arch_model(r_bp, mean="Zero", dist="t", **kw).fit(disp="off", show_warning=False)
                if res.convergence_flag == 0:
                    out[name] = dict(res.params)
            except Exception:
                pass
    return out


def filtered_var(r_bp: np.ndarray, prior_var: float, p: dict, kind: str) -> float:
    """One-step variance (bp^2) after running the recursion through r_bp from prior_var."""
    if kind == "garch":
        w, a, b = p["omega"], p["alpha[1]"], p["beta[1]"]
        s2 = prior_var
        for x in r_bp:
            s2 = w + a * x * x + b * s2
        return s2
    w, a, g, b, nu = p["omega"], p["alpha[1]"], p["gamma[1]"], p["beta[1]"], p["nu"]
    k = e_abs_t(nu) if nu > 2.05 else math.sqrt(2 / math.pi)
    ls2 = lo = hi = math.log(prior_var)
    lo, hi = lo - 8.0, hi + 8.0  # keep the recursion inside e^+-8 of the prior (thin books give wild fits)
    for x in r_bp:
        z = x / math.sqrt(math.exp(ls2))
        ls2 = min(hi, max(lo, w + a * (abs(z) - k) + g * z + b * ls2))
    return math.exp(ls2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config/mm_weekend.yaml")
    ap.add_argument("--until", default=None)
    ap.add_argument("--every", type=float, default=60.0)
    ap.add_argument("--refit-min", type=float, default=30.0)
    ap.add_argument("--horizon-min", type=float, default=3.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    symbols = [s.upper() for s in yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))["symbols"]]
    end = datetime.fromisoformat(a.until.replace("Z", "+00:00")).timestamp() if a.until else None
    params: dict[str, dict] = {}
    fitted_at: dict[str, float] = {}
    log(f"start: {len(symbols)} symbols, horizon {a.horizon_min} min, every {a.every:.0f}s, refit {a.refit_min:.0f} min")
    while end is None or time.time() < end:
        t0 = time.time()
        out = {}
        for s in symbols:
            try:
                c = closes_1m(s)
                if len(c) < 300:
                    continue
                r_bp = np.diff(np.log(c)) * SCALE
                win = r_bp[-240:]
                prior = float(np.mean(win**2)) or 1e-6
                if t0 - fitted_at.get(s, 0) > a.refit_min * 60:
                    params[s] = fit(r_bp)
                    fitted_at[s] = t0
                fc = {k: filtered_var(win, prior, p, k) for k, p in params.get(s, {}).items()}
                # each model's update may move the 4h prior by at most x0.25..x6 in variance (thin books give wild EGARCH
                # fits: UAI read 9.4 %/min); the forecast is the median of prior, GARCH and EGARCH (liq_watch review 12:40)
                fc = {k: min(prior * 6.0, max(prior * 0.25, v)) for k, v in fc.items() if np.isfinite(v) and v > 0}
                v1 = float(np.median([prior, *fc.values()]))
                sig1 = math.sqrt(v1) / SCALE
                m15, m60, m240 = (float(np.median(c[-n:])) for n in (15, 60, 240))
                out[s] = {"sigma_h": sig1 * math.sqrt(a.horizon_min), "sigma_1m": sig1, "prior_1m": math.sqrt(prior) / SCALE,
                          "garch_1m": math.sqrt(fc["garch"]) / SCALE if "garch" in fc else None,
                          "egarch_1m": math.sqrt(fc["egarch"]) / SCALE if "egarch" in fc else None,
                          "anchor": float(np.median([m15, m60, m240])), "med15": m15, "med60": m60, "med240": m240,
                          "last": float(c[-1]), "ret5": float(math.log(c[-1] / c[-6])), "ret15": float(math.log(c[-1] / c[-16])),
                          "horizon_min": a.horizon_min, "ts_ms": int(time.time() * 1000)}
            except Exception as e:
                log(f"{s}: {type(e).__name__}: {e}")
            time.sleep(0.15)
        if out:
            tmp = OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
            tmp.replace(OUT)
            sh = sorted(v["sigma_h"] * 1e4 for v in out.values())
            log(f"wrote {len(out)}/{len(symbols)}: sigma_{a.horizon_min:g}m bp median {sh[len(sh) // 2]:.1f} "
                f"(min {sh[0]:.1f}, max {sh[-1]:.1f}); {sum(1 for s in out if s in params and params[s])} with fits")
        if a.once:
            break
        time.sleep(max(1.0, a.every - (time.time() - t0)))
    log("end")


if __name__ == "__main__":
    main()
