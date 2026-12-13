"""MACROSP data layer: FRED-MD / FRED-QD real-time vintages, ALFRED state panels, BLS regional / metro CPI, Census shapes.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_data fetch     # downloads (idempotent)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_data factors   # FRED-MD factor cache per vintage

Everything lands in data/research/macrosp/ (git-ignored). Point-in-time rules (MACROSP design, diary 2026-12-13):

* FRED-MD vintage v (file YYYY-MM) is treated as known at 00:00 UTC on day 7 of month v+1 (the files are posted around
  the end of month v; day 7 is conservative). 2026-08 exists only as the re-issued "2026-rev-08" file: used as vintage
  2026-08 with the same rule (documented caveat).
* ALFRED series (inflation targets in the lake via `atx alt fred`; state UR / payrolls fetched here with the same rule):
  known_ts = max(vintage date, observation date) + 1 day, as in crates/at-alt/src/fred.rs.
* BLS NSA CPI (regions, divisions, metros) is never revised: known_ts = end of the reference month + 16 days
  (CPI is released 10-15 days after the month; 16 days is conservative). Same for the FRED copies of regional CPI.
* Annual BEA state price data (RPP, implicit regional price deflator) and state labour force (aggregation weights only)
  are latest-vintage: they are used for maps / weights, never as forecast inputs (documented look-ahead-free use).

The FRED API key is read from the environment at runtime by ai_trader.core.config.secret and is never printed or logged:
request errors report only the series id and HTTP status.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.core.config import load, secret
from ai_trader.research import macro_models as mm

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "research" / "macrosp"
RAW = D / "raw"
FIG = ROOT / "research" / "figures" / "macrosp"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
MD_BASE = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md"

# ---------------------------------------------------------------------------------------------- geography

# abbr, FIPS, name, BLS census division code
STATES: list[tuple[str, str, str, str]] = [
    ("AL", "01", "Alabama", "0360"), ("AK", "02", "Alaska", "0490"), ("AZ", "04", "Arizona", "0480"),
    ("AR", "05", "Arkansas", "0370"), ("CA", "06", "California", "0490"), ("CO", "08", "Colorado", "0480"),
    ("CT", "09", "Connecticut", "0110"), ("DE", "10", "Delaware", "0350"), ("DC", "11", "District of Columbia", "0350"),
    ("FL", "12", "Florida", "0350"), ("GA", "13", "Georgia", "0350"), ("HI", "15", "Hawaii", "0490"),
    ("ID", "16", "Idaho", "0480"), ("IL", "17", "Illinois", "0230"), ("IN", "18", "Indiana", "0230"),
    ("IA", "19", "Iowa", "0240"), ("KS", "20", "Kansas", "0240"), ("KY", "21", "Kentucky", "0360"),
    ("LA", "22", "Louisiana", "0370"), ("ME", "23", "Maine", "0110"), ("MD", "24", "Maryland", "0350"),
    ("MA", "25", "Massachusetts", "0110"), ("MI", "26", "Michigan", "0230"), ("MN", "27", "Minnesota", "0240"),
    ("MS", "28", "Mississippi", "0360"), ("MO", "29", "Missouri", "0240"), ("MT", "30", "Montana", "0480"),
    ("NE", "31", "Nebraska", "0240"), ("NV", "32", "Nevada", "0480"), ("NH", "33", "New Hampshire", "0110"),
    ("NJ", "34", "New Jersey", "0120"), ("NM", "35", "New Mexico", "0480"), ("NY", "36", "New York", "0120"),
    ("NC", "37", "North Carolina", "0350"), ("ND", "38", "North Dakota", "0240"), ("OH", "39", "Ohio", "0230"),
    ("OK", "40", "Oklahoma", "0370"), ("OR", "41", "Oregon", "0490"), ("PA", "42", "Pennsylvania", "0120"),
    ("RI", "44", "Rhode Island", "0110"), ("SC", "45", "South Carolina", "0350"), ("SD", "46", "South Dakota", "0240"),
    ("TN", "47", "Tennessee", "0360"), ("TX", "48", "Texas", "0370"), ("UT", "49", "Utah", "0480"),
    ("VT", "50", "Vermont", "0110"), ("VA", "51", "Virginia", "0350"), ("WA", "53", "Washington", "0490"),
    ("WV", "54", "West Virginia", "0350"), ("WI", "55", "Wisconsin", "0230"), ("WY", "56", "Wyoming", "0480"),
]
ABBR = [s[0] for s in STATES]
DIVISIONS: dict[str, str] = {
    "0110": "New England", "0120": "Middle Atlantic", "0230": "East North Central", "0240": "West North Central",
    "0350": "South Atlantic", "0360": "East South Central", "0370": "West South Central", "0480": "Mountain",
    "0490": "Pacific"}
REGIONS: dict[str, str] = {"0100": "Northeast", "0200": "Midwest", "0300": "South", "0400": "West"}
DIV_REGION = {d: "0" + d[1] + "00" for d in DIVISIONS}
STATE_DIV = {s[0]: s[3] for s in STATES}
# BLS metro areas published since 2018 (area code, name, lat, lon, division); bimonthly except New York / LA / Chicago.
METROS: list[tuple[str, str, float, float, str]] = [
    ("S11A", "Boston", 42.36, -71.06, "0110"), ("S12A", "New York", 40.71, -74.01, "0120"),
    ("S12B", "Philadelphia", 39.95, -75.17, "0120"), ("S23A", "Chicago", 41.88, -87.63, "0230"),
    ("S23B", "Detroit", 42.33, -83.05, "0230"), ("S24A", "Minneapolis", 44.98, -93.27, "0240"),
    ("S24B", "St. Louis", 38.63, -90.20, "0240"), ("S35A", "Washington", 38.91, -77.04, "0350"),
    ("S35B", "Miami", 25.76, -80.19, "0350"), ("S35C", "Atlanta", 33.75, -84.39, "0350"),
    ("S35D", "Tampa", 27.95, -82.46, "0350"), ("S35E", "Baltimore", 39.29, -76.61, "0350"),
    ("S37A", "Dallas", 32.78, -96.80, "0370"), ("S37B", "Houston", 29.76, -95.37, "0370"),
    ("S48A", "Phoenix", 33.45, -112.07, "0480"), ("S48B", "Denver", 39.74, -104.99, "0480"),
    ("S49A", "Los Angeles", 34.05, -118.24, "0490"), ("S49B", "San Francisco", 37.77, -122.42, "0490"),
    ("S49C", "Riverside", 33.95, -117.40, "0490"), ("S49D", "Seattle", 47.61, -122.33, "0490"),
    ("S49E", "San Diego", 32.72, -117.16, "0490"), ("S49F", "Urban Hawaii", 21.31, -157.86, "0490"),
    ("S49G", "Urban Alaska", 61.22, -149.90, "0490"),
]

TARGETS = {"CPI": "CPIAUCSL", "CORE_CPI": "CPILFESL", "PCE": "PCEPI", "CORE_PCE": "PCEPILFE"}
EXTRA_INFL = {"MEDIAN_CPI": "MEDCPIM158SFRBCLE", "TRIM_CPI": "TRMMEANCPIM158SFRBCLE", "STICKY_CPI": "CORESTICKM159SFRBATL"}
REGION_FRED = [f"CUUR{r}SA0" for r in REGIONS] + [f"CUUR{r}SA0L1E" for r in REGIONS] + ["CPIAUCNS"]
OIL = "MCOILWTICO"


def ensure() -> None:
    for p in (D, RAW, FIG, D / "tables"):
        p.mkdir(parents=True, exist_ok=True)


def mi(d: date) -> int:
    return mm.month_index(d)


def im(i: int) -> date:
    return mm.index_month(i)


def cpi_known(month: date) -> datetime:
    """NSA CPI known_ts: end of the reference month + 16 days."""
    return mm.utc(im(mi(month) + 1) + timedelta(days=16))


# ---------------------------------------------------------------------------------------------- HTTP helpers


def _get(url: str, tag: str, tries: int = 4, timeout: int = 90) -> bytes:
    """GET with retries; errors name only `tag` (never the URL, which may hold the API key)."""
    last = ""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (400, 404):
                break
        except Exception as e:  # noqa: BLE001 - network errors; message scrubbed below
            last = type(e).__name__
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"fetch failed for {tag}: {last}")


def alfred_all_vintages(sid: str) -> pl.DataFrame:
    """All ALFRED vintages of a FRED series, same known_ts rule as crates/at-alt/src/fred.rs."""
    key = secret("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not available in the environment")
    rows = []
    offset = 0
    while True:
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}&file_type=json"
               f"&realtime_start=1776-07-04&realtime_end=9999-12-31&limit=100000&offset={offset}")
        js = json.loads(_get(url, f"ALFRED {sid}"))
        obs = js.get("observations", [])
        for r in obs:
            v = r["value"]
            rows.append((r["date"], r["realtime_start"], float(v) if v not in (".", "") else None))
        if len(obs) < 100000:
            break
        offset += 100000
    df = pl.DataFrame(rows, schema=["obs", "vintage", "value"], orient="row").with_columns(
        pl.col("obs").str.to_date(), pl.col("vintage").str.to_date())
    return df.with_columns(series_id=pl.lit(sid),
                           known_ts=(pl.max_horizontal("obs", "vintage").cast(pl.Datetime("ms", "UTC")) + pl.duration(days=1)))


def fred_latest(sid: str) -> pl.DataFrame:
    """Latest vintage only (FRED API, no realtime range)."""
    key = secret("FRED_API_KEY")
    url = f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}&file_type=json"
    js = json.loads(_get(url, f"FRED {sid}"))
    rows = [(r["date"], float(r["value"]) if r["value"] not in (".", "") else None) for r in js.get("observations", [])]
    return pl.DataFrame(rows, schema=["obs", "value"], orient="row").with_columns(pl.col("obs").str.to_date(), series_id=pl.lit(sid))


def bls_api(series: list[str], y0: int, y1: int) -> pl.DataFrame:
    """BLS public API v1 (no key; <= 25 series, <= 10 years per call)."""
    body = json.dumps({"seriesid": series, "startyear": str(y0), "endyear": str(y1)}).encode()
    req = urllib.request.Request("https://api.bls.gov/publicAPI/v1/timeseries/data/", data=body,
                                 headers={"Content-Type": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        js = json.loads(r.read())
    if js.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS API: {js.get('status')} {js.get('message')}")
    rows = []
    for s in js["Results"]["series"]:
        for x in s["data"]:
            if not x["period"].startswith("M") or x["period"] == "M13":
                continue
            try:
                v = float(x["value"])
            except ValueError:
                continue
            rows.append((s["seriesID"], date(int(x["year"]), int(x["period"][1:]), 1), v))
    return pl.DataFrame(rows, schema=["series_id", "obs", "value"], orient="row")


# ---------------------------------------------------------------------------------------------- fetch


def fetch(force: bool = False) -> None:
    ensure()
    # 1. state ALFRED panels (UR, payrolls): all vintages
    p = D / "alfred_states.parquet"
    if force or not p.exists():
        out = []
        for i, st in enumerate(ABBR):
            for suf in ("UR", "NA"):
                sid = f"{st}{suf}"
                try:
                    out.append(alfred_all_vintages(sid))
                except RuntimeError as e:
                    print(" ", e, flush=True)
                time.sleep(0.6)
            if i % 10 == 0:
                print(f"  ALFRED states {i + 1}/51", flush=True)
        pl.concat(out).write_parquet(p)
    # 2. latest-only annual / weight series: labour force, RPP, implicit regional price deflator
    p = D / "fred_latest_states.parquet"
    if force or not p.exists():
        out = []
        for st in ABBR:
            for sid in (f"{st}LF", f"{st}RPPALL", f"{st}IRPD"):
                try:
                    out.append(fred_latest(sid))
                except RuntimeError as e:
                    print(" ", e, flush=True)
                time.sleep(0.6)
        out.append(fred_latest(OIL))
        pl.concat(out).write_parquet(p)
    # 3. regional CPI (FRED copies, NSA, unrevised) and extra inflation measures via ALFRED latest
    p = D / "fred_regions.parquet"
    if force or not p.exists():
        out = [fred_latest(s) for s in REGION_FRED]
        pl.concat(out).write_parquet(p)
    # 4. BLS divisions (all items + core) and metros, 2017-2026
    p = D / "bls_cpi.parquet"
    if force or not p.exists():
        div = [f"CUUR{d}SA0" for d in DIVISIONS] + [f"CUUR{d}SA0L1E" for d in DIVISIONS]
        met = [f"CUUR{m[0]}SA0" for m in METROS]
        y1 = datetime.now(UTC).year
        a = bls_api(div, y1 - 9, y1)
        b = bls_api(met, y1 - 9, y1)
        pl.concat([a, b]).write_parquet(p)
    # 5. FRED-MD / FRED-QD vintages (zips + 2026 monthly files) and Census shapes are downloaded by the shell recipe in
    #    the report (curl); verify they exist.
    for f in ("md_hist.zip", "md_2015_2025.zip", "qd_2018_2025.zip"):
        if not (RAW / f).exists():
            raise FileNotFoundError(RAW / f)
    print("fetch done", flush=True)


# ---------------------------------------------------------------------------------------------- FRED-MD vintages


def md_vintage_files() -> dict[int, tuple[str, str]]:
    """vintage month index -> (container, member). container is a zip path or a csv path."""
    out: dict[int, tuple[str, str]] = {}
    for z in ("md_hist.zip", "md_2015_2025.zip"):
        with zipfile.ZipFile(RAW / z) as zf:
            for n in zf.namelist():
                m = re.search(r"(\d{4})[-m](\d{2})\.csv$", n)
                if m:
                    out[mi(date(int(m.group(1)), int(m.group(2)), 1))] = (str(RAW / z), n)
    for f in (RAW / "md").glob("2026-*.csv"):
        m = re.match(r"2026-(rev-)?(\d{2})\.csv$", f.name)
        if m:
            k = mi(date(2026, int(m.group(2)), 1))
            if k not in out or m.group(1) is None:
                out[k] = (str(f), "")
    return dict(sorted(out.items()))


def md_known(v: int) -> datetime:
    """Conservative availability time of FRED-MD vintage v: day 7 of month v+1, 00:00 UTC."""
    return mm.utc(im(v + 1) + timedelta(days=6))


def read_md(container: str, member: str) -> tuple[pd.DataFrame, pd.Series]:
    """(values indexed by month index, tcodes) of one FRED-MD vintage file."""
    if member:
        with zipfile.ZipFile(container) as zf:
            raw = zf.read(member).decode("latin-1")
    else:
        raw = Path(container).read_text(encoding="latin-1")
    df = pd.read_csv(io.StringIO(raw))
    first = df.columns[0]
    tc_row = df[df[first].astype(str).str.lower().str.startswith("transform")]
    tc = tc_row.iloc[0, 1:].astype(float) if len(tc_row) else pd.Series(dtype=float)
    df = df[~df[first].astype(str).str.lower().str.startswith("transform")]
    df = df.dropna(subset=[first])
    dt = pd.to_datetime(df[first], format="mixed", errors="coerce")
    df = df[dt.notna()]
    dt = dt[dt.notna()]
    idx = [d.year * 12 + d.month - 1 for d in dt]
    vals = df.drop(columns=[first]).apply(pd.to_numeric, errors="coerce")
    vals.index = idx
    vals = vals[~vals.index.duplicated(keep="last")].sort_index()
    return vals, tc.reindex(vals.columns)


def tcode(x: np.ndarray, code: int) -> np.ndarray:
    """McCracken-Ng transformation codes: 1 level, 2 diff, 3 2nd diff, 4 log, 5 diff log, 6 2nd diff log,
    7 diff of percent change. Output aligned with the input (leading NaNs)."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        lx = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)
    if code == 1:
        out = x.copy()
    elif code == 2:
        out[1:] = np.diff(x)
    elif code == 3:
        out[2:] = np.diff(x, 2)
    elif code == 4:
        out = lx
    elif code == 5:
        out[1:] = np.diff(lx)
    elif code == 6:
        out[2:] = np.diff(lx, 2)
    elif code == 7:
        pc = np.full_like(x, np.nan)
        pc[1:] = x[1:] / x[:-1] - 1.0
        out[1:] = np.diff(pc)
    return out


def md_transformed(vals: pd.DataFrame, tc: pd.Series, start: int) -> pd.DataFrame:
    """Stationary panel from `start` (month index), outliers (|x - median| > 10 IQR) set to NaN, as in McCracken-Ng."""
    cols = {}
    for c in vals.columns:
        code = tc.get(c)
        if code is None or not np.isfinite(code):
            continue
        cols[c] = tcode(vals[c].to_numpy(), int(code))
    X = pd.DataFrame(cols, index=vals.index)
    X = X.loc[X.index >= start]
    med = X.median()
    iqr = X.quantile(0.75) - X.quantile(0.25)
    X = X.mask((X - med).abs() > 10 * iqr)
    return X


def em_pca(X: np.ndarray, r: int, iters: int = 50, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stock-Watson EM PCA on a standardised panel with missing values. Returns (F (T,r), Lambda (N,r), filled Xs)."""
    mask = np.isfinite(X)
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    Z = np.where(mask, Z, 0.0)
    prev = np.inf
    F = L = None
    for _ in range(iters):
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        F = U[:, :r] * math.sqrt(Z.shape[0])
        L = (Vt[:r].T * S[:r]) / math.sqrt(Z.shape[0])
        fit = F @ L.T
        Znew = np.where(mask, Z, fit)
        ssr = float(((Znew - fit) ** 2).sum())
        Z = Znew
        if abs(prev - ssr) < tol * max(ssr, 1.0):
            break
        prev = ssr
    return F, L, Z


def bai_ng_icp2(Z: np.ndarray, rmax: int = 8) -> int:
    """Bai-Ng (2002) IC_p2 on a complete standardised panel."""
    T, N = Z.shape
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    best, arg = np.inf, 1
    pen = (N + T) / (N * T) * math.log(min(N, T))
    for r in range(1, rmax + 1):
        fit = (U[:, :r] * S[:r]) @ Vt[:r]
        v = float(((Z - fit) ** 2).sum() / (N * T))
        ic = math.log(v) + r * pen
        if ic < best:
            best, arg = ic, r
    return arg


def bai_ng_icp2_em(X: np.ndarray, rmax: int = 8) -> int:
    """Bai-Ng IC_p2 for a panel with missing values: for each r, EM-PCA with r factors and V(r) = mean squared residual
    over OBSERVED cells only (filled cells would otherwise be fitted exactly by the r_max model and bias the choice up)."""
    mask = np.isfinite(X)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    sd[sd == 0] = 1.0
    Zo = (X - mu) / sd
    T, N = X.shape
    pen = (N + T) / (N * T) * math.log(min(N, T))
    best, arg = np.inf, 1
    for r in range(1, rmax + 1):
        F, L, _ = em_pca(X, r)
        res = (Zo - F @ L.T)[mask]
        ic = math.log(float(np.mean(res**2))) + r * pen
        if ic < best:
            best, arg = ic, r
    return arg


FACTOR_START = mi(date(1985, 1, 1))
RMAX = 8


def build_factor_cache(log=print) -> pd.DataFrame:
    """For every FRED-MD vintage: EM-PCA factors (RMAX) on the 1985+ transformed panel and the Bai-Ng IC_p2 choice."""
    ensure()
    parts = []
    files = md_vintage_files()
    for i, (v, (cont, mem)) in enumerate(files.items()):
        vals, tc = read_md(cont, mem)
        X = md_transformed(vals, tc, FACTOR_START)
        del vals
        # drop series with > 25% missing inside the window (late starters) and trailing all-NaN months
        X = X.loc[:, X.notna().mean() >= 0.75]
        X = X.loc[X.notna().sum(axis=1) >= 0.5 * X.shape[1]]
        F, _, Z = em_pca(X.to_numpy(), RMAX)
        r = bai_ng_icp2_em(X.to_numpy(), RMAX)
        a = np.column_stack([np.full(len(X), v), np.asarray(X.index, float), np.full(len(X), r), np.full(len(X), X.shape[1]), F[:, :RMAX]])
        parts.append(a.astype(np.float32 if False else np.float64))
        if i % 24 == 0:
            log(f"  factors vintage {im(v)} r={r} N={X.shape[1]} T={X.shape[0]} ({i + 1}/{len(files)})")
    A = np.vstack(parts)
    df = pd.DataFrame(A, columns=["vintage", "month", "r_icp2", "n_series"] + [f"F{j + 1}" for j in range(RMAX)])
    for c in ("vintage", "month", "r_icp2", "n_series"):
        df[c] = df[c].astype(int)
    df.to_parquet(D / "md_factors.parquet")
    return df


def md_series_cache(names: list[str]) -> pd.DataFrame:
    """Raw (untransformed) values of selected FRED-MD series in every vintage: long frame (vintage, month, series, value)."""
    rows = []
    for v, (cont, mem) in md_vintage_files().items():
        vals, _ = read_md(cont, mem)
        for n in names:
            if n in vals.columns:
                s = vals[n].dropna()
                rows += [(v, int(k), n, float(x)) for k, x in s.items()]
    return pd.DataFrame(rows, columns=["vintage", "month", "series", "value"])


# ---------------------------------------------------------------------------------------------- vintage store for ALFRED frames


class FrameVintages(mm.Vintages):
    """macro_models.Vintages built from a polars frame (series_id, event_ts, value, known_ts) instead of the lake."""

    def __init__(self, df: pl.DataFrame) -> None:  # noqa: D107 - mirrors Vintages.__init__
        df = df.drop_nulls("value")
        self._s = {}
        for (sid,), g in df.group_by("series_id"):
            g = g.sort("event_ts", "known_ts")
            obs = g["event_ts"].dt.date().to_numpy()
            kt = g["known_ts"].dt.epoch("s").to_numpy()
            val = g["value"].to_numpy().astype(float)
            first_kt = kt.min()
            first = kt == first_kt
            lag = 21  # LAUS state data: ~3 weeks after the month (pseudo-real-time rule before the first vintage)
            rule = np.array([int(mm.utc(mm.period_end(o, str(sid)) + timedelta(days=lag)).timestamp()) for o in obs[first].astype(object)])
            keep = rule < first_kt
            obs_all = np.concatenate([obs, obs[first][keep]])
            kt_all = np.concatenate([kt, rule[keep]])
            val_all = np.concatenate([val, val[first][keep]])
            pseudo = np.concatenate([np.zeros(len(obs), bool), np.ones(int(keep.sum()), bool)])
            o = np.lexsort((kt_all, obs_all))
            self._s[str(sid)] = {"obs": obs_all[o], "kt": kt_all[o], "val": val_all[o], "pseudo": pseudo[o],
                                 "first_vintage_ts": np.array([first_kt])}


def state_vintages() -> FrameVintages:
    df = pl.read_parquet(D / "alfred_states.parquet")
    df = df.rename({"obs": "event_ts"}).with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
    return FrameVintages(df.select("series_id", "event_ts", "value", "known_ts"))


def lake_vintages(sids: list[str] | None = None) -> mm.Vintages:
    """macro_models.Vintages for the target series, read with predicate pushdown (the lake also holds ~2M NFCI rows)."""
    sids = sids or list(TARGETS.values()) + list(EXTRA_INFL.values()) + ["UNRATE"]
    root = load().root / "data" / "lake" / "alt_series" / "source=fred"
    df = (pl.scan_parquet(str(root / "**" / "*.parquet"), hive_partitioning=False)
          .select("series_id", "event_ts", "value", "known_ts").filter(pl.col("series_id").is_in(sids)).collect()
          .unique(["series_id", "event_ts", "known_ts", "value"]))
    V = mm.Vintages.__new__(mm.Vintages)
    tmp = FrameVintages.__new__(FrameVintages)
    _build_lake(tmp, df)
    V._s = tmp._s
    return V


def _build_lake(obj, df: pl.DataFrame) -> None:
    """Same construction as macro_models.Vintages.__init__ (LAG_DAYS pseudo-real-time rule) on a pre-filtered frame."""
    df = df.drop_nulls("value")
    obj._s = {}
    for (sid,), g in df.group_by("series_id"):
        g = g.sort("event_ts", "known_ts")
        obs = g["event_ts"].dt.date().to_numpy()
        kt = g["known_ts"].dt.epoch("s").to_numpy()
        val = g["value"].to_numpy().astype(float)
        first_kt = kt.min()
        first = kt == first_kt
        lag = mm.LAG_DAYS.get(str(sid), 32)
        rule = np.array([int(mm.utc(mm.period_end(o, str(sid)) + timedelta(days=lag)).timestamp()) for o in obs[first].astype(object)])
        keep = rule < first_kt
        obs_all = np.concatenate([obs, obs[first][keep]])
        kt_all = np.concatenate([kt, rule[keep]])
        val_all = np.concatenate([val, val[first][keep]])
        pseudo = np.concatenate([np.zeros(len(obs), bool), np.ones(int(keep.sum()), bool)])
        o = np.lexsort((kt_all, obs_all))
        obj._s[str(sid)] = {"obs": obs_all[o], "kt": kt_all[o], "val": val_all[o], "pseudo": pseudo[o], "first_vintage_ts": np.array([first_kt])}


# ---------------------------------------------------------------------------------------------- regional CPI frames


def regional_cpi() -> pd.DataFrame:
    """Wide monthly NSA CPI index levels: regions (FRED), divisions and metros (BLS). Columns = series ids."""
    a = pl.read_parquet(D / "fred_regions.parquet").select("series_id", "obs", "value")
    b = pl.read_parquet(D / "bls_cpi.parquet").select("series_id", "obs", "value")
    df = pl.concat([a, b]).drop_nulls("value").to_pandas()
    df["m"] = [mi(d) for d in df["obs"]]
    w = df.pivot_table(index="m", columns="series_id", values="value", aggfunc="last").sort_index()
    return w


def latest_states() -> pd.DataFrame:
    df = pl.read_parquet(D / "fred_latest_states.parquet").drop_nulls("value").to_pandas()
    return df


def oil_monthly() -> dict[int, float]:
    df = latest_states()
    s = df[df.series_id == OIL]
    return {mi(d): float(v) for d, v in zip(s["obs"], s["value"])}


# ---------------------------------------------------------------------------------------------- shapes


def states_gdf(res: str = "20m"):
    import geopandas as gpd
    g = gpd.read_file(f"zip://{RAW / 'shapes' / f'cb_2023_us_state_{res}.zip'}")
    g = g[g.STUSPS.isin(ABBR)].copy()
    g["abbr"] = g.STUSPS
    g["division"] = g.abbr.map(STATE_DIV)
    return g.set_index("abbr").loc[ABBR].reset_index()


def divisions_gdf():
    import geopandas as gpd
    return gpd.read_file(f"zip://{RAW / 'shapes' / 'cb_2023_us_division_20m.zip'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "factors"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    load()
    if a.cmd == "fetch":
        fetch(a.force)
    else:
        build_factor_cache(lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
