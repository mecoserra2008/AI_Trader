"""BOOKX stream universe: every regenerable daily NET return stream from the strategy studies, with a manifest.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookx.streams build
        -> data/research/bookx/streams.parquet (long: sid, date, r) + manifest.json (meta, source files, sha256)

Every stream is read from the persisted output of the module that produced it (point in time by construction of that
study; net of that study's cost / funding model). Nothing is re-fitted here and no statistic is computed here.

Calendar convention (declared): one calendar-day grid. A stream's P&L is booked on the date its producer books it (TradFi:
trading days; crypto: every day; weekly books on the week date; monthly books on the month end). Inside a stream's active
span, days without a booking are 0 (no P&L). Before its first and after its last booking the stream is NaN (not
investable). Scale-free statistics (Sharpe, t) are invariant to this zero-filling (sqrt(365) on calendar days equals
sqrt(252) on trading days for a 5-day stream).

Units differ by producer (fraction of NAV, R per trade, % of cell capital, USD P&L / NAV); the book layer vol-scales every
stream ex ante, so only the sign and the time profile of each stream matter.

Benchmarks / baselines (long-only references, 60/40, EW market baskets) are excluded: they are not strategies.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "data" / "research"
OUT = R / "bookx"
EPOCH = date(1970, 1, 1)
FORBIDDEN = ("SPY", "SPYUSDT")
AS_OF = pd.Timestamp("2026-12-22")                     # last complete day of every input; later bookings are dropped

_META: dict[str, dict] = {}
_SER: dict[str, pd.Series] = {}
_FILES: dict[str, str] = {}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _src(p: Path) -> str:
    rel = str(p.relative_to(ROOT)).replace("\\", "/")
    if rel not in _FILES:
        _FILES[rel] = _sha(p)
    return rel


def _add(sid: str, s: pd.Series, *, family: str, parent: str, scope: str, asset: str, tf: str, cal: str, units: str,
         src: list[Path], n_parent: int | str, note: str = "", flags: tuple[str, ...] = ()) -> None:
    if any(f in sid.split("|") for f in FORBIDDEN):
        raise ValueError(f"forbidden symbol in {sid}")
    s = s.astype(float)
    s.index = pd.to_datetime(s.index).normalize()
    s = s.groupby(level=0).sum().sort_index()
    s = s[np.isfinite(s) & (s.index <= AS_OF)]
    if len(s) == 0 or (s != 0).sum() < 10:
        return
    first, last = s.index[0], s.index[-1]
    full = s.reindex(pd.date_range(first, last, freq="D")).fillna(0.0)
    _SER[sid] = full
    _META[sid] = {"sid": sid, "family": family, "parent": parent, "scope": scope, "asset": asset, "tf": tf, "calendar": cal,
                  "units": units, "src": [_src(p) for p in src], "n_parent_trials": n_parent, "note": note,
                  "flags": list(flags), "first": str(first.date()), "last": str(last.date()), "n_nonzero": int((full != 0).sum())}


def _i2d(i) -> pd.Timestamp:
    return pd.Timestamp(EPOCH + timedelta(days=int(i)))


# ---------------------------------------------------------------------------------------------------------- loaders
def trendsr() -> None:
    d = R / "trendsr"
    fut = pd.read_parquet(d / "daily_futures.parquet")
    p = [d / "daily_futures.parquet"]
    common = dict(parent="TRENDSR (H-TRENDSR-1..4, F1)", tf="1d", cal="tradfi", units="net return on NAV", n_parent=424)
    _add("TRENDSR|FUT|V0", fut["V0"].dropna(), family="TRENDSR-FUT", scope="pooled", asset="46 futures", src=p, **common,
         note="Carver-style composite (trend + carry + skew/vov sleeves), their costs")
    _add("TRENDSR|FUT|V11_trendonly", fut["V11_trendonly"].dropna(), family="TRENDSR-FUT", scope="pooled", asset="46 futures",
         src=p, **common, note="trend-only sleeve (EWMAC + XS 256d); the user's example, Sharpe 0.57 t 2.37 IS")
    for c in [c for c in fut.columns if c.startswith("V0_cls_")]:
        cls = c.replace("V0_cls_", "")
        _add(f"TRENDSR|FUT|cls|{cls}", fut[c].dropna(), family="TRENDSR-FUT", scope="class", asset=cls, src=p, **common,
             note="V0 class contribution (share of NAV)")
    sl = pd.read_parquet(d / "daily_sleeves.parquet")
    for c in sl.columns:
        _add(f"TRENDSR|SLEEVE|{c}", sl[c].dropna(), family="TRENDSR-SLEEVE", scope="pooled", asset="46 futures",
             src=[d / "daily_sleeves.parquet"], **common, note="single-sleeve book")
    inst = pd.read_parquet(d / "inst_net_V0.parquet")
    nav = pd.read_parquet(d / "nav_V0.parquet")["nav"].shift(1)
    for c in inst.columns:
        r = (inst[c] / nav).where(inst[c].abs() > 0)
        first = r.first_valid_index()
        if first is None:
            continue
        r = (inst[c] / nav).loc[first:].fillna(0.0)
        _add(f"TRENDSR|FUT|inst|{c}", r, family="TRENDSR-FUT", scope="asset", asset=c,
             src=[d / "inst_net_V0.parquet", d / "nav_V0.parquet"], **common, note="V0 per-instrument net P&L / prior NAV")
    etf = pd.read_parquet(d / "daily_etf.parquet")
    pe = [d / "daily_etf.parquet"]
    _add("TRENDSR|ETF|E1", etf["E1"].dropna(), family="TRENDSR-ETF", scope="pooled", asset="ETF set", src=pe, **common,
         note="same engine on ETFs")
    for c in [c for c in etf.columns if c.startswith("E1_cls_")]:
        _add(f"TRENDSR|ETF|cls|{c.replace('E1_cls_', '')}", etf[c].dropna(), family="TRENDSR-ETF", scope="class",
             asset=c.replace("E1_cls_", ""), src=pe, **common, note="E1 class contribution")
    for k in ("X_1d_taker", "X_4h_taker"):
        f = d / f"daily_{k}.parquet"
        _add(f"TRENDSR|CRYPTO|{k}", pd.read_parquet(f)[k].dropna(), family="TRENDSR-CRYPTO", scope="pooled",
             asset="crypto perps L", src=[f], **{**common, "tf": k.split("_")[1]},
             note="engine on Bybit perps, taker costs + funding")


def xta() -> None:
    d = R / "xta"
    common = dict(parent="XTA (H-XTA-1..4)", cal="tradfi", units="R per day (fixed risk per trade)", n_parent=207)
    tf = pd.read_parquet(d / "daily_tradfi.parquet")
    cr = pd.read_parquet(d / "daily_crypto.parquet")
    for df, kinds, fam, cal in ((tf, ("E1|base", "F4|base"), None, "tradfi"), (cr, ("C|base",), "XTA-CRYPTO", "crypto")):
        for kind in kinds:
            sub = df[df.key.str.startswith(kind + "|")]
            fam_k = fam or ("XTA-ETF" if kind.startswith("E1") else "XTA-CFD")
            tfk = "1d" if kind.startswith("E1") else "4h"
            srcf = d / ("daily_tradfi.parquet" if df is tf else "daily_crypto.parquet")
            pooled = sub.groupby("day")["r"].sum()
            pooled.index = [_i2d(i) for i in pooled.index]
            _add(f"XTA|{kind.split('|')[0]}|pooled", pooled, family=fam_k, scope="pooled", asset="all", tf=tfk, src=[srcf],
                 **{**common, "cal": cal}, note="spec A carried to TradFi / crypto, sum of per-asset R")
            for key, g in sub.groupby("key"):
                a = key.split("|")[2]
                s = g.set_index("day")["r"]
                s.index = [_i2d(i) for i in s.index]
                _add(f"XTA|{kind.split('|')[0]}|{a}", s, family=fam_k, scope="asset", asset=a, tf=tfk, src=[srcf],
                     **{**common, "cal": cal})


def specs() -> None:
    from ai_trader.research import compare_build as C

    cache = C.CACHE / "specs"
    files = sorted(cache.glob("*.parquet"))
    common = dict(parent="WS16 spec A/B (H-WS16-*, CMP re-walk)", tf="1h/1d", cal="crypto", units="R per day",
                  n_parent="WS16 zoo; DSR in H-WS16-11")
    sp = C.load_specs()
    for k in ("spec_a", "spec_b"):
        _add(f"WS16|{k}|pooled", sp[k]["r"].dropna(), family="WS16-SPEC", scope="pooled", asset="crypto perps L", src=files,
             **common, note="trade layer re-walked PIT, MTM daily, costs + funding on exit day")
    for f in files:
        d = pd.read_parquet(f)
        d = d[d.spec == "spec_a"]
        if d.empty:
            continue
        s = d.groupby("day")["r"].sum()
        first = int(d["first_day"].min())
        idx = pd.RangeIndex(first, int(s.index.max()) + 1)
        s = s.reindex(idx).fillna(0.0)
        s.index = [_i2d(i) for i in s.index]
        sym = str(d["symbol"].iloc[0])
        _add(f"WS16|spec_a|{sym}", s, family="WS16-SPEC", scope="asset", asset=sym, src=[f], **common)
    vo = C.load_voltf()
    stem = C.CACHE / "voltf_grid_L_4h_exit"
    _add("VOLTF|ew4h|pooled", vo["r"].dropna(), family="VOLTF", parent="VOLTF (CMP exit-booked)", scope="pooled",
         asset="crypto perps L", tf="4h", cal="crypto", units="R per day", src=[stem.with_suffix(".bin"), stem.with_suffix(".json")],
         n_parent=105, note="105-rule 4h grid, ungated, EW over rules")
    wk = C.load_wkmmr()
    _add("WKMMR|R*_F0|pooled", wk["r"].dropna(), family="WKMMR", parent="WKMMR R* (CMP)", scope="pooled",
         asset="TradFi perps on Bybit", tf="weekend", cal="weekly", units="return on lot notional",
         src=sorted((R / "wkmmr").glob("rep.parquet")), n_parent="WKMMR grid", note="weekend MM, booked Sunday")
    try:
        xs = C.load_xsew()
        for k in ("xsew_h0", "xsew_f2", "xsmom30"):
            _add(f"XSEW|{k}|pooled", xs[k]["r"].dropna(), family="XSEW", parent="XSEW (CMP)", scope="pooled", asset="crypto L",
                 tf="1d", cal="crypto", units="return on capital", src=sorted((R / "xsew" / "books").glob("**/*"))[:1] or [R / "xsew" / "eval.json"],
                 n_parent=3015, note="net of fees + funding")
    except Exception as e:  # noqa: BLE001
        print("xsew skipped:", e, file=sys.stderr)


def trb() -> None:
    for tf in ("1d", "4h"):
        f = R / "trb" / f"books_{tf}.npz"
        z = np.load(f)
        day = pd.to_datetime(z["ts"], unit="ms").normalize()
        for c in ("hrp", "erc"):
            s = pd.Series(z[c], index=day).groupby(level=0).sum()
            _add(f"TRB|{c}|{tf}", s, family="TRB", parent="TRB (H-TRB-2..4)", scope="pooled", asset="crypto pairs/perps",
                 tf=tf, cal="crypto", units="net return (lev x ret - funding - cost)", src=[f], n_parent="TRB 8 rows",
                 note="crypto trend book, allocator " + c)


def rvx() -> None:
    f = R / "rvx" / "h3_books.npz"
    z = np.load(f)
    day = pd.to_datetime(z["ts"], unit="ms").normalize()
    for c in ("book_trx", "book_W", "overlay_W"):
        s = pd.Series(z[c], index=day).groupby(level=0).sum()
        _add(f"RVX|{c}", s, family="RVX", parent="RVX (H-RVX-3)", scope="pooled", asset="crypto perps", tf="4h", cal="crypto",
             units="net return", src=[f], n_parent="RVX", note="TRB EW 4h book with vol-forecast risk scaling")


def optx() -> None:
    f = R / "optx" / "weekly.parquet"
    w = pd.read_parquet(f)
    idx = pd.to_datetime(w["week"]) + pd.Timedelta(days=7)        # weekly P&L Fri->Fri booked at the END Friday
    for c in [c for c in w.columns if c not in ("week", "segment")]:
        kind = c.split("_")[0]
        coin = c.split("_")[1]
        tf = c.split("_")[2] if c.count("_") == 2 else "1w"
        fam = "OPTX-SHORTVOL" if kind in ("S1", "S2", "S3", "S1z", "C5") else "OPTX-TREND"
        flags = ("short_vol", "taker_hedge_registered; maker_hedge_is_hypothesis") if fam == "OPTX-SHORTVOL" else ()
        _add(f"OPTX|{c}", pd.Series(w[c].to_numpy(), index=idx).dropna(), family=fam, parent="OPTX (H-OPTX-1..5)",
             scope="asset", asset=coin, tf=tf, cal="weekly", units="% of USD 250k cell capital per week", src=[f], n_parent=32,
             flags=flags, note="Deribit options at real prices, base costs")


def volx() -> None:
    f = R / "volx" / "stream.parquet"
    v = pd.read_parquet(f)
    for var, g in v.groupby("variant"):
        _add(f"VOLX|{var}", g.set_index(pd.to_datetime(g["day"]))["ret"], family="VOLX", parent="VOLX (H-VOLX-*)", scope="asset",
             asset=var.split("_")[0], tf="1d", cal="crypto", units="return on capital", src=[f], n_parent=24,
             flags=("short_vol", "daily_hedge"), note="selected always-short 7d straddle, once-daily hedge")


def carry() -> None:
    for f in sorted((R / "carry" / "streams").glob("*.parquet")):
        s = pd.read_parquet(f)
        ser = pd.Series(s["net"].to_numpy(), index=[_i2d(i) for i in s["day"]])
        _add(f"CARRY|{f.stem}", ser, family="CARRY", parent="CARRY-F (H-CARRY-*)", scope="pooled", asset="crypto spot-perp",
             tf="8h", cal="crypto", units="return on capital", src=[f], n_parent=8, note="funding carry with real spot hedge, all costs")


def port_ext() -> None:
    for k in ("ext_carry", "ext_xs_mom", "ext_ix_quality"):
        f = R / "port" / f"{k}.parquet"
        s = pd.read_parquet(f)
        _add(f"PORT|{k}", pd.Series(s["r"].to_numpy(), index=pd.to_datetime(s["date"])), family="PORT-EXT",
             parent="PORT (H-PORT-1,3)", scope="pooled", asset="crypto", tf="1d", cal="crypto", units="return on capital",
             src=[f], n_parent=1000)


def cotx() -> None:
    f = R / "cotx" / "books_daily.parquet"
    b = pd.read_parquet(f)
    if "date" in b.columns:
        b = b.set_index("date")
    for c in b.columns:
        s = b[c]
        nz = s[s != 0]
        if nz.empty:
            continue
        _add(f"COTX|{c}|pooled", s.loc[nz.index[0]:], family="COTX", parent="COTX (H-COTX-1..9)", scope="pooled",
             asset="CFTC futures", tf="1d", cal="tradfi", units="R per day", src=[f], n_parent=250,
             note="positioning fade / follow books")
    rep = ROOT / "research" / "reports" / "cotx_2026-12-22"
    for tf in sorted(rep.glob("trades_*.csv")):
        name = tf.stem.replace("trades_", "")
        h = int(name.split("-h")[-1])
        t = pd.read_csv(tf, parse_dates=["entry"])
        t["exit"] = t["entry"] + pd.offsets.BDay(h)
        t = t[t["exit"] <= AS_OF]                       # a trade whose exit is after the as-of has no realised R yet
        for cls, g in t.groupby("cls"):
            s = g.groupby("exit")["R"].sum()
            _add(f"COTX|{name}|cls|{cls}", s, family="COTX", parent="COTX (H-COTX-6 books)", scope="class", asset=cls, tf="1d",
                 cal="tradfi", units="R per trade, booked at entry + h bdays", src=[tf], n_parent=250)


def xseq() -> None:
    f = R / "xseq" / "book_daily.parquet"
    b = pd.read_parquet(f).set_index("date")
    for c in [c for c in b.columns if c.endswith("_net") and c != "baseline_net"]:
        s = b[c]
        nz = s[s != 0]
        if nz.empty:
            continue
        _add(f"XSEQ|{c}", s.loc[nz.index[0]:], family="XSEQ", parent="XSEQ (H-XSEQ-1, S1)", scope="pooled", asset="US equities",
             tf="1d", cal="tradfi", units="net return", src=[f], n_parent="XSEQ S1 (DSR T 548)")


def relx() -> None:
    f = R / "relx_r3a" / "ssc_daily.parquet"
    b = pd.read_parquet(f)
    idx = [_i2d(i) for i in b["day"]]
    for c in [c for c in b.columns if c != "day"]:
        _add(f"RELX|ssc|{c}", pd.Series(b[c].to_numpy(), index=idx), family="RELX", parent="RELX R3a (H-RELX-*)", scope="pooled",
             asset="crypto pairs", tf="1h", cal="crypto", units="net return", src=[f], n_parent="RELX r3a")


def fundx() -> None:
    f = R / "fundx" / "portfolio_wf.parquet"
    b = pd.read_parquet(f)
    idx = pd.to_datetime(b["D"])
    for c in ("ls_net", "lo_net", "iv_net"):
        _add(f"FUNDX|{c}", pd.Series(b[c].to_numpy(), index=idx), family="FUNDX", parent="FUNDX portfolio WF (H-FUNDX-*)",
             scope="pooled", asset=f"{int(b['n_assets'].median())} assets", tf="1M", cal="monthly", units="net monthly return",
             src=[f], n_parent="FUNDX")


LOADERS = [trendsr, xta, specs, trb, rvx, optx, volx, carry, port_ext, cotx, xseq, relx, fundx]


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in LOADERS:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"loader {fn.__name__} failed: {e!r}", file=sys.stderr)
            raise
    rows = []
    for sid, s in _SER.items():
        rows.append(pd.DataFrame({"sid": sid, "date": s.index, "r": s.to_numpy()}))
    long = pd.concat(rows, ignore_index=True)
    long.to_parquet(OUT / "streams.parquet", index=False)
    man = {"n_streams": len(_META), "files": _FILES, "streams": list(_META.values())}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    fam = pd.Series([m["family"] for m in _META.values()]).value_counts().to_dict()
    scope = pd.Series([m["scope"] for m in _META.values()]).value_counts().to_dict()
    print(json.dumps({"n": len(_META), "families": fam, "scopes": scope}, indent=1))
    return man


XVB_PICKS = [("N1", "default"), ("N1", "core_x0.5_seod"), ("N1", "zab"), ("Q1", "core_x0.5_seod"), ("Q1", "zab"),
             ("S1", "default"), ("S1", "zab")]
XVB_ASSET = {"N1": "NAS100 (1m, NQ costs)", "Q1": "QQQ (1h)", "S1": "SPX500 (1m, ES costs)"}


def build_xvb() -> dict:
    """Addendum c (c5755b1): the 7 XVB per-instrument streams, written beside (not into) the registered U files."""
    _META.clear(); _SER.clear(); _FILES.clear()
    for tier, var in XVB_PICKS:
        f = R / "xvb" / "daily" / f"{tier}.parquet"
        d = pd.read_parquet(f)
        d = d[d.variant == var]
        _add(f"XVB|{tier}|{var}", pd.Series(d["R"].to_numpy(), index=pd.to_datetime(d["date"])), family="XVB",
             parent="XVB (H-XVB-1..12, 6b)", scope="asset", asset=XVB_ASSET[tier], tf=tier[1:] + ("m" if tier != "Q1" else "h"),
             cal="tradfi", units="net R per day (0.2 ATR risk; 1 ATR for EOD / zab variants)", src=[f], n_parent=408,
             note="Podhajsky ATR breakout family; random-entry null p 0.30 (N1 default)")
    rows = [pd.DataFrame({"sid": k, "date": v.index, "r": v.to_numpy()}) for k, v in _SER.items()]
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "streams_xvb.parquet", index=False)
    man = {"n_streams": len(_META), "files": _FILES, "streams": list(_META.values())}
    (OUT / "manifest_xvb.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: (m["first"], m["last"], m["n_nonzero"]) for k, m in _META.items()}, indent=1))
    return man


def load(extra: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide daily frame (NaN outside each stream's span) and the meta table; extra=True adds the addendum-c XVB streams."""
    long = pd.read_parquet(OUT / "streams.parquet")
    metas = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))["streams"]
    if extra:
        long = pd.concat([long, pd.read_parquet(OUT / "streams_xvb.parquet")], ignore_index=True)
        metas += json.loads((OUT / "manifest_xvb.json").read_text(encoding="utf-8"))["streams"]
    wide = long.pivot(index="date", columns="sid", values="r").sort_index()
    wide = wide.reindex(pd.date_range(wide.index[0], wide.index[-1], freq="D"))
    meta = pd.DataFrame(metas).set_index("sid")
    return wide[meta.index], meta


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
    elif len(sys.argv) > 1 and sys.argv[1] == "build_xvb":
        build_xvb()
