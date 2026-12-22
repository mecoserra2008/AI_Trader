"""MODX stage 2C: gate trials on spec A trades of the 15 universe-L symbols not used in stage 1 (H-MODX-30 / 31).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage2_gate build <SYM>   # 4h series cache
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage2_gate fit <SYM>     # G2-r HMM + K-LL-z-mle per fold

Gates (registered): G-VOL = stage-1 R-HMM-G2-r learned state gate; G-PB-K = keep iff side x K-LL-z-mle drift < 0;
G-PB-EMA = keep iff side x (log c - EMA20 log c) / sigma_next < 0. Evaluation exactly as H-MODX-5.
"""

from __future__ import annotations

import pickle
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import models as Mo
from ai_trader.research.modx import stage1 as S
from ai_trader.research.modx import stage1_analyse as A
from ai_trader.research.modx.stage2_clf import _ema

EXTRA = ["LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT",
         "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
OUT = D.OUT / "stage2" / "gate"
GATES = ("G-VOL", "G-PB-K", "G-PB-EMA")
N_GATE = 235


def build(sym: str) -> None:
    from ai_trader.research.frame import market_frame

    p = D.CACHE / f"{sym}_4h.parquet"
    if p.exists():
        return
    lk = D._narrow_lake()
    lk.con.execute("SET memory_limit = '180MB'")
    lk.con.execute("SET threads = 1")
    f = market_frame(sym, "4h", datetime(2026, 12, 22, tzinfo=UTC), funding=False, oi=False, lake=lk)
    d = D._finish(f, 6, f["close_ts"].dt.epoch("ms").to_numpy())
    d.write_parquet(p)
    print(sym, d.height, flush=True)


def folds_for(d: pl.DataFrame):
    cms = d["close_ms"].to_numpy()
    label_ms = np.r_[cms[1:], np.iinfo(np.int64).max]
    yz = d["fwd_ret"].to_numpy() / d["sigma_next"].to_numpy()
    warm = np.isfinite(d["s_zoo"].to_numpy()) & np.isfinite(yz) & np.isfinite(d["z"].to_numpy())
    first = int(np.argmax(warm))
    out = []
    for f in H.walk_forward(label_ms, S.TEST_STARTS["crypto_4h"], horizon=1, embargo=S.EMBARGO, min_train=S.MIN_TRAIN["4h"]):
        tr = f.train[f.train >= first]
        te = f.test[warm[f.test]]
        if len(tr) >= S.MIN_TRAIN["4h"] and len(te):
            out.append((f, tr, te))
    return out, first


def ema_dev(d: pl.DataFrame) -> np.ndarray:
    lc = np.log(d["close"].to_numpy())
    return (lc - _ema(lc, 20)) / d["sigma_next"].to_numpy()


def fit(sym: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{sym}.pkl"
    if p.exists():
        return
    d = D.load(sym, "4h")
    I = S.inputs(d)
    fl, first = folds_for(d)
    res = {"close_ms": d["close_ms"].to_numpy(), "folds": {}, "info": []}
    for f, tr, te in fl:
        fit_hi = tr[-1] + 2
        t0 = time.time()
        g = Mo.HMM(2, "g", n_starts=5, seed=S.SEED).fit(I["o"]["r"][first:fit_hi])
        filt = g.filtered(I["o"]["r"][first:])
        state = np.full(len(d), -1, np.int8)
        state[first:] = np.argmax(filt, 1)
        k = Mo.LocalLevel("mle").fit(I["o"]["z"][first:fit_hi])
        mix, _ = k.predict(I["o"]["z"][first:])
        drift = np.full(len(d), np.nan)
        drift[first:] = mix.m[:, 0]
        res["folds"][f.name] = {"segment": f.segment, "test_rows": te, "t0": int(res["close_ms"][te[0]]),
                                "G-VOL": state, "G-PB-K": drift.astype(np.float32)}
        res["info"].append({"fold": f.name, "secs": round(time.time() - t0, 1), "hmm": S._jsonable(g.info), "kll": S._jsonable(k.info)})
    res["G-PB-EMA"] = ema_dev(d).astype(np.float32)
    with open(p, "wb") as fh:
        pickle.dump(res, fh)
    print(sym, "folds", list(res["folds"]), flush=True)


def stage1_like(sym: str) -> dict:
    """Same structure for a stage-1 symbol (information only): states / drift from the stage-1 pickles."""
    d = D.load(sym, "4h")
    with open(S.OUT / f"{sym}_4h.pkl", "rb") as fh:
        r = pickle.load(fh)
    fl, _ = folds_for(d)
    res = {"close_ms": d["close_ms"].to_numpy(), "folds": {}, "G-PB-EMA": ema_dev(d).astype(np.float32)}
    for f, tr, te in fl:
        g = r["full"].get(("R-HMM-G2-r", f.name))
        k = r["full"].get(("K-LL-z-mle", f.name))
        if g is None or k is None:
            continue
        res["folds"][f.name] = {"segment": f.segment, "test_rows": te, "t0": int(res["close_ms"][te[0]]),
                                "G-VOL": g["state"], "G-PB-K": k["drift"]}
    return res


def evaluate(syms: list[str], loader) -> dict:
    trades = pl.read_parquet(D.ROOT / "data" / "research" / "xta" / "trades_crypto.parquet")
    recs, match, skipped = [], {}, {}
    for sym in syms:
        try:
            res = loader(sym)
        except FileNotFoundError:
            skipped[sym] = "no series / fit"
            continue
        if not res["folds"]:
            skipped[sym] = "no fold with >= 3000 training bars"
            continue
        cms = res["close_ms"]
        t = trades.filter(pl.col("sym") == sym)
        em = t["entry_ms"].to_numpy()
        idx = np.searchsorted(cms, em)
        okm = (idx < len(cms)) & (cms[np.minimum(idx, len(cms) - 1)] == em)
        match[sym] = [int(okm.sum()), int(len(okm))]
        rows_ = [dict(x, row=int(i)) for x, i, o in zip(t.to_dicts(), idx, okm) if o]
        fold_of = {}
        for fname, fo in res["folds"].items():
            for rr in fo["test_rows"]:
                fold_of[int(rr)] = fname
        for fname, fo in res["folds"].items():
            t0 = fo["t0"]
            st = fo["G-VOL"]
            if st is not None:
                stat = defaultdict(list)
                for x in rows_:
                    if x["exit_ms"] < t0 and st[x["row"]] >= 0:
                        stat[int(st[x["row"]])].append(x["R"])
                keep_states = set(range(int(st.max()) + 1))
                big = {k: np.mean(v) for k, v in stat.items() if len(v) >= 20}
                if big and any(m > 0 for m in big.values()):
                    keep_states = {k for k in keep_states if (k not in big) or big[k] > 0}
            for x in rows_:
                if fold_of.get(x["row"]) != fname:
                    continue
                s_ = int(st[x["row"]]) if st is not None else -1
                kv = (s_ in keep_states) if s_ >= 0 else True
                dk = float(fo["G-PB-K"][x["row"]])
                de = float(res["G-PB-EMA"][x["row"]])
                for gname, keep in (("G-VOL", kv), ("G-PB-K", bool(np.isfinite(dk) and x["side"] * dk < 0)),
                                    ("G-PB-EMA", bool(np.isfinite(de) and x["side"] * de < 0))):
                    recs.append((gname, fname, fo["segment"], sym, x["entry_day"], x["R"], keep))
    g = pl.DataFrame(recs, schema=["gate", "fold", "segment", "sym", "day", "R", "keep"], orient="row")
    out = {"n_trades_matched": match, "skipped": skipped, "gates": {}}
    srs = []
    for gate in GATES:
        o = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            s = g.filter((pl.col("gate") == gate) & (pl.col("segment") == seg)).sort("day")
            if s.height == 0:
                continue
            R, K, day = s["R"].to_numpy(), s["keep"].to_numpy(), s["day"].to_numpy()
            o[seg] = {"n": int(len(R)), "share_kept": float(K.mean()), "mean_all": float(R.mean()),
                      "mean_kept": float(R[K].mean()) if K.any() else None, "mean_rej": float(R[~K].mean()) if (~K).any() else None,
                      "sum_all": float(R.sum()), "sum_kept": float(R[K].sum()), **A.boot_delta(R, K, day),
                      "sharpe_kept": H.sharpe(R[K]) if K.sum() > 2 else None}
            if seg == "llm_in_sample" and K.sum() > 2:
                srs.append(H.sharpe(R[K]))
        out["gates"][gate] = o
    sr_var = max(float(np.nanvar(srs)), 0.0012) if srs else 0.0012          # floor: stage-1 cross-gate variance (0.0012)
    for gate in GATES:
        s = g.filter((pl.col("gate") == gate) & (pl.col("segment") == "llm_in_sample") & pl.col("keep")).sort("day")
        if s.height > 10:
            out["gates"][gate]["dsr_kept_is"] = H.dsr(s["R"].to_numpy(), N_GATE, sr_var)
    p_is = {k: v.get("llm_in_sample", {}).get("p_le0", 1.0) for k, v in out["gates"].items()}
    p_neg = {k: 1 - v.get("llm_in_sample", {}).get("p_le0", 0.0) for k, v in out["gates"].items()}
    out["holm_is"], out["holm_is_neg"] = H.holm(p_is), H.holm(p_neg)
    ho = {k: v.get("clean_holdout", {}).get("p_le0", 1.0) for k, v in out["gates"].items()}
    out["holm_ho"] = H.holm(ho)
    out["sr_var"] = sr_var
    verdict = {}
    for gate, v in out["gates"].items():
        a, b = v.get("llm_in_sample", {}), v.get("clean_holdout", {})
        sup = (out["holm_is"][gate] < 0.05 and b.get("delta", -1) > 0 and b.get("p_le0", 1) < 0.05
               and (a.get("mean_kept") or -1) > 0 and (b.get("mean_kept") or -1) > 0)
        con = out["holm_is_neg"][gate] < 0.05 and a.get("delta", 0) < 0
        verdict[gate] = "supports" if sup else ("contradicts" if con else "inconclusive")
    out["verdict"] = verdict
    return out


def _load_extra(sym: str) -> dict:
    with open(OUT / f"{sym}.pkl", "rb") as fh:
        return pickle.load(fh)


def analyse() -> dict:
    return {"primary_15": evaluate(EXTRA, _load_extra), "info_8": evaluate(D.CRYPTO, stage1_like)}


if __name__ == "__main__":
    cmd, sym = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    {"build": build, "fit": fit}[cmd](sym)
