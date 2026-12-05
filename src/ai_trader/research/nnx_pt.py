"""NNX pre-trained track (H-NNX-12/13/14, H-NNX-20 data; H-NNX-15 gate). Project-venv side: exports windows, launches
the isolated-venv runner (scripts/nnx_kronos_runner.py) chunk by chunk with a timeout and restart (upstream issue #403),
then scores. Resumable: a chunk whose output exists is skipped.

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.nnx_pt export
    ... run sample | embed       (each chunk under governor.py run --mb 1000 --slots light --threads 2)
    ... evaluate [--record]      H-NNX-12/13 (zero-shot), H-NNX-14 (embeddings + NNX-Q head)

Origins: 8 symbols (BTC ETH SOL XRP DOGE BNB ADA LINK). Window = the 512 1h bars ending at bar t-1 (OHLCV + turnover as
'amount'), all 512 present (else the origin is skipped). Sampling origins: 00:00 UTC every K_DAYS-th day from 2025-09-10
(K_DAYS from the timing rule: the smallest k with ceil(451 / k) x 8 x s <= 8 CPU-hours; first timing 125 s per origin on
2026-12-04 (one window, memory-capped), re-timed on the first 4-window chunk at 71.4 s -> k = 10, before any outcome). Embedding origins: every 4 h, every day, 2025-09-10 .. 2026-12-04.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research import nnx_data as D

SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT")
START = datetime(2025, 9, 10, tzinfo=UTC)
END = datetime(2026, 12, 4, tzinfo=UTC)  # last origin day (labels end 2026-12-05 00:00)
CTX = 512
N_SAMPLES = 32
PRED = 24
SEC_PER_ORIGIN = 71.4  # measured: 285.7 s for the first 4-window chunk (16-sample passes), 2026-12-04 22:36 UTC
BUDGET_S = 8 * 3600
VENV_PY = Path(r"C:\Users\Asus\nnx_venv\Scripts\python.exe")
HOUR = 3600 * 1_000_000


def k_days() -> int:
    n_days = (END - START).days + 1
    for k in range(1, n_days + 1):
        if math.ceil(n_days / k) * len(SYMS) * SEC_PER_ORIGIN <= BUDGET_S:
            return k
    return n_days


def kdir() -> Path:
    p = D.cache() / "kronos"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _bars(sym: str):
    import polars as pl

    from ai_trader.research.frame import market_frame

    f = market_frame(sym, "1h", D.AS_OF, funding=False, oi=False).sort("event_ts")
    ts = f["event_ts"].dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    X = f.select("open", "high", "low", "close", "volume", "turnover").to_numpy().astype(np.float64)
    return ts, X


def windows(ts: np.ndarray, X: np.ndarray, origins_us: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each origin t: the CTX bars with event_ts in [t - CTX h, t - 1 h]; kept only if all present and finite."""
    pos = {int(t): i for i, t in enumerate(ts)}
    keep, Xs, Ts = [], [], []
    for t in origins_us:
        j = pos.get(int(t) - HOUR)
        if j is None or j < CTX - 1:
            continue
        sl = slice(j - CTX + 1, j + 1)
        if ts[sl][0] != int(t) - CTX * HOUR or not np.all(np.isfinite(X[sl])) or np.any(X[sl][:, :4] <= 0):
            continue
        keep.append(int(t))
        Xs.append(X[sl])
        Ts.append(ts[sl])
    if not keep:
        return np.zeros(0, dtype=np.int64), np.zeros((0, CTX, 6)), np.zeros((0, CTX), dtype=np.int64)
    return np.array(keep, dtype=np.int64), np.stack(Xs), np.stack(Ts)


def origins(kind: str) -> np.ndarray:
    s = int(START.timestamp() * 1e6)
    days = (END - START).days + 1
    if kind == "sample":
        k = k_days()
        return np.array([s + d * 24 * HOUR for d in range(0, days, k)], dtype=np.int64)
    return np.array([s + h * HOUR for h in range(0, days * 24, 4)], dtype=np.int64)


def _bars_cached(sym: str) -> tuple[np.ndarray, np.ndarray]:
    p = kdir() / f"bars_{sym}.npz"
    if not p.is_file():
        ts, X = _bars(sym)
        np.savez(p, ts=ts, X=X)
    d = np.load(p)
    return d["ts"], d["X"]


def plan() -> dict:
    """Chunk plan: list of (kind, chunk id, symbol index, origins). Inputs are materialised just before each run."""
    p = kdir() / "plan.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    info = {"k_days": k_days(), "symbols": list(SYMS), "chunks": []}
    for kind, per in (("sample", 4), ("embed", 256)):
        org = origins(kind)
        n = 0
        for j, sym in enumerate(SYMS):
            ts, X = _bars_cached(sym)
            keep, _, _ = windows(ts, X, org)
            for c0 in range(0, len(keep), per):
                info["chunks"].append({"kind": kind, "id": f"{kind}_{n:04d}", "sym": j, "origins": [int(x) for x in keep[c0:c0 + per]]})
                n += 1
    p.write_text(json.dumps(info), encoding="utf-8")
    return info


def export() -> dict:
    info = plan()
    summ = {}
    for c in info["chunks"]:
        summ.setdefault(c["kind"], [0, 0])
        summ[c["kind"]][0] += 1
        summ[c["kind"]][1] += len(c["origins"])
    print(json.dumps({"k_days": info["k_days"], "chunks_windows": summ}), flush=True)
    return info


def make_input(c: dict, path: Path) -> None:
    ts, X = _bars_cached(SYMS[c["sym"]])
    org = np.array(c["origins"], dtype=np.int64)
    keep, Xs, Ts = windows(ts, X, org)
    assert np.array_equal(keep, org)
    yts = org[:, None] + np.arange(PRED)[None, :] * HOUR if c["kind"] == "sample" else org[:, None]
    seed = (c["sym"] * 1_000_003 + org // HOUR) % (2**31 - 1)
    np.savez(path, X=Xs.astype(np.float32), ts=Ts.astype(np.int64), yts=yts.astype(np.int64), seed=seed,
             sym=np.full(len(org), c["sym"], dtype=np.int16), origin=org, n_samples=N_SAMPLES, pred_len=PRED, chunk=16)


def run(kind: str, timeout_s: int | None = None) -> None:
    root = Path(__file__).resolve().parents[3]
    gov = [sys.executable, str(root / "scripts" / "ops" / "governor.py"), "run", "--mb", "1000", "--slots", "light",
           "--threads", "2", "--name", "nnx"]
    runner = str(root / "scripts" / "nnx_kronos_runner.py")
    log = kdir() / f"{kind}_run.jsonl"
    chunks = [c for c in plan()["chunks"] if c["kind"] == kind]
    # fixed seeded order (outcome-free) so that a partial run covers symbols and both segments evenly
    order = np.random.default_rng(20261205).permutation(len(chunks))
    for c in (chunks[i] for i in order):
        out = kdir() / f"{c['id']}_out.npz"
        if out.is_file():
            continue
        inp = kdir() / f"{c['id']}_in.npz"
        make_input(c, inp)
        to = timeout_s or (int(len(c["origins"]) * SEC_PER_ORIGIN * 8) + 600 if kind == "sample" else 4 * 3600)
        for attempt in (1, 2):
            t0 = time.time()
            try:
                r = subprocess.run([*gov, "--", str(VENV_PY), runner, kind, str(inp), str(out)], timeout=to, capture_output=True, text=True)
                ok = r.returncode == 0 and out.is_file()
                err = (r.stderr or "")[-400:]
            except subprocess.TimeoutExpired:
                ok, err = False, f"timeout {to}s (restart)"
            rec = {"chunk": c["id"], "n": len(c["origins"]), "attempt": attempt, "ok": ok, "sec": round(time.time() - t0, 1),
                   "err": None if ok else err, "utc": datetime.now(UTC).isoformat(timespec="seconds")}
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if ok:
                break
        inp.unlink(missing_ok=True)


# ------------------------------------------------------------------ evaluation


def _load_chunks(kind: str) -> dict:
    parts = []
    for c in plan()["chunks"]:
        if c["kind"] != kind:
            continue
        out = kdir() / f"{c['id']}_out.npz"
        if not out.is_file():
            continue
        b = np.load(out)
        org = np.array(c["origins"], dtype=np.int64)
        ts, X = _bars_cached(SYMS[c["sym"]])
        pos = np.searchsorted(ts, org - HOUR)
        d = {"sym": np.full(len(org), c["sym"], dtype=np.int16), "origin": org, "last_close": X[pos, 3]}
        if kind == "sample":
            d["close"] = b["paths"][..., 3]
        else:
            d["acts"] = b["acts"]
        parts.append(d)
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def panel_lookup(P: dict, sym_idx: np.ndarray, org: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ti, ni) of the nnx panel for (symbol in SYMS order, origin)."""
    syms = P["symbols"].tolist()
    ni = np.array([syms.index(SYMS[int(j)]) for j in sym_idx])
    ti = np.searchsorted(P["ts"], org)
    ok = (ti < len(P["ts"])) & (P["ts"][np.minimum(ti, len(P["ts"]) - 1)] == org)
    return np.where(ok, ti, -1), ni


def evaluate(record: bool = False) -> dict:
    from ai_trader.ml import nnx as nx
    from ai_trader.research import nnx_study as ns

    P = D.load_panel()
    C = ns.collect(P)
    S = _load_chunks("sample")
    ti, ni = panel_lookup(P, S["sym"], S["origin"])
    ok = ti >= 0
    res: dict = {"n_origins": int(ok.sum()), "k_days": k_days(), "by_h": {}}
    # NNX-Q / B0 parameters on the same rows (walk-forward test rows)
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(C["ti"], C["ni"], strict=True))}
    cidx = np.array([key.get((int(a), int(b)), -1) for a, b in zip(ti, ni, strict=True)])
    s = P["s"][np.maximum(ti, 0), ni].astype(float)
    lastc = S["last_close"]
    for k, h in enumerate(D.H):
        z = P["Z"][np.maximum(ti, 0), ni, k].astype(float)
        m = ok & np.isfinite(z) & (cidx >= 0) & (S["origin"] + h * HOUR <= ns.LABEL_END)
        with np.errstate(all="ignore"):
            zs = np.log(np.maximum(S["close"][:, :, h - 1], 1e-12) / lastc[:, None]) / (np.sqrt(h) * s[:, None])
        idx = np.nonzero(m)[0]
        ens = zs[idx]
        crps_k = nx.fair_crps(ens, z[idx])
        ci = cidx[idx]
        nu = C["_b0"][C["qi"][ci], k, 0]
        sc = C["_b0"][C["qi"][ci], k, 1] * np.sqrt(np.exp(C["lfac"][ci, k]))
        crps_0 = np.array([nx.t_crps(np.array([z[i]]), nu[j], sc[j])[0] for j, i in enumerate(idx)])
        qk = np.quantile(ens, nx.TAUS, axis=1).T
        qs_k = nx.qs(z[idx], qk)
        qs_0 = nx.qs(z[idx], ns.b0_q(C, k, ci))
        qs_n = nx.qs(z[idx], C["qN"][ci, k])
        qs_1 = nx.qs(z[idx], C["_b1"][C["qi"][ci], k])
        pu = (np.sum(ens > 0, axis=1) + 0.5) / (ens.shape[1] + 1)
        yu = (z[idx] > 0).astype(float)
        org = S["origin"][idx]
        seg = {}
        for sg in ns.SEGS:
            mm = ns.seg_mask(org, h, sg)
            if mm.sum() < 5:
                seg[sg] = {"n": int(mm.sum())}
                continue
            mean_path = np.mean(ens[mm], axis=1)
            from scipy.stats import spearmanr

            seg[sg] = {"n": int(mm.sum()), "days": int(len(np.unique(org[mm] // (24 * HOUR)))),
                       "crps_kronos": float(crps_k[mm].mean()), "crps_b0": float(crps_0[mm].mean()),
                       "kronos_minus_b0_crps": ns.paired(crps_k[mm] - crps_0[mm], org[mm]),
                       "qs": {"kronos": float(qs_k[mm].mean()), "b0": float(qs_0[mm].mean()), "nnxq": float(qs_n[mm].mean()), "b1": float(qs_1[mm].mean())},
                       "brier_half_minus_kronos": ns.paired(0.25 - (pu[mm] - yu[mm]) ** 2, org[mm]),
                       "brier_kronos": float(np.mean((pu[mm] - yu[mm]) ** 2)), "ic_mean_path": float(spearmanr(mean_path, z[idx][mm]).statistic),
                       "kronos_sd_z": float(np.mean(np.std(ens[mm], axis=1))), "b0_sd_z": float(np.mean(sc[mm] * np.sqrt(nu[mm] / (nu[mm] - 2))))}
        res["by_h"][h] = seg
    out = {"zero_shot": res}
    out["pvals"] = {}
    for sg in ns.SEGS:
        bh = out["zero_shot"]["by_h"]
        try:
            p12 = max(bh[h][sg]["kronos_minus_b0_crps"]["p_lt"] for h in D.H)
            c12 = 3 * min(bh[h][sg]["kronos_minus_b0_crps"]["p_gt"] for h in D.H)
            ps13 = {h: bh[h][sg]["brier_half_minus_kronos"]["p_gt"] for h in D.H}
            hb = min(ps13, key=ps13.get)
            p13, c13 = min(1.0, 3 * ps13[hb]), max(bh[h][sg]["brier_half_minus_kronos"]["p_lt"] for h in D.H)
            out["pvals"][sg] = {"H-NNX-12": {"hp": p12, "cp": min(1.0, c12), "side": all(bh[h][sg]["kronos_minus_b0_crps"]["mean"] < 0 for h in D.H)},
                                "H-NNX-13": {"hp": p13, "cp": c13, "best_h": hb,
                                             "side_by_h": {h: bh[h][sg]["brier_half_minus_kronos"]["mean"] > 0 for h in D.H}}}
        except KeyError:
            out["pvals"][sg] = {}
    out["h14"] = h14(P, C)
    out["verdicts"] = pt_verdicts(out)
    (ns.outdir() / "pt_results.json").write_text(json.dumps(ns._clean(out), indent=1), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        for hid, v in out["verdicts"].items():
            for sg in ns.SEGS:
                rec(hid, sg, v[sg]["verdict"], ns._clean({k: v[sg].get(k) for k in ("p", "holm_p", "p_contra", "estimates", "reason")}),
                    note="NNX stage 2, nnx_pt; Holm within nnx_pt per segment (H-NNX-15 not run: excluded from Holm)",
                    data="Kronos-mini@f4e68697 + Tokenizer-2k@26966d00 (safetensors, sha256 verified), code shiyu-coder/Kronos@67b630e; "
                         "8 symbols; sampling origins 00:00 UTC every %d days 2025-09-10..2026-12-04" % k_days())
    return out


def pt_verdicts(out: dict) -> dict:
    from ai_trader.ml import nnx as nx

    pv = {sg: dict(out["pvals"].get(sg, {})) for sg in ("llm_in_sample", "clean_holdout")}
    for sg in pv:
        h = out["h14"].get(sg, {})
        if h:
            pv[sg]["H-NNX-14"] = {"hp": h["hp"], "cp": h["cp"], "side": h["side"]}
    hol = {sg: nx.holm({k: v["hp"] for k, v in pv[sg].items()}) for sg in pv}
    V = {}
    for hid in ("H-NNX-12", "H-NNX-13", "H-NNX-14"):
        V[hid] = {}
        for sg in ("llm_in_sample", "clean_holdout"):
            v = pv[sg].get(hid)
            if not v:
                V[hid][sg] = {"verdict": "inconclusive", "reason": "not enough rows"}
                continue
            if hid == "H-NNX-13":
                side = pv["llm_in_sample"][hid]["side_by_h"][v["best_h"]] if sg == "clean_holdout" else v["side_by_h"][v["best_h"]]
            else:
                side = pv["llm_in_sample"][hid]["side"]
            verdict = "supports" if hol[sg][hid] < 0.05 and side else ("contradicts" if v["cp"] < 0.05 else "inconclusive")
            est = out["h14"][sg]["by_h"] if hid == "H-NNX-14" else {h: out["zero_shot"]["by_h"][h][sg] for h in D.H}
            V[hid][sg] = {"verdict": verdict, "p": v["hp"], "holm_p": hol[sg][hid], "p_contra": v["cp"], "estimates": est}
    V["H-NNX-15"] = {sg: {"verdict": "inconclusive", "reason": "not run: gate (granite-tsfm 0.3.12 requires torch 2.11.0 and "
                          "safetensors 0.8.0 / setuptools 81: it would downgrade the pinned torch 2.15.0)"} for sg in ("llm_in_sample", "clean_holdout")}
    return V


def h14(P: dict, C: dict) -> dict:
    """NNX-Q (search config, 3 seeds) trained on 2025-09-10 .. 2026-06-30 minus 24 h embargo with / without the PCA-16 of
    Kronos-mini's final state; evaluated on clean_holdout; llm_in_sample = 3-fold blocked purged CV inside the window."""
    from ai_trader.ml import nnx as nx
    from ai_trader.research import nnx_study as ns

    E = _load_chunks("embed")
    if not E:
        return {"status": "no embeddings"}
    ti, ni = panel_lookup(P, E["sym"], E["origin"])
    ok = ti >= 0
    ti, ni, acts, org = ti[ok], ni[ok], E["acts"][ok, -1, :].astype(np.float64), E["origin"][ok]
    zok = np.isfinite(P["Z"][ti, ni, 0]) & P["present"][ti, ni]
    ti, ni, acts, org = ti[zok], ni[zok], acts[zok], org[zok]
    X = ns.design(P, ti, ni)
    Y = P["Z"][ti, ni].astype(np.float32)
    cfg = ns.search()["best"]
    cfg = {"hidden": tuple(cfg["hidden"]), "weight_decay": cfg["weight_decay"]}
    cut_tr = ns.CUT - 2 * 24 * HOUR

    def fit_eval(tr: np.ndarray, te: np.ndarray, with_emb: bool) -> np.ndarray:
        A = acts[tr]
        mu = A.mean(0)
        U, Sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
        W = Vt[:16].T
        Xe = np.c_[X, (acts - mu) @ W] if with_emb else X
        fit, val = ns.val_split(org[tr])
        trf, trv = np.nonzero(tr)[0][fit], np.nonzero(tr)[0][val]
        st = ns.Std(Xe[trf])
        qs_ = []
        for sd in ns.SEEDS:
            f = nx.train("qnet", {"n_in": Xe.shape[1], "hidden": cfg["hidden"]}, st(Xe[trf]), Y[trf], st(Xe[trv]), Y[trv], seed=sd, cfg=cfg)
            qs_.append(nx.predict(f, st(Xe[te])))
        return np.mean(qs_, 0)

    out = {}
    # clean_holdout
    tr = org <= cut_tr
    te = org >= ns.CUT
    q0, q1 = fit_eval(tr, te, False), fit_eval(tr, te, True)
    rows = {}
    for sgname, (q0_, q1_, tsel) in {"clean_holdout": (q0, q1, np.nonzero(te)[0])}.items():
        for k, h in ((0, 1), (1, 4)):
            z = Y[tsel, k].astype(float)
            mm = np.isfinite(z) & ns.seg_mask(org[tsel], h, "clean_holdout")
            d = nx.qs(z[mm], q1_[mm, k]) - nx.qs(z[mm], q0_[mm, k])
            rows[(sgname, h)] = ns.paired(d, org[tsel][mm])
    # llm_in_sample: 3 blocked folds inside the training window, purged 48 h around each fold
    win = np.nonzero(tr)[0]
    edges = np.quantile(org[win], [0, 1 / 3, 2 / 3, 1])
    dif = {1: [], 4: []}
    dts = {1: [], 4: []}
    for f in range(3):
        lo, hi = edges[f], edges[f + 1]
        te_f = tr & (org >= lo) & (org <= hi)
        tr_f = tr & ((org < lo - 2 * 24 * HOUR) | (org > hi + 2 * 24 * HOUR))
        a, b = fit_eval(tr_f, te_f, False), fit_eval(tr_f, te_f, True)
        tsel = np.nonzero(te_f)[0]
        for k, h in ((0, 1), (1, 4)):
            z = Y[tsel, k].astype(float)
            mm = np.isfinite(z) & ns.seg_mask(org[tsel], h, "llm_in_sample")
            dif[h].append(nx.qs(z[mm], b[mm, k]) - nx.qs(z[mm], a[mm, k]))
            dts[h].append(org[tsel][mm])
    for h in (1, 4):
        rows[("llm_in_sample", h)] = ns.paired(np.concatenate(dif[h]), np.concatenate(dts[h]))
    for sg in ns.SEGS:
        out[sg] = {"by_h": {h: rows[(sg, h)] for h in (1, 4)},
                   "hp": max(rows[(sg, 1)]["p_lt"], rows[(sg, 4)]["p_lt"]),
                   "cp": min(1.0, 2 * min(rows[(sg, 1)]["p_gt"], rows[(sg, 4)]["p_gt"])),
                   "side": rows[(sg, 1)]["mean"] < 0 and rows[(sg, 4)]["mean"] < 0}
    out["n_rows"] = int(len(ti))
    return out


def run_h14(record: bool = False) -> dict:
    """H-NNX-14 on its own (the zero-shot sampling of H-NNX-12/13 runs separately). Holm within nnx_pt with the pending
    H-NNX-12/13 set to p = 1 (conservative) and H-NNX-15 (not run) excluded."""
    from ai_trader.ml import nnx as nx
    from ai_trader.research import nnx_study as ns

    P = D.load_panel()
    P.pop("B")
    r = h14(P, None)
    (ns.outdir() / "h14_results.json").write_text(json.dumps(ns._clean(r), indent=1), encoding="utf-8")
    V = {}
    for sg in ns.SEGS:
        hol = nx.holm({"H-NNX-12": 1.0, "H-NNX-13": 1.0, "H-NNX-14": r[sg]["hp"]})["H-NNX-14"]
        side = r["llm_in_sample"]["side"]
        v = "supports" if hol < 0.05 and side else ("contradicts" if r[sg]["cp"] < 0.05 else "inconclusive")
        V[sg] = {"verdict": v, "p": r[sg]["hp"], "holm_p": hol, "p_contra": r[sg]["cp"], "estimates": r[sg]["by_h"]}
    if record:
        from ai_trader.research.hypotheses import record as rec

        for sg, v in V.items():
            rec("H-NNX-14", sg, v["verdict"], ns._clean(v),
                note="NNX stage 2, nnx_pt; NNX-Q (search config, 3 seeds) trained 2025-09-10 .. 2026-06-28 with / without the PCA-16 of "
                     "Kronos-mini's final last-token state; llm_in_sample = 3-fold blocked purged CV inside the window; Holm in nnx_pt with "
                     "the pending H-NNX-12/13 at p = 1",
                data="Kronos-mini@f4e68697 embeddings, 8 symbols, origins every 4 h 2025-09-10..2026-12-04 (21,648 windows)")
    print(json.dumps(ns._clean(V), indent=1)[:2500])
    return V


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "h14":
        run_h14("--record" in sys.argv)
        sys.exit(0)
    if cmd == "export":
        export()
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "evaluate":
        print(json.dumps(evaluate("--record" in sys.argv)["pvals"], indent=1, default=str))
