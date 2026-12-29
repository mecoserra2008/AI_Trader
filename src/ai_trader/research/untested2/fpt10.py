"""H-FPT-10: does a structural level group have a touch rate different from distance alone (GLM-H offset)? UNTESTED-2.

Registered operationalisation: research/hypotheses_pending/UNTESTED2.yaml (821f7e9).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 2500 --slots light --threads 1 --name unt2_fpt10 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.untested2.fpt10 stageA
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.untested2.fpt10 stageB   # only after a pass
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.untested2.common import OUT, holm, save_json

GROUPS = ("pivot_1h", "pivot_4h", "round", "prior_day")
TYPES = {"p1h_hi": 0, "p1h_lo": 0, "p4h_hi": 1, "p4h_lo": 1, "rnd_up": 2, "rnd_dn": 2, "pdh": 3, "pdl": 3}
HS = (4, 24)
HIDX = {4: 1, 24: 2}           # GLM-H output index of h
RATIO_COL = {4: 6, 24: 11}     # Dn column of (k = 1, h): sig_h / sig_1
DAY_US = 86_400_000_000


def level_rows(d: dict, folder: str, syms: list[str] | None = None, frames: dict | None = None) -> dict:
    """Eligible (origin, level, h) rows aligned to the FPT data arrays d (sorted by ts, sym)."""
    from ai_trader.research.fpt import common as C

    if frames is None:
        frames = {p.stem: pl.read_parquet(p) for p in sorted(C.sub(folder).glob("*.parquet"))}
    lv = pl.concat(list(frames.values()), how="vertical_relaxed")
    key = pl.DataFrame({"ts": d["ts"].astype(np.int64), "sym": d["sym"].astype(np.int8), "row": np.arange(len(d["ts"]), dtype=np.int64)})
    lv = lv.with_columns(pl.col("ts").cast(pl.Int64), pl.col("sym").cast(pl.Int8)).join(key, on=["ts", "sym"], how="inner")
    row = lv["row"].to_numpy()
    parts = {k: [] for k in ("row", "g", "h", "dabs", "side", "y", "slot")}
    for slot, (name, g) in enumerate(TYPES.items()):
        dd = lv[f"{name}_d"].to_numpy().astype(np.float64)
        fh = lv[f"{name}_fh"].to_numpy().astype(np.int16)
        for h in HS:
            ratio = d["Dn"][row, RATIO_COL[h]].astype(np.float64)
            dh = np.abs(dd) / ratio
            ok = np.isfinite(dd) & (dd != 0) & (fh >= 0) & np.isfinite(dh) & (dh >= 0.25) & (dh <= 3.0)
            parts["row"].append(row[ok])
            parts["g"].append(np.full(ok.sum(), g, np.int8))
            parts["h"].append(np.full(ok.sum(), h, np.int8))
            parts["dabs"].append(np.abs(dd[ok]).astype(np.float32))
            parts["side"].append((dd[ok] < 0).astype(np.int8))  # 0 up, 1 down (GLM-H side order)
            parts["y"].append(((fh[ok] >= 1) & (fh[ok] <= h)).astype(np.int8))
            parts["slot"].append(np.full(ok.sum(), slot, np.int8))
    return {k: np.concatenate(v) for k, v in parts.items()}


def glmh_offsets(mm: dict, d: dict, L: dict, rows_mask: np.ndarray | None = None) -> np.ndarray:
    """logit P_GLM-H(touch within h at |d| on the level's side), row-conditional, for every level row (NaN if not needed)."""
    import torch

    from ai_trader.research.fpt import s12

    need = np.ones(len(L["row"]), bool) if rows_mask is None else rows_mask[L["row"]]
    off = np.full(len(L["row"]), np.nan, np.float32)
    idx = np.flatnonzero(need)
    # per origin: the 8 slots' |d| (one value per slot; the same distance is used for every h)
    origins, inv = np.unique(L["row"][idx], return_inverse=True)
    dist8 = np.zeros((len(origins), 8), np.float32)
    dist8[inv, L["slot"][idx]] = L["dabs"][idx]
    P = np.empty((len(origins), 3, 8, 2), np.float32)
    with torch.no_grad():
        for a in range(0, len(origins), 4000):
            o = origins[a:a + 4000]
            x = torch.tensor(s12.apply_std(d["X"], mm["st"], o))
            vp = torch.tensor(d["vprof"][o])
            for half in (0, 1):
                sl = slice(5 * half, 5 * half + 5) if half == 0 else slice(5, 8)
                dd = np.ones((len(o), 3, 5), np.float32)
                w = dist8[a:a + 4000, sl]
                dd[:, :, : w.shape[1]] = np.where(w > 0, w, 1.0)[:, None, :]
                p = mm["m"](x, vp, torch.tensor(dd)).numpy()  # (B, 3, 5, 2)
                P[a:a + 4000, :, sl, :] = p[:, :, : w.shape[1], :]
    hi = np.array([HIDX[int(h)] for h in (4, 24)])
    hsel = np.where(L["h"][idx] == 4, hi[0], hi[1])
    p = P[inv, hsel, L["slot"][idx], L["side"][idx]].astype(np.float64)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    off[idx] = np.log(p / (1 - p))
    return off


def logit_groups(y: np.ndarray, g: np.ndarray, off: np.ndarray, day: np.ndarray, lag: int = 5) -> dict:
    """Logistic of y on four group dummies (no intercept) with offset; NW(lag) over daily score sums; Wald z."""
    X = np.zeros((len(y), 4))
    X[np.arange(len(y)), g] = 1.0
    b = np.zeros(4)
    for _ in range(50):
        eta = off + X @ b
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        grad = X.T @ (y - mu)
        H = (X * w[:, None]).T @ X
        step = np.linalg.solve(H, grad)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    eta = off + X @ b
    mu = 1 / (1 + np.exp(-eta))
    H = (X * (mu * (1 - mu))[:, None]).T @ X
    sc = X * (y - mu)[:, None]
    ud, inv = np.unique(day, return_inverse=True)
    S = np.zeros((len(ud), 4))
    np.add.at(S, inv, sc)
    M = S.T @ S
    for j in range(1, lag + 1):
        G = S[j:].T @ S[:-j]
        M += (1 - j / (lag + 1)) * (G + G.T)
    Hi = np.linalg.inv(H)
    V = Hi @ M @ Hi
    rate = np.array([y[g == k].mean() for k in range(4)])
    prate = np.array([mu[g == k].mean() for k in range(4)])
    poff = 1 / (1 + np.exp(-off))
    return {"beta": b, "var": np.diag(V), "n": int(len(y)), "n_days": int(len(ud)), "touch_rate": rate,
            "offset_rate": np.array([poff[g == k].mean() for k in range(4)]), "fitted_rate": prate,
            "n_group": np.array([(g == k).sum() for k in range(4)])}


def summarise(beta: np.ndarray, var: np.ndarray) -> dict:
    z = beta / np.sqrt(var)
    p = 2 * stats.norm.sf(np.abs(z))
    hp = holm({GROUPS[k]: float(p[k]) for k in range(4)})
    return {GROUPS[k]: {"beta": float(beta[k]), "se": float(np.sqrt(var[k])), "z": float(z[k]), "p": float(p[k]), "holm_p": hp[GROUPS[k]]}
            for k in range(4)}


def by_gh(L, sel, off) -> dict:
    out = {}
    poff = 1 / (1 + np.exp(-off[sel].astype(np.float64)))
    for k in range(4):
        for h in HS:
            m = (L["g"][sel] == k) & (L["h"][sel] == h)
            out[f"{GROUPS[k]}_h{h}"] = {"n": int(m.sum()), "touch": float(L["y"][sel][m].mean()), "offset_p": float(poff[m].mean())}
    return out


def stage_a() -> dict:
    from ai_trader.research.fpt import s12

    t0 = time.time()
    d = s12.build_data("is")
    L = level_rows(d, "levels_h")
    day = (d["ts"][L["row"]] // DAY_US).astype(np.int64)
    sub = s12.subsample(len(d["ts"]))
    folds = []
    for k, fit, val, test in s12.folds(d["ts"]):
        tk = time.time()
        mm = s12.fit_glm_h(d, fit & sub, val & sub)
        train = fit | val
        off = glmh_offsets(mm, d, L, train)
        sel = train[L["row"]]
        r = logit_groups(L["y"][sel].astype(np.float64), L["g"][sel], off[sel].astype(np.float64), day[sel])
        r.update(fold=int(k), nu=float(mm["nu"]), epochs=int(mm["epochs"]), by_group_h=by_gh(L, sel, off), sec=round(time.time() - tk, 1))
        folds.append(r)
        print("fold", k, {g: round(float(b), 4) for g, b in zip(GROUPS, r["beta"])}, r["n"], r["sec"], flush=True)
        del mm, off
    beta = np.mean([f["beta"] for f in folds], 0)
    var = np.mean([f["var"] for f in folds], 0)
    res = summarise(beta, var)
    p_stage = min(v["holm_p"] for v in res.values())
    fam = min(1.0, 2 * p_stage)
    out = {"groups": res, "stage_a_p": p_stage, "family_holm_p": fam, "stage_a_pass": fam < 0.05,
           "verdict": "supports" if fam < 0.05 else "inconclusive", "n_level_rows": int(len(L["y"])),
           "folds": [{k: v for k, v in f.items()} for f in folds], "sec": round(time.time() - t0, 1)}
    save_json("fpt10_stageA.json", out)
    return out


def build_holdout_levels() -> dict:
    """fpt.levels.symbol_levels on labels_ho rows with bars < HO_END (bars <= t-1 only), into data/research/untested2/levels_ho."""
    from ai_trader.research.fpt import common as C
    from ai_trader.research.fpt import labels as LB
    from ai_trader.research.fpt import levels as LV
    from ai_trader.storage.lake import Lake

    lake = Lake()
    P = C.load_panel_holdout(("ts", "symbols"))
    syms = [str(x) for x in P["symbols"]]
    out = OUT / "levels_ho"
    out.mkdir(parents=True, exist_ok=True)
    orig = LV.lake_bars
    LV.lake_bars = lambda sym, freq, lake=None, end=None: orig(sym, freq, lake, end=C.HO_END)  # noqa: E731
    frames = {}
    try:
        for j, sym in enumerate(syms):
            f = C.sub("labels_ho") / f"{sym}.parquet"
            if not f.is_file():
                continue
            lab = pl.read_parquet(f)
            df = LV.symbol_levels(sym, lab, P["ts"], lake)
            df.write_parquet(out / f"{sym}.parquet")
            frames[sym] = df
    finally:
        LV.lake_bars = orig
    return frames


def stage_b() -> dict:
    from ai_trader.research.fpt import s12

    a = json.loads((OUT / "fpt10_stageA.json").read_text(encoding="utf-8"))
    if not a["stage_a_pass"]:
        raise SystemExit("stage A did not pass: the holdout is not read (registered)")
    from ai_trader.research.untested2.fpt8 import log_holdout

    log_holdout("H-FPT-10 stage B (registered read, once): holdout levels + frozen GLM-H offset")
    dis = s12.build_data("is")
    fit, val = s12.stageB_split(dis["ts"])
    sub = s12.subsample(len(dis["ts"]))
    mm = s12.fit_glm_h(dis, fit & sub, val & sub)
    del dis
    dho = s12.build_data("ho")
    frames = build_holdout_levels()
    L = level_rows(dho, "", frames=frames)
    off = glmh_offsets(mm, dho, L)
    day = (dho["ts"][L["row"]] // DAY_US).astype(np.int64)
    r = logit_groups(L["y"].astype(np.float64), L["g"], off.astype(np.float64), day)
    res = summarise(r["beta"], r["var"])
    passed = {g: v for g, v in a["groups"].items() if v["holm_p"] < 0.05}
    same = {g: res[g] for g in passed if np.sign(res[g]["beta"]) == np.sign(passed[g]["beta"])}
    confirm_p = min((v["holm_p"] for v in same.values()), default=1.0)
    out = {"groups": res, "confirm_p": confirm_p, "family_holm_confirm_p": min(1.0, 2 * confirm_p), "passed_in_sample": list(passed),
           "n": r["n"], "n_days": r["n_days"], "nu": float(mm["nu"]), "epochs": int(mm["epochs"]),
           "touch_rate": r["touch_rate"], "offset_rate": r["offset_rate"], "n_group": r["n_group"],
           "by_group_h": by_gh(L, np.ones(len(L["y"]), bool), off)}
    save_json("fpt10_stageB.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stageA"
    r = stage_a() if cmd == "stageA" else stage_b()
    print(json.dumps({k: v for k, v in r.items() if k != "folds"}, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:5000])
