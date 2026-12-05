"""NNE stage-1 pilots: timing and feasibility on llm_in_sample rows only (no clean_holdout row is loaded; the stage-1
panel file holds none). Scores printed here are in-sample pilot numbers on capped training runs: they are logged as
kind='pilot' in the registry and are never used to select an architecture.

    PYTHONIOENCODING=utf-8 uv run python scripts/ops/governor.py run --mb 1000 --slots light --threads 2 --name nne -- \
        uv run python -m ai_trader.research.nne.pilot timing|kfold|tools

timing  per architecture: parameters, training seconds per 10k rows (one capped epoch), inference ms per 1k rows, peak
        working set; sequence models at L = 64 (and 168 for two encoders); JEPA pre-training step; probe head.
kfold   one purged 3-fold run of the driver (NNX-Q-shaped VIB vs NNX-Q and linear) on a 2-year in-sample slice, capped.
tools   pruning (2 rounds), continual (3 blocks, naive / replay / ewc), interpretability tools on a small slice.
Output: data/research/nne/pilot/<step>.json and research/programs/nne/trials.jsonl (pilot rows).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import sys
import time
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.nne import data as ND
from ai_trader.research.nne import models as M
from ai_trader.research.nne import train as T
from ai_trader.research.nne import validity as V
from ai_trader.research.nne.registry import Registry

PILOT_LO = datetime(2023, 7, 1, tzinfo=UTC)
PILOT_HI = datetime(2025, 7, 1, tzinfo=UTC)
N_FIT, N_VAL, N_INF = 40_000, 8_000, 20_000


def peak_mb() -> float:
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    try:
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return float("nan")
        return round(c.PeakWorkingSetSize / 2**20, 1)
    except Exception:  # non-Windows
        return float("nan")


def out_dir():
    p = ND.root() / "pilot"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _slice(P: dict, lo: datetime, hi: datetime, sub: float = 1 / 3) -> tuple[np.ndarray, np.ndarray]:
    ti, ni = ND.rows(P, sub=sub)
    ts = P["ts"][ti]
    m = (ts >= int(lo.timestamp() * 1e6)) & (ts < int(hi.timestamp() * 1e6))
    return ti[m], ni[m]


def _split(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-ordered fit / val / inference index sets with a 24 h purge between them."""
    o = np.argsort(ts, kind="stable")
    fit = o[:N_FIT]
    rest = o[N_FIT:]
    rest = rest[ts[rest] > ts[fit].max() + V.MAX_H * V.HOUR]
    val = rest[:N_VAL]
    inf = rest[N_VAL:N_VAL + N_INF]
    return fit, val, inf


ARCHS = {
    "mlpq_64_32": dict(kind="row", make=lambda bt: M.MLPQ(bt.X.shape[1], (64, 32))),
    "linq": dict(kind="row", make=lambda bt: M.LinQ(bt.X.shape[1])),
    "vib_d16": dict(kind="row", make=lambda bt: M.VIBQ(bt.X.shape[1], (64, 32), 16, 1e-3)),
    "tabm_k16": dict(kind="row", make=lambda bt: M.TabMQ(bt.X.shape[1], (64, 32), 16)),
    "moe_k4": dict(kind="reg", make=lambda bt: M.RegimeMoE(M.MLPQ(bt.X.shape[1], (64, 32)), 32, ND.N_CELLS + 2, K=4)),
    "fusion_gated": dict(kind="ext", make=lambda bt: M.GatedFusion(M.MLPQ(bt.X.shape[1], (64, 32)), 16, freeze_a=False)),
    "fusion_xattn": dict(kind="ext3", make=lambda bt: M.CrossAttnFusion(M.MLPQ(bt.X.shape[1], (64, 32)), 16, freeze_a=False)),
    **{f"seq_{e}_L{L}": dict(kind="seq", L=L, make=(lambda bt, e=e, L=L: M.SeqResidualQ(bt.X.shape[1], M.make_seq_encoder(e, L, bt.fs, d=32))))
       for e in ("linseq", "tsmixer", "patchtst", "mamba", "cfc") for L in (64,)},
    "seq_patchtst_L168": dict(kind="seq", L=168, make=lambda bt: M.SeqResidualQ(bt.X.shape[1], M.make_seq_encoder("patchtst", 168, bt.fs, d=32))),
    "seq_tsmixer_L168": dict(kind="seq", L=168, make=lambda bt: M.SeqResidualQ(bt.X.shape[1], M.make_seq_encoder("tsmixer", 168, bt.fs, d=32))),
}


def timing(max_batches: int = 40, only: list[str] | None = None) -> dict:
    """`only`: run just these names (resume after a failure); results merge into an existing timing.json."""
    import torch

    P = ND.load_insample()
    ti, ni = _slice(P, PILOT_LO, PILOT_HI)
    ts = P["ts"][ti]
    fit, val, inf = _split(ts)
    res = {"rows": {"fit": int(len(fit)), "val": int(len(val)), "inf": int(len(inf))}, "threads": torch.get_num_threads(),
           "max_batches": max_batches, "batch": T.CFG["batch"], "archs": {}}
    prev = out_dir() / "timing.json"
    if only and prev.is_file():
        res["archs"] = json.loads(prev.read_text(encoding="utf-8"))["archs"]
    reg = Registry()
    rng = np.random.default_rng(0)
    for name, spec in ARCHS.items():
        if only and name not in only:
            continue
        kind = spec["kind"]
        ext = None
        if kind == "ext":
            ext = rng.normal(size=(len(ti), 16)).astype(np.float32)  # timing stand-in for a pre-trained embedding
        elif kind == "ext3":
            ext = rng.normal(size=(len(ti), 8, 16)).astype(np.float32)
        bt = ND.Batcher(P, ti, ni, fit, L=spec.get("L", 0), regime=(kind == "reg"), ext=ext)
        torch.manual_seed(0)
        m = spec["make"](bt)
        t0 = time.time()
        status, note = "ok", ""
        try:
            r = T.fit(m, bt, fit, val, cfg={"max_epochs": 1}, max_batches=max_batches)
            train_s = r.wall_s
            t1 = time.time()
            T.predict(m, bt, inf)
            inf_s = time.time() - t1
            rows_trained = min(max_batches * T.CFG["batch"], len(fit))
            row = {"params": M.n_params(m), "train_s_per_10k": round(train_s / rows_trained * 1e4, 2),
                   "infer_ms_per_1k": round(inf_s / len(inf) * 1e6, 1), "val_pilot": round(r.best_val, 5),
                   "peak_mb": peak_mb()}
        except Exception as e:
            status, note, row = "failed", f"{type(e).__name__}: {e}"[:300], {"error": str(e)[:300]}
        res["archs"][name] = row
        _save_partial(res)
        print(name, json.dumps(row), flush=True)
        reg.log(generation=0, kind="pilot", arch=name, config={"spec": {k: v for k, v in spec.items() if k != "make"},
                "max_batches": max_batches}, data_hash=V.data_hash(ts[fit], meta={"pilot": "timing"}), seed=0,
                folds=[{"segment": "llm_in_sample", "n_fit": int(len(fit)), "n_val": int(len(val))}], status=status,
                params=row.get("params"), wall_s=round(time.time() - t0, 1), peak_mb=row.get("peak_mb"), note=note or "timing")
        del bt, m
    # JEPA pre-training step (mamba and patchtst encoders), then a linear probe on the frozen latent
    for enc_name in ("patchtst", "mamba", "cfc"):
        if only and f"jepa_{enc_name}_L64" not in only:
            continue
        bt = ND.Batcher(P, ti, ni, fit, L=64, future=True)
        torch.manual_seed(0)
        j = M.JEPA(M.make_seq_encoder(enc_name, 64, bt.fs, d=32))
        t0 = time.time()
        r = T.fit(j, bt, fit, val, cfg={"max_epochs": 1}, max_batches=max_batches, post_step=lambda mm: mm.ema_update(), init=False)
        rows_trained = min(max_batches * T.CFG["batch"], len(fit))
        lat = []
        j.eval()
        with torch.no_grad():
            for i in range(0, len(inf), 1024):
                lat.append(j.encode(bt.batch(inf[i:i + 1024])["seq"]).numpy())
        lat = np.concatenate(lat)
        sd = lat.std(0)
        row = {"params": M.n_params(j), "train_s_per_10k": round(r.wall_s / rows_trained * 1e4, 2),
               "latent_sd_min": float(sd.min()), "latent_sd_mean": float(sd.mean()),
               "latent_eff_rank": float(_eff_rank(lat)), "peak_mb": peak_mb()}
        res["archs"][f"jepa_{enc_name}_L64"] = row
        print(f"jepa_{enc_name}", json.dumps(row), flush=True)
        reg.log(generation=0, kind="pilot", arch=f"jepa_{enc_name}_L64", config={"max_batches": max_batches},
                data_hash=V.data_hash(ts[fit], meta={"pilot": "timing"}), seed=0, folds=[{"segment": "llm_in_sample"}],
                params=row["params"], wall_s=round(time.time() - t0, 1), peak_mb=row["peak_mb"], note="timing")
        del bt, j
    res["projection"] = project(res)
    (out_dir() / "timing.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _save_partial(res: dict) -> None:
    (out_dir() / "timing.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def _eff_rank(A: np.ndarray) -> float:
    s = np.linalg.svd(A - A.mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def project(res: dict, rows_fit: int = 190_000, epochs: int = 8, k: int = 5) -> dict:
    """CPU-hours of one purged k-fold trial per architecture at generation-1 scale (in-sample rows ~280k after the 1/3
    subsample; ~190k fit rows per fold; ~8 epochs incl. patience), plus the references (fitted once per fold)."""
    out = {}
    for name, r in res["archs"].items():
        if "train_s_per_10k" not in r:
            continue
        s = r["train_s_per_10k"] * rows_fit / 1e4 * epochs * k
        out[name] = round(s / 3600, 2)
    return {"assumptions": {"rows_fit": rows_fit, "epochs": epochs, "k": k}, "cpu_h_per_trial": out}


def kfold_pilot() -> dict:
    P = ND.load_insample()
    ti, ni = _slice(P, PILOT_LO, PILOT_HI, sub=0.1)
    reg = Registry()
    t0 = time.time()
    res = T.kfold(lambda bt: M.VIBQ(bt.X.shape[1], (64, 32), 16, 1e-3), P, ti, ni, arch="vib_d16", config={"beta": 1e-3},
                  registry=reg, generation=0, kind="pilot", k=3, cfg={"max_epochs": 3, "patience": 1},
                  max_batches=60, note="driver check on a 2-year 10% slice, capped; not for selection")
    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_mb"] = peak_mb()
    res.pop("registry_row", None)
    (out_dir() / "kfold.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("status", "wall_s", "peak_mb")}), flush=True)
    return res


def tools() -> dict:
    import torch

    from ai_trader.research.nne import continual as C
    from ai_trader.research.nne import interp as I
    from ai_trader.research.nne import prune as PR

    P = ND.load_insample()
    ti, ni = _slice(P, PILOT_LO, PILOT_HI, sub=0.15)
    ts = P["ts"][ti]
    fit, val, inf = _split(ts)
    bt = ND.Batcher(P, ti, ni, fit)
    out = {}
    t0 = time.time()

    def train_fn(model, post, mb):
        return T.fit(model, bt, fit, val, cfg={"max_epochs": 2, "patience": 1}, post_step=post, max_batches=mb or 60)

    def score_fn(model):
        q = T.predict(model, bt, inf)["q"]
        return {"qs_inf": float(np.nanmean(T.qs_rows(bt.Y[inf].astype(float), q)))}

    hist = PR.imp_rewind(lambda: M.MLPQ(bt.X.shape[1], (64, 32)), train_fn, score_fn, rounds=2, frac=0.5, rewind_batches=20)
    out["prune"] = {"rounds": [{k: v for k, v in h.items() if k != "alive_per_layer"} for h in hist], "wall_s": round(time.time() - t0, 1)}
    # continual: 3 consecutive blocks of the slice
    t0 = time.time()
    o = np.argsort(ts, kind="stable")
    thirds = np.array_split(o, 3)
    blocks = []
    for b_ in thirds:
        n = len(b_)
        blocks.append({"fit": b_[: int(0.7 * n)], "val": b_[int(0.7 * n) + 50: int(0.8 * n)], "test": b_[int(0.8 * n) + 50:]})
    for mode in ("naive", "replay", "ewc"):
        torch.manual_seed(0)
        r = C.run(M.MLPQ(bt.X.shape[1], (64, 32)), bt, blocks, mode=mode, cfg={"max_epochs": 1}, max_batches=40)
        out[f"continual_{mode}"] = {"forgetting": r["forgetting"], "bwt": r["bwt"]}
    out["continual_wall_s"] = round(time.time() - t0, 1)
    # interpretability on a trained pilot MLP
    t0 = time.time()
    m = M.MLPQ(bt.X.shape[1], (64, 32))
    T.fit(m, bt, fit, val, cfg={"max_epochs": 1}, max_batches=60)
    groups, keys = I.groups_from_panel(P, ti[inf], ni[inf])
    Xi, Yi = bt.X[inf], bt.Y[inf].astype(float)
    ta = time.time()
    abl = I.unit_ablation(m, Xi, Yi, ts[inf], groups, layer=0)
    out["ablation_s_per_unit"] = round((time.time() - ta) / 64, 3)
    acts = I.mlp_acts(m, Xi)
    out["cluster_ami_cell"] = I.cluster_vs_regime(acts[1], P["cell"][ti[inf], ni[inf]].astype(int))["ami"]
    _, st, z = I.train_sae(acts[1], m=64, epochs=2)
    out["sae"] = st
    q = T.predict(m, bt, inf)["q"]
    qsr = np.nanmean(T.qs_rows(Yi, q), 1)
    out["residual_top5_keys"] = [(r["key"], r["level"]) for r in I.residual_table(qsr, None, ts[inf], keys)[:5]]
    out["interp_wall_s"] = round(time.time() - t0, 1)
    out["n_units_screened"] = len(abl)
    out["peak_mb"] = peak_mb()
    Registry().log(generation=0, kind="pilot", arch="tools", config={"prune": "2x50%", "continual": "3 blocks"},
                   data_hash=V.data_hash(ts[fit], meta={"pilot": "tools"}), seed=0, folds=[{"segment": "llm_in_sample"}],
                   wall_s=out["interp_wall_s"], peak_mb=out["peak_mb"], note="tools feasibility")
    (out_dir() / "tools.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, default=str), flush=True)
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "timing"
    if step == "timing":
        timing(only=sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    else:
        {"kfold": kfold_pilot, "tools": tools}[step]()
