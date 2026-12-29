"""H-DCAL-2: a frozen split-conformal rescaling of the live NN v2.1 issued bands (BTC, 1h and 24h; 80 % and 90 %) lowers
the mean interval score against the raw issued bands, forward from 2027-01-01 (block DESKCAL).

Feed (writer): scripts/live_nn.py -> ai_trader.live.nn_v2.run_line / write_outputs (desk loop `live_nn`, hourly at hh:03):
  data/journal/live_nn_v2/<date>.jsonl  one line per forecast hour S: id v21-<S>, config_hash, models (pnn_1h / pnn_1d card
                                        shas), flags, net[h].band[L] = issued band {lo_pct, hi_pct} for h in 1h, 24h
  data/journal/live_nn_v2/scores.jsonl  one row per (id, horizon) once the window has closed (nn_v2.score_line): r_pct, the
                                        realised BTC log return in percent over [window_start, window_end)

Recalibration (frozen; parameters fitted ONCE on pre-registration data, CAL below): for horizon h and level L, the issued
band [lo, hi] has midpoint m = (lo + hi) / 2 and half-width w = (hi - lo) / 2; the conformal band is [m - c w, m + c w] with
c = CAL[h][L]["c"], the split-conformal quantile (rank ceil((n + 1) L / 100)) of s = |r - m| / w over the calibration set:
every valid line (pinned config / model hashes, no 'replay' or 'rerun' flag, id without an -r suffix) with a scores row
for h whose scored_at <= CAL_CUTOFF. 24h calibration uses every hourly origin (the 24h test uses 00:00 UTC origins only).

Loss per forecast: d = mean(IS80, IS90)(raw) - mean(IS80, IS90)(conformal), Gneiting-Raftery interval score in percent
log-return units. H1: mean d > 0 at a horizon.
Forward sample: 1h: the first 1,440 valid hourly forecasts with forecast_hour >= 2027-01-01 00:00 UTC; 24h: the first 60
valid forecasts with forecast_hour at 00:00 UTC on or after 2027-01-01 (non-overlapping windows). One read when both counts
are complete (backstop 2028-06-30, minimum 480 / 20).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal2 status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal2 read      # refuses until due
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.deskcal import common as C

HID = "H-DCAL-2"
HORIZONS = ("1h", "24h")
LEVELS = (80, 90)
ALPHA_L = {80: 0.20, 90: 0.10}
NW_LAG = {"1h": 24, "24h": 3}

# Pinned model identity (every eligible line must carry these; a refit or a config change ends eligibility).
PIN = {"schema": "live_nn.v2.1", "config_hash": "2d4ba801a6363fe9",
       "pnn_1h_pt": "e7c756d55281b7c0", "pnn_1h_frozen": "56ae1e478f50efbd",
       "pnn_1d_pt": "0f22c2a234114985", "pnn_1d_frozen": "76037c1f8f01223c"}
CODE_SHA_AT_REGISTRATION = "4b49f3be1bd32c7e"   # models.code_sha256 of the lines at registration (reported, not a gate)

# ---- frozen calibration (fitted once at registration on the pre-registration logs; see calibrate())
CAL_CUTOFF = datetime(2026, 12, 29, 5, 30, tzinfo=C.DCAL_FROM.tzinfo)
CAL: dict = {"1h": {"80": {"c": 0.9283339851078883, "n": 751}, "90": {"c": 0.9439798613515435, "n": 751}},
              "24h": {"80": {"c": 0.98311481393081, "n": 728}, "90": {"c": 0.8174042314935837, "n": 728}}}
CAL_IDS_SHA = {"1h": "0eb7d735b975383bd32e114b250d9726ece846f5c97c19313f24861e5e7ae36a",
               "24h": "49f7522d91d1e4d86963de3ff90aabfc989dc7cd66cb2b5867a4cdc80486ed14"}


def journal_dir(root: Path | None = None) -> Path:
    return (root or C.ROOT) / "data" / "journal" / "live_nn_v2"


def _lines(jdir: Path) -> list[dict]:
    rows = []
    for f in sorted(jdir.glob("20*.jsonl")):
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                try:
                    rows.append(json.loads(x))
                except json.JSONDecodeError:
                    continue
    return rows


def _scores(jdir: Path) -> list[dict]:
    p = jdir / "scores.jsonl"
    if not p.is_file():
        return []
    out = []
    for x in p.read_text(encoding="utf-8").splitlines():
        if x.strip():
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:
                continue
    return out


def eligible_line(ln: dict) -> bool:
    m = ln.get("models") or {}
    p1, pd = m.get("pnn_1h") or {}, m.get("pnn_1d") or {}
    flags = set(ln.get("flags") or [])
    return (ln.get("schema") == PIN["schema"] and ln.get("config_hash") == PIN["config_hash"]
            and p1.get("pt_sha256") == PIN["pnn_1h_pt"] and p1.get("frozen_json_sha256") == PIN["pnn_1h_frozen"]
            and pd.get("pt_sha256") == PIN["pnn_1d_pt"] and pd.get("frozen_json_sha256") == PIN["pnn_1d_frozen"]
            and not ({"replay", "rerun"} & flags) and "-r" not in str(ln.get("id", ""))[4:])


def pairs(jdir: Path | None = None, *, scored_by: datetime | None = None) -> dict[str, list[dict]]:
    """Per horizon: one record per valid (line, horizon) with a scores row: id, forecast_hour, r, bands {L: (lo, hi)}.
    First scores row per (id, horizon) wins; scored_by limits to rows with scored_at <= scored_by."""
    jdir = jdir or journal_dir()
    lines = {ln["id"]: ln for ln in _lines(jdir) if eligible_line(ln)}
    sc: dict[tuple, dict] = {}
    for s in _scores(jdir):
        k = (s.get("id"), s.get("horizon"))
        if k in sc or k[0] not in lines:
            continue
        if scored_by is not None and C.utc(s["scored_at"]) > scored_by:
            continue
        sc[k] = s
    out: dict[str, list[dict]] = {h: [] for h in HORIZONS}
    for (i, h), s in sc.items():
        if h not in out:
            continue
        ln = lines[i]
        r = s.get("r_pct")
        try:
            b = {L: (float(ln["net"][h]["band"][str(L)]["lo_pct"]), float(ln["net"][h]["band"][str(L)]["hi_pct"])) for L in LEVELS}
        except (KeyError, TypeError, ValueError):
            continue
        if r is None or not np.isfinite(r) or any(not (np.isfinite(lo) and np.isfinite(hi) and hi > lo) for lo, hi in b.values()):
            continue
        out[h].append({"id": i, "forecast_hour": C.utc(ln["forecast_hour"]), "r": float(r), "bands": b})
    for v in out.values():
        v.sort(key=lambda x: (x["forecast_hour"], x["id"]))
    return out


def scale_scores(recs: list[dict], L: int) -> np.ndarray:
    s = []
    for x in recs:
        lo, hi = x["bands"][L]
        m, w = (lo + hi) / 2, (hi - lo) / 2
        s.append(abs(x["r"] - m) / w)
    return np.asarray(s, float)


def calibrate(jdir: Path | None = None, cutoff: datetime | None = None) -> dict:
    """The frozen calibration: c[h][L] = split-conformal quantile of |r - m| / w over the pre-registration set."""
    P = pairs(jdir, scored_by=cutoff or CAL_CUTOFF)
    out, ids = {}, {}
    for h in HORIZONS:
        recs = [x for x in P[h] if x["forecast_hour"] < C.DCAL_FROM]
        out[h] = {str(L): {"c": C.conformal_quantile(scale_scores(recs, L), L / 100), "n": len(recs)} for L in LEVELS}
        ids[h] = hashlib.sha256("\n".join(sorted(x["id"] for x in recs)).encode()).hexdigest()
    return {"cal": out, "ids_sha": ids, "cutoff": (cutoff or CAL_CUTOFF).isoformat()}


def conformal_band(lo: float, hi: float, c: float) -> tuple[float, float]:
    m, w = (lo + hi) / 2, (hi - lo) / 2
    return m - c * w, m + c * w


def loss_diff(x: dict, cal_h: dict) -> float:
    raw = np.mean([C.interval_score(*x["bands"][L], x["r"], ALPHA_L[L]) for L in LEVELS])
    con = np.mean([C.interval_score(*conformal_band(*x["bands"][L], cal_h[str(L)]["c"]), x["r"], ALPHA_L[L]) for L in LEVELS])
    return float(raw - con)


def forward(P: dict[str, list[dict]]) -> dict[str, list[dict]]:
    f1 = [x for x in P["1h"] if x["forecast_hour"] >= C.DCAL_FROM]
    f24 = [x for x in P["24h"] if x["forecast_hour"] >= C.DCAL_FROM and x["forecast_hour"].hour == 0]
    return {"1h": f1, "24h": f24}


def status(jdir: Path | None = None) -> dict:
    """Counts only: valid forward forecasts per horizon so far (no score, coverage or loss is computed)."""
    F = forward(pairs(jdir))
    return {"id": HID, "valid_forward": {h: len(v) for h, v in F.items()}, "need": C.N[HID], "backstop": str(C.BACKSTOP[HID])}


def decide(F: dict[str, list[dict]], n: dict[str, int], cal: dict) -> dict:
    stats_h, p_right, p_wrong = {}, {}, {}
    for h in HORIZONS:
        d = [loss_diff(x, cal[h]) for x in F[h][: n[h]]]
        s = C.nw_t(d, NW_LAG[h])
        stats_h[h] = {**s, "n_used": len(d), "first": F[h][0]["forecast_hour"] if d else None,
                      "last": F[h][n[h] - 1]["forecast_hour"] if d else None}
        p_right[h], p_wrong[h] = s["p_gt"], s["p_lt"]
    hr, hw = C.holm(p_right), C.holm(p_wrong)
    sup = [h for h in HORIZONS if stats_h[h]["mean"] > 0 and hr.get(h, 1.0) < C.ALPHA]
    con = [h for h in HORIZONS if stats_h[h]["mean"] < 0 and hw.get(h, 1.0) < C.ALPHA]
    verdict = "supports" if sup and not con else "contradicts" if con and not sup else "inconclusive"
    return {"verdict": verdict, "per_horizon": stats_h, "holm_right": hr, "holm_wrong": hw, "supports_at": sup, "contradicts_at": con}


def read(today: date | None = None, jdir: Path | None = None, record: bool = False) -> dict:
    today = C.today_utc(today)
    if not CAL:
        C.refuse(HID, "no frozen calibration in the code")
    P = pairs(jdir)
    F = forward(P)
    n = C.count_gate(HID, {h: len(v) for h, v in F.items()}, today)
    rep = calibrate(jdir)
    bad = {h: (rep["cal"][h], CAL[h]) for h in HORIZONS
           if any(abs(rep["cal"][h][str(L)]["c"] - CAL[h][str(L)]["c"]) > 1e-9 or rep["cal"][h][str(L)]["n"] != CAL[h][str(L)]["n"] for L in LEVELS)
           or rep["ids_sha"][h] != CAL_IDS_SHA.get(h)}
    if bad:
        C.refuse(HID, f"the frozen calibration does not reproduce from the logs: {bad}")
    out = {"id": HID, "n": n, "backstop_read": any(n[h] < C.N[HID][h] for h in HORIZONS), "cal": CAL, **decide(F, n, CAL),
           "info": C.ledger_n("DESKCAL")}
    C.write_json("dcal2_read.json", out)
    if record:
        from ai_trader.research.hypotheses import record as rec

        ph = out["per_horizon"]
        rec(HID, "clean_holdout", out["verdict"],
            {"mean_d_1h": ph["1h"]["mean"], "t_1h": ph["1h"]["t"], "n_1h": ph["1h"]["n_used"], "mean_d_24h": ph["24h"]["mean"],
             "t_24h": ph["24h"]["t"], "n_24h": ph["24h"]["n_used"], "holm_right": out["holm_right"], "holm_wrong": out["holm_wrong"],
             "backstop_read": out["backstop_read"], "tier3a": False},
            note=f"{HID}: frozen conformal vs raw live NN v2.1 bands, interval score (80/90) difference raw - conformal",
            data="data/research/deskcal/dcal2_read.json")
    return out


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
    elif cmd == "read":
        print(json.dumps(C.jsonable(read(record="--record" in argv)), indent=1, default=str))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
