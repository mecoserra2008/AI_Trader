"""TFLATE run-now tests (block TFLATE in research/hypotheses.yaml; code frozen at the premise commit): TRT-TFPREMKT (primary)
and TRT-TFCLOSE on TFTRAIT's screened TradFi bars and halves. RB-1: refuses to start unless data/research/tflate/premise.json
has all_pass, and TFTRAIT's tables still match their pinned sha256.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tflate -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflate.run [premkt close]

Every sample is after the knowledge cutoff (no TradFi unit qualifies before it: D-TF-1H-QA, TFTRAIT premise), so each id is one
clean_holdout row with TFTRAIT's internal split (halves 2026-07-01 .. 10-15 / 10-16 .. 11-30).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.tflate import common as C
from ai_trader.research.tflate import data as D


def _types() -> dict:
    from ai_trader.research.tftrait.common import INFO

    info = pl.read_csv(INFO, columns=["symbol", "symbolType"], infer_schema_length=10000)
    return dict(info.iter_rows())


def load_inputs() -> tuple[pl.DataFrame, pl.DataFrame, tuple[int, int], tuple[int, int]]:
    ok = C.tftrait_inputs_ok()
    if not all(ok.values()):
        raise SystemExit(f"TFLATE: TFTRAIT input tables changed since their premise (sha256): {ok}")
    tp = json.loads((C.TFT_OUT / "premise.json").read_text(encoding="utf-8"))
    sp = int(tp["vov_gap_split_ms"])
    B = D.add_labels(pl.read_parquet(C.TFT_OUT / "bars_screen.parquet"))
    days = pl.read_parquet(C.TFT_OUT / "days_screen.parquet")
    return B, days, (C.HO_LO, sp), (sp, C.HO_HI)


def _units_check(got: list[str], frozen: list[str], name: str) -> None:
    if sorted(got) != sorted(frozen):
        raise SystemExit(f"TFLATE {name}: eligible symbols differ from the premise's frozen list (RB-1)")


def _arr(j: pl.DataFrame, cols, sfx: str = "") -> np.ndarray:
    return np.column_stack([j[f"{c}{sfx}"].to_numpy().astype(float) for c in cols])


def _by_type(j: pl.DataFrame, y: str, cols) -> dict:
    ty = _types()
    st = np.array([ty.get(s) for s in j["sym"].to_list()])
    out = {}
    for typ in C.TYPES:
        m = st == typ
        out[typ] = {"n": int(m.sum()), "partial": C.TC.partial_halves(j[y].to_numpy()[m], _arr(j, cols)[m], j[f"{y}_2"].to_numpy()[m], _arr(j, cols, "_2")[m])
                    if m.sum() >= 10 else None, "raw": C.spearman(j[y].to_numpy()[m], j[f"{y}_2"].to_numpy()[m]) if m.sum() >= 5 else None}
    return out


def trait(j: pl.DataFrame, y: str, cols, seed: int) -> dict:
    t = C.halves_trait(j[y].to_numpy().astype(float), _arr(j, cols), j[f"{y}_2"].to_numpy().astype(float), _arr(j, cols, "_2"),
                       C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, seed=seed)
    return t | {"rule": C.trait_rule(t)}


# ============================================================================ TRT-TFPREMKT
PREMKT_CONTROLS = ("L_cash", "lsig", "g")


def premkt() -> dict:
    pr = C.gate()
    B, days, h1, h2 = load_inputs()
    j = D.premkt_units(B, days, h1, h2)
    _units_check(j["sym"].to_list(), pr["premkt_symbols"], "TRT-TFPREMKT")
    prim = trait(j, "p", PREMKT_CONTROLS, C.SEED + 11)
    res = {"primary": prim, "halves": [C.iso(h1[0]), C.iso(h1[1]), C.iso(h2[1])], "units": j["sym"].to_list()} | C.trait_rule(prim)
    arms = {"tfgap_controls_only": trait(j, "p", ("L_cash", "lsig"), C.SEED + 13)}
    for hr in C.PRE_HOURS:
        jj = j.filter(pl.col(f"n{hr}") >= 10).filter(pl.col(f"n{hr}_2") >= 10)
        if jj.height >= 10:
            arms[f"hour_{hr:02d}"] = trait(jj, f"p{hr}", PREMKT_CONTROLS, C.SEED + 15 + hr)
    arms["by_type"] = _by_type(j, "p", PREMKT_CONTROLS)
    arms["earnings_excluded"] = {"void": True, "why": "no earnings calendar on disk (IDEATION-14 data gap 6)"}
    q = np.quantile(j["p"].to_numpy(), 0.8)
    top = j["p"].to_numpy() >= q
    arms["breakeven"] = {"top_quintile_h1_by_p": int(top.sum()), "top_quintile_h2_pre_abs_z": float(j["p_2"].to_numpy()[top].mean()),
                         "rest_h2_pre_abs_z": float(j["p_2"].to_numpy()[~top].mean()), "pooled_h2_pre_abs_z": float(j["p_2"].mean()),
                         "bar": C.PREMKT_BREAKEVEN, "above_bar": bool(j["p_2"].to_numpy()[top].mean() > C.PREMKT_BREAKEVEN),
                         "pooled_h2_open_abs_z": float(j["g_2"].mean()), "normal_abs_z": float(np.sqrt(2 / np.pi))}
    arms["pooled"] = {"mean_p_h1": float(j["p"].mean()), "mean_p_h2": float(j["p_2"].mean()), "median_n_pre_h1": float(j["n_pre"].median()),
                      "median_n_pre_h2": float(j["n_pre_2"].median()), "spearman_p_g_h1": C.spearman(j["p"].to_numpy(), j["g"].to_numpy()),
                      "spearman_p_g_h2": C.spearman(j["p_2"].to_numpy(), j["g_2"].to_numpy())}
    res["arms"] = arms
    C.save("res_premkt.json", res)
    return res


# ============================================================================ TRT-TFCLOSE
CLOSE_CONTROLS = ("L_cash_x", "lsig", "g")


def close() -> dict:
    pr = C.gate()
    B, days, h1, h2 = load_inputs()
    j = D.close_units(B, days, h1, h2)
    _units_check(j["sym"].to_list(), pr["close_symbols"], "TRT-TFCLOSE")
    prim = trait(j, "c", CLOSE_CONTROLS, C.SEED + 21)
    res = {"primary": prim, "halves": [C.iso(h1[0]), C.iso(h1[1]), C.iso(h2[1])], "units": j["sym"].to_list()} | C.trait_rule(prim)
    arms = {"full_L_cash_control": trait(j, "c", ("L_cash", "lsig", "g"), C.SEED + 23)}
    jp = j.filter((pl.col("n_post") >= C.MIN_POST) & (pl.col("n_post_2") >= C.MIN_POST) & pl.col("c_post").is_not_null() & pl.col("c_post_2").is_not_null())
    if jp.height >= 10:
        arms["post_close_bar"] = trait(jp, "c_post", CLOSE_CONTROLS, C.SEED + 25)
    arms["by_type"] = _by_type(j, "c", CLOSE_CONTROLS)
    q = np.quantile(j["c"].to_numpy(), 0.8)
    top = j["c"].to_numpy() >= q
    cash_abs = np.sqrt(np.exp(j["L_cash_x_2"].to_numpy())) * np.sqrt(2 / np.pi)
    ex = float(j["c_2"].to_numpy()[top].mean() - cash_abs[top].mean())
    arms["breakeven"] = {"top_quintile_h2_close_abs_z": float(j["c_2"].to_numpy()[top].mean()), "top_quintile_h2_cash_x_abs_z_proxy": float(cash_abs[top].mean()),
                         "excess_sigma": ex, "bar": C.CLOSE_BREAKEVEN, "above_bar": bool(ex >= C.CLOSE_BREAKEVEN), "pooled_h2_close_abs_z": float(j["c_2"].mean())}
    arms["pooled"] = {"mean_c_h1": float(j["c"].mean()), "mean_c_h2": float(j["c_2"].mean()), "median_n_close_h1": float(j["n_close"].median()),
                      "median_n_close_h2": float(j["n_close_2"].median())}
    res["arms"] = arms
    C.save("res_close.json", res)
    return res


if __name__ == "__main__":
    for a in (sys.argv[1:] or ["premkt", "close"]):
        r = {"premkt": premkt, "close": close}[a]()
        p = r["primary"]
        print(a, r["verdict"], "rho", p.get("rho"), "n", p.get("n"), "boot p10", (p.get("boot") or {}).get("p10"), flush=True)
