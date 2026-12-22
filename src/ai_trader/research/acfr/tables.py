"""ACFR report tables (markdown) from res/*.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.tables   -> res/tables.md
"""

from __future__ import annotations

import json

import numpy as np

from ai_trader.research.acfr import data as D

RES = D.OUT / "res"
LAB = {"all:0": "all", "g2:0": "vol low", "g2:1": "vol normal", "g2:2": "vol high", "g3:0": "HMM calm", "g3:1": "HMM wide",
       "g4:0": "MS-AR low-var", "g4:1": "MS-AR high-var", "g5:0": "weekday", "g5:1": "weekend", "g6:0": "off US session",
       "g6:1": "US session", "g7:0": "flat", "g7:1": "trend"}
SEGS = ("llm_in_sample", "clean_holdout")


def f(x, nd=3):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def sig_table(p1, fq: str) -> str:
    rows = ["| regime | z rho1 IS / HO | z PACF2 IS | z Q5 IS / HO | abs-r rho1 IS / HO | lrv rho1 IS / HO | lrv Q20 IS | flow rho1 IS / HO |",
            "|---|---|---|---|---|---|---|---|"]
    A = {se: p1["acf"].get(f"{fq}|{se}") for se in ("z", "absr", "lrv", "f_ds")}
    if A["z"] is None:
        return f"(no {fq} results)\n"
    for v, nm in LAB.items():
        def g(se, seg, key, i=None):
            t = A[se][seg].get(v) if A[se] else None
            if t is None:
                return None
            x = t[key]
            return x[i] if i is not None else x

        if g("z", SEGS[0], "rho", 0) is None:
            continue
        pac = A["z"][SEGS[0]][v].get("pacf_dl")
        rows.append(f"| {nm} | {f(g('z', SEGS[0], 'rho', 0))} / {f(g('z', SEGS[1], 'rho', 0))} | {f(pac[1] if pac else None)} | "
                    f"{f(g('z', SEGS[0], 'q5'))} / {f(g('z', SEGS[1], 'q5'))} | {f(g('absr', SEGS[0], 'rho', 0), 2)} / {f(g('absr', SEGS[1], 'rho', 0), 2)} | "
                    f"{f(g('lrv', SEGS[0], 'rho', 0), 2)} / {f(g('lrv', SEGS[1], 'rho', 0), 2)} | {f(g('lrv', SEGS[0], 'q20'), 1)} | "
                    f"{f(g('f_ds', SEGS[0], 'rho', 0))} / {f(g('f_ds', SEGS[1], 'rho', 0))} |")
    return "\n".join(rows) + "\n"


def se_table(p1) -> str:
    rows = ["| freq | z rho1 all IS | DK SE | Taylor SE | Bartlett SE | share of z cells where Bartlett and DK disagree |", "|---|---|---|---|---|---|"]
    for fq in ("5m", "15m", "1h", "4h", "1d"):
        a = p1["acf"].get(f"{fq}|z")
        if not a:
            continue
        c = a[SEGS[0]]["all:0"]
        rows.append(f"| {fq} | {f(c['rho'][0], 4)} | {c['se_dk'][0]:.4f} | {c['se_taylor'][0]:.4f} | {c['se_bartlett'][0]:.4f} | "
                    f"{p1['bartlett_disagree'][f'{fq}|z']['share']:.2f} |")
    return "\n".join(rows) + "\n"


def h_table(p2) -> str:
    rows = ["| grid | family | H by value IS | H by value HO | R IS | bootstrap p (IS) |", "|---|---|---|---|---|---|"]
    names = {"g2": ("low", "normal", "high"), "g3": ("calm", "wide"), "g4": ("low-var", "high-var"), "g5": ("weekday", "weekend"),
             "g6": ("off", "US"), "g7": ("flat", "trend")}
    for grid in ("daily_origin", "daily_both", "hourly_origin"):
        for fam, r in p2[grid].items():
            if fam == "all":
                rows.append(f"| {grid} | all | {f(r[SEGS[0]]['H'][0])} | {f(r[SEGS[1]]['H'][0])} | | |")
                continue
            nm = names[fam]
            hi = ", ".join(f"{n} {f(h)}" for n, h in zip(nm, r[SEGS[0]]["H"]))
            ho = ", ".join(f"{n} {f(h)}" for n, h in zip(nm, r[SEGS[1]]["H"]))
            b = r.get("boot", {}).get(SEGS[0], {})
            rows.append(f"| {grid} | {fam} | {hi} | {ho} | {f(r.get('R_IS'))} | {b.get('p_two', '-')} |")
    return "\n".join(rows) + "\n"


def fc_table(p3) -> str:
    rows = ["| h | segment | HAR_log | RFSV | RFSV_reg | V1 (H_g) | V2 (H_g, c_g) | V3 (c_g) | V4 | V5 (reg-HAR) | V2 g3 | V2 g7 | DM t V2-HAR | DM t V2-RFSV |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in ("1", "4", "24", "168"):
        for sg in SEGS:
            r = p3.get(h, {}).get(sg)
            if not r:
                continue
            q = r["qlike"]
            rows.append(f"| {h} | {sg[:3]} | " + " | ".join(f"{q[k]:.4f}" for k in ("HAR_log", "RFSV", "RFSV_reg", "V1_g2", "V2_g2", "V3_g2", "V4_g2", "V5_g2", "V2_g3", "V2_g7"))
                        + f" | {r['dm']['q:V2_g2-HAR_log']['t']:+.2f} | {r['dm']['q:V2_g2-RFSV']['t']:+.2f} |")
    return "\n".join(rows) + "\n"


def ret_table() -> str:
    rows = ["| freq | model | OOS R2 IS | OOS R2 HO | DM t vs U1 IS | DM t vs U1 HO | Brier(Platt) - base IS | HO |", "|---|---|---|---|---|---|---|---|"]
    for fq in ("5m", "15m", "1h", "4h"):
        p = RES / f"p3ret_{fq}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        si, sh = r["segments"][SEGS[0]], r["segments"][SEGS[1]]
        for nm in si["oos_r2"]:
            if not nm.endswith("p1"):
                continue
            k = [x for x in si["dm"] if x.startswith(f"se:{nm}-")][0]
            b = f"brier_platt:{nm}-base"
            rows.append(f"| {fq} | {nm} | {si['oos_r2'][nm]:+.5f} | {sh['oos_r2'][nm]:+.5f} | {si['dm'][k]['t']:+.2f} | {sh['dm'][k]['t']:+.2f} | "
                        f"{si['dm'][b]['mean']:+.1e} | {sh['dm'][b]['mean']:+.1e} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    p1 = json.loads((RES / "p1.json").read_text(encoding="utf-8"))
    p2 = json.loads((RES / "p2.json").read_text(encoding="utf-8"))
    p3 = json.loads((RES / "p3vol.json").read_text(encoding="utf-8"))
    out = ["# ACFR tables\n"]
    for fq in ("5m", "15m", "1h", "4h", "1d"):
        out += [f"\n## Regime signatures, {fq} (pooled within-regime ACF; PACF2 from Durbin-Levinson)\n", sig_table(p1, fq)]
    out += ["\n## Standard errors of the lag-1 ACF of z\n", se_table(p1), "\n## Roughness H by regime\n", h_table(p2),
            "\n## Vol forecasts (QLIKE)\n", fc_table(p3), "\n## Conditional AR return forecasts (p = 1)\n", ret_table()]
    (RES / "tables.md").write_text("".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
