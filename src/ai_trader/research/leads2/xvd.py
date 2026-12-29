"""H-L2-XVD (block LEADS2): FORWARD read of the H-LIFE-2A lead with the frozen design. An OKX or KuCoin delisting notice in
the past 90 days multiplies the 8-week Bybit perp delisting odds by more than 2, on Monday origins 2026-11-30 .. 2027-05-31
(notices published after the LIFE data end 2026-11-27). Read together with H-LIFE-1L, on or after 2027-08-02.

Frozen at registration (research/hypotheses_pending/LEADS2.yaml). Nothing here downloads. The read needs the same two
user-approved refreshes as H-LIFE-1L (life.later): the Bybit / OKX / KuCoin announcement feed (data/research/wmn/
events.parquet) to >= 2027-07-26 and Bybit daily bars / funding / OI for all USDT perps incl. closed ones to >= 2027-05-30,
written to the paths ai_trader.research.life.data reads. It refuses earlier and refuses on stale inputs.

Design (frozen):
  - Panel: life.data.build_panel(2026-11-30, 2027-05-31) (LIFE's notice rules, universe and features unchanged), written to
    data/research/life/panel_l2xvd.parquet (LIFE's later-read convention; the registered LIFE files are not touched).
  - Offset: the frozen LIFE turnover-only logit (research/reports/life_2026-12-29/frozen_life1.json, `base`: lt30, dlt90,
    rk; median imputation and standardisation as frozen). eta_i = its linear predictor.
  - Model: y ~ a + b x90 + offset(eta), Logit on forward origins only, cluster-robust by 8-origin blocks (LIFE-2A's
    clustering), Student t(G - 1). H1: b > ln 2 (HR > 2), one-sided at 0.05.
  - Inconclusive if fewer than 12 exposed perps (x90 = 1 at some origin) later receive a qualifying notice (y = 1 while
    exposed), whatever the p.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from ai_trader.research.leads2 import common as C

HID = "H-L2-XVD"
READ_ON_OR_AFTER = date(2027, 8, 2)
ORIG0 = C.ms(2026, 11, 30)
ORIG1 = C.ms(2027, 5, 31)
NOTICES_TO = C.ms(2027, 7, 26)
BARS_TO_DAY = C.ms(2027, 5, 30) // C.DAY_MS
MIN_EXPOSED_NOTICED = 12
LN2 = math.log(2.0)
FROZEN = C.ROOT / "research" / "reports" / "life_2026-12-29" / "frozen_life1.json"
FROZEN_SHA256 = "a4f00cbc9d7e4307673966de99500f2b9e272a277be9c8f0fc856488b4c0e859"


def refuse(msg: str) -> None:
    raise SystemExit(f"{HID}: the read refuses: {msg}")


def eta_base(spec: dict, D: pd.DataFrame) -> np.ndarray:
    """Linear predictor of the frozen LIFE baseline logit (same arithmetic as life.later.frozen_predict)."""
    X = D[spec["feats"]].to_numpy(float)
    med = np.asarray(spec["median"], float)
    X = np.where(np.isfinite(X), X, med)
    z = (X - np.asarray(spec["mean"], float)) / np.asarray(spec["sd"], float)
    return spec["intercept"] + z @ np.asarray(spec["coef"], float)


def test(D: pd.DataFrame, spec: dict) -> dict:
    """Offset logit on the forward panel; Wald test of b > ln 2 with 8-origin block clusters."""
    import statsmodels.api as sm
    from scipy import stats

    D = D.sort_values(["t", "sym"]).reset_index(drop=True)
    eta = eta_base(spec, D)
    ts = np.sort(D["t"].unique())
    blk = D["t"].map({t: i // 8 for i, t in enumerate(ts)}).to_numpy()
    y = D["y"].to_numpy(int)
    x = D["x90"].to_numpy(float)
    G = int(len(np.unique(blk)))
    ex = D[D["x90"] == 1]
    n_exp_noticed = int(ex[ex["y"] == 1]["sym"].nunique())
    info = {"rows": int(len(D)), "origins": int(len(ts)), "event_rows": int(y.sum()), "exposed_rows": int(len(ex)),
            "exposed_syms": int(ex["sym"].nunique()), "exposed_noticed_syms": n_exp_noticed, "G": G,
            "rate_exposed": float(ex["y"].mean()) if len(ex) else None, "rate_unexposed": float(D[D["x90"] == 0]["y"].mean())}
    m = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial(), offset=eta).fit(cov_type="cluster", cov_kwds={"groups": blk})
    b, se = float(m.params[1]), float(m.bse[1])
    t = (b - LN2) / se
    info.update({"b": b, "se": se, "hr": math.exp(b), "t_vs_ln2": t, "p_gt": float(stats.t.sf(t, max(G - 1, 1))),
                 "p_lt": float(stats.t.cdf(t, max(G - 1, 1)))})
    v = C.seg_verdict(b > LN2, info["p_gt"], info["p_lt"], b < LN2)
    if n_exp_noticed < MIN_EXPOSED_NOTICED:
        v = "inconclusive"
        info["note"] = f"fewer than {MIN_EXPOSED_NOTICED} exposed-and-noticed perps"
    return {"id": HID, "segment": "clean_holdout", "verdict": v, **info}


def read(today: date | None = None) -> dict:
    today = today or datetime.now(UTC).date()
    if today < READ_ON_OR_AFTER:
        refuse(f"read on or after {READ_ON_OR_AFTER}; today is {today}")
    import hashlib

    sha = hashlib.sha256(FROZEN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if sha != FROZEN_SHA256:
        refuse("the frozen LIFE object changed since registration")
    from ai_trader.research.life import data as LD

    ev = pd.read_parquet(LD.WMN, columns=["source", "known_ts"])
    if int(ev.loc[ev["source"] == "bybit_ann", "known_ts"].max()) < NOTICES_TO:
        refuse("announcement feed not refreshed to 2027-07-26 (user approval needed)")
    r = LD.build_panel(ORIG0, ORIG1, out_name="panel_l2xvd.parquet")
    if r["end_day"] < BARS_TO_DAY:
        refuse("daily bars not refreshed to 2027-05-30 (user approval needed)")
    spec = json.loads(FROZEN.read_text(encoding="utf-8"))["base"]
    return test(r["panel"], spec)


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read()), indent=1, default=str))
