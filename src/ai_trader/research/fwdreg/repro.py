"""FWDREG reproductions on PRE-registration data (not results; no result row): each frozen read reproduces the published
lead numbers of UNTESTED-1 at the stamp REPRO_AS_OF. Writes data/research/fwdreg/repro.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fwdreg.repro
"""

from __future__ import annotations

import json

from ai_trader.research.fwdreg import common as C
from ai_trader.research.fwdreg import f3b, ofi5, s3r


def run() -> dict:
    r_s3 = s3r.reproduce()
    r_f3 = f3b.reproduce()
    r_of = ofi5.reproduce()
    f3_diff = max(abs(r_f3["got"][k] - v) for k, v in f3b.PUBLISHED.items())
    out = {
        "label": "reproduction on pre-registration data (not a result)",
        "as_of": C.REPRO_AS_OF,
        "H-FWDREG-S3R <- H-S3": {**r_s3, "pass": r_s3["max_abs_diff"] <= 1e-6},
        "H-FWDREG-F3B <- H-F3": {"got": r_f3["got"], "want": f3b.PUBLISHED, "max_abs_diff": f3_diff, "pass": f3_diff <= f3b.REPRO_TOL},
        "H-FWDREG-OFI5 <- H-F1": {**r_of, "pass": r_of["max_abs_diff"] <= ofi5.REPRO_TOL},
    }
    C.write_json("repro.json", out)
    return out


if __name__ == "__main__":
    o = run()
    print(json.dumps(C.jsonable({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("got", "want")})
                                 for k, v in o.items()}), indent=1, default=str))
