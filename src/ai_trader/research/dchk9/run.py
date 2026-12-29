"""Run every DCHK9 check and save data/research/dchk9/<id>.json.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name dchk9 -- \
        .venv/Scripts/python.exe -m ai_trader.research.dchk9.run [--only D-LQ3-1,...]
"""

from __future__ import annotations

import argparse
import time

from ai_trader.research.dchk9 import common as C
from ai_trader.research.dchk9 import disk, lq, ops

IDS = ("D-LQ3-1", "D-LQ-COV", "D-CH-FLIQ", "D-LIV-1", "D-LIV-2", "D-LIV-3", "D-LIV-4", "D-DISK-1", "D-GX-1", "D-GX-2",
       "D-OPT-1", "D-GOV-2", "D-GOV-4", "D-SENT-3")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(x for x in a.only.split(",") if x) or set(IDS)
    now = ops.now_utc()
    t0 = time.time()

    def done(cid: str, r: dict) -> None:
        r = {"id": cid, "as_of": now.isoformat(), "registered": C.REG, **r}
        C.save(cid, r)
        print(f"{cid}: {r.get('result')} bug={r.get('bug')} rate={r.get('rate')} ({time.time() - t0:.0f}s)", flush=True)

    if "D-LQ3-1" in only:
        done("D-LQ3-1", lq.d_lq3_1())
    if only & {"D-LQ-COV", "D-CH-FLIQ"}:
        ci = lq.coverage_inputs(now)
        if "D-LQ-COV" in only:
            done("D-LQ-COV", lq.d_lq_cov(ci, now))
        if "D-CH-FLIQ" in only:
            done("D-CH-FLIQ", lq.d_ch_fliq(ci))
        del ci
    if only & {"D-LIV-1", "D-LIV-2", "D-LIV-3", "D-LIV-4"}:
        for k, v in ops.d_liv(now).items():
            if k in only:
                done(k, v)
    if "D-GX-2" in only:
        done("D-GX-2", ops.d_gx_2())
    if "D-GOV-2" in only:
        done("D-GOV-2", ops.d_gov_2())
    if "D-GOV-4" in only:
        done("D-GOV-4", ops.d_gov_4(now))
    if "D-SENT-3" in only:
        done("D-SENT-3", ops.d_sent_3())
    if only & {"D-DISK-1", "D-GX-1", "D-OPT-1"}:
        dk = disk.d_disk_1(now) if "D-DISK-1" in only else C.load_out("D-DISK-1")
        if "D-DISK-1" in only:
            done("D-DISK-1", dk)
        if "D-GX-1" in only:
            done("D-GX-1", disk.d_gx_1(now, dk))
        if "D-OPT-1" in only:
            done("D-OPT-1", disk.d_opt_1(now, dk))


if __name__ == "__main__":
    main()
