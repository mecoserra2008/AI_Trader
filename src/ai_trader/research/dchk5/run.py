"""Run DCHK5 checks and write data/research/dchk5/<id>.json.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name dchk5_<group> -- \\
        .venv/Scripts/python.exe -m ai_trader.research.dchk5.run <group>
groups: light (sect, pkt, costs w/o stream, cal, ops w/o D3, PEG), d3, stream (D-PB-1 with the stream, D-KILL-1), ch, all.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import polars as pl  # noqa: E402

from ai_trader.research.dchk5 import common as C  # noqa: E402


def _save(cid: str, r: dict) -> None:
    C.save(cid, r)
    print(f"{cid}: {r.get('result')} bug={r.get('bug')}", flush=True)


def light() -> None:
    from ai_trader.research.dchk5 import cal, costs, ops, pkt, sect, trend

    _save("D-SECT-1", sect.d_sect_1())
    r2, r3 = sect.d_sect_2_3()
    _save("D-SECT-2", r2)
    _save("D-SECT-3", r3)
    _save("D-SECT-4", sect.d_sect_4())
    S = pkt.sessions()
    _save("D-PKT-1", pkt.d_pkt_1(S))
    _save("D-PKT-2", pkt.d_pkt_2(S))
    _save("D-PKT-3", pkt.d_pkt_3(S))
    _save("D-PKT-4", pkt.d_pkt_4(S))
    _save("D-PKT-5", pkt.d_pkt_5())
    _save("D-PNR-1", pkt.d_pnr_1())
    _save("D-FEE-2", costs.d_fee_2())
    _save("D-FEE-1", costs.d_fee_1())
    _save("D-INST-1", costs.d_inst_1())
    _save("D-CAL-1", cal.d_cal_1())
    _save("D-CAL-2", cal.d_cal_2())
    _save("D-CAL-3", cal.d_cal_3())
    _save("D-LIVE-1", ops.d_live_1())
    _save("D-LIVE-2", ops.d_live_2())
    _save("D-UNI-1", ops.d_uni_1())
    _save("D-SIG-2", ops.d_sig_2())
    _save("D-FLD-1", ops.d_fld_1())
    _save("D-PEG-1", trend.d_peg_1())


def d3() -> None:
    from ai_trader.research.dchk5 import ops

    _save("D-D3-1", ops.d_d3_1())


def stream() -> None:
    from ai_trader.research.dchk5 import costs, trend

    st = costs.stream_trades_now()
    _save("D-PB-1", costs.d_pb_1(st))
    R = trend.historical_stream()
    _save("D-KILL-1", trend.d_kill_1(R))


def ch() -> None:
    from ai_trader.research.dchk5 import ch as CH

    r = CH.d_ch_1()
    rows = r.pop("_rows")
    C.OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([{k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in x.items()} for x in rows], infer_schema_length=None).write_parquet(C.OUT / "dch1_rows.parquet")
    _save("D-CH-1", r)


def main(argv: list[str]) -> None:
    g = argv[0] if argv else "light"
    t = time.time()
    for name, fn in (("light", light), ("d3", d3), ("stream", stream), ("ch", ch)):
        if g in (name, "all"):
            fn()
    print(f"done {g} in {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
