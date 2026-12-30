"""LATEREAD2 later reads (registered with block LATEREAD2 before any 2027 data existed; frozen code, see frozen.py).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name lateread2 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.lateread2.later <id> [--allow-changed]

ids: MEC-RV4-LEG-L, TRT-BASISCTR-L, REP-AS1-SPOT-L, AUD-PEGT-L (on or after 2027-02-03), MEC-TFOPEN-SLIP-L (2027-03-02),
SURF-POOL-L (2027-07-02). Each read refuses before its date, unless the LATEREAD2 premise passed (RB-1), and when a pinned
source or the frozen SURF parameter file changed (--allow-changed runs it anyway and records every changed pin as a
deviation). Lake reads are point in time at the read date 00:00 UTC. One segment: clean_holdout (new data). A read whose
feed is missing is recorded inconclusive with run false (data-failed)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import polars as pl

from . import common as C
from . import frozen as F

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (frozen.pins(), LATEREAD2 premise)
    "janrep.xv_extract_window": "26fcef3bb4c331b4f6b763f7a3b7e7002fb1b5c056b8cdc6612605cd475e4153",
    "janrep.window_events": "f8420bccc4c4d586c1574f23f84599ae502962fe794df9fd8cccf39b7515e6b0",
    "janrep.coin_series_window": "9b8e6cd9cccb6f2acc55e0e7cf282f0fe9b253867484037d5d09bff7b18762f2",
    "janrep.session_of": "4a42e4984714c750452a56865586aff8862a62c925cbb686d2638d05a022ca35",
    "microrep.xv_events": "c91e8bffa753786d55b8e1b517807c232e9732c6d50af8620d179ab4f9cae84c",
    "microrep.trailing_med_mad": "725f136d7cd5ad14b17e64445970fcd890dec29f0415acb0537aa4227edfdd55",
    "microrep._xv_frame": "672aecd5b6801e258a5b517dfc929a7cefa19f08d2637436e12b60ed80123593",
    "microrep.seg_test": "8dd89c3eca541faf701f46cc64a4c78aefaf05774a20ac6642fb4418b65fabff",
    "microrep.cr1_ratio": "01db40730182aaa6e102d5b804fe4c5c56b738bbb6bf8efc95aae38c790f0cd6",
    "microrep.cluster_boot_means": "e3df6fb8950a9adf76a403cef1dc33790d6dde120ce51eeff3f9b5e1f2704c5c",
    "microrep.holm": "2582b78cf9093fa96960096beac3d5073efad4f0deaa0f8c4875fb7823cd933f",
    "microrep.symday": "ccf52ffec8fe045e6710b8f46ee30b62eaf17a3bc71b19d3aac800bc6613c0a4",
    "microrep.AS1Stream": "e6a129aa29ed95a4ef258721944a3e2b9f14e91c0af5d3268662e7b678ac6a9c",
    "microrep.as1_inputs": "bc264a9d96a66882a8da77204f322ae182460a437354aafe92472e85bded3aab",
    "microrep.day_grid": "ee6e86f0dfd5559170599d3b2e97349f065ad4bb55054a5ae196796227dd42f7",
    "microrep.flow.run_as1": "1f70c4080206a9da7792adccba247a8d20e089309cee7d6147838f6d07050b37",
    "microrep.flow.read_day": "94dbac58e5c79ce8abea2b61791e3d31ef55bf92b6718968ea570295c875d4ef",
    "microrep.flow.day_symbols": "ca075f716f31fa66a5b19f572e28410f8ad9f3393371f357e0401c98addc9174",
    "microrep.xs_files": "eb83d848aa435f2e5fd5a183db090c375ecc4ff738626ddbbbc4512f2c6b50bb",
    "microrep.basis_values": "7cb949762eb900bcfbb4b1e8f0f95b134e365fe650277b9048d688f5302e7827",
    "xvbasis.legs": "ff27205928c1b5d282bdc56aab8b86a2e68d6e12ad238c7e2f9fd00e3bffc2ee",
    "xvbasis.consensus_legs": "45f22ea2297fc3d57c59720c1666030f9a2a0ca623a2f3f6729f7ac919412112",
    "xvbasis.bybit_share": "9748f19899df36ffd4a5b9e2b2403394665fbb757b3ef59504bcf0971d30d0f7",
    "xvbasis.ctr.eligible": "64634479c8ef7ea94f22c419fd89dc6656253d6c0402edfc5953f406242f701d",
    "xvbasis.ctr.ctr_rule": "02170969ae6f07d065748e4557a12e2667172be02edadd02df99fe2c6589d2f0",
    "v1ccost.trait_test": "5d7d04f1d8df23c5f7274111e96abe5fbd0b3f183136504a56f7eb3c1c14b27a",
    "costaud.build.compact": "896c8361a5f62833b588355a87f3e52239af05e1fdff087122592da7f25f020d",
    "costaud.measure.load_sym": "98d28094e5d549a9ab34f0fdf7398d2e2f1f011fab16360020ff683b42a98fe3",
    "costaud.measure.arrays": "f23a7c71bd5c5148b69d85fce8a552aa338249f6fb21d69668f66a896c3fdf61",
    "costaud.measure.sym_meta": "deb67ebded54024a780bc9787c097ce20d72dc4a5f835c7d9fd84ef31f0b7a30",
    "costaud.measure.peg_rows": "8b2b32d19a12b079177a35248a9899e86bd2a634fdab30be167398c0770e786f",
    "costaud.measure.fill_state": "e00d4ab7f13c513a62ba012608b10fb45cfdfb5cce3ee7f0868548f90295e862",
    "costaud.common.touch_arrays": "76399c7e42874a03d5bb4a635fe992093cc1d390dc5457fa3bfba3a3c5deaa2d",
    "costaud.common.taker_slip": "34189458863cdb175299cb85b7657e3189a7b7c5d859f3925069aff7a7ddf2a5",
    "costaud.common.walk_bp": "7674001938335541d310c459f215ff78b137bcd6501ff32c85abe393161869db",
    "costsess.pegt.sim_symbol": "1bb9ba90510b5e78789933d6927f90717119c007399239f0fda8c027b9a3a253",
    "costsess.pegt.dec_index": "875aa5ed15afa6532b34997c20fac07149c3cdd653026d370ed865903555e3a3",
    "costsess.pegt.valid": "4671de633bbb99fa118c8d57eb0fd9827d16ce1a8a4ba1470936a661aae34b57",
    "costsess.pegt.pair_table": "6e01d7d8b373595ff24e5fdbe8c0f265b1673d3aac45d1747d31d022619933f8",
    "costsess.pegt.sessions_raw": "334488f7f52c94c605f91bc83ee39f584d2f5b48af430876cf8a3aac28f39df3",
    "costsess.mean_vs_bar": "832248f7afb04a2eeadd304dee83d519b2b101a44da7684e5461f81e64a0a9d3",
    "costsess.part_of": "9f317c4041495eb44d9b09c3f7cbb34be84a65973310b61e2db83d27caabd23b",
    "costsess.holm": "06066d941006eef56e851a3cab135caecb683386e56e03b65764c3a256881759",
    "tfrep.slip.ratio_cell": "e873f7192f140df61454395ad4dc2e723e2c13f402872a335cf0aeca519581ee",
    "tfrep.et_minutes": "33b7f29dde8f46f1fca8b6fba24c856b994fdf26e8583f19fcd6356ef3d0f1f1",
    "stoptape.tape_slip": "076f72f5e2fa5f71aa5902f4f95748163c647a611cabed8abbfe66766d86fc65",
    "stoptape.woodruff": "5d3c03f327abff5ead1d7756e0b02a6b8ea072f10d69a0faa5fdfbae293d519f",
    "surf.data.origins": "88632964848f15a3bd290dc549ae3abb57eef5b3f07345087998d9670b3ae467",
    "surf.data.hourly": "9cf863375bc53c04af50db00f529df45db6dc72e8769d6c83668c5b90aa83bcc",
    "surf.data.svi_inputs": "40c1a366e55c0f11bd3ed2ad4bfc272bc0c9b4efd0bac3c963a21e83ac1137e6",
    "surf.data.segment": "d2d223ec4040aaf54f7e0b604daf0afd96f9909ab2ee3861744120f929415de9",
    "surf.density.rnd_batch": "57b1264c7b30e4101b977fdea9d0214c8917a9d7110211b82e2f0aa93f317e81",
    "surf.run.forecasts": "30e2ac001394b694fddc3a0c52608036a78ff4145343d12d73c12911ef5b9ec5",
    "surf.run.date_avg": "3e4a521b1dbd6a8a306878919ca17c243d8f83e17cdf771f758e352f59b332d0",
    "surf.models.HarT": "54f326262e0d68a7e7055b51ce3e02181918c42a6b5a6c571f5e9d82f1f4386a",
    "surf.models.Rnd": "42f046ca1a87eb767f0a25cfbcaae9381333a7acff7ca4c14d1da4cff97abca6",
    "surf.scoring.dm_one_sided": "a6bfd544875d1621244409ca9d455d12f0706c633fc2f2c00c6027f40f43619c",
    "surf.scoring.nw_lag": "c5c0bd295c3a4d4f18090b8a18d6df3c7e98fed2ab89dc2c1b225e2c4b55ffab",
    "surf.scoring.floor_log": "d2e93e1f284bece0f0d5e5bb55f73aecc92acb07dd689aaa8baf7d1712489924",
    "lateread2.leg_table": "78d338d6269c5833a12c20a6e9ce675995612fe87d22327602dd160fa5029337",
    "lateread2.rv4_cell": "42d43ba41013afd4971dd277ec673ba17eb7550b53c5a436255e74c2a2d42901",
    "lateread2.rv4_stat": "bcaff9dd19ffbc6bbeb251a574bdf1a9656a906a6227fd4c4ff5106031f63911",
    "lateread2.rv4_extract_events": "8f671fc29c2030b22443bfdf6e479f75589a2629116c0a9eeb27049540585746",
    "lateread2.basisctr_trait": "d037ce6cc161151ce2f5ca1fabd1c303bc979e07cf01ad4628a0477821b9f1c5",
    "lateread2.as1_spot_hours": "7dab2ea77fcba1ad4380d35f97e7a5e03f591839b57b99bdd0d2ad2a7ef10b5a",
    "lateread2.as1_spot_stat": "da69e3f3b3aa93e4269d22a5651bebf4cd1bab056a22df106f1ef342a1c31c76",
    "lateread2.day_symbols_asof": "4c66be391bc47b69c97116d19283b5342675d029bac12fccc566cfce0ec576b9",
    "lateread2.c3_build_day": "09e33fae893201f55b895ac648650798a816981aac1d5c24e8461582be879587",
    "lateread2.instruments_hist": "2ea9e3f68139d28b9144908a27ba2c194552375e1f08a9276f470ad3c2f7b0e5",
    "lateread2.pegt_anchors": "af43e360252da6f18453f375314814956e0e22eaffdc8e0d7024b27826eb8750",
    "lateread2.pegt_posts": "b3c3c4ce637400ef41a385f3c14fe8a5cc45d52cb99c79e067a0697449188877",
    "lateread2.pegt_symbol": "6db6d4785db87c9da29153af58574b84d7d04a6f44198bd2665d342e94c788a5",
    "lateread2.pegt_one_part": "2bfa6f9c8de8fb9fc9390ad36bdde25377f6ad932056edc73048df37d678151f",
    "lateread2.tfopen_label": "8bd0798626a91ddfabb9a9892b8ae2675e4dc6c32a12787064925e74eb711b39",
    "lateread2.tfopen_stat": "3511ea143e800f5bf94613e697b86a8edad64ebea973e76edf102e53f4a2f1b5",
    "lateread2.tfopen_events": "92c518fbdd74cf0e2251fa118b259a47cc3b79cfd50f0150e0ed399155875297",
    "lateread2.surf_frames": "a25ae3577aa5431b5b3985d30339ddf9c95530ef6a8fb12999bcb5853105fcdf",
    "lateread2.pool_diff": "a288754acfa9650c0767d8bed61a463c67405f984994422a72a782c9ee805461",
    "lateread2.surf_stat": "6f5526f2bb21e151cd28be9454ea000efd81edb8ada73ceb4dc4bb452a2b73c6",
    "lateread2.surf_params_diff": "74d7031ded2cb73627589f6175bc6e081b51ddaa4d01943247fa748dc822f4cd",
    "lateread2.constants": "d22d6edbeb99788d744bc08e073a5b07cd56f95672681775281cc8127b9cf2aa",
}


def _gate(hid: str, now: datetime, allow_changed: bool) -> dict:
    if now < C.READ[hid]:
        raise SystemExit(f"{hid} is read on or after {C.READ[hid].date()}; now {now.isoformat()}")
    pr = C.load("premise.json") if (C.OUT / "premise.json").exists() else {}
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: the LATEREAD2 premise output is missing or did not pass")
    got = F.pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if C.SURF_PARAMS_SHA256 and C.sha_file(C.SURF_PARAMS_FILE) != C.SURF_PARAMS_SHA256:
        changed["surf_params_1d.json"] = [C.SURF_PARAMS_SHA256, C.sha_file(C.SURF_PARAMS_FILE)]
    if changed and not allow_changed:
        raise SystemExit(f"{hid}: pinned sources changed since registration: {sorted(changed)} (use --allow-changed to read and record them)")
    return {"changed_pins": changed, "read_as_of": C.READ[hid].isoformat()}


def _days(lo: datetime, hi: datetime) -> list[datetime]:
    out, d = [], lo
    while d < hi:
        out.append(d)
        d += timedelta(days=1)
    return out


def _lakes(mem: str = "400MB") -> list:
    from ai_trader.storage.lake import Lake

    out = []
    for root in (None, C.ROOT / "data" / "archive"):
        if root is not None and not (root / "flow_3s").is_dir():
            continue
        lk = Lake(root=root) if root else Lake()
        lk.con.execute(f"SET memory_limit = '{mem}'")
        lk.con.execute("SET threads = 1")
        out.append(lk)
    return out


def rv4_leg_l(now: datetime, allow_changed: bool = False) -> dict:
    g = _gate("MEC-RV4-LEG-L", now, allow_changed)
    lo, hi = C.XV_EXTRACT
    df, ev = F.rv4_extract_events(lo, hi, C.JAN, C.XV_DAYS)
    out = {"id": "MEC-RV4-LEG-L", "segment": "clean_holdout", **g, "minutes": df.height, "events": ev.height}
    if ev.height == 0:
        out.update(verdict="inconclusive", run=False, why="no January xvenue minutes or spikes (data-failed)")
    else:
        L = F.leg_table(df, ev, C.ms(lo), C.ms(hi))
        L.write_parquet(C.guard(C.OUT / "later_rv4_legs.parquet"))
        out.update(F.rv4_stat(L), run=True)
    C.save("later_rv4_leg_l.json", out)
    return out


def basisctr_l(now: datetime, allow_changed: bool = False) -> dict:
    from ai_trader.research.microrep.premise import xs_files

    g = _gate("TRT-BASISCTR-L", now, allow_changed)
    base, target = xs_files(*C.BASIS_BASE), xs_files(*C.BASIS_TARGET)
    out = {"id": "TRT-BASISCTR-L", "segment": "clean_holdout", **g, **F.basisctr_trait(base, target)}
    out["run"] = out.get("n_tokens", 0) >= 6
    C.save("later_basisctr_l.json", out)
    return out


def as1_spot_l(now: datetime, allow_changed: bool = False) -> dict:
    g = _gate("REP-AS1-SPOT-L", now, allow_changed)
    days = _days(*C.AS1_DAYS)
    H = F.as1_spot_hours(days, C.AS1_DAYS[1], C.READ["REP-AS1-SPOT-L"], _lakes())
    out = {"id": "REP-AS1-SPOT-L", "segment": "clean_holdout", **g, "symbol_hours": H.height}
    if H.height == 0:
        out.update(verdict="inconclusive", run=False, why="no January spot flow_3s (data-failed)")
    else:
        H.write_parquet(C.guard(C.OUT / "later_as1_spot.parquet"))
        out.update(F.as1_spot_stat(H, C.ms(C.JAN[0]), C.ms(C.JAN[1])), run=True)
    C.save("later_as1_spot_l.json", out)
    return out


def pegt_l(now: datetime, allow_changed: bool = False) -> dict:
    from ai_trader.research.costsess import common as CS
    from ai_trader.research.costsess import pegt as CP

    g = _gate("AUD-PEGT-L", now, allow_changed)
    as_of = C.READ["AUD-PEGT-L"]
    cdir = C.OUT / "c3_jan"
    syms = list(CS.universe_l())
    built = []
    lakes = _lakes("300MB")
    for day in _days(*C.PEGT_BUILD):
        r = {"day": day.date().isoformat(), "rows": 0}
        for lk in lakes:
            r = F.c3_build_day(lk, day, syms, cdir, as_of)
            if r.get("rows") or r.get("skipped"):
                break
        built.append(r)
    inst = F.instruments_hist(as_of)
    posts = F.pegt_posts(*C.JAN)
    anc = F.pegt_anchors(C.JAN[0], C.JAN[1], posts)
    parts = []
    for s in syms:
        P = F.pegt_symbol(s, cdir, C.JAN[0] - timedelta(hours=1), C.JAN[1], anc, inst)
        if P.height:
            parts.append(P)
    out = {"id": "AUD-PEGT-L", "segment": "clean_holdout", **g, "build": built, "posts": len(posts)}
    if not parts:
        out.update(verdict="inconclusive", run=False, why="no January c3 rows (data-failed)")
    else:
        P = pl.concat(parts, how="diagonal_relaxed")
        P.write_parquet(C.guard(C.OUT / "later_pegt_rows.parquet"))
        res = {}
        for k, nm in enumerate(("m13", "post", "m9", "m39")):
            if nm not in anc:
                continue
            res[nm] = F.pegt_one_part(CP.pair_table(P, nm), seed=C.SEED + 41 + 10 * k)
        out.update(anchors=res, verdict=res["m13"]["verdict"], run=True)
    C.save("later_pegt_l.json", out)
    return out


def tfopen_l(now: datetime, allow_changed: bool = False) -> dict:
    g = _gate("MEC-TFOPEN-SLIP-L", now, allow_changed)
    out = {"id": "MEC-TFOPEN-SLIP-L", "segment": "clean_holdout", **g}
    if not C.MSTAPE_2027.is_dir():
        out.update(verdict="inconclusive", run=False, why="no January-February 2027 MSTAPE extraction (user decision, data gap 4): data-failed")
    else:
        ev = F.tfopen_events(C.MSTAPE_2027, C.ms(C.TF_WIN[0]), C.ms(C.TF_WIN[1]))
        d = F.tfopen_label(ev) if ev.height else ev
        out["events"] = d.height
        out.update(F.tfopen_stat(d) if d.height else {"verdict": "inconclusive", "why": "no events"}, run=bool(d.height))
    C.save("later_tfopen_l.json", out)
    return out


def surf_pool_l(now: datetime, allow_changed: bool = False) -> dict:
    g = _gate("SURF-POOL-L", now, allow_changed)
    frames, params = F.surf_frames(C.SURF_AS_OF)
    frozen = json.loads(C.SURF_PARAMS_FILE.read_text(encoding="utf-8"))
    pdiff = {x: F.surf_params_diff({"p": params[x]}, {"p": frozen[f"{x}|1d"]}) for x in params}
    pdf = F.pool_diff(frames, C.ms(C.SURF_WIN[0]), C.ms(C.SURF_WIN[1]))
    out = {"id": "SURF-POOL-L", "segment": "clean_holdout", **g, "origins": pdf.height, "params_max_abs_diff": pdiff}
    out.update(F.surf_stat(pdf["v"].to_numpy()) if pdf.height >= 20 else {"verdict": "inconclusive", "why": "fewer than 20 origins"}, run=pdf.height >= 20)
    C.save("later_surf_pool_l.json", out)
    return out


RUNS = {"MEC-RV4-LEG-L": rv4_leg_l, "TRT-BASISCTR-L": basisctr_l, "REP-AS1-SPOT-L": as1_spot_l, "AUD-PEGT-L": pegt_l,
        "MEC-TFOPEN-SLIP-L": tfopen_l, "SURF-POOL-L": surf_pool_l}

if __name__ == "__main__":
    hid = sys.argv[1]
    r = RUNS[hid](datetime.now(UTC), allow_changed="--allow-changed" in sys.argv[2:])
    print(json.dumps(C.jsonable({k: v for k, v in r.items() if k in ("id", "verdict", "run", "primary", "changed_pins", "why")}), indent=1)[:3000])
