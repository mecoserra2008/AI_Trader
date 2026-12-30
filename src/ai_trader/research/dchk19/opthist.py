"""D-OPTHIST-MANIFEST (DCHK19 exact check, descriptive): is the irreplaceable option history complete and pinned?

Every parquet file of data/research/options (BTC) and data/research/options_eth (ETH) is opened READ ONLY, one file at a time
(never moved, renamed, rewritten or deleted): sha256 of the bytes, size, rows, trades (sum n), instruments, first / last hour,
hours of the month with no row, the longest empty run, days with no row, per-day expiries / instruments / rows / hours with
trades, rows outside the file's month, duplicate (instrument, hour) keys, null last_iv / last_mark shares; compared with the
folder's manifest.json. Output data/research/dchk19/options_manifest.json.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk19.opthist
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import numpy as np

from . import common as C

UTC = timezone.utc
FOLDERS = {"BTC": (C.ROOT / "data" / "research" / "options", "btc", ("2020-01", "2026-11")),
           "ETH": (C.ROOT / "data" / "research" / "options_eth", "eth", ("2024-11", "2026-12"))}


def months(a: str, b: str) -> list[str]:
    y, m = map(int, a.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= b:
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def month_bounds(ym: str) -> tuple[datetime, datetime]:
    y, m = map(int, ym.split("-"))
    a = datetime(y, m, 1, tzinfo=UTC)
    b = datetime(y + (m == 12), 1 if m == 12 else m + 1, 1, tzinfo=UTC)
    return a, b


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def file_stats(p, ym: str, last_day: str | None) -> dict:
    import pyarrow.parquet as pq

    st = p.stat()
    sha = C.sha256_file(p)
    pf = pq.ParquetFile(p)                               # read only
    t = pf.read(columns=["instrument", "expiry", "n", "n_block", "hour", "last_iv", "last_mark"])
    hour = t.column("hour").to_numpy().astype("datetime64[ms]").astype(np.int64)
    inst = np.asarray(t.column("instrument").to_pylist(), dtype=object)
    exp = t.column("expiry").to_numpy().astype("datetime64[D]").astype(np.int64)
    n = t.column("n").to_numpy().astype(np.int64)
    iv = t.column("last_iv").to_numpy(zero_copy_only=False).astype(float)
    mk = t.column("last_mark").to_numpy(zero_copy_only=False).astype(float)
    a, b = month_bounds(ym)
    a_ms, b_ms = int(a.timestamp() * 1000), int(b.timestamp() * 1000)
    # expected hours: the calendar month, capped at the manifest's last_day for a month still being filled
    end = b
    if last_day:
        ld = datetime.fromisoformat(last_day).replace(tzinfo=UTC) + timedelta(days=1)
        end = min(b, ld)
    n_hours_exp = int((end - a).total_seconds() // 3600)
    h_idx = (hour - a_ms) // 3_600_000
    inside = (hour >= a_ms) & (hour < b_ms)
    present = np.zeros(int((b - a).total_seconds() // 3600), dtype=bool)
    present[h_idx[inside]] = True
    empty = ~present[:n_hours_exp]
    d_idx = h_idx[inside] // 24
    n_days_exp = (n_hours_exp + 23) // 24
    per_day = []
    for d in range(n_days_exp):
        m = d_idx == d
        sel = np.where(inside)[0][m]
        per_day.append([int(len(np.unique(exp[sel]))), int(len(set(inst[sel]))), int(m.sum()), int(present[d * 24:(d + 1) * 24].sum())])
    key = np.char.add(inst.astype(str), hour.astype(str))
    dup = int(len(key) - len(np.unique(key)))
    return {"file": p.name, "sha256": sha, "bytes": st.st_size, "mtime": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(),
            "rows": int(t.num_rows), "trades": int(n.sum()), "n_block": int(t.column("n_block").to_numpy().astype(np.int64).sum()), "instruments": int(len(set(inst))),
            "first_hour": datetime.fromtimestamp(hour.min() / 1000, UTC).isoformat() if len(hour) else None,
            "last_hour": datetime.fromtimestamp(hour.max() / 1000, UTC).isoformat() if len(hour) else None,
            "rows_outside_month": int((~inside).sum()), "dup_instrument_hour": dup,
            "hours_expected": n_hours_exp, "hours_empty": int(empty.sum()), "longest_empty_run_h": longest_run(empty),
            "days_expected": n_days_exp, "days_empty": int(sum(1 for x in per_day if x[2] == 0)),
            "expiries_per_day_min": min((x[0] for x in per_day), default=0), "expiries_per_day_median": float(np.median([x[0] for x in per_day])) if per_day else 0,
            "expiries_per_day_max": max((x[0] for x in per_day), default=0),
            "null_last_iv_share": round(float(np.mean(~np.isfinite(iv))), 5) if len(iv) else None,
            "null_last_mark_share": round(float(np.mean(~np.isfinite(mk))), 5) if len(mk) else None,
            "per_day_expiries_instruments_rows_hours": per_day,
            "empty_hours": [datetime.fromtimestamp((a_ms + 3_600_000 * i) / 1000, UTC).strftime("%Y-%m-%dT%H") for i in np.where(empty)[0][:200]]}


def main() -> dict:
    out = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), "read_only": True, "assets": {}}
    for asset, (folder, pfx, (m0, m1)) in FOLDERS.items():
        man_p = folder / "manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8")).get("months", {}) if man_p.is_file() else {}
        files = sorted(p for p in folder.glob(f"{pfx}_*.parquet") if re.fullmatch(rf"{pfx}_\d{{4}}-\d{{2}}\.parquet", p.name))
        have = {p.name[len(pfx) + 1:len(pfx) + 8]: p for p in files}
        exp = months(m0, m1)
        rows = {}
        for ym in sorted(have):                       # one month at a time
            me = man.get(ym, {})
            s = file_stats(have[ym], ym, me.get("last_day"))
            s["manifest"] = {k: me.get(k) for k in ("rows", "trades", "bytes", "complete", "last_day", "fetched_at")}
            s["manifest_match"] = {"rows": me.get("rows") == s["rows"], "bytes": me.get("bytes") == s["bytes"]}
            # manifest 'trades' counts every fetched trade; the file keeps n (book) + n_block on hours with a book trade
            # (options_download.aggregate drops block-only instrument-hours), so trades >= n + n_block by design
            s["manifest_trades_minus_n_nblock"] = None if me.get("trades") is None else me["trades"] - s["trades"] - s["n_block"]
            s["manifest_trades_le_ok"] = None if me.get("trades") is None else me["trades"] >= s["trades"] + s["n_block"]
            rows[ym] = s
            C.log(asset, ym, s["rows"], s["hours_empty"], s["manifest_match"])
        out["assets"][asset] = {
            "folder": str(folder.relative_to(C.ROOT)).replace("\\", "/"), "files": len(files), "expected_range": [m0, m1],
            "missing_months": [m for m in exp if m not in have], "extra_months": [m for m in have if m not in exp],
            "manifest_sha256": C.sha256_file(man_p) if man_p.is_file() else None, "manifest_months": len(man),
            "manifest_months_without_file": [m for m in man if m not in have],
            "manifest_incomplete": [m for m, v in man.items() if not v.get("complete")],
            "total_rows": sum(r["rows"] for r in rows.values()), "total_trades": sum(r["trades"] for r in rows.values()),
            "total_bytes": sum(r["bytes"] for r in rows.values()),
            "months_with_mismatch": [m for m, r in rows.items() if not all(r["manifest_match"].values())],
            "months_with_empty_days": {m: r["days_empty"] for m, r in rows.items() if r["days_empty"]},
            "months_with_dups": {m: r["dup_instrument_hour"] for m, r in rows.items() if r["dup_instrument_hour"]},
            "months_rows_outside": {m: r["rows_outside_month"] for m, r in rows.items() if r["rows_outside_month"]},
            "hours_empty_total": sum(r["hours_empty"] for r in rows.values()), "hours_expected_total": sum(r["hours_expected"] for r in rows.values()),
            "longest_empty_run_h": max((r["longest_empty_run_h"] for r in rows.values()), default=0),
            "months": rows}
    p = C.save("options_manifest.json", out)
    out_sha = C.sha256_file(p)
    C.save("options_manifest.sha256.json", {"options_manifest.json": out_sha, "bytes": p.stat().st_size})
    C.log("manifest", p.stat().st_size, out_sha[:16])
    return out


if __name__ == "__main__":
    main()
