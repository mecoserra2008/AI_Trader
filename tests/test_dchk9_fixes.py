"""Offline tests for DCHK-9's safe-to-fix-now items (2026-12-29): the extractor disk guard (D-DISK-1, a wrapper because the
extractors are pinned), the governor's 'killed' end line (D-GOV-4), the LQ3 age on the challenge card (D-LQ3-1, display
only), liquidation coverage on the tape card (D-LQ-COV, tape only) and the RSS-only sentiment label (D-SENT-3).
The liveness changes (D-LIV-1..4) are tested in tests/test_liveness.py."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import challenge as CH
from ai_trader.desk import sentiment as SE
from ai_trader.desk import snapshot as SN
from ai_trader.desk import tape as T
from ai_trader.ops import diskguard as DG
from ai_trader.ops import guarded_extract as GE
from ai_trader.ops import liveness as L

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------- D-DISK-1: the disk guard
def test_diskguard_rule_matches_stoptail():
    from ai_trader.research.stoptail import common as STC

    assert DG.FLOOR_BYTES == STC.MIN_FREE_BYTES == 20e9 and DG.DISK_EXIT == 3
    assert DG.check(free=21.0e9).ok and DG.check(free=21.0e9 - 1).ok is False      # free - 1 GB reserve >= 20 GB
    assert DG.check(free=20.5e9, reserve=0).ok and not DG.check(free=19.9e9, reserve=0).ok


def test_guard_warn_line_is_a_disk_stop_for_liveness():
    line = DG.check(free=18.4e9).warn_line("ai_trader.research.repl2b.pegf extract", datetime(2027, 1, 3, 11, 40, tzinfo=UTC))
    assert line.startswith("### WARN 2027-01-03T11:40:00Z free disk 18.4 GB < 21.0 GB") and "exit 3" in line
    ev = L.parse_log(["### 2027-01-03T11:40:00Z", line, "### exit 3"])
    assert [e.kind for e in ev] == ["pass", "disk", "exit"] and ev[2].code == 3


def test_guarded_extract_refuses_below_floor_and_runs_nothing(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(GE.runpy, "run_module", lambda *a, **k: called.append(a))
    monkeypatch.setattr(DG, "free_bytes", lambda path=None: int(15e9))
    assert GE.main(["ai_trader.research.repl2b.pegf", "extract"]) == 3
    assert called == [] and capsys.readouterr().out.startswith("### WARN ")


def test_guarded_extract_runs_module_unchanged(monkeypatch):
    seen = {}

    def fake_run(mod, run_name=None, alter_sys=False):
        seen.update(mod=mod, run_name=run_name, alter_sys=alter_sys, argv=list(sys.argv))

    monkeypatch.setattr(GE.runpy, "run_module", fake_run)
    monkeypatch.setattr(DG, "free_bytes", lambda path=None: int(500e9))
    monkeypatch.setattr(sys, "argv", ["x"])
    assert GE.main(["ai_trader.research.repl.as1f", "extract"]) == 0
    assert seen == {"mod": "ai_trader.research.repl.as1f", "run_name": "__main__", "alter_sys": True,
                    "argv": ["ai_trader.research.repl.as1f", "extract"]}


@pytest.mark.parametrize("exc,rc", [(SystemExit(0), 0), (SystemExit(None), 0), (SystemExit(5), 5), (SystemExit("H-REP-PEGF: changed"), 1)])
def test_guarded_extract_passes_the_module_exit_code(monkeypatch, exc, rc):
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(GE.runpy, "run_module", boom)
    monkeypatch.setattr(DG, "free_bytes", lambda path=None: int(500e9))
    monkeypatch.setattr(sys, "argv", ["x"])
    assert GE.main(["ai_trader.research.fwdrep.extract"]) == rc


def test_guarded_extract_only_ai_trader_modules():
    with pytest.raises(SystemExit):
        GE.main(["os", "remove"])


def _lf_sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.mark.parametrize("pins", ["REPL2B_pegf_pins.json", "FWDREP_pins.json"])
def test_pinned_extractors_are_untouched(pins):
    d = json.loads((ROOT / "research" / "hypotheses_pending" / pins).read_text(encoding="utf-8"))
    files = d.get("files", d)
    for rel in ("src/ai_trader/research/repl2b/pegf.py", "src/ai_trader/research/fwdrep/extract.py"):
        if rel in files:
            assert _lf_sha(rel) == files[rel], rel


def test_as1f_frozen_function_untouched():
    from ai_trader.research.repl import as1f

    as1f.check_frozen()          # raises SystemExit when untested2.flow3s.as1 changed


# ------------------------------------------------------------------------------------------- D-GOV-4: governor 'killed'
@pytest.fixture
def gov(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("the governor is Windows-only")
    spec = importlib.util.spec_from_file_location("governor_dfx", ROOT / "scripts" / "ops" / "governor.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    monkeypatch.setattr(g, "RUN", tmp_path)
    monkeypatch.setattr(g, "LOG", tmp_path / "governor.jsonl")
    return g


def _write(g, recs):
    g.LOG.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def _read(g):
    return [json.loads(x) for x in g.LOG.read_text(encoding="utf-8").splitlines()]


def test_open_starts_matches_ends_by_governor_pid(gov):
    recs = [{"ts": 1, "event": "start", "name": "a", "gpid": 11}, {"ts": 2, "event": "end", "name": "a", "gpid": 11, "rc": 0},
            {"ts": 3, "event": "start", "name": "b", "gpid": 12}, {"ts": 4, "event": "start", "name": "old", "slot": 0},
            {"ts": 5, "event": "start", "name": "c", "gpid": 11}]
    assert [r["name"] for r in gov.open_starts(recs)] == ["b", "c"]


def test_reap_logs_killed_once_for_gone_governors(gov):
    _write(gov, [{"ts": 1, "event": "start", "name": "gone", "slot": 2, "mb": 900, "gpid": 101},
                 {"ts": 2, "event": "start", "name": "alive", "slot": 3, "mb": 900, "gpid": 102},
                 {"ts": 3, "event": "start", "name": "done", "slot": 1, "mb": 900, "gpid": 103},
                 {"ts": 4, "event": "end", "name": "done", "slot": 1, "gpid": 103, "rc": 0}])
    out = gov.reap(now=10.0, alive=lambda pid, started: pid == 102)
    assert [(r["name"], r["rc"], r["inferred"], r["gpid"]) for r in out] == [("gone", "killed", True, 101)]
    assert gov.reap(now=11.0, alive=lambda pid, started: pid == 102) == []      # an end line now exists
    assert sum(1 for r in _read(gov) if r.get("rc") == "killed") == 1


def test_pid_alive_on_real_processes(gov):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert gov.pid_alive(os.getpid(), time.time())                   # created before its start line: alive
    assert not gov.pid_alive(os.getpid(), time.time() - 7 * 86400)  # created after the start line: a reused pid
    assert not gov.pid_alive(p.pid, time.time())


def test_end_once_writes_a_single_end(gov):
    e = gov.EndOnce({"name": "j", "slot": 0, "gpid": 7})
    assert e.end(rc="killed", signal="SIGTERM") and not e.end(rc=0)
    recs = _read(gov)
    assert len(recs) == 1 and recs[0]["rc"] == "killed" and recs[0]["event"] == "end"


def test_governor_terminated_outright_is_reaped(gov, tmp_path):
    """TerminateProcess (what a `timeout` kill does to a native process) leaves no end line; the next reap writes it."""
    script = tmp_path / "g.py"
    script.write_text(
        "import argparse, importlib.util, sys\nfrom pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('g', r'{ROOT / 'scripts' / 'ops' / 'governor.py'}')\n"
        "g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)\n"
        f"g.RUN = Path(r'{tmp_path}'); g.LOG = g.RUN / 'governor.jsonl'\n"
        "a = argparse.Namespace(slots='light', mb=200, name='victim', threads=1, cmd=[sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "sys.exit(g.run(a))\n", encoding="utf-8")
    exe = getattr(sys, "_base_executable", sys.executable)          # not the venv launcher: p.pid is the governor's pid
    p = subprocess.Popen([exe, str(script)])
    t0 = time.time()
    while time.time() - t0 < 30 and not (gov.LOG.exists() and '"victim"' in gov.LOG.read_text(encoding="utf-8")):
        time.sleep(0.2)
    assert gov.LOG.exists(), "governor did not start"
    p.kill()                                    # TerminateProcess
    p.wait(timeout=10)
    out = gov.reap()
    assert [(r["name"], r["rc"], r["gpid"]) for r in out] == [("victim", "killed", p.pid)]


# ------------------------------------------------------------------------------------------- D-LQ3-1: LQ3 age (display)
AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def _card(map_as_of: datetime) -> dict:
    row = {"price": 101.0, "dist_logpct": 1.0, "dist_sig24": 0.5, "k_usd": 40}
    return {"symbol": "SOLUSDT", "side": "long", "kind": "open", "source": "spec A", "verdict": "continuation intact", "score": 0,
            "core_score": 0, "core_verdict": "continuation intact", "action": "hold",
            "momentum": {"s": 0.1}, "flow": {"windows": {}},
            "positioning": {"oi": {}, "funding": {}, "liquidations": {},
                            "lq3_map": {"map_as_of": map_as_of.isoformat(), "short_liq_above": {"nearest": row, "largest_10pct": row},
                                        "long_liq_below": {"nearest": row, "largest_10pct": row}, "sum5_k_usd": {"short_above": 40, "long_below": 10}}},
            "levels": {"pivots": []}, "drivers": [], "news": {}, "key_obs": [], "supportive": [], "conditions": []}


def test_lq3_line_prints_age_and_hides_after_20_days():
    # LIQMAP H-AUD-LQ3-DECAY contradicts the 7-day cut: the hide threshold is now 20 d (was 7 d, f64fa1c)
    fresh = CH.card_lines(_card(AS_OF - timedelta(days=2)), AS_OF)
    stale = CH.card_lines(_card(AS_OF - timedelta(days=21.5)), AS_OF)
    old_style = CH.card_lines(_card(AS_OF - timedelta(days=9.5)))            # no as_of: the previous text
    lq = [x for x in fresh if "LQ3" in x]
    assert len(lq) == 1 and "2.0 d old, model" in lq[0] and "shorts above nearest" in lq[0]
    lq = [x for x in stale if "LQ3" in x]
    assert lq == ["- LQ3 map hidden: 21.5 d old (> 20 d; refresh with scripts/lq2_build.py)"]
    assert any("LQ3 map (12-20T00:00, model)" in x and "d old" not in x for x in old_style)
    assert len(fresh) == len(stale) == len(old_style)


def test_lq3_display_change_leaves_verdict_inputs_alone():
    c = _card(AS_OF - timedelta(days=30))
    before = json.dumps(c, sort_keys=True)
    doc = {"version": CH.VERSION, "as_of": AS_OF.isoformat(), "runtime_s": 1.0, "errors": [], "cards": [c],
           "lq3_map": {"as_of": (AS_OF - timedelta(days=30)).isoformat()}, "base_rates": {"status": "not built"}}
    lines = CH.digest(doc)
    assert "(30.0 d old; hidden on the cards, > 20 d)" in lines[1]
    assert json.dumps(c, sort_keys=True) == before and CH.VERSION == "challenge3d.v1"


# ------------------------------------------------------------------------------------------- D-LQ-COV: tape coverage
T0 = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def _liq(rows):
    return pl.DataFrame({"event_ts": [r[0] for r in rows], "side": [r[1] for r in rows], "price": [1.0] * len(rows),
                         "size": [r[2] for r in rows], "known_ts": [r[0] for r in rows]},
                        schema={"event_ts": pl.Datetime("us", "UTC"), "side": pl.Utf8, "price": pl.Float64, "size": pl.Float64,
                                "known_ts": pl.Datetime("us", "UTC")})


def _mins(a: datetime, b: datetime) -> np.ndarray:
    return np.arange(int(a.timestamp()) // 60, int(b.timestamp()) // 60 + 1, dtype=np.int64)


def test_tape_without_alive_minutes_is_unchanged():
    liq = _liq([(T0 - timedelta(minutes=m), "long", 100.0 + m) for m in range(1, 200, 7)])
    a = T.liq_summary(liq, T0)
    assert "coverage" not in a and a["status"] == "ok" and a["1h"]["n"] > 0
    assert T.liq_summary(None, T0) == {"status": "no prints in 24h", **{k: {"long_usd": 0, "short_usd": 0, "n": 0} for k in T.LIQ_WIN}}


def test_tape_coverage_and_downtime_unknown_not_zero():
    # collector down for the 12 h before the last 6 h; a small cluster in the last hour
    alive = np.concatenate([_mins(T0 - timedelta(hours=24), T0 - timedelta(hours=18)), _mins(T0 - timedelta(hours=6), T0)])
    rows = [(T0 - timedelta(hours=20, minutes=m), "long", 50.0) for m in range(0, 40)]          # covered quiet minutes
    rows += [(T0 - timedelta(minutes=10, seconds=s), "short", 400.0) for s in (1, 2, 3)]       # 3 prints, 1 200 USD
    full = T.liq_summary(_liq(rows), T0)
    cov = T.liq_summary(_liq(rows), T0, alive)
    assert cov["coverage"]["24h"] == pytest.approx((6 * 60 + 1 + 6 * 60 + 1) / 1440, abs=2e-3) and cov["coverage"]["1h"] == 1.0
    # zero-filled downtime pulls the 99th percentile down; unknown downtime does not
    assert cov["cluster_60m"]["threshold_usd"] >= full["cluster_60m"]["threshold_usd"]
    # a window with no covered minute and no print is unknown, not zero
    alive_old = _mins(T0 - timedelta(hours=24), T0 - timedelta(hours=5))
    x = T.liq_summary(_liq(rows[:40]), T0, alive_old)
    assert x["coverage"]["1h"] == 0.0 and x["1h"] == {"long_usd": None, "short_usd": None, "n": None} and x["24h"]["n"] == 40
    none = T.liq_summary(None, T0, alive_old)
    assert none["15m"]["long_usd"] is None and none["24h"] == {"long_usd": 0, "short_usd": 0, "n": 0}


def test_tape_flush_lag_tail_counts_as_covered():
    alive = _mins(T0 - timedelta(hours=24), T0 - timedelta(minutes=6))       # flow_3s not flushed for the last 6 min
    assert T.liq_coverage(alive, T0)["15m"] == 1.0
    stale = _mins(T0 - timedelta(hours=24), T0 - timedelta(minutes=30))
    assert T.liq_coverage(stale, T0)["15m"] == 0.0


def test_tape_digest_prints_coverage_and_question_marks():
    alive_old = _mins(T0 - timedelta(hours=24), T0 - timedelta(hours=5))
    tape = T.build_tape(T0, {"AUSDT": {"ticker": {"lastPrice": "1.0"}, "liq": None}}, alive_min=alive_old)
    d = SN.digest_tape(tape)
    assert d[1].startswith("liquidation coverage (collector alive): 0.79 of the last 24 h") and "unknown, not zero" in d[1]
    row = next(x for x in d if x.startswith("| A |"))
    assert "| ?/? |" in row and "| 0/0~ |" in row
    d0 = SN.digest_tape(T.build_tape(T0, {"AUSDT": {"ticker": {"lastPrice": "1.0"}, "liq": None}}))
    assert d0[1] == "liquidation coverage (collector alive): unknown" and "| 0/0 | 0/0 |" in next(x for x in d0 if x.startswith("| A |"))


# ------------------------------------------------------------------------------------------- D-SENT-3: RSS-only label
@pytest.mark.parametrize("reddit,keys,label", [
    (False, {"REDDIT_CLIENT_ID": "missing"}, "RSS headlines only (reddit keys missing)"),
    (False, {"REDDIT_CLIENT_ID": "present"}, "RSS headlines only (no reddit items yet)"),
    (True, {"REDDIT_CLIENT_ID": "present"}, "reddit (official OAuth API) + RSS headlines"),
])
def test_sentiment_sources_label(monkeypatch, tmp_path, reddit, keys, label):
    seen = (T0 - timedelta(hours=1)).isoformat()
    items = [{"source": "rss", "seen_ts": seen}] + ([{"source": "reddit", "seen_ts": seen}] if reddit else [])
    monkeypatch.setattr(SE, "all_items", lambda store, as_of: items)
    monkeypatch.setattr(SE, "hourly_panel", lambda items, as_of: {})
    monkeypatch.setattr(SE, "trend", lambda panel, as_of, since: {"mentions_24h": 0, "z_mentions": None, "trend": "flat"})
    monkeypatch.setattr(SE, "key_status", lambda: keys)
    s = SE.build_sentiment(T0, tmp_path, {"BTC": "BTCUSDT"})
    assert s["method"]["sources"] == label and s["reddit_items_known"] == int(reddit)
    s.update(tickers=[])
    assert f"sources: {label}" in SN.digest_sentiment(s)[0]
