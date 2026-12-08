"""SENT-LLM: extractor plumbing, budget, retries, point-in-time store and forward scorer. Stub / fakes only: no network."""

import io
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from email.message import Message

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.sent import headlines as H
from ai_trader.research.sent import llm as L
from ai_trader.research.sent import llm_forward as F
from ai_trader.research.sent import llm_run as R
from ai_trader.research.sent.tuples import TupleExtractor

T0 = datetime(2026, 12, 8, 12, tzinfo=UTC)


def _h(k, title, kts=T0 - timedelta(hours=1)):
    return L.Headline(key=k, title=title, knowledge_ts=kts, source_kind="test", doc_id=f"t:{k}")


def test_pins_and_cacheable_prefix():
    assert L.MODEL == "claude-haiku-4-5-20251001" and L.PROMPT_VERSION == "sent-llm-v1"
    # changing the prompt, tool schema or asset table must be a deliberate new prompt version (new track record)
    assert L.PROMPT_SHA256 == "ab64a6e9faf14182b2a5775fcb7f4e54a4b2e066aa686c8c0093ad9430625bab"
    assert L.prefix_tokens_est() >= 1.3 * 4096  # Haiku 4.5 caches only prefixes >= 4096 tokens
    req = L.build_request([_h("a", "SEC sues Kraken")])
    assert req["model"] == L.MODEL and req["temperature"] == 0
    assert req["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert req["tool_choice"] == {"type": "tool", "name": L.TOOL_NAME}
    assert "SEC sues Kraken" in req["messages"][0]["content"] and "SEC sues Kraken" not in req["system"][0]["text"]
    assert set(L.STOCK_PERPS) <= L.ASSET_SET


def test_protocol_extract_single(tmp_path):
    ex: TupleExtractor = L.LLMTupleExtractor(L.StubTransport(), tmp_path, clock=lambda: T0)
    ev = ex.extract("SEC sues Coinbase over staking program", T0 - timedelta(hours=1), doc_id="d1")
    assert ex.version == L.STUB_VERSION and len(ev) == 1
    assert ev[0].source == L.STUB_VERSION and ev[0].target == "COIN" and ev[0].polarity < 0 and ev[0].assets == ("COINUSDT",)
    assert ev[0].knowledge_ts == T0 - timedelta(hours=1) and ev[0].doc_id == "d1"


def test_validation():
    t = L.validate_tuple({"actor": "us sec", "actor_type": "regulator", "action": "teleport", "event_class": "hack_exploit",
                          "target": "Kraken!", "target_type": "exchange", "polarity": -3, "magnitude": 0.7, "novelty": "x",
                          "certainty": 1, "assets": ["BTCUSDT", "FAKEUSDT"], "scope": "crypto_wide", "evidence": "sues kraken"},
                         "SEC sues Kraken over staking")
    assert t.actor == "US_SEC" and t.target == "KRAKEN" and t.action == "other" and t.cameo_root is None
    assert t.polarity == -1.0 and t.novelty == 0.0 and t.assets == ("BTCUSDT",) and t.evidence_ok
    assert {"action", "polarity", "novelty", "assets"} <= set(t.fixes)
    assert L.ACTIONS["attack_hack"] == "18" and L.ACTIONS["criticize_sue"] == "11"


def test_parse_response_missing_and_duplicates():
    batch = [_h("a", "x one"), _h("b", "x two"), _h("c", "x three")]
    body = {"content": [{"type": "tool_use", "name": L.TOOL_NAME, "input": {"items": [
        {"i": 0, "tuples": []}, {"i": 0, "tuples": []}, {"i": 7, "tuples": []}, {"i": 2, "tuples": []}]}}], "stop_reason": "tool_use"}
    out, diag = L.parse_response(body, batch)
    assert set(out) == {0, 2} and diag["missing"] == [1] and diag["duplicate"] == [0] and diag["bad_index"] == 1


def test_stub_extraction_logs_and_budget(tmp_path):
    ex = L.LLMTupleExtractor(L.StubTransport(), tmp_path, clock=lambda: T0)
    heads = [_h(f"k{i}", t) for i, t in enumerate(["Hackers drain $120 million from Solana lender", "Ten cozy winter recipes",
                                                    "SEC sues Coinbase over staking program"] * 30)]
    res = ex.extract_batch(heads)
    assert len(res) == 90 and ex.stats["calls"] == 3  # batches of 40
    assert res["k0"][0].action == "attack_hack" and res["k1"] == []
    rows = [json.loads(x) for x in (tmp_path / "raw" / "2026-12-08.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for r in rows:
        assert {"request_hash", "model", "prompt_version", "prompt_sha256", "usage", "latency_ms", "raw", "user"} <= set(r)
        assert r["model"] == L.MODEL and len(r["request_hash"]) == 64
    u = ex.budget.used()
    assert u["calls"] == 3 and u["cache_read_input_tokens"] > 0 and u["usd"] > 0
    small = L.LLMTupleExtractor(L.StubTransport(), tmp_path / "b", L.DailyBudget(tmp_path / "b", 10_000, 10_000, clock=lambda: T0))
    with pytest.raises(L.BudgetExhausted):
        small.extract_batch(heads)


class _Resp:
    def __init__(self, body):
        self._b = json.dumps(body).encode()
        self.headers = {"request-id": "req_1"}

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code, retry_after=None):
    m = Message()
    if retry_after:
        m["retry-after"] = retry_after
    return urllib.error.HTTPError(L.API_URL, code, "err", m, io.BytesIO(b'{"error":{"message":"overloaded"}}'))


def test_http_retry_backoff_and_key_hygiene(tmp_path):
    secret = "sk-test-NOT-A-REAL-KEY"
    calls, sleeps = [], []
    ok_body = L.StubTransport()(L.build_request([_h("a", "SEC sues Coinbase")])).body

    def opener(req, timeout):
        calls.append(req)
        assert req.get_header("X-api-key") == secret and req.get_header("Anthropic-version") == L.API_VERSION
        if len(calls) <= 2:
            raise _http_error(529, retry_after="1" if len(calls) == 1 else None)
        return _Resp(ok_body)

    tr = L.HTTPTransport(secret, opener=opener, sleep=sleeps.append)
    assert secret not in repr(tr)
    ex = L.LLMTupleExtractor(tr, tmp_path, clock=lambda: T0)
    res = ex.extract_batch([_h("a", "SEC sues Coinbase")])
    assert "a" in res and len(calls) == 3 and sleeps[0] == 1.0 and len(sleeps) == 2
    log = (tmp_path / "raw" / "2026-12-08.jsonl").read_text(encoding="utf-8")
    assert secret not in log and json.loads(log.splitlines()[0])["attempts"] == 3

    def bad(req, timeout):
        raise _http_error(400)

    tr2 = L.HTTPTransport(secret, opener=bad, sleep=sleeps.append)
    with pytest.raises(L.APIError) as e:
        tr2(L.build_request([_h("a", "x")]))
    assert e.value.status == 400 and not e.value.retryable and secret not in str(e.value)


def test_missing_indices_are_retried(tmp_path):
    seen = []

    def flaky(req):
        r = L.StubTransport()(req)
        items = r.body["content"][0]["input"]["items"]
        seen.append(len(items))
        if len(seen) == 1:
            r.body["content"][0]["input"]["items"] = items[:-1]  # the model drops the last index once
        return r

    ex = L.LLMTupleExtractor(flaky, tmp_path, clock=lambda: T0)
    res = ex.extract_batch([_h("a", "SEC sues Coinbase"), _h("b", "Bitcoin falls 5%")])
    assert set(res) == {"a", "b"} and seen == [2, 1] and ex.stats["missing"] == 0


def test_seen_ledger_point_in_time(tmp_path):
    led = H.SeenLedger(tmp_path)
    items = [{"source_kind": "desk", "doc_id": "d1", "title": "SEC Sues Coinbase!", "lang": "en", "source_seen": T0 - timedelta(hours=3)},
             {"source_kind": "live_news", "doc_id": "l1", "title": "sec sues coinbase", "lang": "en", "source_seen": T0 - timedelta(hours=1)}]
    hs = led.observe(items, T0)  # first observed now: knowledge_ts = max(source first-seen, our first observation) = T0
    assert len(hs) == 1 and hs[0].knowledge_ts == T0 and hs[0].doc_id == "d1"
    hs2 = led.observe(items, T0 + timedelta(hours=5))  # the first observation is never rewritten
    assert hs2[0].knowledge_ts == T0
    assert H.title_key("SEC Sues  Coinbase!") == H.title_key("sec sues coinbase")
    late = [{"source_kind": "live_news", "doc_id": "l2", "title": "Fed holds rates steady", "lang": "en",
             "source_seen": T0 + timedelta(hours=2)}]
    assert led.observe(late, T0 + timedelta(hours=1))[0].knowledge_ts == T0 + timedelta(hours=2)


def test_run_once_idempotent_and_stub_isolated(tmp_path):
    items = [{"source_kind": "desk", "doc_id": f"d{i}", "title": t, "lang": "en", "source_seen": T0 - timedelta(hours=i + 1)}
             for i, t in enumerate(["Hackers drain $120 million from Solana lender", "SEC sues Coinbase over staking program",
                                    "Ten cozy winter recipes for the weekend"])]
    s1 = R.run_once(T0, transport=L.StubTransport(), dry_run=True, store=tmp_path, items=items)
    assert s1["extracted"] == 3 and s1["tuples"] == 2
    s2 = R.run_once(T0 + timedelta(minutes=30), transport=L.StubTransport(), dry_run=True, store=tmp_path, items=items)
    assert s2["pending"] == 0 and s2["extracted"] == 0
    df = R.load_tuples(tmp_path, T0 - timedelta(days=1), T0 + timedelta(days=1))
    assert len(df) == 2 and (df["knowledge_ts"] <= df["extracted_ts"]).all() and set(df["extractor"]) == {L.STUB_VERSION}
    assert not (tmp_path / "forward_from.json").exists()  # dry runs never start the forward record
    with pytest.raises(ValueError):
        R.run_once(T0, transport=L.StubTransport(), dry_run=False, store=tmp_path / "live", items=items)


def test_forward_waits_without_record(tmp_path):
    st = F.tests_at(T0, store=tmp_path)
    assert [t["hypothesis"] for t in st] == ["H-SENTLLM-1", "H-SENTLLM-2", "H-SENTLLM-3"]
    assert all(t["status"] == "waiting_for_key" and t["t"] is None and t["n"] == 0 for t in st)
    assert F.CRIT["H-SENTLLM-1"].count("< 0") == 1 and F.CRIT["H-SENTLLM-3"].count("> 0") == 1  # ledger criterion_sign
    assert len(F.STOCKS) == 19 and "SNDK" not in F.STOCKS.values()


def _tup(kts, target, pol, mag=0.8, ecls="enforcement_legal", scope="issuer", assets=()):
    return {"knowledge_ts": pd.Timestamp(kts), "target": target, "polarity": pol, "magnitude": mag, "certainty": 1.0, "novelty": 1.0,
            "event_class": ecls, "scope": scope, "assets": list(assets)}


def test_feature_windows_point_in_time():
    mon = pd.Timestamp("2026-12-07", tz="UTC")  # a Monday
    tup = pd.DataFrame([_tup("2026-12-05 10:00", "TSLA", -0.5),        # Saturday: in Monday's window [Fri, Mon)
                        _tup("2026-12-07 00:00", "TSLA", -1.0),        # exactly D 00:00: NOT known before D
                        _tup("2026-12-04 23:59", "TSLA", 0.5),         # Friday: in the window
                        _tup("2026-12-03 12:00", "TSLA", -1.0)])       # Thursday: before the window
    f = F.stock_features(tup, [mon]).set_index("ticker").loc["TSLA"]
    w = 0.8
    assert f["lneg"] == pytest.approx(np.log1p(w * 0.5)) and f["net"] == pytest.approx(w * 0.5 - w * 0.5) and f["n_tup"] == 2
    c = pd.DataFrame([_tup("2026-12-06 12:00", "CRYPTO", -0.6, 0.7, "regulatory", "crypto_wide"),
                      _tup("2026-12-06 13:00", "SOL", -0.9, 0.9, "hack_exploit", "issuer", ["SOLUSDT"]),
                      _tup("2026-12-06 14:00", "BTC", -0.2, 0.3, "hack_exploit", "issuer", ["BTCUSDT"])])  # magnitude < 0.6: out
    cf = F.crypto_features(c, [mon]).set_index("symbol")
    assert cf.loc["BTCUSDT", "lhi"] == pytest.approx(np.log1p(0.7)) and cf.loc["SOLUSDT", "lhi"] == pytest.approx(np.log1p(0.7 + 0.9))


def test_walk_forward_dm_detects_a_real_signal():
    rng = np.random.default_rng(1)
    rows = []
    for d in pd.date_range("2026-01-01", periods=90, freq="D", tz="UTC"):
        for s in range(10):
            x = rng.exponential(1.0) * (rng.random() < 0.3)
            h = rng.normal(-8, 0.3)
            rows.append({"date": d, "symbol": f"S{s}", "har1": h, "har_m": h, "har_l": h, "lneg": x,
                         "log_rv": h + 0.6 * x + rng.normal(0, 0.4)})
    p = pd.DataFrame(rows)
    d = F.dm(F.walk_forward(p, ["har1", "har_m", "har_l"], ["lneg"]))
    assert d["n"] == 70 and d["est"] < 0 and d["t"] < -3
    null = p.assign(lneg=rng.permutation(p["lneg"].to_numpy()))
    assert F.dm(F.walk_forward(null, ["har1", "har_m", "har_l"], ["lneg"]))["t"] > -2.5
    s = F.dk_slope(p["log_rv"].to_numpy() - p["har1"].to_numpy(), p["lneg"].to_numpy(), pd.factorize(p["date"])[0])
    assert s["est"] == pytest.approx(0.6, abs=0.1) and s["t"] > 5


def test_runner_check_key_prints_boolean_only(monkeypatch, capsys):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("sent_llm_hourly", Path(__file__).resolve().parents[1] / "scripts" / "ops" / "sent_llm_hourly.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-NOT-A-REAL-KEY")
    assert mod.main(["--check-key"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out) == {"anthropic_api_key_present": True} and "sk-test" not in out
    assert mod.main(["--as-of", "2026-12-08T00:00:00+00:00"]) == 2  # replays only in dry-run mode
