"""options_download currency generalisation: BTC paths / manifest unchanged, ETH in its own dir with its own manifest.
Offline: the network fetch is monkeypatched."""

from __future__ import annotations

import json
from datetime import date

import pytest

from ai_trader.research import options_download as OD


def _trade(i: int, name: str, ts: int) -> dict:
    return {"trade_id": f"t{i}", "instrument_name": name, "timestamp": ts, "price": 0.01, "mark_price": 0.0101, "iv": 50.0,
            "index_price": 3000.0, "amount": 1.0, "block_trade_id": None}


def test_btc_paths_and_manifest_unchanged():
    assert OD.out_dir() == OD.OUT == OD.ROOT / "data" / "research" / "options"
    assert OD.out_dir("BTC") == OD.OUT
    b = OD.budgets("BTC")
    assert b["dataset_gb"] == OD.BUDGET_DATASET_GB == 3.0 and b["repo_data_gb"] == OD.BUDGET_LAKE_GB and b["free_gb"] == 5.0
    assert OD.parse_instrument("BTC-29MAR24-15000-P") == (date(2024, 3, 29), 15000.0, "P")
    assert OD.parse_instrument("ETH-29MAR24-3500-C") is None          # BTC default rejects ETH names, as before


def test_eth_own_dir_manifest_and_budgets():
    e = OD.out_dir("ETH")
    assert e == OD.ROOT / "data" / "research" / "options_eth" and e != OD.OUT
    b = OD.budgets("ETH")
    assert b["dataset_gb"] == 1.0 and b["free_gb"] == 20.0 and b["lake_gb"] >= 30
    assert OD.parse_instrument("ETH-29MAR24-3500-C", "ETH") == (date(2024, 3, 29), 3500.0, "C")
    assert OD.parse_instrument("ETH_USDC-29MAR24-3500-C", "ETH") is None
    assert OD.parse_instrument("BTC-29MAR24-15000-P", "ETH") is None
    with pytest.raises(ValueError):
        OD.out_dir("SOL")


def test_eth_month_written_to_own_dir(tmp_path, monkeypatch):
    btc_dir, eth_dir = tmp_path / "options", tmp_path / "options_eth"
    btc_dir.mkdir()
    (btc_dir / "manifest.json").write_text(json.dumps({"months": {"2024-02": {"trades": 1}}}))
    monkeypatch.setattr(OD, "OUT", btc_dir)
    monkeypatch.setattr(OD, "out_dir", lambda c="BTC": btc_dir if c == "BTC" else eth_dir)
    monkeypatch.setattr(OD, "check_budget", lambda c, o, lg: 0.0)
    calls = []

    def fake_fetch(d, currency="BTC"):
        calls.append(currency)
        ts = int(__import__("datetime").datetime(d.year, d.month, d.day, 9, tzinfo=__import__("datetime").UTC).timestamp() * 1000)
        return [_trade(1, f"{currency}-29MAR24-3500-C", ts), _trade(2, f"{currency}-29MAR24-3500-C", ts + 1000)]

    monkeypatch.setattr(OD, "fetch_day", fake_fetch)
    rec = OD.download_month(2024, 2, log=lambda s: None, currency="ETH")
    assert rec is not None and set(calls) == {"ETH"}
    assert (eth_dir / "eth_2024-02.parquet").is_file() and (eth_dir / "manifest.json").is_file()
    assert "2024-02" in json.loads((eth_dir / "manifest.json").read_text())["months"]
    # BTC manifest untouched and no ETH file in the BTC dir
    assert json.loads((btc_dir / "manifest.json").read_text()) == {"months": {"2024-02": {"trades": 1}}}
    assert not list(btc_dir.glob("eth_*"))
