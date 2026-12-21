"""RELX R1 data: Binance archive parsers (klines / metrics / funding), lossless tick prices, flow derivation, Bybit trade
aggregation, compact writer round trip and integrity checks. No network."""

from __future__ import annotations

import gzip
import hashlib
import io
import zipfile

import numpy as np
import polars as pl
import pytest

from ai_trader.research import relx_data as R

KL_NOHDR = (b"1609459200000,28948.19,28997.16,28935.30,28991.01,143.661,1609459259999,4161509.63465,1120,114.439,"
            b"3315299.05690,0\n"
            b"1609459260000,28992.98,29045.93,28991.01,29035.18,256.280,1609459319999,7437730.55930,1967,179.650,"
            b"5213712.61350,0\n")
KL_HDR = (b"open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
          b"1733011200000,0.0723400,0.0724100,0.0722000,0.0723900,1000,1733011259999,72.39,5,600,43.434,0\n"
          b"1733011260000,0.0723900,0.0723900,0.0723900,0.0723900,0,1733011319999,0,0,0,0,0\n")


def test_parse_klines_no_header_lossless_prices():
    d = R.parse_klines(KL_NOHDR)
    assert d.columns == ["ts", "px_exp", "open", "high", "low", "close", "volume", "quote_vol", "buy_q", "n_trades"]
    assert d["ts"].to_list() == [1609459200000, 1609459260000]
    assert d["px_exp"].to_list() == [2, 2]
    assert d["close"].to_list() == [2899101, 2903518]
    f = R.prices_f64(d)
    assert f["open"][0] == pytest.approx(28948.19, abs=1e-9)
    assert f["low"][0] == pytest.approx(28935.30, abs=1e-9)
    assert d["n_trades"].to_list() == [1120, 1967]


def test_parse_klines_header_trailing_zeros_and_zero_volume():
    d = R.parse_klines(KL_HDR)
    assert d["px_exp"][0] == 5                    # 0.0723400 -> 5 decimals once trailing zeros are dropped
    assert d["open"].to_list() == [7234, 7239]
    fl = R.flow_1m(R.prices_f64(d))
    assert fl["sell_q"][0] == pytest.approx(72.39 - 43.434, rel=1e-6)
    assert fl["imb"][0] == pytest.approx((43.434 - (72.39 - 43.434)) / 72.39, rel=1e-6)
    assert np.isnan(fl["imb"][1])                 # no volume -> NaN, not 0
    assert fl["close"][1] == pytest.approx(0.07239, abs=1e-12)


def test_price_exp():
    s = pl.Series(["100", "100.50", "0.000123400", " 7.1 "])
    assert R.price_exp([s]) == 7
    assert R.price_exp([pl.Series(["5", "6"])]) == 0


def test_parse_metrics():
    raw = (b"create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
           b"sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
           b"2024-01-01 00:00:00,BTCUSDT,74006.266,3131493738.8974,1.3682031,1.253668,1.50710938,1.31174499\n"
           b"2024-01-01 00:05:00,BTCUSDT,73839.811,3133154733.161327,,1.26060333,1.50756624,\n")
    m = R.parse_metrics(raw)
    assert m["ts"].to_list() == [1704067200000, 1704067500000]
    assert m["sum_open_interest"][0] == pytest.approx(74006.266, rel=1e-6)
    assert m["count_toptrader_long_short_ratio"][1] is None
    assert m["sum_taker_long_short_vol_ratio"][1] is None
    assert m.schema["sum_open_interest_value"] == pl.Float32


def test_parse_funding_with_and_without_header():
    a = R.parse_funding(b"calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.00037409\n")
    b = R.parse_funding(b"1704067200000,8,0.00037409\n")
    c = R.parse_funding(b"1609516800003,8,0.000345\n")
    assert c["ts"].to_list() == [1609516800000] and c["calc_ts"].to_list() == [1609516800003]
    for d in (a, b):
        assert d["ts"].to_list() == [1704067200000]
        assert d["interval_h"].to_list() == [8]
        assert d["rate"][0] == pytest.approx(0.00037409)


def test_write_compact_round_trip(tmp_path):
    d = R.parse_klines(KL_NOHDR)
    p = tmp_path / "x" / "2021.parquet"
    R.write_compact(d, p)
    back = pl.read_parquet(p)
    assert back.equals(d)
    assert not p.with_suffix(".tmp").exists()


def _zip(name: str, body: bytes) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, body)
    return b.getvalue()


def test_unzip_and_etag_check(monkeypatch):
    z = _zip("X-1m-2021-01.csv", KL_NOHDR)
    assert R.unzip_csv(z) == KL_NOHDR
    md5 = hashlib.md5(z).hexdigest()  # noqa: S324
    sha = hashlib.sha256(z).hexdigest()
    assert R.check_zip(z, "k", md5, "etag") == sha
    monkeypatch.setattr(R, "log", lambda *a, **k: None)
    # ETag mismatch (file revised after listing) -> falls back to the CHECKSUM file
    monkeypatch.setattr(R, "get", lambda url, **k: f"{sha}  k\n".encode())
    assert R.check_zip(z, "k", "0" * 32, "etag") == sha
    monkeypatch.setattr(R, "get", lambda url, **k: None)
    with pytest.raises(ValueError):
        R.check_zip(z, "k", "0" * 32, "etag")


def test_check_zip_checksum(monkeypatch):
    z = _zip("a.csv", b"1,2\n")
    sha = hashlib.sha256(z).hexdigest()
    monkeypatch.setattr(R, "get", lambda url, **k: f"{sha}  a.zip\n".encode())
    assert R.check_zip(z, "a.zip", None, "checksum") == sha
    monkeypatch.setattr(R, "get", lambda url, **k: f"{'f' * 64}  a.zip\n".encode())
    with pytest.raises(ValueError):
        R.check_zip(z, "a.zip", None, "checksum")
    # multipart ETag ('-' suffix) falls back to the CHECKSUM file
    monkeypatch.setattr(R, "get", lambda url, **k: f"{sha}  a.zip\n".encode())
    assert R.check_zip(z, "a.zip", "abc-2", "etag") == sha


def test_bybit_trades_1m_aggregation_any_order():
    # Bybit archive rows: timestamp (s), symbol, side (taker), size, price, ... ; rows given newest-first
    rows = [
        (1704067261.5, "Sell", 2.0, 101.0),
        (1704067260.2, "Buy", 1.0, 100.0),
        (1704067259.9, "Buy", 3.0, 99.0),
        (1704067200.0, "Sell", 1.0, 98.0),
    ]
    txt = "timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional\n"
    txt += "".join(f"{t},X,{s},{q},{p},ZeroPlusTick,id,0,0,0\n" for t, s, q, p in rows)
    gz = gzip.compress(txt.encode())
    for chunk in (1 << 20, 64):                   # tiny chunks force the cross-chunk merge path
        a = R.bybit_trades_1m(gz, chunk=chunk)
        assert a["ts"].to_list() == [1704067200000, 1704067260000]
        r0, r1 = a.row(0, named=True), a.row(1, named=True)
        assert r0["open"] == pytest.approx(98.0) and r0["close"] == pytest.approx(99.0)
        assert r0["buy_q"] == pytest.approx(297.0) and r0["quote_vol"] == pytest.approx(395.0)
        assert r0["n_trades"] == 2 and r0["high"] == pytest.approx(99.0) and r0["low"] == pytest.approx(98.0)
        assert r1["open"] == pytest.approx(100.0) and r1["close"] == pytest.approx(101.0)
        assert r1["buy_q"] == pytest.approx(100.0) and r1["quote_vol"] == pytest.approx(302.0)
        assert r1["volume"] == pytest.approx(3.0)


def test_month_day_keys():
    assert R._month_of("data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip") == "2024-01"
    assert R._month_of("data/futures/um/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-12-03.zip") == "2026-12"
    assert R._day_of("data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-12-03.zip") == "2026-12-03"
    assert R._day_of("x/BTCUSDT-1m-2024-01.zip") is None


def test_manual_map_targets_are_usdt():
    assert all(v.endswith("USDT") for v in R.MANUAL_MAP.values())
    assert set(R.MUST) >= {"BTCUSDT", "ETHUSDT"}


def test_trim_dead_tail():
    d = pl.DataFrame({"ts": [0, 60_000, 120_000, 180_000, 240_000], "quote_vol": [5.0, 0.0, 3.0, 0.0, 0.0]})
    assert R.trim_dead(d)["ts"].to_list() == [0, 60_000, 120_000]      # interior zero-volume bars are kept
    assert R.trim_dead(d.with_columns(pl.lit(0.0).alias("quote_vol"))).height == 0


def test_clean_metrics_grid_and_dead_rows():
    m = pl.DataFrame({"ts": [300_000, 600_040, 900_000, 1_200_000],
                      "sum_open_interest": [10.0, 11.0, 0.0, 0.0],
                      "count_long_short_ratio": [1.0, 1.1, None, None]})
    c = R.clean_metrics(m)
    assert c["ts5"].to_list() == [300_000, 600_000]
    assert c["known_ts"].to_list() == [600_000, 900_040]
