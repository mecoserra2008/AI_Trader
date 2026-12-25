from ai_trader.research.deribit_ticks import parse_instrument, to_frame


def test_parse_instrument():
    exp, k, cp = parse_instrument("BTC-29MAR24-15000-P", "BTC")
    assert (k, cp) == (15000.0, -1)
    assert exp == 1711699200000  # 2024-03-29 08:00 UTC
    assert parse_instrument("ETH-29MAR24-3500-C", "BTC") is None
    assert parse_instrument("BTC_USDC-29MAR24-15000-P", "BTC") is None


def test_to_frame_side_and_flags():
    tr = [
        {"timestamp": 2, "trade_id": "b", "instrument_name": "ETH-29MAR24-3500-C", "price": 0.01, "mark_price": 0.011,
         "iv": 60.0, "index_price": 3400.0, "direction": "sell", "amount": 5, "block_trade_id": "x", "tick_direction": 1},
        {"timestamp": 1, "trade_id": "a", "instrument_name": "ETH-29MAR24-3500-P", "price": 0.02, "mark_price": 0.019,
         "iv": 61.0, "index_price": 3400.0, "direction": "buy", "amount": 1},
        {"timestamp": 3, "trade_id": "c", "instrument_name": "ETH-PERPETUAL", "price": 1.0, "direction": "buy", "amount": 1},
    ]
    df = to_frame(tr, "ETH")
    assert df.height == 2
    assert df["trade_id"].to_list() == ["a", "b"]  # sorted by ts, perp dropped
    assert df["side"].to_list() == [1, -1]
    assert df["block"].to_list() == [False, True]
    assert df["cp"].to_list() == [-1, 1]


def test_empty_frame_has_schema():
    df = to_frame([], "BTC")
    assert df.height == 0 and "side" in df.columns
