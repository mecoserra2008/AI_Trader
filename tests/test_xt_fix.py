"""scripts/xt_ctrader_fix.py: FIX 4.4 encoding / framing, the QUOTE-only and outbound-allowlist safety rules, redaction, and
an end-to-end session against a local fake server (plain TCP on 127.0.0.1; no live connection is ever made in tests)."""

from __future__ import annotations

import importlib.util
import socket
import threading
import time
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("xt_ctrader_fix", ROOT / "scripts" / "xt_ctrader_fix.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

PWD, USER, SENDER = "pw-S3cret!x", "7654321", "demo.broker.7654321"


def test_encode_sets_bodylength_and_checksum():
    m = F.encode([("35", "0"), ("49", "A"), ("56", "B"), ("34", "1"), ("52", "20261129-06:00:00.000")])
    s = m.decode()
    body = s.split("\x01", 2)[2]
    body = body[: body.index("10=")]
    assert s.startswith("8=FIX.4.4\x019=") and int(s.split("\x01")[1][2:]) == len(body.encode())
    head_and_body = m[: m.index(b"10=")]
    assert s.endswith(f"10={sum(head_and_body) % 256:03d}\x01")


def test_parser_frames_split_chunks_and_drops_bad_checksums():
    a = F.encode([("35", "0"), ("34", "1")])
    b = F.encode([("35", "1"), ("34", "2"), ("112", "T")])
    bad = bytearray(F.encode([("35", "0"), ("34", "3")]))
    bad[-2] = ord("9") if bad[-2] != ord("9") else ord("8")          # corrupt the checksum
    p = F.FixParser()
    out = p.feed(a[:7]) + p.feed(a[7:] + bytes(bad) + b[:10]) + p.feed(b[10:])
    assert [dict(m)["35"] for m in out] == ["0", "1"] and p.bad >= 1


class RecSock:
    def __init__(self):
        self.sent = []

    def sendall(self, b):
        self.sent.append(b)

    def settimeout(self, t):
        pass

    def close(self):
        pass


def _session(log=None, **kw):
    args = dict(host="127.0.0.1", port=9999, sender_comp_id=SENDER, username=USER, password=PWD, quote_port=9999,
                sock_factory=lambda h, p: RecSock(), log=log or (lambda m: None))
    args.update(kw)
    return F.FixQuoteSession(**args)


def test_only_the_quote_session_and_quote_port_are_accepted():
    with pytest.raises(F.FixSafetyError):
        _session(sender_sub_id="TRADE")
    with pytest.raises(F.FixSafetyError):
        _session(target_sub_id="TRADE")
    with pytest.raises(F.FixSafetyError):
        _session(port=9998)                                          # not the configured quote port
    with pytest.raises(F.FixSafetyError):                            # live (SSL) path: only a known quote port
        F.FixQuoteSession("h", 6000, SENDER, USER, PWD, 6000)
    F.FixQuoteSession("h", 5211, SENDER, USER, PWD, 5211)            # constructing does not connect


@pytest.mark.parametrize("mt", ["D", "F", "G", "H", "AF", "AN", "BB", "AD", "8", "j", "Y", "W", "X", "y", "3"])
def test_outbound_allowlist_refuses_every_other_msg_type_before_sending(mt):
    s = _session()
    s.sock = RecSock()
    with pytest.raises(F.FixSafetyError):
        s.send(mt, [("55", "1")])
    assert s.sock.sent == [] and s.out_seq == 1


def test_logon_is_never_logged_and_secrets_are_redacted():
    lines = []
    s = _session(log=lines.append)
    s.connect()
    assert b"554=" + PWD.encode() in s.sock.sent[0]                  # the password goes on the wire only
    s.send("0", [("112", f"echo {PWD} {USER} {SENDER}")])
    s.admin([("35", "3"), ("34", "2"), ("49", "cServer"), ("56", SENDER), ("58", f"bad user {USER}")])
    text = "\n".join(lines)
    assert PWD not in text and USER not in text and SENDER not in text
    assert "35=A" not in text and "554" not in text
    assert "49=***" in text and "56=***" in text
    red = F.redact([("553", USER), ("554", PWD), ("55", "1")])
    assert "553=***" in red and "554=***" in red and "55=1" in red


def test_resend_request_is_answered_with_a_gap_fill():
    s = _session()
    s.sock = RecSock()
    s.out_seq = 7
    s.admin([("35", "2"), ("34", "3"), ("7", "2"), ("16", "0")])
    d = dict(F.split_fields(s.sock.sent[-1][: s.sock.sent[-1].index(b"10=")]))
    assert d["35"] == "4" and d["123"] == "Y" and d["34"] == "2" and d["36"] == "7" and s.out_seq == 7


# ------------------------------------------------------------------------------------------------ fake server


def _srv_msg(t, seq, body):
    return F.encode([("35", t), ("49", "cServer"), ("56", SENDER), ("34", str(seq)), ("52", F.fix_time())] + body)


def _fake_server(lsock, seen):
    conn, _ = lsock.accept()
    conn.settimeout(5)
    p = F.FixParser()
    seq = 1
    try:
        t_end = time.time() + 8
        while time.time() < t_end:
            try:
                data = conn.recv(65536)
            except TimeoutError:
                break
            if not data:
                break
            for m in p.feed(data):
                d = dict(m)
                seen.append(d["35"])
                if d["35"] == "A":
                    conn.sendall(_srv_msg("A", seq, [("98", "0"), ("108", "30")])); seq += 1  # noqa: E702
                elif d["35"] == "x":
                    conn.sendall(_srv_msg("y", seq, [("320", d["320"]), ("146", "2"), ("55", "41"), ("1007", "XAUUSD"),
                                                     ("55", "1"), ("1007", "EURUSD")])); seq += 1  # noqa: E702
                elif d["35"] == "V":
                    conn.sendall(_srv_msg("W", seq, [("55", "41"), ("268", "4"), ("269", "0"), ("270", "3650.10"), ("271", "100"),
                                                     ("278", "b1"), ("269", "0"), ("270", "3650.00"), ("271", "300"), ("278", "b2"),
                                                     ("269", "1"), ("270", "3650.30"), ("271", "200"), ("278", "a1"),
                                                     ("269", "1"), ("270", "3650.50"), ("271", "500"), ("278", "a2")])); seq += 1  # noqa: E702
                    conn.sendall(_srv_msg("X", seq, [("268", "2"), ("279", "2"), ("278", "b1"), ("55", "41"),
                                                     ("279", "0"), ("269", "0"), ("278", "b3"), ("55", "41"), ("270", "3650.20"),
                                                     ("271", "50")])); seq += 1  # noqa: E702
                    conn.sendall(_srv_msg("1", seq, [("112", "T1")])); seq += 1  # noqa: E702
                elif d["35"] == "0" and d.get("112") == "T1":
                    conn.sendall(_srv_msg("5", seq, [("58", "bye")])); seq += 1  # noqa: E702
                elif d["35"] == "5":
                    return
    finally:
        conn.close()


def test_end_to_end_against_a_local_fake_server(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "LOG", tmp_path / "fix.log")
    monkeypatch.setattr(F, "IDS_PATH", tmp_path / "ids.json")
    monkeypatch.setattr(F, "STOP", {"flag": False})
    lsock = socket.socket()
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(1)
    port = lsock.getsockname()[1]
    seen = []
    th = threading.Thread(target=_fake_server, args=(lsock, seen), daemon=True)
    th.start()
    lines = []

    def factory(h, p):
        assert h == "127.0.0.1"
        return socket.create_connection((h, p), timeout=5)

    s = F.FixQuoteSession("127.0.0.1", port, SENDER, USER, PWD, port, sock_factory=factory, log=lines.append)
    rec = F.FixRecorder(s, ["XAUUSD"], 0, tmp_path / "out", None, {})
    res = rec.run(check_s=6)
    th.join(5)
    lsock.close()
    assert seen[:3] == ["A", "x", "V"] and "0" in seen                # test request answered
    assert res["symbols_resolved"] == 1 and res["ticks"] == 2 and res["depth_rows"] == 2
    ticks = pl.read_parquet(next((tmp_path / "out" / "ticks").glob("date=*/*.parquet")))
    assert ticks.select("bid", "ask").rows() == [(3650.10, 3650.30), (3650.20, 3650.30)]
    depth = pl.read_parquet(next((tmp_path / "out" / "depth").glob("date=*/*.parquet")))
    assert depth["bp2"].to_list() == [3650.00, 3650.00] and depth["as2"].to_list() == [500.0, 500.0]
    assert (tmp_path / "out" / "README.txt").read_text().startswith("TRUE TICKS")
    text = "\n".join(lines) + (tmp_path / "fix.log").read_text(encoding="utf-8")
    assert PWD not in text and USER not in text and SENDER not in text


def test_missing_env_prints_only_the_names(monkeypatch, capsys):
    monkeypatch.setattr(F, "load_env", lambda: ({k: "" for k in F.ENV_NAMES}, list(F.ENV_NAMES)))
    assert F.main(["--check"]) == 2
    out = capsys.readouterr().out
    assert out.strip() == "missing environment variables: " + ", ".join(F.ENV_NAMES)
