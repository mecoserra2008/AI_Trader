"""NNE program (stage 1 infrastructure): validity layer, registry, models, training, pruning, continual, interpretability."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ai_trader.ml import nnx as nx  # noqa: E402
from ai_trader.research.nne import continual as C  # noqa: E402
from ai_trader.research.nne import interp as I  # noqa: E402
from ai_trader.research.nne import models as M  # noqa: E402
from ai_trader.research.nne import prune as PR  # noqa: E402
from ai_trader.research.nne import train as T  # noqa: E402
from ai_trader.research.nne import validity as V  # noqa: E402
from ai_trader.research.nne.registry import Registry  # noqa: E402

H_US = V.HOUR


def _ts(start: datetime, hours: int) -> np.ndarray:
    s = int(start.timestamp() * 1_000_000)
    return s + np.arange(hours, dtype=np.int64) * H_US


# ------------------------------------------------------------------ validity


def test_kfold_purge_and_embargo_no_label_overlap():
    ts = _ts(datetime(2024, 1, 1, tzinfo=UTC), 24 * 60)
    for f in V.blocked_kfold(ts, k=5):
        tr = ts[f.train]
        # no training label window [t, t+24h] overlaps the test rows' label span
        assert not np.any((tr + 24 * H_US > f.test_lo) & (tr <= f.test_hi + 24 * H_US))
        # embargo after the test block
        assert not np.any((tr > f.test_hi + 24 * H_US) & (tr <= f.test_hi + 48 * H_US))
        assert not np.any(f.train & f.test)
    tests = np.sum([f.test for f in V.blocked_kfold(ts, k=5)], axis=0)
    assert np.all(tests == 1)  # each row tested exactly once


def test_holdout_rows_are_sealed():
    ts = _ts(datetime(2026, 6, 20, tzinfo=UTC), 24 * 20)
    with pytest.raises(V.HoldoutSealed):
        V.blocked_kfold(ts, k=3)
    with pytest.raises(V.HoldoutSealed):
        V.assert_insample(ts)
    ok = ts[V.insample_mask(ts)]
    assert ok.max() + 24 * H_US <= V.CUT
    V.assert_insample(ok)


def test_insample_view_cuts_hours_and_masks_labels():
    ts = _ts(datetime(2026, 6, 29, tzinfo=UTC), 24 * 5)
    Z = np.ones((len(ts), 2, 3), dtype=np.float32)
    P = {"ts": ts, "Z": Z, "X": np.zeros((len(ts), 2, 4)), "symbols": np.array(["A", "B"])}
    S = V.insample_view(P)
    assert S["ts"].max() < V.CUT and S["sealed"]
    for j, h in enumerate(V.H):
        late = S["ts"] + h * H_US > V.CUT
        assert np.all(np.isnan(S["Z"][late, :, j])) and np.all(S["Z"][~late, :, j] == 1)
    assert np.all(P["Z"] == 1)  # the input is not modified


def test_inner_val_is_before_test_and_purged():
    ts = _ts(datetime(2024, 1, 1, tzinfo=UTC), 24 * 100)
    f = V.blocked_kfold(ts, k=4)[2]
    fit, val = V.inner_val(ts, f.train, f.test_lo)
    assert ts[val].max() < f.test_lo and not np.any(fit & val)
    assert not np.any((ts[fit] + 24 * H_US > ts[val].min()) & (ts[fit] <= ts[val].max() + 24 * H_US))


def test_thresholdout_budget_and_release(tmp_path):
    p = tmp_path / "to.json"
    to = V.Thresholdout.init(p, seed=1, T=0.3, sigma=0.0001, budget_per_gen=2, queries_per_gen=10,
                             public_log=tmp_path / "pub.jsonl")
    with pytest.raises(FileExistsError):
        V.Thresholdout.init(p, seed=2)
    assert to.query("a", 1, -0.50, -0.55) == pytest.approx(-0.50)  # close: train value released, no budget spent
    r = to.query("b", 1, -0.50, -2.00)  # far: holdout + noise, budget spent
    assert r == pytest.approx(-2.0, abs=0.051)
    to.query("c", 1, 0.0, 3.0)
    assert to.exhausted(1) and to.query("d", 1, 0.0, 3.0) is None
    assert not V.Thresholdout(p).exhausted(2)  # per-generation budget, state persisted
    with pytest.raises(V.HoldoutSealed):
        to.query("e", 99, 0.0, 0.0)
    pub = [json.loads(x) for x in (tmp_path / "pub.jsonl").read_text().splitlines()]
    assert [x["qid"] for x in pub] == ["a", "b", "c"] and "holdout" not in json.dumps(pub)


def test_lord_pp_matches_msr_and_stream_order(tmp_path):
    ps = [0.0001, 0.2, 0.001, 0.5, 0.00001, 0.03]
    a, r = V.lord_pp(ps, q=0.05)
    assert r[0] and not r[1] and all(x > 0 for x in a)
    try:
        from ai_trader.research.msr import ledger as L
    except ImportError:
        L = None
    if L is not None:
        a2, r2 = L.lord_pp(ps, q=0.05)
        assert np.allclose(a, a2) and r == r2
    s = V.FDRStream(tmp_path / "fdr.jsonl")
    s.register(["H1", "H2"], 1)
    with pytest.raises(ValueError):
        s.test("H2", 0.01)
    ev = s.test("H1", 0.0001)
    assert ev["reject"]
    with pytest.raises(ValueError):
        s.register(["H1"], 2)


def test_deflation_grows_with_trials():
    a = V.deflated_t(3.0, [0.1, -0.5, 1.0, 3.0])
    b = V.deflated_t(3.0, list(np.random.default_rng(0).normal(size=200)) + [3.0])
    assert b["t_star"] > a["t_star"] and b["p_deflated"] > a["p_deflated"]
    x = np.random.default_rng(1).normal(0.2, 1, 300)
    d1 = V.deflated_sharpe(x, [0.2])
    d2 = V.deflated_sharpe(x, list(np.random.default_rng(2).normal(0, 0.1, 100)))
    assert 0 <= d2["dsr"] <= d1["dsr"] <= 1
    assert V.budget_iut(0.01, 0.2) == 0.2


def test_registry_counts_and_refuses_holdout_folds(tmp_path):
    reg = Registry(tmp_path / "trials.jsonl")
    reg.log(generation=1, kind="trial", arch="mlp", config={"h": 1}, data_hash="x", seed=0, folds=[{"fold": 0}], cv={"t": 1.5})
    reg.log(generation=1, kind="pilot", arch="mlp", config={"h": 1}, data_hash="x", seed=0, folds=[], status="failed")
    reg.log(generation=2, kind="trial", arch="tabm", config={}, data_hash="x", seed=0, folds=[], status="failed")
    with pytest.raises(ValueError):
        reg.log(generation=1, kind="trial", arch="m", config={}, data_hash="x", seed=0, folds=[{"segment": "clean_holdout"}])
    assert reg.n_trials(1) == 1 and reg.n_trials(2) == 2 and reg.t_stats(2) == [1.5]
    r = reg.rows()
    assert r[0]["config_hash"] == V.config_hash({"arch": "mlp", "h": 1})


# ------------------------------------------------------------------ models


def _batch(n=64, F=20, L=16, Fs=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(n, F, generator=g), "seq": torch.randn(n, L, Fs, generator=g),
            "fut": torch.randn(n, 24, Fs, generator=g), "ext": torch.randn(n, 10, generator=g),
            "reg": torch.randn(n, 12, generator=g), "y": torch.randn(n, 3, generator=g)}


def _noncrossing(q):
    return bool(torch.all(q[..., 1:] >= q[..., :-1] - 1e-6))


@pytest.mark.parametrize("name", ["linseq", "tsmixer", "patchtst", "mamba", "cfc"])
def test_seq_encoders_and_residual_start(name):
    torch.manual_seed(0)
    b = _batch()
    enc = M.make_seq_encoder(name, 16, 6, d=16)
    z = enc(b["seq"])
    assert z.shape == (64, 16) and torch.isfinite(z).all()
    m = M.SeqResidualQ(20, enc, hidden=(16, 8))
    out = m(b)
    assert out["q"].shape == (64, 3, 7) and _noncrossing(out["q"])
    row = {"x": b["x"]}
    assert torch.allclose(out["q"], m.row(row)["q"])  # starts exactly at the row model


def test_row_models_shapes_and_aux():
    b = _batch()
    for m in (M.MLPQ(20), M.LinQ(20), M.VIBQ(20, d_z=8), M.TabMQ(20, k=4)):
        out = m(b)
        assert out["q"].shape == (64, 3, 7) and _noncrossing(out["q"])
    v = M.VIBQ(20, d_z=8, beta=1.0)
    v.train()
    assert float(v(b)["kl"]) >= 0
    tm = M.TabMQ(20, k=4)
    assert tm(b)["q_members"].shape == (64, 4, 3, 7)


def test_fusion_starts_at_brain_a_and_moe_routes():
    torch.manual_seed(0)
    b = _batch()
    base = M.MLPQ(20, (16, 8))
    q0 = base({"x": b["x"]})["q"]
    assert torch.allclose(M.GatedFusion(base, 10)(b)["q"], q0)
    b3 = {**b, "ext": torch.randn(64, 5, 10)}
    assert torch.allclose(M.CrossAttnFusion(base, 10)(b3)["q"], q0, atol=1e-6)
    moe = M.RegimeMoE(M.MLPQ(20, (16, 8)), 8, 12, K=3)
    out = moe(b)
    assert torch.allclose(out["route"].sum(1), torch.ones(64)) and out["q"].shape == (64, 3, 7)


def test_jepa_loss_ema_and_vicreg():
    torch.manual_seed(0)
    j = M.JEPA(M.make_seq_encoder("cfc", 16, 6, d=8), momentum=0.5)
    out = j(_batch())
    assert torch.isfinite(out["loss"]) and out["z"].shape == (64, 8)
    out["loss"].backward()
    assert all(p.grad is None for p in j.tgt.parameters())  # the target encoder gets no gradient
    with torch.no_grad():
        for p in j.ctx.parameters():
            p.add_(1.0)
    before = [p.clone() for p in j.tgt.parameters()]
    j.ema_update()
    moved = [(a - b_).abs().sum() for a, b_ in zip(j.tgt.parameters(), before, strict=True)]
    assert sum(float(x) for x in moved) > 0
    var_collapsed, _ = M.vicreg_terms(torch.zeros(32, 4) + 1e-3 * torch.randn(32, 4))
    var_spread, _ = M.vicreg_terms(torch.randn(256, 4) * 2)
    assert float(var_collapsed) > 0.9 and float(var_spread) < 0.05


def test_graft_and_stitch():
    torch.manual_seed(0)
    rec, don = M.MLPQ(20, (16, 8)), M.MLPQ(20, (16, 8))
    x = {"x": torch.randn(32, 20)}
    g = M.graft_units(rec, don, [3, 5])
    assert g.layers[0].out_features == 18
    assert torch.allclose(g(x)["q"], rec(x)["q"], atol=1e-6)
    assert torch.allclose(g.layers[0].weight[16], don.layers[0].weight[3])
    A = np.random.default_rng(0).normal(size=(500, 6))
    W = np.random.default_rng(1).normal(size=(4, 6))
    B = A @ W.T + 0.5
    W2, b2 = M.stitch_init(A, B, ridge=1e-8)
    assert np.allclose(W2, W, atol=1e-4) and np.allclose(b2, 0.5, atol=1e-4)


# ------------------------------------------------------------------ synthetic panel, training, k-fold


def _panel(T_h=24 * 120, N=4, seed=0):
    from ai_trader.ml import xs_net as xs
    from ai_trader.research import nnx_data as D

    rng = np.random.default_rng(seed)
    feats = [*xs.feature_names(), *D.TIER_A_EXTRA]
    X = rng.normal(size=(T_h, N, len(feats))).astype(np.float32)
    lsig = X[..., feats.index("lsig2")]
    Z = (rng.standard_t(5, size=(T_h, N, 3)) * np.exp(0.3 * lsig)[..., None]).astype(np.float32)
    return {"ts": _ts(datetime(2023, 1, 1, tzinfo=UTC), T_h), "X": X, "M": rng.normal(size=(T_h, 8)).astype(np.float32),
            "Z": Z, "s": np.ones((T_h, N), np.float32), "present": np.ones((T_h, N), bool),
            "cell": rng.integers(0, 10, size=(T_h, N)).astype(np.int8), "features": np.array(feats),
            "sector": np.array(["btc", "l1", "meme", "defi"][:N]), "symbols": np.array([f"S{i}USDT" for i in range(N)])}


def test_batcher_windows_are_causal():
    from ai_trader.research.nne.data import SEQ_X, Batcher

    P = _panel(T_h=24 * 10, N=2)
    ti, ni = np.nonzero(P["present"])
    bt = Batcher(P, ti, ni, np.arange(len(ti)), L=8, future=True, regime=True)
    j = np.array([np.nonzero((ti == 100) & (ni == 1))[0][0]])
    b = bt.batch(j)
    c = P["features"].tolist().index(SEQ_X[0])
    raw = (P["X"][93:101, 1, c] - bt.mu[0]) / bt.sd[0]
    assert np.allclose(b["seq"][0, :, 0].numpy(), np.clip(raw, -6, 6), atol=1e-5)  # window ends at t (inclusive)
    fut = (P["X"][101:125, 1, c] - bt.mu[0]) / bt.sd[0]
    assert np.allclose(b["fut"][0, :, 0].numpy(), np.clip(fut, -6, 6), atol=1e-5)  # future starts at t+1
    assert b["reg"].shape == (1, 12)


def test_kfold_driver_logs_trial(tmp_path):
    P = _panel()
    ti, ni = np.nonzero(P["present"])
    sub = np.random.default_rng(0).random(len(ti)) < 0.5
    ti, ni = ti[sub], ni[sub]
    reg = Registry(tmp_path / "t.jsonl")
    res = T.kfold(lambda bt: M.VIBQ(bt.X.shape[1], (16, 8), d_z=4), P, ti, ni, arch="vib", config={"d_z": 4}, registry=reg,
                  generation=0, kind="pilot", k=3, cfg={"max_epochs": 2, "patience": 1}, ref_hidden=(16, 8))
    assert res["status"] == "ok", res["note"]
    assert len(res["folds"]) == 3 and {"nnxq", "linq", "qs"} <= set(res["cv"])
    assert np.isfinite(res["cv"]["nnxq"]["pooled"]["rel_pct"])
    assert reg.rows()[0]["arch"] == "vib"


def test_seq_model_trains_with_batcher():
    from ai_trader.research.nne.data import Batcher

    P = _panel(T_h=24 * 30, N=3)
    ti, ni = np.nonzero(P["present"])
    idx = np.arange(len(ti))
    bt = Batcher(P, ti, ni, idx[:1500], L=16, regime=True)
    m = M.SeqResidualQ(bt.X.shape[1], M.make_seq_encoder("tsmixer", 16, bt.fs, d=8), hidden=(16, 8))
    r = T.fit(m, bt, idx[:1500], idx[1500:1800], cfg={"max_epochs": 1})
    assert np.isfinite(r.best_val) and r.batches > 0


# ------------------------------------------------------------------ pruning, continual, interpretability


def test_pruning_masks_and_rewind_curve():
    torch.manual_seed(0)
    m = M.MLPQ(20, (16, 8))
    masks = PR.init_masks(m)
    masks = PR.global_magnitude(m, masks, 0.5)
    assert PR.sparsity(masks) == pytest.approx(0.5, abs=0.02)
    PR.apply_masks(m, masks)
    assert float(m.layers[0].weight.detach()[~masks["layers.0.weight"]].abs().sum()) == 0
    assert "head.lin.weight" not in masks

    X = torch.randn(400, 20)
    Y = (X[:, :3] + 0.5 * torch.randn(400, 3)).numpy()

    class B:
        def __init__(self):
            self.Y = Y.astype(np.float32)

        def batch(self, i):
            return {"x": X[i], "y": torch.as_tensor(self.Y[i])}

    bt = B()

    def train_fn(model, post, mb):
        return T.fit(model, bt, np.arange(300), np.arange(300, 400), cfg={"max_epochs": 3, "batch": 64}, post_step=post,
                     max_batches=mb)

    hist = PR.imp_rewind(lambda: M.MLPQ(20, (16, 8)), train_fn, lambda mm: {"ok": 1}, rounds=2, frac=0.5, rewind_batches=3)
    assert [h["round"] for h in hist] == [0, 1, 2]
    assert hist[2]["sparsity"] == pytest.approx(0.75, abs=0.03)


def test_replay_forgetting_and_ewc():
    r = C.Replay(100, seed=0)
    r.add(np.arange(1000))
    assert len(r.buf) == 100 and r.seen == 1000 and len(set(r.buf.tolist())) == 100
    R = np.array([[0.5, 0.9], [0.6, 0.5]])
    f = C.forgetting(R)
    assert f["forgetting"] == pytest.approx(0.1) and f["bwt"] == pytest.approx(0.1)
    m = M.MLPQ(5, (4,))
    e = C.EWC(1.0)
    e.terms.append(({n: p.detach().clone() for n, p in m.named_parameters()},
                    {n: torch.ones_like(p) for n, p in m.named_parameters()}))
    assert float(e.penalty(m).detach()) == 0.0


def test_interp_tools():
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 3, 3000)
    acts = rng.normal(size=(3000, 6)) + 4 * np.eye(6)[lab][:, :6]
    assert I.cluster_vs_regime(acts, lab, k=3)["ami"] > 0.8
    sae, st, z = I.train_sae(acts.astype(np.float32), m=8, epochs=2)
    assert z.shape == (3000, 8) and 0 <= st["fvu"] < 2
    qs_m = rng.random(3000) + (lab == 2)
    ts = _ts(datetime(2024, 1, 1, tzinfo=UTC), 3000)
    tab = I.residual_table(qs_m, qs_m - 0.01, ts, {"lab": lab})
    assert tab[0]["level"] == "2"
    m = M.MLPQ(10, (8, 4))
    X = rng.normal(size=(600, 10)).astype(np.float32)
    Y = rng.normal(size=(600, 3))
    t6 = _ts(datetime(2024, 1, 1, tzinfo=UTC), 600)
    out = I.unit_ablation(m, X, Y, t6, {"g": X[:, 0] > 0}, layer=0, units=[0, 1])
    assert len(out) == 2 and "g" in out[0] and np.isfinite(out[0]["cost_all"])


def test_qs_rows_matches_nnx():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(50, 3))
    q = np.sort(rng.normal(size=(50, 3, 7)), -1)
    r = T.qs_rows(Y, q)
    assert np.allclose(r[:, 1], nx.qs(Y[:, 1], q[:, 1]))
