"""Kronos-mini runner for the NNX program (H-NNX-12/13/14/20). Runs ONLY in the isolated venv outside the repo
(C:\\Users\\Asus\\nnx_venv): it imports nothing from ai_trader, never opens the lake or .env, reads one exported input
.npz and writes one output .npz.

    C:\\Users\\Asus\\nnx_venv\\Scripts\\python.exe scripts/nnx_kronos_runner.py sample  IN.npz OUT.npz
    ...                                                                       embed   IN.npz OUT.npz
    ...                                                                       amnesic IN.npz OUT.npz

Model code: data/models/hf/shiyu-coder__Kronos@67b630e.../model (3 files, read in full, sha256 in its manifest.json).
Weights: Kronos-mini@f4e68697 and Kronos-Tokenizer-2k@26966d00, model.safetensors (sha256 checked here against the
manifests before loading), loaded with safetensors.torch.load_file + load_state_dict(strict=True). Two upstream imports
are shimmed instead of installed: huggingface_hub.PyTorchModelHubMixin (an empty base class: we never call
from_pretrained) and tqdm.trange (= range). model.eval() / tokenizer.eval() are called here (upstream issue #415).

sample: the upstream auto_regressive_inference loop (kronos.py), unchanged except that the sample paths are returned
        individually instead of averaged (upstream averages them, which would destroy the distribution). Inputs per
        window: 512 x (open, high, low, close, volume, amount) and timestamps; normalisation = the window's own mean / sd
        (KronosPredictor.predict), clip 5; T = 1.0, top_k = 0, top_p = 1.0; torch seed per window from the input.
embed:  one deterministic pass (no sampling): tokenizer.encode(half=True) -> model.decode_s1; returns the residual stream
        after each of the 4 transformer blocks and the final normed state, at the last context token.
amnesic: 1-step sampling with a projection hook on the output of one transformer block (H-NNX-20 causal test).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data" / "models" / "hf"
CODE = HF / "shiyu-coder__Kronos@67b630e67f6a18c9e9be918d9b4337c960db1e9a"
MODEL = HF / "NeoQuasar__Kronos-mini@f4e68697d9d5aed55cef5c96aabc3376bcad9f81"
TOK = HF / "NeoQuasar__Kronos-Tokenizer-2k@26966d0035065a0cae0ebad7af8ece35bc1fb51c"
MAX_CONTEXT = 512
CLIP = 5.0


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verify() -> dict:
    out = {}
    for d in (MODEL, TOK):
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        for f in man["files"]:
            got = _sha(d / f["file"])
            if got != f["sha256"]:
                raise SystemExit(f"sha256 mismatch for {d.name}/{f['file']}")
            out[f"{d.name}/{f['file']}"] = got
    man = json.loads((CODE / "manifest.json").read_text(encoding="utf-8"))
    for f in man["files"]:
        got = _sha(CODE / f["file"])
        if got != f["sha256"]:
            raise SystemExit(f"sha256 mismatch for code {f['file']}")
        out[f"code/{f['file']}"] = got
    return out


def _load():
    import torch
    from safetensors.numpy import load_file as np_load

    def load_file(path: str) -> dict:  # safetensors.numpy (safetensors.torch needs the undeclared 'packaging')
        return {k: torch.from_numpy(v.copy()) for k, v in np_load(path).items()}

    torch.set_num_threads(int(os.environ.get("NNX_THREADS", "2")))
    hub = types.ModuleType("huggingface_hub")

    class PyTorchModelHubMixin:  # shim: from_pretrained / push_to_hub are never used
        pass

    hub.PyTorchModelHubMixin = PyTorchModelHubMixin
    tq = types.ModuleType("tqdm")
    tq.trange = range
    sys.modules["huggingface_hub"] = hub
    sys.modules["tqdm"] = tq
    sys.path.insert(0, str(CODE))
    from model.kronos import Kronos, KronosTokenizer  # noqa: E402

    tcfg = json.loads((TOK / "config.json").read_text(encoding="utf-8"))
    mcfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    tok = KronosTokenizer(**tcfg)
    tok.load_state_dict(load_file(str(TOK / "model.safetensors")), strict=True)
    mod = Kronos(**mcfg)
    mod.load_state_dict(load_file(str(MODEL / "model.safetensors")), strict=True)
    tok.eval()
    mod.eval()
    assert not tok.training and not mod.training
    return torch, tok, mod


def _stamps(ts_us: np.ndarray) -> np.ndarray:
    """calc_time_stamps: minute, hour, weekday (Mon = 0), day, month from UTC timestamps (us)."""
    d = ts_us.astype("datetime64[us]")
    minute = (d.astype("datetime64[m]").astype(np.int64) % 60)
    hour = (d.astype("datetime64[h]").astype(np.int64) % 24)
    days = d.astype("datetime64[D]")
    weekday = (days.astype(np.int64) + 3) % 7  # 1970-01-01 was a Thursday (3)
    months = d.astype("datetime64[M]")
    day = (days - months.astype("datetime64[D]")).astype(np.int64) + 1
    month = months.astype(np.int64) % 12 + 1
    return np.stack([minute, hour, weekday, day, month], -1).astype(np.float32)


def _norm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = x.mean(0), x.std(0)
    return np.clip((x - mu) / (sd + 1e-5), -CLIP, CLIP).astype(np.float32), mu, sd


def _one(torch, tok, mod, xn, ts_w, yts_w, S, P, sample_from_logits):
    """One pass of the upstream loop for S samples of one window; returns normalised outputs (S, P, 6)."""
    with torch.no_grad():
        x = torch.from_numpy(xn)[None].repeat(S, 1, 1)
        xs = torch.from_numpy(_stamps(ts_w))[None].repeat(S, 1, 1)
        ys = torch.from_numpy(_stamps(yts_w))[None].repeat(S, 1, 1)
        x_token = tok.encode(x, half=True)
        L = x.size(1)
        full_stamp = torch.cat([xs, ys], dim=1)
        pre_buf = x_token[0].new_zeros(S, MAX_CONTEXT)
        post_buf = x_token[1].new_zeros(S, MAX_CONTEXT)
        bl = min(L, MAX_CONTEXT)
        st0 = max(0, L - MAX_CONTEXT)
        pre_buf[:, :bl] = x_token[0][:, st0:st0 + bl]
        post_buf[:, :bl] = x_token[1][:, st0:st0 + bl]
        gen_pre = x_token[0].new_empty(S, P)
        gen_post = x_token[1].new_empty(S, P)
        for i in range(P):
            cur = L + i
            win = min(cur, MAX_CONTEXT)
            toks = [pre_buf[:, :win], post_buf[:, :win]] if cur <= MAX_CONTEXT else [pre_buf, post_buf]
            cs = max(0, cur - MAX_CONTEXT)
            stamp = full_stamp[:, cs:cur, :].contiguous()
            s1_logits, context = mod.decode_s1(toks[0], toks[1], stamp)
            sp = sample_from_logits(s1_logits[:, -1, :], temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
            s2_logits = mod.decode_s2(context, sp)
            sq = sample_from_logits(s2_logits[:, -1, :], temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
            gen_pre[:, i] = sp.squeeze(-1)
            gen_post[:, i] = sq.squeeze(-1)
            if cur < MAX_CONTEXT:
                pre_buf[:, cur] = sp.squeeze(-1)
                post_buf[:, cur] = sq.squeeze(-1)
            else:
                pre_buf.copy_(torch.roll(pre_buf, shifts=-1, dims=1))
                post_buf.copy_(torch.roll(post_buf, shifts=-1, dims=1))
                pre_buf[:, -1] = sp.squeeze(-1)
                post_buf[:, -1] = sq.squeeze(-1)
        full_pre = torch.cat([x_token[0], gen_pre], dim=1)
        full_post = torch.cat([x_token[1], gen_post], dim=1)
        tot = L + P
        cs = max(0, tot - MAX_CONTEXT)
        z = tok.decode([full_pre[:, cs:tot].contiguous(), full_post[:, cs:tot].contiguous()], half=True)
        return z[:, -P:, :].numpy()


def sample(inp: dict, torch, tok, mod) -> dict:
    """Upstream auto_regressive_inference with per-sample outputs kept. inp: X (W, 512, 6), ts (W, 512) us,
    yts (W, P) us, seed (W,), n_samples, pred_len."""
    from model.kronos import sample_from_logits

    X, ts, yts, seeds = inp["X"], inp["ts"], inp["yts"], inp["seed"]
    S, P = int(inp["n_samples"]), int(inp["pred_len"])
    out = np.full((len(X), S, P, 6), np.nan, dtype=np.float32)
    CH = int(inp["chunk"]) if "chunk" in inp else 16  # samples per pass (memory); seed per (window, chunk)
    for w in range(len(X)):
        xn, mu, sd = _norm(X[w].astype(np.float64))
        zs = []
        for c0 in range(0, S, CH):
            Sc = min(CH, S - c0)
            torch.manual_seed(int(seeds[w]) * 1000 + c0)
            zs.append(_one(torch, tok, mod, xn, ts[w], yts[w], Sc, P, sample_from_logits))
        out[w] = (np.concatenate(zs, 0) * (sd + 1e-5) + mu).astype(np.float32)
    return {"paths": out}


def embed(inp: dict, torch, tok, mod) -> dict:
    """Residual stream after each transformer block + final normed state, at the last context token."""
    X, ts = inp["X"], inp["ts"]
    nl = len(mod.transformer)
    acts = np.zeros((len(X), nl + 1, mod.d_model), dtype=np.float32)
    cache = {}
    hooks = [blk.register_forward_hook(lambda m, a, o, k=k: cache.__setitem__(k, o[:, -1, :].detach().clone())) for k, blk in enumerate(mod.transformer)]
    B = 16
    with torch.no_grad():
        for i in range(0, len(X), B):
            xb = np.stack([_norm(X[w].astype(np.float64))[0] for w in range(i, min(i + B, len(X)))])
            sb = np.stack([_stamps(ts[w]) for w in range(i, min(i + B, len(X)))])
            x = torch.from_numpy(xb)
            tk = tok.encode(x, half=True)
            _, ctx = mod.decode_s1(tk[0], tk[1], torch.from_numpy(sb))
            for k in range(nl):
                acts[i:i + len(xb), k] = cache[k].numpy()
            acts[i:i + len(xb), nl] = ctx[:, -1, :].numpy()
    for h in hooks:
        h.remove()
    return {"acts": acts}


def amnesic(inp: dict, torch, tok, mod) -> dict:
    """1-step sampled closes with an optional projection removal on block `layer`'s output (all positions).
    inp: X, ts, yts (W, 1), seed, n_samples, layer, proj (R, d, d) projection matrices to remove (R runs; identity-free:
    x <- x - x @ Pr). Returns closes (W, R, S)."""
    from model.kronos import sample_from_logits

    X, ts, yts, seeds = inp["X"], inp["ts"], inp["yts"], inp["seed"]
    S, layer, Pr = int(inp["n_samples"]), int(inp["layer"]), inp["proj"].astype(np.float32)
    R = Pr.shape[0]
    out = np.full((len(X), R, S), np.nan, dtype=np.float32)
    state = {"P": None}

    def hook(m, a, o):
        if state["P"] is None:
            return o
        return o - o @ state["P"]

    h = mod.transformer[layer].register_forward_hook(hook)
    with torch.no_grad():
        for w in range(len(X)):
            xn, mu, sd = _norm(X[w].astype(np.float64))
            x = torch.from_numpy(xn)[None]
            stamp = torch.from_numpy(_stamps(ts[w]))[None]
            ystamp = torch.from_numpy(_stamps(yts[w]))[None]
            tk = tok.encode(x, half=True)
            for r in range(R):
                state["P"] = None if not np.any(Pr[r]) else torch.from_numpy(Pr[r])
                torch.manual_seed(int(seeds[w]))
                s1_logits, ctx = mod.decode_s1(tk[0], tk[1], stamp)
                s1_logits, ctx = s1_logits.repeat(S, 1, 1), ctx.repeat(S, 1, 1)
                sp = sample_from_logits(s1_logits[:, -1, :], temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
                s2 = mod.decode_s2(ctx, sp)
                sq = sample_from_logits(s2[:, -1, :], temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
                pre = torch.cat([tk[0].repeat(S, 1), sp], 1)[:, -MAX_CONTEXT:]
                post = torch.cat([tk[1].repeat(S, 1), sq], 1)[:, -MAX_CONTEXT:]
                state["P"] = None
                z = tok.decode([pre.contiguous(), post.contiguous()], half=True)[:, -1, :].numpy()
                out[w, r] = (z * (sd + 1e-5) + mu)[:, 3]
            _ = ystamp
    h.remove()
    return {"closes": out}


def main() -> None:
    mode, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    hashes = _verify()
    torch, tok, mod = _load()
    d = np.load(src, allow_pickle=False)
    inp = {k: d[k] for k in d.files}
    if "rand_seed" in inp:  # H-NNX-20 baseline: same architecture, random transformer weights, pre-trained tokenizer
        from model.kronos import Kronos

        torch.manual_seed(int(inp["rand_seed"]))
        mod = Kronos(**json.loads((MODEL / "config.json").read_text(encoding="utf-8")))
        mod.eval()
    res = {"sample": sample, "embed": embed, "amnesic": amnesic}[mode](inp, torch, tok, mod)
    res["hashes_json"] = np.array(json.dumps(hashes))
    res["torch_version"] = np.array(torch.__version__)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, dst)


if __name__ == "__main__":
    main()
