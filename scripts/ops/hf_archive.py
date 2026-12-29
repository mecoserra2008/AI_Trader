"""Off-site copy of data/archive to a private Hugging Face dataset, verified file by file against the local manifests.

The user approved (2026-12-29) moving the archive off the laptop on condition that no data is lost. Order of use:

    plan    every manifest entry exists locally with the recorded size; totals per set (no network)
    upload  create the private dataset if needed and upload data/archive with upload_large_folder (resumable)
    verify  for every manifest entry, the file on the Hub has the manifest's sha256 (LFS) and size;
            writes data/archive/HF_VERIFY.jsonl and prints a summary
    prune   --confirm: delete the local archive copies that verify passed. Only files under data/archive,
            never the lake. Without --confirm it lists what it would delete.

The token is read from HF_TOKEN in .env (write access) and never printed.

    .venv/Scripts/python.exe scripts/ops/hf_archive.py plan|upload|verify|prune [--confirm]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "data" / "archive"
REPO_ID = os.environ.get("HF_ARCHIVE_REPO", "mecoserra2008/ai-trader-archive")
VERIFY = ARCH / "HF_VERIFY.jsonl"

# (manifest, local directory the manifest paths are relative to, path prefix inside data/archive)
SETS = [
    (ARCH / "flow_3s" / "MANIFEST.jsonl", ARCH / "flow_3s", "flow_3s/"),
    (ARCH / "flow_3s_tmp" / "MANIFEST.jsonl", ARCH / "flow_3s_tmp", "flow_3s_tmp/"),
    (ARCH / "bn_pre_refresh_20261229.MANIFEST.jsonl", ARCH / "bn_pre_refresh_20261229", "bn_pre_refresh_20261229/"),
]


def entries() -> list[dict]:
    out = []
    for man, base, prefix in SETS:
        for line in man.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            out.append({"set": prefix.rstrip("/"), "local": base / e["path"], "repo_path": prefix + e["path"],
                        "bytes": int(e["bytes"]), "sha256": e["sha256"]})
    return out


def api():
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(ROOT / ".env", override=False)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN is not set in .env (needs a write token)")
    return HfApi(token=tok)


def plan() -> None:
    tot: dict[str, list[int]] = {}
    bad = []
    for e in entries():
        t = tot.setdefault(e["set"], [0, 0])
        t[0] += 1
        t[1] += e["bytes"]
        if not e["local"].exists() or e["local"].stat().st_size != e["bytes"]:
            bad.append(e["repo_path"])
    for s, (n, b) in tot.items():
        print(f"{s}: {n} files, {b / 1e9:.2f} GB")
    print(f"missing or size mismatch locally: {len(bad)}")
    for p in bad[:20]:
        print("  ", p)


def upload() -> None:
    a = api()
    a.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    info = a.repo_info(REPO_ID, repo_type="dataset")
    if not info.private:
        raise SystemExit(f"{REPO_ID} exists and is not private; refusing to upload")
    a.upload_large_folder(repo_id=REPO_ID, folder_path=str(ARCH), repo_type="dataset", private=True,
                          ignore_patterns=["HF_VERIFY.jsonl", ".cache/**"], num_workers=4)
    print("upload finished")


def verify() -> None:
    a = api()
    es = entries()
    rows, ok = [], 0
    for i in range(0, len(es), 100):
        chunk = es[i:i + 100]
        info = {p.path: p for p in a.get_paths_info(REPO_ID, [e["repo_path"] for e in chunk], repo_type="dataset", expand=True)}
        for e in chunk:
            p = info.get(e["repo_path"])
            lfs = getattr(p, "lfs", None) if p is not None else None
            remote_sha = lfs.sha256 if lfs is not None else None
            remote_size = getattr(p, "size", None) if p is not None else None
            good = remote_sha == e["sha256"] and remote_size == e["bytes"]
            ok += good
            rows.append({"repo_path": e["repo_path"], "bytes": e["bytes"], "sha256": e["sha256"],
                         "remote_sha256": remote_sha, "remote_bytes": remote_size, "ok": good})
    VERIFY.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"verified {ok} of {len(rows)} files on {REPO_ID}; details in {VERIFY.relative_to(ROOT)}")


def prune(confirm: bool) -> None:
    if not VERIFY.exists():
        raise SystemExit("run verify first")
    good = {json.loads(x)["repo_path"] for x in VERIFY.read_text(encoding="utf-8").splitlines() if json.loads(x)["ok"]}
    n, b = 0, 0
    for e in entries():
        if e["repo_path"] not in good or not e["local"].exists():
            continue
        if ARCH not in e["local"].resolve().parents:
            raise SystemExit(f"refusing to touch a path outside data/archive: {e['local']}")
        n += 1
        b += e["bytes"]
        if confirm:
            e["local"].unlink()
    print(f"{'deleted' if confirm else 'would delete'} {n} files, {b / 1e9:.2f} GB (manifests and HF_VERIFY.jsonl kept)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    {"plan": plan, "upload": upload, "verify": verify}.get(cmd, lambda: prune("--confirm" in sys.argv))()
