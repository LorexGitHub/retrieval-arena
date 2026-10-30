"""Fetch every Hugging Face repo the run reads, at the revision arena/config.py pins, then prove each one
loads from the cache with the network off. Run on the login node by prefetch.sh; HF_HOME decides where.

    python hpc/prefetch_hf.py [--ollama-digests]

--ollama-digests also compares the digest of each pulled Ollama model (OLLAMA_URL) with the digests
recorded in any manifest.json under ARENA_DATA_DIR. Exit 1 if anything is missing or differs."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arena import config  # noqa: E402

# weights in formats sentence-transformers never loads; skipping them saves several GB
IGNORE = ["*.onnx", "onnx/*", "openvino/*", "*.msgpack", "*.h5", "tf_model*", "flax_model*", "rust_model*", "*.gguf"]


def specs() -> list:
    """Every embedding model the run may load: the roster, the fallbacks and block 2."""
    return [*config.roster(), *config.FALLBACKS.values(), *config.BLOCK_2]


def repos() -> list[tuple[str, str]]:
    out = [(s.hf_id, s.revision) for s in specs()]
    out.append((config.SIMILARITY_MODEL, config.SIMILARITY_REVISION))
    return list(dict.fromkeys(out))


def code_repos(model_dirs: dict[str, Path]) -> list[tuple[str, str]]:
    """The repos holding remote modeling code (config.json auto_map "org/repo--module.Class"), at code_revision."""
    out = []
    for s in specs():
        if not s.code_revision:
            continue
        auto_map = json.loads((model_dirs[s.hf_id] / "config.json").read_text()).get("auto_map", {})
        for ref in {v for v in auto_map.values() if isinstance(v, str) and "--" in v}:
            out.append((ref.split("--")[0], s.code_revision))
    return list(dict.fromkeys(out))


def fetch() -> bool:
    from huggingface_hub import snapshot_download
    ok, dirs = True, {}
    for repo, rev in repos():
        try:
            dirs[repo] = Path(snapshot_download(repo, revision=rev, ignore_patterns=IGNORE))
            print(f"ok   {repo}@{rev[:12]}", flush=True)
        except Exception as e:  # report every failure, then fail once
            print(f"FAIL {repo}@{rev[:12]}: {type(e).__name__}: {e}", flush=True)
            ok = False
    # nomic's remote code loads its weights with cached_file(hf_id, name) and no revision, so it reads
    # "main"; a cache fetched by SHA has no refs/main, and offline that lookup fails. Point main at the pin.
    for s in specs():
        if s.code_revision and s.hf_id in dirs:
            ref = dirs[s.hf_id].parents[1] / "refs" / "main"
            ref.parent.mkdir(exist_ok=True)
            ref.write_text(s.revision)
            print(f"ok   {s.hf_id}: refs/main -> {s.revision[:12]} (remote code reads main)", flush=True)
    for repo, rev in code_repos(dirs):
        try:
            snapshot_download(repo, revision=rev)
            print(f"ok   {repo}@{rev[:12]} (remote code)", flush=True)
        except Exception as e:
            print(f"FAIL {repo}@{rev[:12]} (remote code): {e}", flush=True)
            ok = False
    from datasets import load_dataset
    for name, src in config.DATASETS.items():
        try:
            n = len(load_dataset(src.hf_id, split=src.split, revision=src.revision))
            print(f"ok   dataset {name}: {src.hf_id}@{src.revision[:12]} {src.split}, {n} rows", flush=True)
        except Exception as e:
            print(f"FAIL dataset {name}: {type(e).__name__}: {e}", flush=True)
            ok = False
    return ok


OFFLINE_CHECK = """
import sys
from huggingface_hub import snapshot_download
from datasets import load_dataset
sys.path.insert(0, sys.argv[1])
from hpc.prefetch_hf import repos, IGNORE
from arena import config
bad = 0
for repo, rev in repos():
    try:
        snapshot_download(repo, revision=rev, ignore_patterns=IGNORE, local_files_only=True)
    except Exception as e:
        print(f"FAIL offline {repo}@{rev[:12]}: {e}"); bad += 1
for name, src in config.DATASETS.items():
    try:
        load_dataset(src.hf_id, split=src.split, revision=src.revision)
    except Exception as e:
        print(f"FAIL offline dataset {name}: {e}"); bad += 1
print("offline: every repo and dataset loads from the cache" if not bad else f"offline: {bad} failed")
sys.exit(1 if bad else 0)
"""


def offline_check() -> bool:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    return subprocess.run([sys.executable, "-c", OFFLINE_CHECK, str(config.ROOT)], env=env).returncode == 0


def ollama_digests() -> bool:
    from arena.llm import OllamaLLM
    pinned: dict[str, set[str]] = {}
    for path in config.DATA_DIR.glob("*/manifest.json"):
        m = json.loads(path.read_text())
        for model, dg in {**m["generators"]["digests"], **m["judges"]["digests"]}.items():
            if dg:
                pinned.setdefault(model, set()).add(dg)
    ok = True
    for model in (*config.GENERATORS, *config.JUDGES):
        dg = OllamaLLM(model).digest()
        known = pinned.get(model)
        if dg is None:
            print(f"FAIL ollama {model}: not pulled")
            ok = False
        elif known and dg not in known:
            print(f"FAIL ollama {model}: digest {dg[:12]} differs from the manifest's {sorted(known)}")
            ok = False
        else:
            print(f"ok   ollama {model}: {dg[:12]}" + (" (as in the manifest)" if known else " (no manifest yet)"))
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ollama-digests", action="store_true")
    a = p.parse_args()
    ok = fetch()
    ok &= offline_check()
    if a.ollama_digests:
        ok &= ollama_digests()
    print("prefetch complete" if ok else "prefetch found problems (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
