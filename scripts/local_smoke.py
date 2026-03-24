#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def shard_summary(path: Path) -> dict[str, object]:
    size = path.stat().st_size
    return {
        "path": str(path),
        "bytes": size,
    }


def check_required_paths(repo_root: Path) -> dict[str, object]:
    data_root = repo_root / "data" / "datasets" / "fineweb10B_sp1024"
    tokenizer_root = repo_root / "data" / "tokenizers"
    train_shard = data_root / "fineweb_train_000000.bin"
    val_shard = data_root / "fineweb_val_000000.bin"
    tokenizer_model = tokenizer_root / "fineweb_1024_bpe.model"
    tokenizer_vocab = tokenizer_root / "fineweb_1024_bpe.vocab"

    return {
        "repo_root": str(repo_root),
        "dataset_ready": all(p.exists() for p in (train_shard, val_shard)),
        "tokenizer_ready": all(p.exists() for p in (tokenizer_model, tokenizer_vocab)),
        "train_shard": shard_summary(train_shard) if train_shard.exists() else None,
        "val_shard": shard_summary(val_shard) if val_shard.exists() else None,
        "tokenizer_model": str(tokenizer_model),
        "tokenizer_vocab": str(tokenizer_vocab),
    }


def run_subprocess(command: list[str], cwd: Path, timeout: int = 30) -> dict[str, object]:
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def probe_python_env(repo_root: Path, python_bin: str) -> dict[str, object]:
    return run_subprocess(
        [
            python_bin,
            "-c",
            (
                "import numpy, sentencepiece, datasets, tqdm, torch; "
                "print('python-deps-ok'); "
                "print(torch.__version__)"
            ),
        ],
        cwd=repo_root,
    )


def probe_mlx(repo_root: Path, python_bin: str) -> dict[str, object]:
    return run_subprocess(
        [
            python_bin,
            "-c",
            (
                "import mlx.core as mx; "
                "print('mlx-import-ok'); "
                "print(mx.default_device())"
            ),
        ],
        cwd=repo_root,
    )


def build_report(repo_root: Path, python_bin: str) -> dict[str, object]:
    path_report = check_required_paths(repo_root)
    python_report = probe_python_env(repo_root, python_bin)
    mlx_report = probe_mlx(repo_root, python_bin)

    local_runner = {
        "recommended_runner": None,
        "status": "blocked",
        "reason": None,
    }
    if python_report["returncode"] != 0:
        local_runner["reason"] = "python dependency check failed"
    elif mlx_report["returncode"] == 0:
        local_runner["recommended_runner"] = "train_gpt_mlx.py"
        local_runner["status"] = "ready"
        local_runner["reason"] = "MLX imports successfully"
    else:
        local_runner["recommended_runner"] = "remote torchrun on Runpod"
        local_runner["status"] = "fallback"
        local_runner["reason"] = "MLX import crashes in this session; use remote CUDA path"

    return {
        "paths": path_report,
        "python": python_report,
        "mlx": mlx_report,
        "local_runner": local_runner,
        "next_steps": [
            "If MLX probe passes, run a small local smoke job with train_gpt_mlx.py.",
            "If MLX probe fails, use the generated record scaffold plus Runpod for a real training run.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate local Parameter Golf smoke-test readiness.")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to probe. Defaults to the current interpreter.",
    )
    parser.add_argument(
        "--repo-root",
        default=Path(__file__).resolve().parents[1],
        type=Path,
        help="Repository root. Defaults to the parent of scripts/.",
    )
    args = parser.parse_args()

    report = build_report(args.repo_root.resolve(), args.python)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
