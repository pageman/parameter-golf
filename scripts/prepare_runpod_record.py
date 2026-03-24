#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


README_TEMPLATE = """This folder is a scaffold for a real Parameter Golf submission.

Status:
- This is not a submitted result yet.
- Metrics in `submission.json` and `train.log` must be replaced with real Runpod outputs before opening a PR.

Planned run:
- Author: {author}
- GitHub ID: {github_id}
- Record name: {record_name}
- Date scaffolded: {date_only}
- Track: `track_10min_16mb`

Intended workflow:
- Copy the exact trainer snapshot used for the run into this folder.
- Run the job on `8xH100 SXM` with the official FineWeb export.
- Save the exact stdout/stderr log as `train.log`.
- Replace placeholder metadata in `submission.json` with measured values.

Suggested remote command:
```bash
cd /workspace/parameter-golf
source .venv/bin/activate 2>/dev/null || true
NCCL_IB_DISABLE=1 \\
RUN_ID={slug} \\
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \\
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \\
VOCAB_SIZE=1024 \\
MAX_WALLCLOCK_SECONDS=600 \\
TRAIN_LOG_EVERY=50 \\
VAL_LOSS_EVERY=200 \\
torchrun --standalone --nproc_per_node=8 ./records/track_10min_16mb/{folder_name}/train_gpt.py
```

Files included:
- `README.md` - this scaffold
- `submission.json` - placeholder metadata to fill after a real run
- `execution_script.sh` - wrapper for remote execution
- `train.log` - placeholder to overwrite with the exact run log
- `train_gpt.py` - copied trainer snapshot
- `requirements.txt` - copied reference requirements
"""


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def make_submission_json(author: str, github_id: str, record_name: str, blurb: str) -> str:
    payload = {
        "author": author,
        "github_id": github_id,
        "name": record_name,
        "blurb": blurb,
        "date": None,
        "val_loss": None,
        "val_bpb": None,
        "bytes_total": None,
        "bytes_code": None,
    }
    return json.dumps(payload, indent=2) + "\n"


def make_execution_script(folder_name: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

cd /workspace/parameter-golf

NCCL_IB_DISABLE="${{NCCL_IB_DISABLE:-1}}" \\
RUN_ID="${{RUN_ID:-{folder_name}}}" \\
DATA_PATH="${{DATA_PATH:-/workspace/parameter-golf/data/datasets/fineweb10B_sp1024}}" \\
TOKENIZER_PATH="${{TOKENIZER_PATH:-/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model}}" \\
VOCAB_SIZE="${{VOCAB_SIZE:-1024}}" \\
MAX_WALLCLOCK_SECONDS="${{MAX_WALLCLOCK_SECONDS:-600}}" \\
TRAIN_LOG_EVERY="${{TRAIN_LOG_EVERY:-50}}" \\
VAL_LOSS_EVERY="${{VAL_LOSS_EVERY:-200}}" \\
torchrun --standalone --nproc_per_node="${{NPROC_PER_NODE:-8}}" \\
  "./records/track_10min_16mb/{folder_name}/train_gpt.py" | tee "./records/track_10min_16mb/{folder_name}/train.log"
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a local scaffold for a real Runpod Parameter Golf record.")
    parser.add_argument("--author", required=True)
    parser.add_argument("--github-id", required=True)
    parser.add_argument("--name", required=True, help="Human-readable record name.")
    parser.add_argument("--slug", required=True, help="Short filesystem slug without the date prefix.")
    parser.add_argument("--track", default="track_10min_16mb")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root. Defaults to the parent of scripts/.",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    date_only = datetime.now(timezone.utc).date().isoformat()
    folder_name = f"{date_only}_{args.slug}"
    record_dir = repo_root / "records" / args.track / folder_name
    record_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(repo_root / "train_gpt.py", record_dir / "train_gpt.py")
    shutil.copy2(repo_root / "requirements.txt", record_dir / "requirements.txt")

    blurb = (
        "Scaffold for a real 8xH100 submission. Replace all placeholder metadata with measured values "
        "from a reproducible Runpod run before submitting."
    )
    write_text(
        record_dir / "README.md",
        README_TEMPLATE.format(
            author=args.author,
            github_id=args.github_id,
            record_name=args.name,
            date_only=date_only,
            slug=args.slug,
            folder_name=folder_name,
        ),
    )
    write_text(record_dir / "submission.json", make_submission_json(args.author, args.github_id, args.name, blurb))
    write_text(record_dir / "execution_script.sh", make_execution_script(folder_name))
    write_text(
        record_dir / "train.log",
        "PLACEHOLDER: overwrite this file with the exact stdout/stderr from a real remote training run.\n",
    )
    (record_dir / "execution_script.sh").chmod(0o755)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
