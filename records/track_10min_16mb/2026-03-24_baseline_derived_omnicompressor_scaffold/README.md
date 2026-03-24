This folder is a scaffold for a real Parameter Golf submission.

Status:
- This is not a submitted result yet.
- Metrics in `submission.json` and `train.log` must be replaced with real Runpod outputs before opening a PR.

Planned run:
- Author: Hifi User
- GitHub ID: hifi
- Record name: Runpod Scaffold: Baseline-Derived OmniCompressor Placeholder
- Date scaffolded: 2026-03-24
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
NCCL_IB_DISABLE=1 \
RUN_ID=baseline_derived_omnicompressor_scaffold \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
MAX_WALLCLOCK_SECONDS=600 \
TRAIN_LOG_EVERY=50 \
VAL_LOSS_EVERY=200 \
torchrun --standalone --nproc_per_node=8 ./records/track_10min_16mb/2026-03-24_baseline_derived_omnicompressor_scaffold/train_gpt.py
```

Files included:
- `README.md` - this scaffold
- `submission.json` - placeholder metadata to fill after a real run
- `execution_script.sh` - wrapper for remote execution
- `train.log` - placeholder to overwrite with the exact run log
- `train_gpt.py` - copied trainer snapshot
- `requirements.txt` - copied reference requirements
