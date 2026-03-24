## Candidate: 11L EMA + GPTQ-lite+ + warmdown3500 + QAT@0.15 rerun

This folder is the strongest legitimate public starting point currently available in the official repository, adapted for a fresh rerun under the `pageman` fork and extended with one low-risk export-time change.

Status:
- This is not a submitted result yet.
- `train_gpt.py` is copied from the public March 22 record snapshot, with a small GPTQ-lite+ improvement in the int6 export search grid.
- `submission.json` and `train.log` are placeholders and must be replaced with your own measured outputs before opening a PR.

Model stack in this snapshot:
- 11 transformer layers, model dim 512
- 8 attention heads with 4 KV heads
- 3x MLP expansion
- XSA on the last 4 layers
- Partial RoPE on 16 attention dims
- BigramHash with 2048 buckets and dim 128
- SmearGate
- Shared value embedding with `VE_DIM=128` on layers `9,10`
- EMA + tight SWA
- GPTQ-lite+ post-training quantization
- Late QAT threshold `0.15`

Local change on top of the public snapshot:
- `GPTQ-lite+`: the per-row int6 clip search is now configurable via `INT6_GPTQ_CLIP_PERCENTILES` and defaults to a denser search grid: `0.9990, 0.9995, 0.99975, 0.9999, 0.99995, 0.99999, 0.999995, 1.0`

Important defaults already embedded in `train_gpt.py`:
- `TRAIN_BATCH_TOKENS=786432`
- `TRAIN_SEQ_LEN=2048`
- `WARMDOWN_ITERS=3500`
- `NUM_LAYERS=11`
- `MODEL_DIM=512`
- `NUM_HEADS=8`
- `NUM_KV_HEADS=4`
- `MLP_MULT=3.0`
- `EVAL_STRIDE=64`
- `MUON_WD=0.04`
- `ADAM_WD=0.04`
- `LATE_QAT_THRESHOLD=0.15`
- `INT6_GPTQ_CLIP_PERCENTILES=0.9990,0.9995,0.99975,0.9999,0.99995,0.99999,0.999995,1.0`

Run plan:
1. Sync this branch to a Runpod `8xH100 SXM` pod using the official template.
2. Download the official `fineweb10B_sp1024` export.
3. Run three seeds, for example `1337`, `42`, and `2024`.
4. Save each exact stdout log.
5. Fill in `submission.json` using your measured best run or mean, depending on what you decide to submit.

Suggested single-seed command:
```bash
cd /workspace/parameter-golf
bash ./records/track_10min_16mb/2026-03-24_pageman_legit_entry_scaffold/execution_script.sh
```

Suggested three-seed sweep:
```bash
cd /workspace/parameter-golf
for seed in 1337 42 2024; do
  SEED="$seed" \
  RUN_ID="pageman_11l_ema_gptqlite_seed${seed}" \
  bash ./records/track_10min_16mb/2026-03-24_pageman_legit_entry_scaffold/execution_script.sh
  cp ./records/track_10min_16mb/2026-03-24_pageman_legit_entry_scaffold/train.log \
     ./records/track_10min_16mb/2026-03-24_pageman_legit_entry_scaffold/train_seed${seed}.log
done
```

Files included:
- `README.md` - run instructions and configuration summary
- `submission.json` - placeholder metadata for your rerun
- `execution_script.sh` - Runpod launch wrapper
- `train.log` - placeholder to overwrite with your exact log
- `train_gpt.py` - copied public top-record trainer snapshot
- `requirements.txt` - reference requirements for local setup
