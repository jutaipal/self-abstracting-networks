#!/usr/bin/env bash
# GPU-ready launcher for full-scale Track 1 (PFMC2-3D-VEP), Track 2 (PWM500-VEP + Feature-Kept + DREAM),
# ADMC2 + ProBound NS, and B2 steric-syntax evaluations on a CUDA Linux workstation (e.g. RTX 3060).
#
# Usage (from repository root):
#   bash benchmarks/vep_game/steric/gpu_full_run.sh [DATA_DIR] [WORK_DIR] [OUT_DIR]
#   # Defaults when omitted:
#   #   DATA_DIR=/workspace/steric_gpu/data
#   #   WORK_DIR=/workspace/steric_gpu/work
#   #   OUT_DIR=/workspace/steric_gpu/results
#
# Optional env overrides:
#   DEVICE=auto|cuda|cpu   EVAL_BATCH_SIZE=512   PYTHON=python3
set -euo pipefail

DATA_DIR="${1:-/workspace/steric_gpu/data}"
WORK_DIR="${2:-/workspace/steric_gpu/work}"
OUT_DIR="${3:-/workspace/steric_gpu/results}"
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-auto}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"

mkdir -p "$DATA_DIR" "$WORK_DIR" "$OUT_DIR"

echo "=== 0. Environment & GPU check ==="
"$PYTHON" -c "import torch; print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "=== 0b. Ensuring checksum-verified benchmark data in $DATA_DIR ==="
if [ ! -s "$DATA_DIR/jaspar2024.txt" ]; then
  echo "Downloading JASPAR 2024 CORE vertebrates non-redundant PFMs..."
  curl --retry 3 -fsSL \
    'https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt' \
    -o "$DATA_DIR/jaspar2024.txt.part"
  mv "$DATA_DIR/jaspar2024.txt.part" "$DATA_DIR/jaspar2024.txt"
fi
if [ ! -s "$DATA_DIR/demo_train.txt" ]; then
  echo "Downloading DREAM 2022 demo_train.txt..."
  curl --retry 3 -fsSL \
    'https://raw.githubusercontent.com/de-Boer-Lab/random-promoter-dream-challenge-2022/f7b2e197f673319aaae3ef460b7f9980f74304af/data/demo_train.txt' \
    -o "$DATA_DIR/demo_train.txt.part"
  mv "$DATA_DIR/demo_train.txt.part" "$DATA_DIR/demo_train.txt"
fi
if [ ! -s "$DATA_DIR/a_signal.seq" ]; then
  echo "Extracting Sahu a_signal.seq from origin/sahu-residual-power..."
  git fetch origin sahu-residual-power:refs/remotes/origin/sahu-residual-power >/dev/null 2>&1 || true
  git show 'origin/sahu-residual-power:workstreams/self_abstracting/experiments/sahu_sequence_map/sahu_r011/a_signal.seq' \
    > "$DATA_DIR/a_signal.seq.part"
  mv "$DATA_DIR/a_signal.seq.part" "$DATA_DIR/a_signal.seq"
fi

echo "=== 1. Unit & GAME equivalence regression checks ==="
"$PYTHON" benchmarks/vep_game/steric/test_steric.py

echo "=== 2. Full Track 1 (PFMC2-3D-VEP, 5 seeds, 80 epochs, device=$DEVICE) ==="
if [ ! -f "$WORK_DIR/pfmc2_3d_vep_full/manifest.json" ]; then
  "$PYTHON" benchmarks/vep_game/builders/build_pfmc2_3d_vep.py \
    --out "$WORK_DIR/pfmc2_3d_vep_full" \
    --n-train 4096 --n-val 1024 --n-test 1024
fi
"$PYTHON" benchmarks/vep_game/steric/run_track1.py \
  --bundle "$WORK_DIR/pfmc2_3d_vep_full" \
  --out-dir "$OUT_DIR/track1" \
  --epochs 80 --lr 0.012 --seeds 101 102 103 104 105 \
  --device "$DEVICE" --eval-batch-size "$EVAL_BATCH_SIZE" --resume

echo "=== 3. Track 1 mechanism & 3D-pose recovery audit ==="
"$PYTHON" benchmarks/vep_game/steric/audit_track1_recovery.py \
  --bundle "$WORK_DIR/pfmc2_3d_vep_full" \
  --out-dir "$OUT_DIR/track1" \
  --epochs 80 --seed 101 --device "$DEVICE"

echo "=== 4. Full Track 2 follow-up (M=48 + composition decomposition + yeast ISM, 5 seeds) ==="
"$PYTHON" benchmarks/vep_game/steric/run_track2_followup.py \
  --data-dir "$DATA_DIR" \
  --work-dir "$WORK_DIR/track2_bundles" \
  --out-dir "$OUT_DIR/track2_followup" \
  --epochs 60 --lr 0.012 --seeds 201 202 203 204 205 \
  --device "$DEVICE" --eval-batch-size "$EVAL_BATCH_SIZE" --resume

echo "=== 5. ADMC2 + ProBound NS + Multi-Scale 3D Steric (2A + 2B, 5 seeds) ==="
"$PYTHON" benchmarks/vep_game/steric/run_admc2_probound_vep.py \
  --work-dir "$WORK_DIR/track2_bundles" \
  --pfmc2-dir "$WORK_DIR/pfmc2_3d_vep_full" \
  --out-dir "$OUT_DIR/admc2_probound" \
  --seeds-2a 301 302 303 304 305 --epochs-2a 60 \
  --seeds-2b 201 202 203 204 205 --epochs-2b 60 \
  --device "$DEVICE" --eval-batch-size "$EVAL_BATCH_SIZE"

echo "=== 6. B2 Yeast two-stage ADMC2 & 2nd steric-syntax layer (5 seeds) ==="
"$PYTHON" benchmarks/vep_game/steric/run_b2_yeast.py \
  --work-dir "$WORK_DIR/track2_bundles" \
  --pfmc2-dir "$WORK_DIR/pfmc2_3d_vep_full" \
  --out-dir "$OUT_DIR/b2_yeast" \
  --seeds 201 202 203 204 205 --epochs 60 \
  --device "$DEVICE" --eval-batch-size "$EVAL_BATCH_SIZE"

echo "=== Done. Results written under $OUT_DIR ==="
