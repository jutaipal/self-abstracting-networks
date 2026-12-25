#!/usr/bin/env bash
# GPU-ready launcher for full-scale Track 1 (PFMC2-3D-VEP) and Track 2 (PWM500-VEP + Feature-Kept + DREAM)
# overlap-rule & 3D-steric evaluations on a CUDA Linux workstation.
#
# Usage (from repository root):
#   nohup bash benchmarks/vep_game/steric/gpu_full_run.sh /path/to/data_dir /path/to/work_dir > steric_gpu.log 2>&1 &
#
# Expected files in DATA_DIR (checksum-verified by builders):
#   - jaspar2024.txt  (JASPAR 2024 CORE vertebrates non-redundant PFMs)
#   - a_signal.seq    (Sahu discovery sequences)
#   - demo_train.txt  (DREAM 2022 yeast demo sequences)
set -euo pipefail

DATA_DIR="${1:?Usage: $0 DATA_DIR WORK_DIR [OUT_DIR]}"
WORK_DIR="${2:?Usage: $0 DATA_DIR WORK_DIR [OUT_DIR]}"
OUT_DIR="${3:-$WORK_DIR/results}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$WORK_DIR" "$OUT_DIR"

echo "=== 1. Unit & GAME equivalence regression checks ==="
"$PYTHON" benchmarks/vep_game/steric/test_steric.py

echo "=== 2. Full Track 1 (PFMC2-3D-VEP, 5 seeds, 80 epochs) ==="
"$PYTHON" benchmarks/vep_game/builders/build_pfmc2_3d_vep.py \
  --out "$WORK_DIR/pfmc2_3d_vep_full" \
  --n-train 4096 --n-val 1024 --n-test 1024
"$PYTHON" benchmarks/vep_game/steric/run_track1.py \
  --bundle "$WORK_DIR/pfmc2_3d_vep_full" \
  --out-dir "$OUT_DIR/track1" \
  --epochs 80 --lr 0.012 --seeds 101 102 103 104 105 --resume

echo "=== 3. Track 1 mechanism & 3D-pose recovery audit ==="
"$PYTHON" benchmarks/vep_game/steric/audit_track1_recovery.py \
  --bundle "$WORK_DIR/pfmc2_3d_vep_full" \
  --out-dir "$OUT_DIR/track1" \
  --epochs 80 --seed 101

echo "=== 4. Full Track 2 follow-up (M=48 + composition decomposition + yeast ISM, 5 seeds) ==="
"$PYTHON" benchmarks/vep_game/steric/run_track2_followup.py \
  --data-dir "$DATA_DIR" \
  --work-dir "$WORK_DIR/track2_bundles" \
  --out-dir "$OUT_DIR/track2_followup" \
  --epochs 60 --lr 0.012 --seeds 201 202 203 204 205 --resume

echo "=== Done. Results written under $OUT_DIR ==="
