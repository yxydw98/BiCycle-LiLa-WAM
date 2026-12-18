#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

DATA_DIR="${DATA_DIR:-/content/data/RoboDojo}"
OUTPUT_DIR="${OUTPUT_DIR:-/content/outputs/stage2}"

if [ -d "/content/drive/MyDrive" ]; then
    STAGE1_DRIVE_CKPT_DIR="${STAGE1_DRIVE_CKPT_DIR:-/content/drive/MyDrive/BiCycle-LiLa-WAM/checkpoints/stage1}"
    DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/BiCycle-LiLa-WAM/checkpoints/stage2}"
    DRIVE_LOG_DIR="${DRIVE_LOG_DIR:-/content/drive/MyDrive/BiCycle-LiLa-WAM/logs}"
else
    STAGE1_DRIVE_CKPT_DIR="${STAGE1_DRIVE_CKPT_DIR:-$REPO_ROOT/outputs/stage1_drive}"
    DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-$REPO_ROOT/outputs/stage2_drive}"
    DRIVE_LOG_DIR="${DRIVE_LOG_DIR:-$REPO_ROOT/logs}"
fi
mkdir -p "$DATA_DIR" "$OUTPUT_DIR" "$DRIVE_CKPT_DIR" "$DRIVE_LOG_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

PARQUET_CHECK="$(find "$DATA_DIR/data/RoboDojo_lerobot_v21_video/data" -name '*.parquet' 2>/dev/null | head -n 1 || true)"
if [ -z "$PARQUET_CHECK" ]; then
    echo "=== Step A: Downloading RoboDojo subset8 to $DATA_DIR ===" | tee "$DRIVE_LOG_DIR/download_subset8.log"
    "$PYTHON_BIN" -u scripts/download_robodojo_subset.py \
        --subset subset8 \
        --out-dir "$DATA_DIR" 2>&1 | tee -a "$DRIVE_LOG_DIR/download_subset8.log"
else
    echo "=== Step A: RoboDojo subset8 already cached under $DATA_DIR ==="
fi

SRC_ARGS=()
if [ -f "$DRIVE_CKPT_DIR/latest/model.pt" ]; then
    echo "=== Step B: Resuming Stage 2 from $DRIVE_CKPT_DIR/latest ==="
    SRC_ARGS=(--resume "$DRIVE_CKPT_DIR/latest")
elif [ -f "$STAGE1_DRIVE_CKPT_DIR/latest/model.pt" ]; then
    echo "=== Step B: Initializing Stage 2 from Stage 1 Drive checkpoint ($STAGE1_DRIVE_CKPT_DIR/latest) ==="
    if [ -f "$DRIVE_CKPT_DIR/metrics.jsonl" ]; then
        mv "$DRIVE_CKPT_DIR/metrics.jsonl" "$DRIVE_CKPT_DIR/metrics_archived_$(date +%Y%m%d_%H%M%S).jsonl"
    fi
    SRC_ARGS=(--init-from "$STAGE1_DRIVE_CKPT_DIR/latest")
elif [ -f "/content/outputs/stage1/latest/model.pt" ]; then
    echo "=== Step B: Initializing Stage 2 from local Stage 1 checkpoint (/content/outputs/stage1/latest) ==="
    if [ -f "$DRIVE_CKPT_DIR/metrics.jsonl" ]; then
        mv "$DRIVE_CKPT_DIR/metrics.jsonl" "$DRIVE_CKPT_DIR/metrics_archived_$(date +%Y%m%d_%H%M%S).jsonl"
    fi
    SRC_ARGS=(--init-from "/content/outputs/stage1/latest")
else
    echo "ERROR: No Stage 1 checkpoint found at '$STAGE1_DRIVE_CKPT_DIR/latest/model.pt' or '/content/outputs/stage1/latest/model.pt', and no Stage 2 checkpoint found at '$DRIVE_CKPT_DIR/latest/model.pt'." >&2
    exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"$PYTHON_BIN" -u -m bicycle_wam.training.train \
    --config configs/stage2_cycle_birrt.yaml \
    --data-root "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --drive-backup-dir "$DRIVE_CKPT_DIR" \
    "${SRC_ARGS[@]}" 2>&1 | tee -a "$DRIVE_LOG_DIR/train_stage2.log"

if [ "${AUTO_UNASSIGN:-0}" = "1" ]; then
    echo "=== Step C: Auto-unassigning Colab runtime (AUTO_UNASSIGN=1) ==="
    "$PYTHON_BIN" -c "
try:
    from google.colab import runtime
    runtime.unassign()
except Exception as exc:
    print(f'Skipping runtime.unassign(): {exc}')
"
fi
